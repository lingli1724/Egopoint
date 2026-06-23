"""
python main.py \
  --model_dir /path/to/model \
  --json_root /path/to/labeled_json \
  --image_root /path/to/images \
  --output_json ./REC_eval_result_deepseek-ocr.json \
  --max_new_tokens 64 \
  --start 0 \
  --end -1 \
  --bf16
"""

import argparse
import contextlib
import io
import json
import os
import random
import re
from typing import Any, Dict, List, Optional, Tuple

import torch
from PIL import Image, ImageDraw, ImageFont
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer

DEFAULT_JSON_ROOT = "/path/to/labeled_json"
DEFAULT_IMAGE_ROOT = "/path/to/images"
VOCAB_IMAGE_W = 1000
VOCAB_IMAGE_H = 1000


def save_json(path: str, obj: Any) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def model_name_from_path(model_dir: str) -> str:
    return os.path.basename(os.path.normpath(model_dir)) or "model"


def save_visualization(
    image_path: str,
    save_path: str,
    gt_bbox_abs: Optional[List[int]],
    pred_bbox_abs: Optional[List[int]],
    iou_val: Optional[float],
    status_text: str,
) -> None:
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    img = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(img)

    try:
        font = ImageFont.load_default()
    except Exception:
        font = None

    if gt_bbox_abs is not None:
        draw.rectangle(gt_bbox_abs, outline=(0, 255, 0), width=3)
        draw.text((gt_bbox_abs[0], max(0, gt_bbox_abs[1] - 12)), "GT", fill=(0, 255, 0), font=font)

    if pred_bbox_abs is not None:
        draw.rectangle(pred_bbox_abs, outline=(255, 0, 0), width=3)
        draw.text((pred_bbox_abs[0], max(0, pred_bbox_abs[1] - 12)), "Pred", fill=(255, 0, 0), font=font)

    iou_text = f"IoU={iou_val:.3f}" if iou_val is not None else "IoU=NA"
    draw.text((5, 5), f"{iou_text} | {status_text}", fill=(255, 255, 255), font=font)
    img.save(save_path, quality=95)


def save_raw_text(save_path: str, raw_text: str, prompt_text: str = "") -> None:
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    with open(save_path, "w", encoding="utf-8") as f:
        f.write("[PROMPT]\n")
        f.write(prompt_text if prompt_text is not None else "")
        f.write("\n\n[RAW_TEXT]\n")
        f.write(raw_text if raw_text is not None else "")


def list_json_files(data_path: str) -> List[str]:
    all_paths: List[str] = []
    for root, _, files in os.walk(data_path):
        for fn in files:
            if fn.endswith(".json"):
                all_paths.append(os.path.join(root, fn))
    return sorted(all_paths)


def sanitize_bbox(b: Any) -> Optional[List[float]]:
    if not isinstance(b, (list, tuple)) or len(b) != 4:
        return None
    try:
        x1, y1, x2, y2 = [float(x) for x in b]
    except Exception:
        return None

    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1
    return [x1, y1, x2, y2]


def round_bbox_to_int(b: Optional[List[float]]) -> Optional[List[int]]:
    if b is None:
        return None
    return [int(round(v)) for v in b]


def clamp_bbox_to_image(b: List[int], w: int, h: int) -> List[int]:
    x1, y1, x2, y2 = b
    x1 = max(0, min(w - 1, x1))
    y1 = max(0, min(h - 1, y1))
    x2 = max(0, min(w - 1, x2))
    y2 = max(0, min(h - 1, y2))
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1
    return [x1, y1, x2, y2]


def rel_1000_to_abs(b: List[float], w: int, h: int) -> Optional[List[int]]:
    x1, y1, x2, y2 = b
    out = [
        (x1 / VOCAB_IMAGE_W) * w,
        (y1 / VOCAB_IMAGE_H) * h,
        (x2 / VOCAB_IMAGE_W) * w,
        (y2 / VOCAB_IMAGE_H) * h,
    ]
    bb = round_bbox_to_int(sanitize_bbox(out))
    if bb is None:
        return None
    return clamp_bbox_to_image(bb, w, h)


def abs_to_rel_1000(b: List[float], w: int, h: int) -> Optional[List[int]]:
    x1, y1, x2, y2 = b
    out = [
        x1 / max(w, 1) * VOCAB_IMAGE_W,
        y1 / max(h, 1) * VOCAB_IMAGE_H,
        x2 / max(w, 1) * VOCAB_IMAGE_W,
        y2 / max(h, 1) * VOCAB_IMAGE_H,
    ]
    bb = round_bbox_to_int(sanitize_bbox(out))
    if bb is None:
        return None
    return [max(0, min(VOCAB_IMAGE_W, v)) for v in bb]


def iou_xyxy(a: List[int], b: List[int]) -> float:
    ax1, ay1, ax2, ay2 = [float(x) for x in a]
    bx1, by1, bx2, by2 = [float(x) for x in b]

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter_area
    if union <= 0:
        return 0.0
    return inter_area / union


_HAND_KEYWORDS = [
    "hand",
    "hands",
    "finger",
    "fingers",
    "palm",
    "thumb",
    "wrist",
    "index finger",
    "middle finger",
    "ring finger",
    "little finger",
]


def _is_hand_label(label: str) -> bool:
    if not label:
        return False
    s = label.strip().lower()
    return any(k in s for k in _HAND_KEYWORDS)


def _bbox_area(bb: List[int]) -> float:
    x1, y1, x2, y2 = bb
    return max(0, x2 - x1) * max(0, y2 - y1)


def _parse_det_to_bboxes(det_raw: str) -> List[List[int]]:
    if not det_raw:
        return []
    boxes: List[List[int]] = []
    for m in re.finditer(
        r"\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]",
        det_raw,
    ):
        bb = round_bbox_to_int(sanitize_bbox([m.group(1), m.group(2), m.group(3), m.group(4)]))
        if bb is not None:
            boxes.append(bb)
    return boxes


def extract_deepseek_groundings(text: str) -> List[Dict[str, Any]]:
    if not text:
        return []
    pattern = re.compile(r"<\|ref\|>(.*?)<\|/ref\|>\s*<\|det\|>(.*?)<\|/det\|>", flags=re.DOTALL)
    out: List[Dict[str, Any]] = []
    for m in pattern.finditer(text):
        label = (m.group(1) or "").strip()
        det_raw = (m.group(2) or "").strip()
        bboxes = _parse_det_to_bboxes(det_raw)
        if bboxes:
            out.append({"label": label, "bboxes": bboxes})
    return out


def extract_bbox_from_text_deepseek(text: str) -> Optional[List[int]]:
    groups = extract_deepseek_groundings(text)
    if not groups:
        return None

    candidates: List[List[int]] = []
    for g in groups:
        if _is_hand_label(g["label"]):
            continue
        candidates.extend(g["bboxes"])

    if not candidates:
        return None

    candidates.sort(key=_bbox_area, reverse=True)
    return candidates[0]


def _extract_grounding_line(stdout_text: str) -> str:
    if not stdout_text:
        return ""
    lines = []
    for ln in stdout_text.splitlines():
        if "<|ref|>" in ln and "<|det|>" in ln:
            lines.append(ln.strip())
    return "\n".join(lines).strip()


def find_target_annotation(sample: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    anns = sample.get("annotations", [])
    if not isinstance(anns, list):
        return None

    candidates = []
    for ann in anns:
        if str(ann.get("ann_id")).lower() != "1":
            continue
        bb = sanitize_bbox(ann.get("bbox"))
        if bb is None:
            continue
        expr_list = ann.get("expressions")
        expr_len = len(expr_list) if isinstance(expr_list, list) else 0
        candidates.append((expr_len, ann))

    if not candidates:
        return None
    candidates.sort(key=lambda x: x[0], reverse=True)
    return candidates[0][1]


def get_underspecified_referents(target_ann: Dict[str, Any]) -> List[str]:
    val = target_ann.get("underspecified_referent")
    if isinstance(val, list):
        refs = [x.strip() for x in val if isinstance(x, str) and x.strip()]
        if refs:
            return refs
    if isinstance(val, str) and val.strip():
        return [val.strip()]
    return ["None"]


def resolve_image_path(json_path: str, image_root: str, sample: Dict[str, Any]) -> str:
    file_name = sample.get("file_name", "")
    if isinstance(file_name, str) and file_name:
        if os.path.isabs(file_name) and os.path.exists(file_name):
            return file_name

        split = os.path.basename(os.path.dirname(json_path))
        candidates = [
            os.path.join(image_root, split, file_name),
            os.path.join(image_root, file_name),
            os.path.join(os.path.dirname(json_path), file_name),
        ]
        for c in candidates:
            if os.path.exists(c):
                return c

    return ""


def build_prompt(underspecified_referent: str) -> str:
    return (
        "<image>\n"
        "<|grounding|> "
        "Your task is to localize the pointed-at target object and output its bounding box. "
        f"Locate the target object's underspecified reference: {underspecified_referent}."
        
    )


@torch.inference_mode()
def infer_one(model, tokenizer, image_path: str, prompt: str, max_new_tokens: int) -> Tuple[Optional[List[int]], str, str]:
    os.makedirs("./tmp_output", exist_ok=True)

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        res = model.infer(
            tokenizer,
            prompt=prompt,
            image_file=image_path,
            output_path="./tmp_output",
            base_size=1024,
            image_size=640,
            crop_mode=True,
            test_compress=True,
            save_results=False,
        )

    decoded = ""
    if res is not None:
        decoded = str(res).strip()

    if not decoded:
        printed = buf.getvalue()
        decoded = _extract_grounding_line(printed)

    bbox_norm = extract_bbox_from_text_deepseek(decoded)
    return bbox_norm, decoded, prompt


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", type=str, required=True)
    ap.add_argument("--json_root", type=str, default=DEFAULT_JSON_ROOT)
    ap.add_argument("--image_root", type=str, default=DEFAULT_IMAGE_ROOT)
    ap.add_argument("--output_json", type=str, required=True)
    ap.add_argument("--max_new_tokens", type=int, default=64)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=-1)
    ap.add_argument("--bf16", action="store_true")
    args = ap.parse_args()

    print(f"Loading DeepSeek-OCR from {args.model_dir} ...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True)

    model = AutoModel.from_pretrained(
        args.model_dir,
        trust_remote_code=True,
        use_safetensors=True,
        _attn_implementation="flash_attention_2",
    ).eval()

    if tokenizer.eos_token_id is None:
        if tokenizer.eos_token is None and tokenizer.sep_token is not None:
            tokenizer.eos_token = tokenizer.sep_token
        elif tokenizer.eos_token is None and tokenizer.unk_token is not None:
            tokenizer.eos_token = tokenizer.unk_token
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token is not None:
            tokenizer.pad_token = tokenizer.eos_token
        elif tokenizer.unk_token is not None:
            tokenizer.pad_token = tokenizer.unk_token

    eos_id = tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id
    if hasattr(model, "config"):
        if getattr(model.config, "eos_token_id", None) is None and eos_id is not None:
            model.config.eos_token_id = eos_id
        if getattr(model.config, "pad_token_id", None) is None and pad_id is not None:
            model.config.pad_token_id = pad_id
    if getattr(model, "generation_config", None) is not None:
        if getattr(model.generation_config, "eos_token_id", None) is None and eos_id is not None:
            model.generation_config.eos_token_id = eos_id
        if getattr(model.generation_config, "pad_token_id", None) is None and pad_id is not None:
            model.generation_config.pad_token_id = pad_id

    if torch.cuda.is_available():
        model = model.cuda()
        if args.bf16:
            model = model.to(torch.bfloat16)
    elif args.bf16:
        model = model.to(torch.bfloat16)

    model_name = model_name_from_path(args.model_dir)
    visualize_dir = os.path.abspath(os.path.join(".", "visualize", model_name))
    os.makedirs(visualize_dir, exist_ok=True)

    all_jsons = list_json_files(args.json_root)
    if not all_jsons:
        raise ValueError(f"No json files found under: {args.json_root}")

    random.shuffle(all_jsons)

    n = len(all_jsons)
    start = max(0, args.start)
    end = n if args.end == -1 else min(n, args.end)
    if start >= end:
        raise ValueError(f"Invalid slice: start={start}, end={end}, len={n}")

    print(f"Loaded json files: {n}, running [{start}, {end})")

    results: List[Dict[str, Any]] = []
    parsed_ok = 0
    skipped_negative = 0
    skipped_missing_target = 0
    valid_iou_count = 0
    gt_iou_count = 0
    iou_sum = 0.0
    hit_03 = 0
    hit_05 = 0
    hit_07 = 0

    for idx in tqdm(range(start, end), desc="Inferring REC"):
        json_path = all_jsons[idx]
        stem = os.path.splitext(os.path.basename(json_path))[0]

        try:
            with open(json_path, "r", encoding="utf-8") as f:
                sample = json.load(f)
        except Exception as e:
            results.append(
                {
                    "index": idx,
                    "json_path": json_path,
                    "pred": None,
                    "gt": None,
                    "iou": None,
                    "raw_text": "",
                    "error": f"json_load_failed: {repr(e)}",
                }
            )
            continue

        if str(sample.get("sample_type", "")).lower() == "negative":
            skipped_negative += 1
            continue

        image_path = resolve_image_path(json_path, args.image_root, sample)
        if not image_path:
            results.append(
                {
                    "index": idx,
                    "json_path": json_path,
                    "pred": None,
                    "gt": None,
                    "iou": None,
                    "raw_text": "",
                    "error": "image_path_resolve_failed",
                }
            )
            continue

        w = int(sample.get("width", 0))
        h = int(sample.get("height", 0))
        if w <= 0 or h <= 0:
            try:
                with Image.open(image_path) as im:
                    w, h = im.size
            except Exception:
                w, h = 0, 0

        target_ann = find_target_annotation(sample)
        if target_ann is None or w <= 0 or h <= 0:
            skipped_missing_target += 1
            vis_name = f"{idx:06d}_{stem}.jpg"
            txt_name = f"{idx:06d}_{stem}.txt"
            try:
                save_visualization(
                    image_path=image_path,
                    save_path=os.path.join(visualize_dir, vis_name),
                    gt_bbox_abs=None,
                    pred_bbox_abs=None,
                    iou_val=None,
                    status_text="missing_target_or_invalid_sample",
                )
            except Exception:
                pass
            save_raw_text(
                os.path.join(visualize_dir, txt_name),
                "SKIPPED: missing_target_or_invalid_sample",
                "",
            )
            results.append(
                {
                    "index": idx,
                    "json_path": json_path,
                    "image": image_path,
                    "image_size": [w, h],
                    "gt": None,
                    "pred": None,
                    "iou": None,
                    "raw_text": "",
                    "error": "missing_target_or_invalid_sample",
                }
            )
            continue

        gt_bbox_abs = round_bbox_to_int(sanitize_bbox(target_ann.get("bbox")))
        if gt_bbox_abs is not None:
            gt_bbox_abs = clamp_bbox_to_image(gt_bbox_abs, w, h)

        referents = get_underspecified_referents(target_ann)
        assert referents, f"Positive sample missing underspecified_referent: {json_path}"

        for ref_i, underspecified_referent in enumerate(referents):
            prompt = build_prompt(underspecified_referent)
            try:
                pred_raw, raw_text, prompt_used = infer_one(
                    model=model,
                    tokenizer=tokenizer,
                    image_path=image_path,
                    prompt=prompt,
                    max_new_tokens=args.max_new_tokens,
                )

                pred_abs = None
                pred_rel = None
                if pred_raw is not None:
                    parsed_ok += 1
                    pred_rel = round_bbox_to_int(sanitize_bbox(pred_raw))
                    pred_abs = rel_1000_to_abs(pred_raw, w, h) if pred_rel is not None else None

                iou_val = None
                gt_rel = abs_to_rel_1000(gt_bbox_abs, w, h) if gt_bbox_abs is not None else None
                if gt_bbox_abs is not None:
                    gt_iou_count += 1
                    if pred_abs is not None:
                        iou_val = iou_xyxy(pred_abs, gt_bbox_abs)
                        valid_iou_count += 1
                        iou_sum += iou_val
                        if iou_val >= 0.3:
                            hit_03 += 1
                        if iou_val >= 0.5:
                            hit_05 += 1
                        if iou_val >= 0.7:
                            hit_07 += 1

                vis_name = f"{idx:06d}_{stem}_ref{ref_i}.jpg"
                txt_name = f"{idx:06d}_{stem}_ref{ref_i}.txt"
                try:
                    save_visualization(
                        image_path=image_path,
                        save_path=os.path.join(visualize_dir, vis_name),
                        gt_bbox_abs=gt_bbox_abs,
                        pred_bbox_abs=pred_abs,
                        iou_val=iou_val,
                        status_text="ok" if pred_abs is not None else "parse_failed_or_filtered",
                    )
                except Exception:
                    pass
                save_raw_text(os.path.join(visualize_dir, txt_name), raw_text, prompt_used)

                results.append(
                    {
                        "index": idx,
                        "json_path": json_path,
                        "image": image_path,
                        "image_size": [w, h],
                        "underspecified_referent": underspecified_referent,
                        "gt": {
                            "bbox_2d_abs": gt_bbox_abs,
                            "bbox_2d": gt_rel,
                        }
                        if gt_bbox_abs is not None
                        else None,
                        "pred": {
                            "bbox_2d_abs": pred_abs,
                            "bbox_2d": pred_rel,
                        }
                        if pred_abs is not None
                        else None,
                        "iou": iou_val,
                        "raw_text": raw_text,
                        "error": None if pred_abs is not None else "parse_failed_or_filtered",
                    }
                )

            except Exception as e:
                vis_name = f"{idx:06d}_{stem}_ref{ref_i}.jpg"
                txt_name = f"{idx:06d}_{stem}_ref{ref_i}.txt"
                try:
                    save_visualization(
                        image_path=image_path,
                        save_path=os.path.join(visualize_dir, vis_name),
                        gt_bbox_abs=gt_bbox_abs,
                        pred_bbox_abs=None,
                        iou_val=None,
                        status_text="infer_exception",
                    )
                except Exception:
                    pass
                save_raw_text(os.path.join(visualize_dir, txt_name), f"INFER_EXCEPTION: {repr(e)}", prompt)
                results.append(
                    {
                        "index": idx,
                        "json_path": json_path,
                        "image": image_path,
                        "image_size": [w, h],
                        "underspecified_referent": underspecified_referent,
                        "gt": {"bbox_2d_abs": gt_bbox_abs} if gt_bbox_abs else None,
                        "pred": None,
                        "iou": None,
                        "raw_text": "",
                        "error": f"infer_exception: {repr(e)}",
                    }
                )

        if (idx - start + 1) % 20 == 0:
            print(f"[{idx + 1}/{end}] parsed_ok={parsed_ok}, valid_iou={valid_iou_count}")

    iou_avg = (iou_sum / gt_iou_count) if gt_iou_count > 0 else 0.0
    acc_03 = (hit_03 / gt_iou_count) if gt_iou_count > 0 else 0.0
    acc_05 = (hit_05 / gt_iou_count) if gt_iou_count > 0 else 0.0
    acc_07 = (hit_07 / gt_iou_count) if gt_iou_count > 0 else 0.0

    out_obj = {
        "meta": {
            "model_dir": args.model_dir,
            "visualize_dir": visualize_dir,
            "json_root": args.json_root,
            "image_root": args.image_root,
            "coord_mode": "relative_1000",
            "start": start,
            "end": end,
            "count": end - start,
            "parsed_ok": parsed_ok,
            "skipped_negative": skipped_negative,
            "skipped_missing_target": skipped_missing_target,
            "valid_iou_count": valid_iou_count,
            "gt_iou_count": gt_iou_count,
        },
        "metrics": {
            "iou@0.3": acc_03,
            "iou@0.5": acc_05,
            "iou@0.7": acc_07,
            "iou_avg": iou_avg,
        },
        "results": results,
    }

    save_json(args.output_json, out_obj)
    print(f"Saved predictions to: {args.output_json}")
    print(
        f"IoU@0.3={acc_03:.4f}, IoU@0.5={acc_05:.4f}, IoU@0.7={acc_07:.4f}, IoU_avg={iou_avg:.4f} "
        f"(valid_pred={valid_iou_count}, gt={gt_iou_count})"
    )


if __name__ == "__main__":
    main()

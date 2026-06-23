"""
python main.py \
  --model_dir /path/to/model \
  --data_path /path/to/data_json \
  --output_json ./pog_eval_result.json \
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

VOCAB_IMAGE_W = 1000
VOCAB_IMAGE_H = 1000


def save_json(path: str, obj: Any) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def model_name_from_path(model_dir: str) -> str:
    return os.path.basename(os.path.normpath(model_dir)) or "model"


def list_json_files(data_path: str) -> List[str]:
    all_paths: List[str] = []
    for root, _, files in os.walk(data_path):
        for fn in files:
            if fn.endswith(".json"):
                all_paths.append(os.path.join(root, fn))
    return sorted(all_paths)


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


def get_hand_bbox(sample: Dict[str, Any]) -> Optional[List[int]]:
    anns = sample.get("annotations", [])
    if isinstance(anns, list):
        for a in anns:
            if str(a.get("ann_id", "")).lower() == "anno_hand":
                bb = round_bbox_to_int(sanitize_bbox(a.get("bbox")))
                if bb is not None:
                    return bb
    return None


def get_gt_bbox_abs(sample: Dict[str, Any]) -> Optional[List[int]]:
    anns = sample.get("annotations", [])
    if not isinstance(anns, list):
        return None

    non_hand: List[Dict[str, Any]] = []
    for a in anns:
        if str(a.get("category_name", "")).lower() != "hand" and "bbox" in a:
            non_hand.append(a)

    if not non_hand:
        return None

    def score(ann: Dict[str, Any]) -> Tuple[int, int]:
        expr = ann.get("expressions")
        has_expr = 1 if isinstance(expr, list) and len(expr) > 0 else 0
        bb = sanitize_bbox(ann.get("bbox"))
        area = 0
        if bb is not None:
            area = int(max(0.0, bb[2] - bb[0]) * max(0.0, bb[3] - bb[1]))
        return (has_expr, area)

    tgt = sorted(non_hand, key=score, reverse=True)[0]
    bb = round_bbox_to_int(sanitize_bbox(tgt.get("bbox")))
    return bb


def resolve_image_path(json_path: str, data_path: str, sample: Dict[str, Any]) -> str:
    file_name = sample.get("file_name", "")
    if isinstance(file_name, str) and file_name:
        if os.path.isabs(file_name) and os.path.exists(file_name):
            return file_name

        split = os.path.basename(os.path.dirname(json_path))
        data_root = os.path.abspath(data_path)
        resize_root = os.path.dirname(data_root) if os.path.basename(data_root) == "json" else data_root

        candidates = [
            os.path.join(resize_root, "img", split, file_name),
            os.path.join(resize_root, "img", file_name),
            os.path.join(os.path.dirname(json_path), file_name),
        ]
        for c in candidates:
            if os.path.exists(c):
                return c

    return ""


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


def bbox_to_1000(hand_bbox: List[int], w: int, h: int) -> List[int]:
    x1, y1, x2, y2 = hand_bbox
    out = [
        int(round(x1 / max(w, 1) * VOCAB_IMAGE_W)),
        int(round(y1 / max(h, 1) * VOCAB_IMAGE_H)),
        int(round(x2 / max(w, 1) * VOCAB_IMAGE_W)),
        int(round(y2 / max(h, 1) * VOCAB_IMAGE_H)),
    ]
    return [max(0, min(VOCAB_IMAGE_W, v)) for v in out]


def build_prompt(hand_bbox: List[int], w: int, h: int) -> str:
    hand_input = bbox_to_1000(hand_bbox, w, h)
    return (
        "<image>\n"
        "<|grounding|> "
        f"Hand bbox in [0, 1000] relative coordinates: {hand_input}. "
        "Your task is to localize the hand-pointing object and output its bounding box. "
        
    )


@torch.inference_mode()
def infer_one(
    model,
    tokenizer,
    image_path: str,
    hand_bbox: List[int],
    w: int,
    h: int,
    max_new_tokens: int,
) -> Tuple[Optional[List[int]], str, str]:
    ds_prompt = build_prompt(hand_bbox, w, h)

    os.makedirs("./tmp_output", exist_ok=True)

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        res = model.infer(
            tokenizer,
            prompt=ds_prompt,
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
    return bbox_norm, decoded, ds_prompt


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", type=str, required=True)
    ap.add_argument("--data_path", type=str, required=True, help="Directory containing json files (recursive).")
    ap.add_argument("--output_json", type=str, required=True)
    ap.add_argument("--max_new_tokens", type=int, default=64)  # kept for compatibility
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

    # Make generation token ids explicit to avoid repeated pad/eos warnings in infer().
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

    all_jsons = list_json_files(args.data_path)
    if not all_jsons:
        raise ValueError(f"No json files found under: {args.data_path}")

    n = len(all_jsons)
    loaded_items: List[Dict[str, Any]] = []
    json_load_failed = 0
    for json_path in tqdm(all_jsons, desc="Loading jsons"):
        try:
            with open(json_path, "r", encoding="utf-8") as f:
                sample = json.load(f)
            loaded_items.append({"json_path": json_path, "sample": sample})
        except Exception:
            json_load_failed += 1

    if not loaded_items:
        raise ValueError(f"All json files failed to load under: {args.data_path}")

    loaded_n = len(loaded_items)
    start = max(0, args.start)
    if args.end == -1:
        sample_count = loaded_n - start
        end = loaded_n
    else:
        sample_count = args.end - start
        end = args.end
    if sample_count <= 0:
        raise ValueError(
            f"Invalid sample size: start={start}, end={args.end}, loaded={loaded_n}. Need end - start > 0."
        )

    random.shuffle(loaded_items)
    selected_items = loaded_items[: min(sample_count, loaded_n)]
    selected_n = len(selected_items)

    print(
        f"Found jsons: {n}, loaded: {loaded_n}, load_failed: {json_load_failed}, "
        f"randomly selected: {selected_n} (requested={sample_count})."
    )

    results: List[Dict[str, Any]] = []
    parsed_ok = 0
    skipped_no_hand_bbox = 0
    valid_iou_count = 0
    gt_iou_count = 0
    iou_sum = 0.0
    hit_03 = 0
    hit_05 = 0
    hit_07 = 0

    for idx, item in enumerate(tqdm(selected_items, desc="Inferring POG")):
        json_path = item["json_path"]
        sample = item["sample"]

        image_path = resolve_image_path(json_path, args.data_path, sample)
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

        hand_bbox = get_hand_bbox(sample)
        gt_bbox_abs = get_gt_bbox_abs(sample)
        if gt_bbox_abs is not None and w > 0 and h > 0:
            gt_bbox_abs = clamp_bbox_to_image(gt_bbox_abs, w, h)

        if not hand_bbox or w <= 0 or h <= 0:
            if not hand_bbox:
                skipped_no_hand_bbox += 1
            vis_name = f"{idx:06d}_{os.path.splitext(os.path.basename(json_path))[0]}.jpg"
            txt_name = f"{idx:06d}_{os.path.splitext(os.path.basename(json_path))[0]}.txt"
            try:
                save_visualization(
                    image_path=image_path,
                    save_path=os.path.join(visualize_dir, vis_name),
                    gt_bbox_abs=gt_bbox_abs,
                    pred_bbox_abs=None,
                    iou_val=None,
                    status_text="skip_no_hand_bbox" if not hand_bbox else "invalid_sample",
                )
            except Exception:
                pass
            save_raw_text(
                os.path.join(visualize_dir, txt_name),
                "SKIPPED: missing_hand_bbox_skip" if not hand_bbox else "SKIPPED: invalid_sample",
                "",
            )
            results.append(
                {
                    "index": idx,
                    "json_path": json_path,
                    "image": image_path,
                    "image_size": [w, h],
                    "pred": None,
                    "gt": {"bbox_2d_abs": gt_bbox_abs} if gt_bbox_abs else None,
                    "iou": None,
                    "raw_text": "",
                    "error": "missing_hand_bbox_skip" if not hand_bbox else "invalid_sample",
                }
            )
            continue

        try:
            pred_raw, raw_text, prompt = infer_one(
                model=model,
                tokenizer=tokenizer,
                image_path=image_path,
                hand_bbox=hand_bbox,
                w=w,
                h=h,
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

            vis_name = f"{idx:06d}_{os.path.splitext(os.path.basename(json_path))[0]}.jpg"
            txt_name = f"{idx:06d}_{os.path.splitext(os.path.basename(json_path))[0]}.txt"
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
            save_raw_text(os.path.join(visualize_dir, txt_name), raw_text, prompt)

            results.append(
                {
                    "index": idx,
                    "json_path": json_path,
                    "image": image_path,
                    "image_size": [w, h],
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
            vis_name = f"{idx:06d}_{os.path.splitext(os.path.basename(json_path))[0]}.jpg"
            txt_name = f"{idx:06d}_{os.path.splitext(os.path.basename(json_path))[0]}.txt"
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
            save_raw_text(
                os.path.join(visualize_dir, txt_name),
                f"INFER_EXCEPTION: {repr(e)}",
                build_prompt(hand_bbox, w, h),
            )
            results.append(
                {
                    "index": idx,
                    "json_path": json_path,
                    "image": image_path,
                    "image_size": [w, h],
                    "gt": {"bbox_2d_abs": gt_bbox_abs} if gt_bbox_abs else None,
                    "pred": None,
                    "iou": None,
                    "raw_text": "",
                    "error": f"infer_exception: {repr(e)}",
                }
            )

        if (idx + 1) % 20 == 0:
            print(f"[{idx + 1}/{selected_n}] parsed_ok={parsed_ok}, valid_iou={valid_iou_count}")

    iou_avg = (iou_sum / gt_iou_count) if gt_iou_count > 0 else 0.0
    acc_03 = (hit_03 / gt_iou_count) if gt_iou_count > 0 else 0.0
    acc_05 = (hit_05 / gt_iou_count) if gt_iou_count > 0 else 0.0
    acc_07 = (hit_07 / gt_iou_count) if gt_iou_count > 0 else 0.0

    out_obj = {
        "meta": {
            "model_dir": args.model_dir,
            "visualize_dir": visualize_dir,
            "data_path": args.data_path,
            "coord_mode": "relative_1000",
            "start": start,
            "end": end,
            "count": selected_n,
            "total_json_count": n,
            "loaded_json_count": loaded_n,
            "json_load_failed": json_load_failed,
            "parsed_ok": parsed_ok,
            "skipped_no_hand_bbox": skipped_no_hand_bbox,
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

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
import json
import os
import re
from typing import Any, Dict, List, Optional, Tuple

import torch
from PIL import Image, ImageDraw, ImageFont
from tqdm import tqdm
from transformers import AutoModelForImageTextToText, AutoProcessor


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
        (x1 / 1000.0) * w,
        (y1 / 1000.0) * h,
        (x2 / 1000.0) * w,
        (y2 / 1000.0) * h,
    ]
    bb = round_bbox_to_int(sanitize_bbox(out))
    if bb is None:
        return None
    return clamp_bbox_to_image(bb, w, h)


def abs_to_rel_1000(b: List[float], w: int, h: int) -> Optional[List[int]]:
    x1, y1, x2, y2 = b
    out = [
        x1 / max(w, 1) * 1000.0,
        y1 / max(h, 1) * 1000.0,
        x2 / max(w, 1) * 1000.0,
        y2 / max(h, 1) * 1000.0,
    ]
    bb = round_bbox_to_int(sanitize_bbox(out))
    if bb is None:
        return None
    return [max(0, min(1000, v)) for v in bb]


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


def extract_bbox_from_text(text: str) -> Optional[List[float]]:
    if not text:
        return None

    for m in re.finditer(r"\{.*?\}", text, flags=re.DOTALL):
        block = m.group(0)
        if "bbox_2d" not in block:
            continue
        try:
            obj = json.loads(block)
            if isinstance(obj, dict) and "bbox_2d" in obj:
                bb = sanitize_bbox(obj["bbox_2d"])
                if bb is not None:
                    return bb
        except Exception:
            pass

    m = re.search(
        r"bbox_2d\s*[:=]\s*\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]",
        text,
    )
    if m:
        bb = sanitize_bbox([m.group(1), m.group(2), m.group(3), m.group(4)])
        if bb is not None:
            return bb

    m = re.search(
        r"\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]",
        text,
    )
    if m:
        bb = sanitize_bbox([m.group(1), m.group(2), m.group(3), m.group(4)])
        if bb is not None:
            return bb

    return None


def infer_coord_mode(model_dir: str, coord_mode: str) -> str:
    if coord_mode in {"relative", "absolute"}:
        return coord_mode
    s = model_dir.lower()
    if "qwen3" in s:
        return "relative"
    return "absolute"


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
        # Prefer entries with expressions; then larger area.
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


def bbox_to_1000(hand_bbox: List[int], w: int, h: int) -> List[int]:
    x1, y1, x2, y2 = hand_bbox
    out = [
        int(round(x1 / max(w, 1) * 1000.0)),
        int(round(y1 / max(h, 1) * 1000.0)),
        int(round(x2 / max(w, 1) * 1000.0)),
        int(round(y2 / max(h, 1) * 1000.0)),
    ]
    return [max(0, min(1000, v)) for v in out]


def build_prompt(hand_bbox: List[int], w: int, h: int, use_relative_coord: bool) -> str:
    hand_input = bbox_to_1000(hand_bbox, w, h) if use_relative_coord else hand_bbox

    if use_relative_coord:
        return (
            "You are an object bounding box detector. Given an image and a hand bbox, "
            "predict the bounding box of the object being pointed at in format [x1, y1, x2, y2] "
            "where coordinates are in range [0, 1000] (relative to image size). "
            f"Input hand bbox: {hand_input}. "
            "Return ONLY the bbox of the hand pointed object in this format: {\"bbox_2d\": [x1, y1, x2, y2]}."
        )

    return (
        "You are an object bounding box detector. Given an image and a hand bbox, "
        "predict the bounding box of the object being pointed at in format [x1, y1, x2, y2] "
        "in absolute pixel coordinates. "
        f"Input hand bbox: {hand_input}. "
        "Return ONLY the bbox of the hand pointed object in this format: {\"bbox_2d\": [x1, y1, x2, y2]}."
    )


@torch.inference_mode()
def infer_one(
    model,
    processor,
    image_path: str,
    prompt: str,
    max_new_tokens: int,
) -> Tuple[Optional[List[float]], str]:
    msgs = [{
        "role": "user",
        "content": [
            {"type": "image", "image": image_path},
            {"type": "text", "text": prompt},
        ],
    }]

    inputs = processor.apply_chat_template(
        msgs,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    )
    inputs = {k: v.to(model.device) for k, v in inputs.items()}

    out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    trimmed = out[:, inputs["input_ids"].shape[1]:]
    decoded = processor.batch_decode(trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0].strip()

    pred_bbox = extract_bbox_from_text(decoded)
    return pred_bbox, decoded


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", type=str, required=True)
    ap.add_argument("--data_path", type=str, required=True, help="Directory containing json files (recursive).")
    ap.add_argument("--output_json", type=str, required=True)
    ap.add_argument("--max_new_tokens", type=int, default=64)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=-1)
    ap.add_argument("--bf16", action="store_true")
    ap.add_argument(
        "--coord_mode",
        type=str,
        default="auto",
        choices=["auto", "relative", "absolute"],
        help="auto: Qwen3->relative(0-1000), others->absolute",
    )
    args = ap.parse_args()

    dtype = torch.bfloat16 if args.bf16 else None

    print(f"Loading model from {args.model_dir} ...")
    model = AutoModelForImageTextToText.from_pretrained(
        args.model_dir,
        torch_dtype=dtype,
        device_map="auto",
        trust_remote_code=True,
    ).eval()
    processor = AutoProcessor.from_pretrained(args.model_dir, trust_remote_code=True)

    mode = infer_coord_mode(args.model_dir, args.coord_mode)
    use_relative_coord = mode == "relative"
    print(f"Coordinate mode: {mode}")
    model_name = model_name_from_path(args.model_dir)
    visualize_dir = os.path.abspath(os.path.join(".", "visualize", model_name))
    os.makedirs(visualize_dir, exist_ok=True)

    all_jsons = list_json_files(args.data_path)
    if not all_jsons:
        raise ValueError(f"No json files found under: {args.data_path}")

    n = len(all_jsons)
    start = max(0, args.start)
    end = n if args.end == -1 else min(n, args.end)
    if start >= end:
        raise ValueError(f"Invalid slice: start={start}, end={end}, len={n}")

    print(f"Loaded json files: {n}, running [{start}, {end})")

    results: List[Dict[str, Any]] = []
    parsed_ok = 0
    skipped_no_hand_bbox = 0
    valid_iou_count = 0
    gt_iou_count = 0
    iou_sum = 0.0
    hit_03 = 0
    hit_05 = 0
    hit_07 = 0

    for idx in tqdm(range(start, end), desc="Inferring POG"):
        json_path = all_jsons[idx]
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
                from PIL import Image

                with Image.open(image_path) as im:
                    w, h = im.size
            except Exception:
                w, h = 0, 0

        hand_bbox = get_hand_bbox(sample)
        gt_bbox_abs = get_gt_bbox_abs(sample)
        if gt_bbox_abs is not None:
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
            prompt_for_txt = build_prompt(hand_bbox, w, h, use_relative_coord) if hand_bbox and w > 0 and h > 0 else ""
            save_raw_text(
                os.path.join(visualize_dir, txt_name),
                "SKIPPED: missing_hand_bbox_skip" if not hand_bbox else "SKIPPED: invalid_sample",
                prompt_for_txt,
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

        hand_bbox = clamp_bbox_to_image(hand_bbox, w, h)
        prompt = build_prompt(hand_bbox, w, h, use_relative_coord)

        try:
            pred_raw, raw_text = infer_one(
                model=model,
                processor=processor,
                image_path=image_path,
                prompt=prompt,
                max_new_tokens=args.max_new_tokens,
            )

            pred_abs = None
            pred_rel = None
            if pred_raw is not None:
                parsed_ok += 1
                if use_relative_coord:
                    pred_rel = round_bbox_to_int(sanitize_bbox(pred_raw))
                    pred_abs = rel_1000_to_abs(pred_raw, w, h) if pred_rel is not None else None
                else:
                    pred_abs_raw = round_bbox_to_int(sanitize_bbox(pred_raw))
                    pred_abs = clamp_bbox_to_image(pred_abs_raw, w, h) if pred_abs_raw is not None else None
                    pred_rel = abs_to_rel_1000(pred_raw, w, h)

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
                    status_text="ok" if pred_abs is not None else "parse_failed",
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
                    "error": None if pred_abs is not None else "parse_failed",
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
            save_raw_text(os.path.join(visualize_dir, txt_name), f"INFER_EXCEPTION: {repr(e)}", prompt)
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
            "data_path": args.data_path,
            "coord_mode": mode,
            "start": start,
            "end": end,
            "count": end - start,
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

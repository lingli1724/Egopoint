"""
python main.py \
  --model_dir /path/to/model \
  --output_json ./METHOD_eval_result_qwen3-vl-8b-instruct.json \
  --max_new_tokens 128 \
  --start 0 \
  --end -1 \
  --bf16
"""

import argparse
import json
import math
import os
import random
import re
from typing import Any, Dict, List, Optional, Tuple

import torch
from PIL import Image, ImageDraw, ImageFont
from tqdm import tqdm
from transformers import AutoModelForImageTextToText, AutoProcessor

DEFAULT_JSON_ROOT = "/path/to/labeled_json"
DEFAULT_IMAGE_ROOT = "/path/to/images"
SPATIAL_BINS = 1000


def save_json(path: str, obj: Any) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def model_name_from_path(model_dir: str) -> str:
    return os.path.basename(os.path.normpath(model_dir)) or "model"


def save_visualization(
    image_path: str,
    save_path: str,
    hand_bbox_abs: Optional[List[int]],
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

    if hand_bbox_abs is not None:
        draw.rectangle(hand_bbox_abs, outline=(0, 128, 255), width=3)
        draw.text((hand_bbox_abs[0], max(0, hand_bbox_abs[1] - 12)), "Hand", fill=(0, 128, 255), font=font)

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


def get_hand_bbox(sample: Dict[str, Any]) -> Optional[List[int]]:
    anns = sample.get("annotations", [])
    if not isinstance(anns, list):
        return None

    for ann in anns:
        if str(ann.get("ann_id")).lower() == "anno_hand":
            bb = round_bbox_to_int(sanitize_bbox(ann.get("bbox")))
            if bb is not None:
                return bb
    return None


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
    if not isinstance(file_name, str) or not file_name:
        return ""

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


def quantize_coord(coord: float, length: int, n_bins: int = SPATIAL_BINS) -> int:
    if length <= 0:
        return 0
    coord = max(0.0, min(float(length), float(coord)))
    value = math.floor(coord / float(length) * float(n_bins - 1))
    return int(max(0, min(n_bins - 1, value)))


def build_spatial_anchor_tokens(hand_bbox: List[int], w: int, h: int, n_bins: int = SPATIAL_BINS) -> Tuple[List[int], str]:
    x1, y1, x2, y2 = hand_bbox
    bins = [
        quantize_coord(x1, w, n_bins=n_bins),
        quantize_coord(y1, h, n_bins=n_bins),
        quantize_coord(x2, w, n_bins=n_bins),
        quantize_coord(y2, h, n_bins=n_bins),
    ]
    tokens = " ".join([f"<bin_{b}>" for b in bins])
    return bins, tokens


def build_prompt(
    hand_bbox: List[int],
    underspecified_referent: str,
    w: int,
    h: int,
    use_relative_coord: bool,
    tau: float,
) -> str:
    hand_bins, hand_tokens = build_spatial_anchor_tokens(hand_bbox, w, h, n_bins=SPATIAL_BINS)
    hand_center = [round((hand_bbox[0] + hand_bbox[2]) / 2.0, 1), round((hand_bbox[1] + hand_bbox[3]) / 2.0, 1)]

    coord_instruction = (
        "Use [x1, y1, x2, y2] with each value in [0, 1000] (relative to image size)."
        if use_relative_coord
        else "Use [x1, y1, x2, y2] in absolute pixel coordinates."
    )

    return (
        "You are an egocentric pointing grounding model using SV-CoT (Spatial-Reasoning Visual Chain-of-Thought). "
        "Given image, hand region and language query, infer the pointed object by 3 steps: "
        "(1) r_dir: infer pointing direction from hand orientation; "
        "(2) r_path: trace a virtual ray from hand center and prune candidate regions; "
        "(3) r_ref: verify semantic consistency with query and pick final target. "
        "Spatial Anchor from quantized hand box is provided for coordinate-to-token alignment. "
        f"Hand bbox (abs xyxy): {hand_bbox}. "
        f"Hand center: {hand_center}. "
        f"Spatial bins N={SPATIAL_BINS}: {hand_bins}. "
        f"Spatial anchor tokens: {hand_tokens}. "
        f"Query: {underspecified_referent}. "
        f"{coord_instruction} "
        f"Confidence threshold tau={tau:.2f}. If confidence < tau, set bbox_2d to null. "
        "Output ONLY one JSON object with schema: "
        "{\"reasoning\": {\"r_dir\": string, \"r_path\": string, \"r_ref\": string}, "
        "\"confidence\": number, \"bbox_2d\": [x1, y1, x2, y2] or null}."
    )


def _extract_json_blocks(text: str) -> List[str]:
    blocks: List[str] = []

    for m in re.finditer(r"```(?:json)?\s*(\{[\s\S]*?\})\s*```", text, flags=re.IGNORECASE):
        blocks.append(m.group(1))

    decoder = json.JSONDecoder()
    i = 0
    while i < len(text):
        if text[i] != "{":
            i += 1
            continue
        try:
            obj, end = decoder.raw_decode(text[i:])
            if isinstance(obj, dict):
                blocks.append(json.dumps(obj, ensure_ascii=False))
            i += end
        except Exception:
            i += 1

    if not blocks:
        for m in re.finditer(r"\{.*\}", text, flags=re.DOTALL):
            blocks.append(m.group(0))

    return blocks


def parse_method_output(text: str) -> Tuple[Optional[List[float]], Optional[float], Optional[Dict[str, str]], bool]:
    if not text:
        return None, None, None, False

    for block in _extract_json_blocks(text):
        try:
            obj = json.loads(block)
        except Exception:
            continue
        if not isinstance(obj, dict):
            continue

        reasoning = None
        r_obj = obj.get("reasoning")
        if isinstance(r_obj, dict):
            reasoning = {
                "r_dir": str(r_obj.get("r_dir", "")),
                "r_path": str(r_obj.get("r_path", "")),
                "r_ref": str(r_obj.get("r_ref", "")),
            }

        conf_val: Optional[float] = None
        conf = obj.get("confidence")
        if isinstance(conf, (int, float)):
            conf_val = float(conf)
        elif isinstance(conf, str):
            try:
                conf_val = float(conf.strip())
            except Exception:
                conf_val = None

        if "bbox_2d" in obj:
            if obj["bbox_2d"] is None:
                return None, conf_val, reasoning, True
            bb = sanitize_bbox(obj["bbox_2d"])
            if bb is not None:
                return bb, conf_val, reasoning, True

    fallback_bbox = extract_bbox_from_text(text)
    return fallback_bbox, None, None, fallback_bbox is not None


@torch.inference_mode()
def infer_one(
    model,
    processor,
    image_path: str,
    prompt: str,
    max_new_tokens: int,
) -> Tuple[Optional[List[float]], Optional[float], Optional[Dict[str, str]], str, bool]:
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
    trimmed = out[:, inputs["input_ids"].shape[1] :]
    decoded = processor.batch_decode(trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0].strip()

    pred_bbox, confidence, reasoning, parsed = parse_method_output(decoded)
    return pred_bbox, confidence, reasoning, decoded, parsed


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", type=str, required=True)
    ap.add_argument("--json_root", type=str, default=DEFAULT_JSON_ROOT)
    ap.add_argument("--image_root", type=str, default=DEFAULT_IMAGE_ROOT)
    ap.add_argument("--output_json", type=str, required=True)
    ap.add_argument("--max_new_tokens", type=int, default=128)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=-1)
    ap.add_argument("--bf16", action="store_true")
    ap.add_argument("--tau", type=float, default=0.30, help="confidence threshold for explicit rejection")
    ap.add_argument(
        "--coord_mode",
        type=str,
        default="auto",
        choices=["auto", "relative", "absolute"],
        help="auto: Qwen3->relative(0-1000), others->absolute",
    )
    args = ap.parse_args()

    json_root = args.json_root
    image_root = args.image_root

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
    tau = max(0.0, min(1.0, float(args.tau)))
    print(f"Coordinate mode: {mode}")
    print(f"JSON root: {json_root}")
    print(f"Image root: {image_root}")
    print(f"SV-CoT tau: {tau:.3f}")

    model_name = model_name_from_path(args.model_dir)
    visualize_dir = os.path.abspath(os.path.join(".", "visualize", model_name))
    os.makedirs(visualize_dir, exist_ok=True)

    all_jsons = list_json_files(json_root)
    if not all_jsons:
        raise ValueError(f"No json files found under: {json_root}")

    random.shuffle(all_jsons)

    n = len(all_jsons)
    start = max(0, args.start)
    end = n if args.end == -1 else min(n, args.end)
    if start >= end:
        raise ValueError(f"Invalid slice: start={start}, end={end}, len={n}")

    print(f"Loaded json files: {n}, running [{start}, {end})")

    results: List[Dict[str, Any]] = []
    parsed_ok = 0
    valid_iou_count = 0
    gt_iou_count = 0
    iou_sum = 0.0
    hit_03 = 0
    hit_05 = 0
    hit_07 = 0
    skipped_missing_target = 0
    skipped_no_hand_bbox = 0
    skipped_negative = 0
    rejected_by_tau = 0

    for idx in tqdm(range(start, end), desc="Inferring METHOD"):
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

        image_path = resolve_image_path(json_path, image_root, sample)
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
        hand_bbox_abs = get_hand_bbox(sample)
        if hand_bbox_abs is None:
            skipped_no_hand_bbox += 1

        if target_ann is None or hand_bbox_abs is None or w <= 0 or h <= 0:
            skipped_missing_target += 1
            vis_name = f"{idx:06d}_{stem}.jpg"
            txt_name = f"{idx:06d}_{stem}.txt"
            try:
                save_visualization(
                    image_path=image_path,
                    save_path=os.path.join(visualize_dir, vis_name),
                    hand_bbox_abs=hand_bbox_abs,
                    gt_bbox_abs=None,
                    pred_bbox_abs=None,
                    iou_val=None,
                    status_text="missing_target_or_hand_or_invalid_sample",
                )
            except Exception:
                pass
            prompt_for_txt = ""
            if hand_bbox_abs is not None and w > 0 and h > 0 and target_ann is not None:
                refs = get_underspecified_referents(target_ann)
                prompt_for_txt = build_prompt(hand_bbox_abs, refs[0] if refs else "None", w, h, use_relative_coord, tau)
            save_raw_text(
                os.path.join(visualize_dir, txt_name),
                "SKIPPED: missing_target_or_hand_or_invalid_sample",
                prompt_for_txt,
            )
            results.append(
                {
                    "index": idx,
                    "json_path": json_path,
                    "image": image_path,
                    "image_size": [w, h],
                    "hand_bbox_abs": hand_bbox_abs,
                    "pred": None,
                    "gt": None,
                    "iou": None,
                    "raw_text": "",
                    "error": "missing_target_or_hand_or_invalid_sample",
                }
            )
            continue

        hand_bbox_abs = clamp_bbox_to_image(hand_bbox_abs, w, h)
        gt_bbox_abs = round_bbox_to_int(sanitize_bbox(target_ann.get("bbox")))
        if gt_bbox_abs is not None:
            gt_bbox_abs = clamp_bbox_to_image(gt_bbox_abs, w, h)

        referents = get_underspecified_referents(target_ann)
        assert len(referents) == 3, f"Positive sample has {len(referents)} underspecified_referent: {json_path}, referents={referents}, target_ann={target_ann}"
        assert referents, f"Positive sample missing underspecified_referent: {json_path}"

        hand_anchor_bins, hand_anchor_tokens = build_spatial_anchor_tokens(hand_bbox_abs, w, h)

        for ref_i, underspecified_referent in enumerate(referents):
            prompt = build_prompt(hand_bbox_abs, underspecified_referent, w, h, use_relative_coord, tau)

            try:
                pred_raw, confidence, reasoning, raw_text, parsed = infer_one(
                    model=model,
                    processor=processor,
                    image_path=image_path,
                    prompt=prompt,
                    max_new_tokens=args.max_new_tokens,
                )

                pred_abs = None
                pred_rel = None
                if parsed:
                    parsed_ok += 1

                if confidence is not None and confidence < tau:
                    pred_raw = None

                if pred_raw is not None:
                    if use_relative_coord:
                        pred_rel = round_bbox_to_int(sanitize_bbox(pred_raw))
                        pred_abs = rel_1000_to_abs(pred_raw, w, h) if pred_rel is not None else None
                    else:
                        pred_abs_raw = round_bbox_to_int(sanitize_bbox(pred_raw))
                        pred_abs = clamp_bbox_to_image(pred_abs_raw, w, h) if pred_abs_raw is not None else None
                        pred_rel = abs_to_rel_1000(pred_raw, w, h)
                elif confidence is not None and confidence < tau:
                    rejected_by_tau += 1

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

                status = "ok" if pred_abs is not None else ("rejected" if confidence is not None and confidence < tau else "parse_failed")
                vis_name = f"{idx:06d}_{stem}_ref{ref_i}.jpg"
                txt_name = f"{idx:06d}_{stem}_ref{ref_i}.txt"
                try:
                    save_visualization(
                        image_path=image_path,
                        save_path=os.path.join(visualize_dir, vis_name),
                        hand_bbox_abs=hand_bbox_abs,
                        gt_bbox_abs=gt_bbox_abs,
                        pred_bbox_abs=pred_abs,
                        iou_val=iou_val,
                        status_text=status,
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
                        "underspecified_referent": underspecified_referent,
                        "hand_bbox_abs": hand_bbox_abs,
                        "spatial_anchor": {
                            "n_bins": SPATIAL_BINS,
                            "hand_bins": hand_anchor_bins,
                            "tokens": hand_anchor_tokens,
                        },
                        "sv_cot": {
                            "reasoning": reasoning,
                            "confidence": confidence,
                            "tau": tau,
                            "rejected": bool(confidence is not None and confidence < tau),
                        },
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
                        "error": None if pred_abs is not None or (confidence is not None and confidence < tau) else "parse_failed",
                    }
                )

            except Exception as e:
                vis_name = f"{idx:06d}_{stem}_ref{ref_i}.jpg"
                txt_name = f"{idx:06d}_{stem}_ref{ref_i}.txt"
                try:
                    save_visualization(
                        image_path=image_path,
                        save_path=os.path.join(visualize_dir, vis_name),
                        hand_bbox_abs=hand_bbox_abs,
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
                        "hand_bbox_abs": hand_bbox_abs,
                        "gt": {"bbox_2d_abs": gt_bbox_abs} if gt_bbox_abs else None,
                        "pred": None,
                        "iou": None,
                        "raw_text": "",
                        "error": f"infer_exception: {repr(e)}",
                    }
                )

        if (idx - start + 1) % 20 == 0:
            print(f"[{idx + 1}/{end}] parsed_ok={parsed_ok}, valid_iou={valid_iou_count}, rejected={rejected_by_tau}")

    iou_avg = (iou_sum / gt_iou_count) if gt_iou_count > 0 else 0.0
    acc_03 = (hit_03 / gt_iou_count) if gt_iou_count > 0 else 0.0
    acc_05 = (hit_05 / gt_iou_count) if gt_iou_count > 0 else 0.0
    acc_07 = (hit_07 / gt_iou_count) if gt_iou_count > 0 else 0.0
    reject_rate = (rejected_by_tau / gt_iou_count) if gt_iou_count > 0 else 0.0

    out_obj = {
        "meta": {
            "model_dir": args.model_dir,
            "visualize_dir": visualize_dir,
            "data_path": json_root,
            "image_root": image_root,
            "coord_mode": mode,
            "spatial_bins": SPATIAL_BINS,
            "tau": tau,
            "start": start,
            "end": end,
            "count": end - start,
            "parsed_ok": parsed_ok,
            "skipped_negative": skipped_negative,
            "skipped_missing_target": skipped_missing_target,
            "skipped_no_hand_bbox": skipped_no_hand_bbox,
            "rejected_by_tau": rejected_by_tau,
            "valid_iou_count": valid_iou_count,
            "gt_iou_count": gt_iou_count,
        },
        "metrics": {
            "iou@0.3": acc_03,
            "iou@0.5": acc_05,
            "iou@0.7": acc_07,
            "iou_avg": iou_avg,
            "reject_rate": reject_rate,
        },
        "results": results,
    }

    save_json(args.output_json, out_obj)
    print(f"Saved predictions to: {args.output_json}")
    print(
        f"IoU@0.3={acc_03:.4f}, IoU@0.5={acc_05:.4f}, IoU@0.7={acc_07:.4f}, IoU_avg={iou_avg:.4f}, reject_rate={reject_rate:.4f} "
        f"(valid_pred={valid_iou_count}, gt={gt_iou_count}, rejected={rejected_by_tau})"
    )


if __name__ == "__main__":
    main()

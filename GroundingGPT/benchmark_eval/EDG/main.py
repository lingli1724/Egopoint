"""
python main.py \
  --model_dir /path/to/model \
  --repo_path /path/to/repo \
  --json_root /path/to/labeled_json \
  --image_root /path/to/images \
  --output_json ./EDG_eval_result_groundinggpt.json \
  --max_new_tokens 128 \
  --start 0 \
  --end -1
"""

import argparse
import json
import os
import random
import re
import sys
from typing import Any, Dict, List, Optional, Tuple

import torch
from PIL import Image, ImageDraw, ImageFont
from tqdm import tqdm

DEFAULT_JSON_ROOT = "/path/to/labeled_json"
DEFAULT_IMAGE_ROOT = "/path/to/images"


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


def sanitize_bbox_01(b: Any) -> Optional[List[float]]:
    bb = sanitize_bbox(b)
    if bb is None:
        return None
    x1, y1, x2, y2 = bb
    x1 = max(0.0, min(1.0, x1))
    y1 = max(0.0, min(1.0, y1))
    x2 = max(0.0, min(1.0, x2))
    y2 = max(0.0, min(1.0, y2))
    if x2 <= x1 or y2 <= y1:
        return None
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


def rel_1_to_abs(b: List[float], w: int, h: int) -> Optional[List[int]]:
    x1, y1, x2, y2 = b
    out = [x1 * w, y1 * h, x2 * w, y2 * h]
    bb = round_bbox_to_int(sanitize_bbox(out))
    if bb is None:
        return None
    return clamp_bbox_to_image(bb, w, h)


def abs_to_rel_1(b: List[float], w: int, h: int) -> Optional[List[float]]:
    x1, y1, x2, y2 = b
    return sanitize_bbox_01([x1 / max(w, 1), y1 / max(h, 1), x2 / max(w, 1), y2 / max(h, 1)])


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

    m = re.search(
        r"\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]",
        text,
    )
    if m:
        return sanitize_bbox_01([m.group(1), m.group(2), m.group(3), m.group(4)])

    return None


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
        if str(ann.get("ann_id", "")).lower() == "anno_hand":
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


def bbox_to_1(hand_bbox: List[int], w: int, h: int) -> List[float]:
    x1, y1, x2, y2 = hand_bbox
    return [
        round(max(0.0, min(1.0, x1 / max(w, 1))), 3),
        round(max(0.0, min(1.0, y1 / max(h, 1))), 3),
        round(max(0.0, min(1.0, x2 / max(w, 1))), 3),
        round(max(0.0, min(1.0, y2 / max(h, 1))), 3),
    ]


def build_prompt(hand_bbox: List[int], underspecified_referent: str, w: int, h: int) -> str:
    hand_input = bbox_to_1(hand_bbox, w, h)
    return (
        "You are given an egocentric (first-person) image, a hand bbox, and an underspecified reference for the pointed object. "
        "Your task is to localize the pointed-at target object and output its bounding box in format [x1, y1, x2, y2]. "
        f"Hand bbox (xyxy, normalized to [0,1]): {hand_input}. "
        f"Underspecified reference: {underspecified_referent}. "
        "Use normalized coordinates in [0,1]. "
        "Return ONLY the bbox in this format: [x1, y1, x2, y2]."
    )


def init_model(model_path: str, repo_path: Optional[str]):
    if repo_path:
        rp = os.path.abspath(repo_path)
        if rp not in sys.path:
            sys.path.append(rp)

    from lego.model.builder import CONFIG, load_pretrained_model
    from lego import conversation as conversation_lib
    from lego.constants import (
        DEFAULT_IMAGE_END_TOKEN,
        DEFAULT_IMAGE_PATCH_TOKEN,
        DEFAULT_IMAGE_START_TOKEN,
        DEFAULT_IMAGE_TOKEN,
        IMAGE_TOKEN_INDEX,
    )
    from lego.conversation import SeparatorStyle
    from lego.mm_utils import KeywordsStoppingCriteria, load_image_square, postprocess_output, tokenizer_image_token

    model, tokenizer, image_processor, _, _ = load_pretrained_model(model_path)

    return {
        "model": model,
        "tokenizer": tokenizer,
        "image_processor": image_processor,
        "conversation_lib": conversation_lib,
        "CONFIG": CONFIG,
        "DEFAULT_IMAGE_END_TOKEN": DEFAULT_IMAGE_END_TOKEN,
        "DEFAULT_IMAGE_PATCH_TOKEN": DEFAULT_IMAGE_PATCH_TOKEN,
        "DEFAULT_IMAGE_START_TOKEN": DEFAULT_IMAGE_START_TOKEN,
        "DEFAULT_IMAGE_TOKEN": DEFAULT_IMAGE_TOKEN,
        "IMAGE_TOKEN_INDEX": IMAGE_TOKEN_INDEX,
        "SeparatorStyle": SeparatorStyle,
        "KeywordsStoppingCriteria": KeywordsStoppingCriteria,
        "load_image_square": load_image_square,
        "postprocess_output": postprocess_output,
        "tokenizer_image_token": tokenizer_image_token,
    }


@torch.inference_mode()
def infer_one(state: Dict[str, Any], image_path: str, prompt: str, max_new_tokens: int) -> Tuple[Optional[List[float]], str]:
    model = state["model"]
    tokenizer = state["tokenizer"]
    image_processor = state["image_processor"]
    conversation_lib = state["conversation_lib"]
    CONFIG = state["CONFIG"]
    DEFAULT_IMAGE_END_TOKEN = state["DEFAULT_IMAGE_END_TOKEN"]
    DEFAULT_IMAGE_PATCH_TOKEN = state["DEFAULT_IMAGE_PATCH_TOKEN"]
    DEFAULT_IMAGE_START_TOKEN = state["DEFAULT_IMAGE_START_TOKEN"]
    DEFAULT_IMAGE_TOKEN = state["DEFAULT_IMAGE_TOKEN"]
    IMAGE_TOKEN_INDEX = state["IMAGE_TOKEN_INDEX"]
    SeparatorStyle = state["SeparatorStyle"]
    KeywordsStoppingCriteria = state["KeywordsStoppingCriteria"]
    load_image_square = state["load_image_square"]
    postprocess_output = state["postprocess_output"]
    tokenizer_image_token = state["tokenizer_image_token"]

    image = load_image_square(image_path, image_processor)
    image_tensor = image_processor.preprocess(image, return_tensors="pt")["pixel_values"].half().cuda()

    conv = conversation_lib.default_conversation.copy()
    inp = prompt
    if model.config.mm_use_im_start_end:
        inp = DEFAULT_IMAGE_START_TOKEN + DEFAULT_IMAGE_PATCH_TOKEN * CONFIG.image_token_len + DEFAULT_IMAGE_END_TOKEN + "\n" + inp
    else:
        inp = DEFAULT_IMAGE_TOKEN + "\n" + inp

    conv.append_message(conv.roles[0], inp)
    conv.append_message(conv.roles[1], None)

    prompt_text = conv.get_prompt()
    input_ids = tokenizer_image_token(prompt_text, tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt").unsqueeze(0).cuda()

    stop_str = conv.sep if conv.sep_style != SeparatorStyle.TWO else conv.sep2
    stopping_criteria = KeywordsStoppingCriteria([stop_str], tokenizer, input_ids)

    output_ids = model.generate(
        input_ids,
        images=image_tensor,
        do_sample=True,
        temperature=0.1,
        max_new_tokens=max_new_tokens,
        use_cache=True,
        stopping_criteria=[stopping_criteria],
    )

    outputs = tokenizer.decode(output_ids[0, input_ids.shape[1] :]).strip()
    outputs = postprocess_output(outputs, image_path)
    if outputs.endswith(stop_str):
        outputs = outputs[: -len(stop_str)].strip()

    pred_bbox = extract_bbox_from_text(outputs)
    return pred_bbox, outputs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", type=str, required=True)
    ap.add_argument("--repo_path", type=str, default="", help="GroundingGPT repo root that contains lego package")
    ap.add_argument("--json_root", type=str, default=DEFAULT_JSON_ROOT)
    ap.add_argument("--image_root", type=str, default=DEFAULT_IMAGE_ROOT)
    ap.add_argument("--output_json", type=str, required=True)
    ap.add_argument("--max_new_tokens", type=int, default=128)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=-1)
    args = ap.parse_args()

    print(f"Loading GroundingGPT from {args.model_dir} ...")
    state = init_model(args.model_dir, args.repo_path)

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
    skipped_no_hand_bbox = 0
    valid_iou_count = 0
    gt_iou_count = 0
    iou_sum = 0.0
    hit_03 = 0
    hit_05 = 0
    hit_07 = 0

    for idx in tqdm(range(start, end), desc="Inferring EDG"):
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
            if hand_bbox_abs is not None and target_ann is not None and w > 0 and h > 0:
                refs = get_underspecified_referents(target_ann)
                prompt_for_txt = build_prompt(hand_bbox_abs, refs[0] if refs else "None", w, h)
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
                    "gt": None,
                    "pred": None,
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
        assert referents, f"Positive sample missing underspecified_referent: {json_path}"

        for ref_i, underspecified_referent in enumerate(referents):
            prompt = build_prompt(hand_bbox_abs, underspecified_referent, w, h)
            try:
                pred_raw, raw_text = infer_one(
                    state=state,
                    image_path=image_path,
                    prompt=prompt,
                    max_new_tokens=args.max_new_tokens,
                )

                pred_abs = None
                pred_rel = None
                if pred_raw is not None:
                    parsed_ok += 1
                    pred_rel = sanitize_bbox_01(pred_raw)
                    pred_abs = rel_1_to_abs(pred_raw, w, h) if pred_rel is not None else None

                iou_val = None
                gt_rel = abs_to_rel_1(gt_bbox_abs, w, h) if gt_bbox_abs is not None else None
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
                        hand_bbox_abs=hand_bbox_abs,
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
                        "underspecified_referent": underspecified_referent,
                        "hand_bbox_abs": hand_bbox_abs,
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
            "coord_mode": "relative_1",
            "start": start,
            "end": end,
            "count": end - start,
            "parsed_ok": parsed_ok,
            "skipped_negative": skipped_negative,
            "skipped_missing_target": skipped_missing_target,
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

"""
python main.py \
  --model_dir /path/to/model \
  --output_json ./DVQA_eval_result_qwen3-vl-8b-instruct.json \
  --max_new_tokens 16 \
  --start 0 \
  --end -1 \
  --bf16
"""

import argparse
import json
import os
import random
import re
import string
from typing import Any, Dict, List, Optional

import torch
from PIL import Image, ImageDraw, ImageFont
from tqdm import tqdm
from transformers import AutoModelForImageTextToText, AutoProcessor

DEFAULT_JSON_ROOT = "/path/to/labeled_json"
DEFAULT_IMAGE_ROOT = "/path/to/images"
DEFAULT_CATEGORY_INFO_JSON = "/path/to/dataset_info.json"
DEFAULT_QUESTIONS = ["what is this?"]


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


def load_category_keys(path: str) -> List[str]:
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception:
        return []
    if not isinstance(data, dict):
        return []
    return [str(k).strip() for k in data.keys() if str(k).strip()]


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


def bbox_to_1000(hand_bbox: List[int], w: int, h: int) -> List[int]:
    x1, y1, x2, y2 = hand_bbox
    out = [
        int(round(x1 / max(w, 1) * 1000.0)),
        int(round(y1 / max(h, 1) * 1000.0)),
        int(round(x2 / max(w, 1) * 1000.0)),
        int(round(y2 / max(h, 1) * 1000.0)),
    ]
    return [max(0, min(1000, v)) for v in out]


def infer_coord_mode(model_dir: str, coord_mode: str) -> str:
    if coord_mode in {"relative", "absolute"}:
        return coord_mode
    s = model_dir.lower()
    if "qwen3" in s:
        return "relative"
    return "absolute"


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


def find_target_annotation(sample: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    anns = sample.get("annotations", [])
    if not isinstance(anns, list):
        return None

    candidates: List[Dict[str, Any]] = []
    for ann in anns:
        if str(ann.get("category_name", "")).lower() == "hand":
            continue
        if sanitize_bbox(ann.get("bbox")) is None:
            continue
        candidates.append(ann)

    if not candidates:
        return None

    ann_id_1 = [a for a in candidates if str(a.get("ann_id", "")).lower() == "1"]
    if ann_id_1:
        return ann_id_1[0]

    with_ref = [a for a in candidates if a.get("underspecified_referent")]
    if with_ref:
        return with_ref[0]

    return candidates[0]


def normalize_label(text: str) -> str:
    x = text.strip().lower()
    x = x.replace("_", " ")
    x = x.translate(str.maketrans("", "", string.punctuation))
    x = re.sub(r"\s+", " ", x).strip()

    prefixes = [
        "the answer is ",
        "answer: ",
        "it is ",
        "this is ",
        "this appears to be ",
        "this looks like ",
        "object: ",
        "category: ",
        "category name: ",
    ]
    for p in prefixes:
        if x.startswith(p):
            x = x[len(p) :].strip()
            break
    return x


def parse_category_from_text(raw_text: str) -> str:
    text = (raw_text or "").strip()
    if not text:
        return ""

    for m in re.finditer(r"\{.*?\}", text, flags=re.DOTALL):
        block = m.group(0)
        try:
            obj = json.loads(block)
        except Exception:
            continue
        if isinstance(obj, dict):
            for key in ("category_name", "category", "answer", "label"):
                val = obj.get(key)
                if isinstance(val, str) and val.strip():
                    return normalize_label(val)

    first_line = text.splitlines()[0].strip().strip("\"'`")
    return normalize_label(first_line)


def build_prompt(
    hand_bbox: List[int],
    question: str,
    w: int,
    h: int,
    use_relative_coord: bool,
    category_candidates_text: str,
) -> str:
    hand_input = bbox_to_1000(hand_bbox, w, h) if use_relative_coord else hand_bbox
    coord_desc = "[0,1000] relative coordinates" if use_relative_coord else "absolute pixel coordinates"
    return (
        "You are given an egocentric (first-person) image where a visible hand/finger is pointing to an object. "
        "Your task is to answer a question about the pointed target object. "
        f"Question: {question} "
        f"Input hand bbox ({coord_desc}): {hand_input}. "
        "Answer only the question. Do not output anything else. "
        "Output exactly one concise category term (1-2 words), with no articles, no adjectives, and no extra text."
    )


def save_visualization(
    image_path: str,
    save_path: str,
    hand_bbox_abs: Optional[List[int]],
    gt_bbox_abs: Optional[List[int]],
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

    draw.text((5, 5), status_text, fill=(255, 255, 255), font=font)
    img.save(save_path, quality=95)


def save_raw_text(save_path: str, raw_text: str, prompt_text: str = "") -> None:
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    with open(save_path, "w", encoding="utf-8") as f:
        f.write("[PROMPT]\n")
        f.write(prompt_text if prompt_text is not None else "")
        f.write("\n\n[RAW_TEXT]\n")
        f.write(raw_text if raw_text is not None else "")


@torch.inference_mode()
def infer_one(
    model,
    processor,
    image_path: str,
    prompt: str,
    max_new_tokens: int,
) -> str:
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
    return processor.batch_decode(trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0].strip()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", type=str, required=True)
    ap.add_argument("--json_root", type=str, default=DEFAULT_JSON_ROOT)
    ap.add_argument("--image_root", type=str, default=DEFAULT_IMAGE_ROOT)
    ap.add_argument("--output_json", type=str, required=True)
    ap.add_argument("--max_new_tokens", type=int, default=16)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=-1)
    ap.add_argument("--bf16", action="store_true")
    ap.add_argument("--category_info_json", type=str, default=DEFAULT_CATEGORY_INFO_JSON)
    ap.add_argument(
        "--coord_mode",
        type=str,
        default="auto",
        choices=["auto", "relative", "absolute"],
        help="auto: Qwen3->relative(0-1000), others->absolute",
    )
    ap.add_argument(
        "--questions",
        type=str,
        nargs="+",
        default=DEFAULT_QUESTIONS,
        help="Question templates for D-VQA. Run one inference per question for each sample.",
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
    category_keys = load_category_keys(args.category_info_json)
    category_candidates_text = ", ".join(category_keys)
    if not category_candidates_text:
        category_candidates_text = "unknown"

    mode = infer_coord_mode(args.model_dir, args.coord_mode)
    use_relative_coord = mode == "relative"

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

    print(f"Coordinate mode: {mode}")
    print(f"JSON root: {args.json_root}")
    print(f"Image root: {args.image_root}")
    print(f"Questions: {args.questions}")
    print(f"Loaded json files: {n}, running [{start}, {end})")

    results: List[Dict[str, Any]] = []
    total_eval = 0
    correct_eval = 0
    # class_stats[c] keeps one-vs-rest counts for class c.
    class_stats: Dict[str, Dict[str, int]] = {}
    skipped_negative = 0
    skipped_invalid_sample = 0
    skipped_no_target = 0

    for idx in tqdm(range(start, end), desc="Inferring D-VQA"):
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
                    "error": f"json_load_failed: {repr(e)}",
                }
            )
            continue

        if str(sample.get("sample_type", "")).lower() == "negative":
            skipped_negative += 1
            continue

        image_path = resolve_image_path(json_path, args.image_root, sample)
        if not image_path:
            skipped_invalid_sample += 1
            results.append(
                {
                    "index": idx,
                    "json_path": json_path,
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

        hand_bbox_abs = get_hand_bbox(sample)
        target_ann = find_target_annotation(sample)
        if hand_bbox_abs is None or target_ann is None or w <= 0 or h <= 0:
            skipped_no_target += 1
            results.append(
                {
                    "index": idx,
                    "json_path": json_path,
                    "image": image_path,
                    "error": "missing_hand_or_target_or_invalid_image_size",
                }
            )
            continue

        hand_bbox_abs = clamp_bbox_to_image(hand_bbox_abs, w, h)
        gt_bbox_abs = round_bbox_to_int(sanitize_bbox(target_ann.get("bbox")))
        if gt_bbox_abs is not None:
            gt_bbox_abs = clamp_bbox_to_image(gt_bbox_abs, w, h)
        gt_category = normalize_label(str(target_ann.get("category_name", "")).strip())
        if not gt_category:
            skipped_no_target += 1
            results.append(
                {
                    "index": idx,
                    "json_path": json_path,
                    "image": image_path,
                    "error": "empty_gt_category_name",
                }
            )
            continue

        for q_i, question in enumerate(args.questions):
            prompt = build_prompt(hand_bbox_abs, question, w, h, use_relative_coord, category_candidates_text)
            vis_name = f"{idx:06d}_{stem}_q{q_i}.jpg"
            txt_name = f"{idx:06d}_{stem}_q{q_i}.txt"
            total_eval += 1

            if gt_category not in class_stats:
                class_stats[gt_category] = {"tp": 0, "fp": 0, "fn": 0}

            try:
                raw_text = infer_one(
                    model=model,
                    processor=processor,
                    image_path=image_path,
                    prompt=prompt,
                    max_new_tokens=args.max_new_tokens,
                )
                pred_category = parse_category_from_text(raw_text)
                is_correct = pred_category == gt_category
                if is_correct:
                    correct_eval += 1
                    class_stats[gt_category]["tp"] += 1
                else:
                    class_stats[gt_category]["fn"] += 1
                    if pred_category:
                        if pred_category not in class_stats:
                            class_stats[pred_category] = {"tp": 0, "fp": 0, "fn": 0}
                        class_stats[pred_category]["fp"] += 1

                try:
                    save_visualization(
                        image_path=image_path,
                        save_path=os.path.join(visualize_dir, vis_name),
                        hand_bbox_abs=hand_bbox_abs,
                        gt_bbox_abs=gt_bbox_abs,
                        status_text=f"ok={is_correct}, gt={gt_category}, pred={pred_category}",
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
                        "question": question,
                        "hand_bbox_abs": hand_bbox_abs,
                        "gt": {
                            "category_name": gt_category,
                            "bbox_2d_abs": gt_bbox_abs,
                        },
                        "pred": {
                            "category_name": pred_category,
                        },
                        "correct": is_correct,
                        "raw_text": raw_text,
                        "error": None,
                    }
                )
            except Exception as e:
                save_raw_text(os.path.join(visualize_dir, txt_name), f"INFER_EXCEPTION: {repr(e)}", prompt)
                results.append(
                    {
                        "index": idx,
                        "json_path": json_path,
                        "image": image_path,
                        "image_size": [w, h],
                        "question": question,
                        "hand_bbox_abs": hand_bbox_abs,
                        "gt": {
                            "category_name": gt_category,
                            "bbox_2d_abs": gt_bbox_abs,
                        },
                        "pred": None,
                        "correct": False,
                        "raw_text": "",
                        "error": f"infer_exception: {repr(e)}",
                    }
                )
                # Inference failure is treated as unmatched prediction.
                class_stats[gt_category]["fn"] += 1

        if (idx - start + 1) % 20 == 0:
            acc = (correct_eval / total_eval) if total_eval > 0 else 0.0
            print(f"[{idx + 1}/{end}] total_eval={total_eval}, correct={correct_eval}, acc={acc:.4f}")

    accuracy = (correct_eval / total_eval) if total_eval > 0 else 0.0
    gt_classes = [c for c, s in class_stats.items() if (s["tp"] + s["fn"]) > 0]
    per_class_metrics: Dict[str, Dict[str, Any]] = {}
    macro_f1 = 0.0
    macro_recall = 0.0
    for c in sorted(gt_classes):
        s = class_stats[c]
        tp = s["tp"]
        fp = s["fp"]
        fn = s["fn"]
        precision = (tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        recall = (tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        macro_recall += recall
        macro_f1 += f1
        per_class_metrics[c] = {
            "support": tp + fn,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }
    if gt_classes:
        macro_recall /= len(gt_classes)
        macro_f1 /= len(gt_classes)

    out_obj = {
        "meta": {
            "model_dir": args.model_dir,
            "visualize_dir": visualize_dir,
            "json_root": args.json_root,
            "image_root": args.image_root,
            "coord_mode": mode,
            "questions": args.questions,
            "start": start,
            "end": end,
            "count": end - start,
            "total_eval": total_eval,
            "correct_eval": correct_eval,
            "skipped_negative": skipped_negative,
            "skipped_invalid_sample": skipped_invalid_sample,
            "skipped_no_target": skipped_no_target,
        },
        "metrics": {
            "accuracy": accuracy,
            "macro_f1": macro_f1,
            "recall_macro": macro_recall,
            "recall_micro": accuracy,
            "num_classes_in_gt": len(gt_classes),
        },
        "per_class_metrics": per_class_metrics,
        "results": results,
    }

    save_json(args.output_json, out_obj)
    print(f"Saved predictions to: {args.output_json}")
    print(
        f"Accuracy={accuracy:.4f} ({correct_eval}/{total_eval}), "
        f"Macro-F1={macro_f1:.4f}, Macro-Recall={macro_recall:.4f}"
    )


if __name__ == "__main__":
    main()

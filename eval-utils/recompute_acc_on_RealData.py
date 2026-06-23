#!/usr/bin/env python3
import argparse
import copy
import json
import re
import string
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple


DEFAULT_REAL_META = "/path/to/real_data_meta.json"
OUTPUT_SUFFIX = "-on_RealData"
CLEAR_OUTPUT_SUFFIX = "-on_ClearData"


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path: Path, data: Any) -> None:
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def is_generated_split_file(path: Path) -> bool:
    name = path.name
    return ("on_RealData" in name) or ("on_ClearData" in name)


def load_real_file_stems(real_meta_path: Path) -> Set[str]:
    obj = load_json(real_meta_path)
    names = obj.get("file_names", [])
    if not isinstance(names, list):
        raise ValueError(f"'file_names' is not a list in {real_meta_path}")
    return {str(name).strip() for name in names if str(name).strip()}


def normalize_label(text: str) -> str:
    x = text.strip().lower()
    x = re.sub(r"<\|[^|]+\|>", " ", x)
    x = x.replace("_", " ")
    x = x.translate(str.maketrans("", "", string.punctuation))
    x = re.sub(r"\s+", " ", x).strip()

    prefixes = [
        "the answer is ",
        "answer ",
        "answer is ",
        "it is ",
        "this is ",
        "this appears to be ",
        "this looks like ",
        "object ",
        "category ",
        "category name ",
    ]
    for p in prefixes:
        if x.startswith(p):
            x = x[len(p):].strip()
            break
    return x


def is_acc_evaluate_json(obj: Any) -> bool:
    if not isinstance(obj, dict):
        return False
    results = obj.get("results")
    if not isinstance(results, list) or not results:
        return False
    sample = results[0]
    if not isinstance(sample, dict):
        return False
    # Exclude IoU-style result json files.
    if "iou" in sample:
        return False
    return ("correct" in sample) and ("gt" in sample or "pred" in sample or "raw_text" in sample)


def extract_candidate_stems(result_item: Dict[str, Any]) -> Set[str]:
    stems: Set[str] = set()
    for key in ("image", "json_path", "image_path", "img", "file_name", "filename"):
        value = result_item.get(key)
        if isinstance(value, str) and value.strip():
            stems.add(Path(value).stem)
    return stems


def is_real_result(result_item: Dict[str, Any], real_stems: Set[str]) -> bool:
    return any(stem in real_stems for stem in extract_candidate_stems(result_item))


def parse_bool_like(value: Any) -> Optional[bool]:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if value == 1:
            return True
        if value == 0:
            return False
        return None
    if isinstance(value, str):
        v = value.strip().lower()
        if v in ("true", "1", "yes", "y"):
            return True
        if v in ("false", "0", "no", "n"):
            return False
    return None


def result_json_path(result_item: Dict[str, Any]) -> Optional[Path]:
    raw = result_item.get("json_path")
    if isinstance(raw, str) and raw.strip():
        return Path(raw)
    return None


def get_clear_flag_from_result(
    result_item: Dict[str, Any],
    clear_flag_cache: Dict[str, Optional[bool]],
) -> Optional[bool]:
    json_path = result_json_path(result_item)
    if json_path is None:
        return None

    key = str(json_path)
    if key in clear_flag_cache:
        return clear_flag_cache[key]

    try:
        obj = load_json(json_path)
    except Exception:
        clear_flag_cache[key] = None
        return None

    raw = obj.get("clear_or_not")
    if raw is None:
        raw = obj.get("clean_or_not")
    flag = parse_bool_like(raw)
    clear_flag_cache[key] = flag
    return flag


def is_clear_result(
    result_item: Dict[str, Any],
    real_stems: Set[str],
    clear_flag_cache: Dict[str, Optional[bool]],
) -> bool:
    return is_real_result(result_item, real_stems) or (get_clear_flag_from_result(result_item, clear_flag_cache) is True)


def extract_category(x: Any) -> str:
    if isinstance(x, dict):
        value = x.get("category_name")
        if isinstance(value, str):
            return normalize_label(value)
    if isinstance(x, str):
        return normalize_label(x)
    return ""


def recompute_cls_metrics(filtered_results: List[Dict[str, Any]]) -> Tuple[Dict[str, Any], Dict[str, Dict[str, Any]], int, int]:
    total_eval = 0
    correct_eval = 0
    class_stats: Dict[str, Dict[str, int]] = {}

    for item in filtered_results:
        if not isinstance(item, dict):
            continue
        gt_category = extract_category(item.get("gt"))
        if not gt_category:
            continue
        pred_category = extract_category(item.get("pred"))
        raw_correct = item.get("correct")
        is_correct = raw_correct if isinstance(raw_correct, bool) else (pred_category == gt_category)

        total_eval += 1
        if gt_category not in class_stats:
            class_stats[gt_category] = {"tp": 0, "fp": 0, "fn": 0}

        if is_correct:
            correct_eval += 1
            class_stats[gt_category]["tp"] += 1
        else:
            class_stats[gt_category]["fn"] += 1
            if pred_category:
                if pred_category not in class_stats:
                    class_stats[pred_category] = {"tp": 0, "fp": 0, "fn": 0}
                class_stats[pred_category]["fp"] += 1

    accuracy = (correct_eval / total_eval) if total_eval > 0 else 0.0
    gt_classes = [c for c, s in class_stats.items() if (s["tp"] + s["fn"]) > 0]
    macro_f1 = 0.0
    macro_recall = 0.0
    per_class_metrics: Dict[str, Dict[str, Any]] = {}

    for c in sorted(gt_classes):
        s = class_stats[c]
        tp, fp, fn = s["tp"], s["fp"], s["fn"]
        precision = (tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        recall = (tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        macro_f1 += f1
        macro_recall += recall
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
        macro_f1 /= len(gt_classes)
        macro_recall /= len(gt_classes)

    metrics = {
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "recall_macro": macro_recall,
        "recall_micro": accuracy,
        "num_classes_in_gt": len(gt_classes),
    }
    return metrics, per_class_metrics, total_eval, correct_eval


def recompute_meta(
    meta: Dict[str, Any],
    original_result_count: int,
    filtered_results: List[Dict[str, Any]],
    total_eval: int,
    correct_eval: int,
    real_meta_path: Path,
    filter_tag: str,
) -> Dict[str, Any]:
    out_meta = copy.deepcopy(meta) if isinstance(meta, dict) else {}
    out_meta["count"] = len(filtered_results)
    out_meta["total_eval"] = total_eval
    out_meta["correct_eval"] = correct_eval
    out_meta["real_data_meta_path"] = str(real_meta_path)
    out_meta["filtered_from_result_count"] = original_result_count
    out_meta["filtered_to_result_count"] = len(filtered_results)
    out_meta["filter_type"] = filter_tag
    return out_meta


def validate_real_is_subset_of_clear(
    filtered_real_results: List[Dict[str, Any]],
    filtered_clear_results: List[Dict[str, Any]],
    json_path: Path,
) -> str:
    real_ids = {id(item) for item in filtered_real_results}
    clear_ids = {id(item) for item in filtered_clear_results}
    missing = len(real_ids - clear_ids)
    if missing > 0:
        raise AssertionError(f"{json_path}: found {missing} real-data results not included in clear subset.")
    return ", real_in_clear=ok"


def process_one_file(
    json_path: Path,
    real_stems: Set[str],
    real_meta_path: Path,
    clear_flag_cache: Dict[str, Optional[bool]],
) -> Tuple[bool, str]:
    if is_generated_split_file(json_path):
        return False, f"skip (already split result): {json_path}"

    try:
        obj = load_json(json_path)
    except Exception as e:
        return False, f"skip (json load failed): {json_path} -> {e}"

    if not is_acc_evaluate_json(obj):
        return False, f"skip (not acc evaluate format): {json_path}"

    results = obj.get("results", [])
    filtered_real_results = [item for item in results if isinstance(item, dict) and is_real_result(item, real_stems)]
    filtered_clear_results = [
        item for item in results if isinstance(item, dict) and is_clear_result(item, real_stems, clear_flag_cache)
    ]

    real_clear_msg = validate_real_is_subset_of_clear(
        filtered_real_results=filtered_real_results,
        filtered_clear_results=filtered_clear_results,
        json_path=json_path,
    )

    real_metrics, real_pcm, real_total_eval, real_correct_eval = recompute_cls_metrics(filtered_real_results)
    clear_metrics, clear_pcm, clear_total_eval, clear_correct_eval = recompute_cls_metrics(filtered_clear_results)

    out_real_obj = copy.deepcopy(obj)
    out_real_obj["results"] = filtered_real_results
    out_real_obj["metrics"] = real_metrics
    out_real_obj["per_class_metrics"] = real_pcm
    out_real_obj["meta"] = recompute_meta(
        obj.get("meta", {}),
        original_result_count=len(results),
        filtered_results=filtered_real_results,
        total_eval=real_total_eval,
        correct_eval=real_correct_eval,
        real_meta_path=real_meta_path,
        filter_tag="real_data",
    )

    out_clear_obj = copy.deepcopy(obj)
    out_clear_obj["results"] = filtered_clear_results
    out_clear_obj["metrics"] = clear_metrics
    out_clear_obj["per_class_metrics"] = clear_pcm
    out_clear_obj["meta"] = recompute_meta(
        obj.get("meta", {}),
        original_result_count=len(results),
        filtered_results=filtered_clear_results,
        total_eval=clear_total_eval,
        correct_eval=clear_correct_eval,
        real_meta_path=real_meta_path,
        filter_tag="clear_or_real",
    )

    out_real_path = json_path.with_name(f"{json_path.stem}{OUTPUT_SUFFIX}.json")
    out_clear_path = json_path.with_name(f"{json_path.stem}{CLEAR_OUTPUT_SUFFIX}.json")
    save_json(out_real_path, out_real_obj)
    save_json(out_clear_path, out_clear_obj)
    return (
        True,
        f"ok: {json_path} -> {out_real_path}, {out_clear_path} "
        f"(real={len(filtered_real_results)}/{len(results)}, clear={len(filtered_clear_results)}/{len(results)}{real_clear_msg})",
    )


def iter_json_files(root: Path) -> Iterable[Path]:
    if root.is_file():
        if root.suffix == ".json" and not is_generated_split_file(root):
            yield root
        return
    for path in root.rglob("*.json"):
        if is_generated_split_file(path):
            continue
        yield path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Batch filter acc-style evaluate JSON files to real/clear subsets and recompute classification metrics."
    )
    parser.add_argument(
        "root_pos",
        nargs="?",
        type=Path,
        default=None,
        help="Target json file or root directory (positional alias of --root).",
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=None,
        help="Target json file or root directory to scan for json files (default: current working directory).",
    )
    parser.add_argument(
        "--real-meta",
        type=Path,
        default=Path(DEFAULT_REAL_META),
        help=f"Path to real-data meta json (default: {DEFAULT_REAL_META}).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root_arg = args.root if args.root is not None else args.root_pos
    root = (root_arg if root_arg is not None else Path.cwd()).resolve()
    real_meta_path = args.real_meta.resolve()

    if not root.exists():
        raise FileNotFoundError(f"Target path does not exist: {root}")
    if not real_meta_path.exists():
        raise FileNotFoundError(f"Real meta file does not exist: {real_meta_path}")

    real_stems = load_real_file_stems(real_meta_path)
    if not real_stems:
        raise ValueError(f"No file names loaded from {real_meta_path}")

    json_files = list(iter_json_files(root))
    ok_count = 0
    skip_count = 0
    clear_flag_cache: Dict[str, Optional[bool]] = {}

    print(f"Scanning target: {root}")
    print(f"Found json files: {len(json_files)}")
    print(f"Real image stems: {len(real_stems)}")

    for json_path in json_files:
        ok, msg = process_one_file(
            json_path=json_path,
            real_stems=real_stems,
            real_meta_path=real_meta_path,
            clear_flag_cache=clear_flag_cache,
        )
        print(msg)
        if ok:
            ok_count += 1
        else:
            skip_count += 1

    print(f"Done. processed={ok_count}, skipped={skip_count}, source_json_cached={len(clear_flag_cache)}")


if __name__ == "__main__":
    main()

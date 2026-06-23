#!/usr/bin/env python3
import argparse
import copy
import json
import math
import re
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


def is_evaluate_json(obj: Any) -> bool:
    if not isinstance(obj, dict):
        return False
    results = obj.get("results")
    if not isinstance(results, list):
        return False
    if not results:
        return False
    sample = results[0]
    if not isinstance(sample, dict):
        return False
    return ("image" in sample or "json_path" in sample) and ("iou" in sample)


def extract_candidate_stems(result_item: Dict[str, Any]) -> Set[str]:
    stems: Set[str] = set()
    for key in ("image", "json_path", "image_path", "img", "file_name", "filename"):
        value = result_item.get(key)
        if isinstance(value, str) and value.strip():
            stems.add(Path(value).stem)
    return stems


def is_real_result(result_item: Dict[str, Any], real_stems: Set[str]) -> bool:
    return any(stem in real_stems for stem in extract_candidate_stems(result_item))


def to_valid_iou(value: Any) -> Optional[float]:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        val = float(value)
        if math.isnan(val) or math.isinf(val):
            return None
        return val
    return None


def recompute_metrics(metrics: Dict[str, Any], filtered_results: List[Dict[str, Any]]) -> Dict[str, Any]:
    out_metrics = copy.deepcopy(metrics) if isinstance(metrics, dict) else {}
    ious = [to_valid_iou(item.get("iou")) for item in filtered_results]
    valid_ious = [v for v in ious if v is not None]
    gt_count = len(filtered_results)
    iou_sum = sum(valid_ious)

    if gt_count <= 0:
        iou_avg = 0.0
    else:
        iou_avg = iou_sum / gt_count

    threshold_keys: List[Tuple[str, float]] = []
    for key in out_metrics:
        m = re.match(r"^iou@([0-9]*\.?[0-9]+)$", key)
        if m:
            threshold_keys.append((key, float(m.group(1))))

    if not threshold_keys:
        threshold_keys = [("iou@0.3", 0.3), ("iou@0.5", 0.5), ("iou@0.7", 0.7)]

    for key, threshold in threshold_keys:
        if gt_count <= 0:
            out_metrics[key] = 0.0
        else:
            hits = sum(1 for v in valid_ious if v >= threshold)
            out_metrics[key] = hits / gt_count

    out_metrics["iou_avg"] = iou_avg
    return out_metrics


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


def recompute_meta(
    meta: Dict[str, Any],
    original_result_count: int,
    filtered_results: List[Dict[str, Any]],
    real_meta_path: Path,
    filter_tag: str,
) -> Dict[str, Any]:
    out_meta = copy.deepcopy(meta) if isinstance(meta, dict) else {}
    valid_iou_count = sum(1 for item in filtered_results if to_valid_iou(item.get("iou")) is not None)
    parsed_ok = sum(1 for item in filtered_results if item.get("error") in (None, ""))

    out_meta["count"] = len(filtered_results)
    out_meta["valid_iou_count"] = valid_iou_count
    out_meta["gt_iou_count"] = len(filtered_results)
    if "parsed_ok" in out_meta:
        out_meta["parsed_ok"] = parsed_ok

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

    if not is_evaluate_json(obj):
        return False, f"skip (not evaluate format): {json_path}"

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

    out_real_obj = copy.deepcopy(obj)
    out_real_obj["results"] = filtered_real_results
    out_real_obj["metrics"] = recompute_metrics(obj.get("metrics", {}), filtered_real_results)
    out_real_obj["meta"] = recompute_meta(
        obj.get("meta", {}),
        original_result_count=len(results),
        filtered_results=filtered_real_results,
        real_meta_path=real_meta_path,
        filter_tag="real_data",
    )

    out_clear_obj = copy.deepcopy(obj)
    out_clear_obj["results"] = filtered_clear_results
    out_clear_obj["metrics"] = recompute_metrics(obj.get("metrics", {}), filtered_clear_results)
    out_clear_obj["meta"] = recompute_meta(
        obj.get("meta", {}),
        original_result_count=len(results),
        filtered_results=filtered_clear_results,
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
    for path in root.rglob("*.json"):
        if is_generated_split_file(path):
            continue
        yield path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Batch filter evaluate JSON files to real-image-only results and recompute IoU metrics."
    )
    parser.add_argument(
        "root_pos",
        nargs="?",
        type=Path,
        default=None,
        help="Root directory (positional alias of --root).",
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=None,
        help="Root directory to recursively scan for JSON files (default: current working directory).",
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

    if not root.exists() or not root.is_dir():
        raise FileNotFoundError(f"Root directory does not exist: {root}")
    if not real_meta_path.exists():
        raise FileNotFoundError(f"Real meta file does not exist: {real_meta_path}")

    real_stems = load_real_file_stems(real_meta_path)
    if not real_stems:
        raise ValueError(f"No file names loaded from {real_meta_path}")

    json_files = list(iter_json_files(root))
    ok_count = 0
    skip_count = 0
    clear_flag_cache: Dict[str, Optional[bool]] = {}

    print(f"Scanning root: {root}")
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

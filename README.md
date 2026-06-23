# EgoPoint-Ground: Egocentric Deictic Visual Grounding

> **ECCV 2026** · Anonymous Submission #4558

<p align="center">
  <img src="assets/teaser.jpg" width="720" alt="Egocentric scene: first-person hand pointing at a target person"/>
</p>

**EgoPoint-Ground** is the first large-scale multimodal dataset and benchmark for **egocentric deictic visual grounding** — localizing the object a person is pointing at, given the hand bounding box and a language query in a first-person video frame.

---

## Dataset Overview

<p align="center">
  <img src="assets/annotation_overview.png" width="760" alt="Annotation overview: hand pose, bounding box, captions, VQA"/>
</p>

Each sample in the dataset is richly annotated with:
- **Hand bounding box & 2D pose keypoints** (M0–M19)
- **Target object bounding box**
- **Fine-grained captions** for the hand, target object, and full scene
- **Visual QA** pairs about the pointed-at object
- **Underspecified referent** — a natural language description that introduces intentional ambiguity

### Dataset Samples

<p align="center">
  <img src="assets/example_motorcycle.jpg" width="260" alt="Example: pointing at a police motorcycle"/>
  &nbsp;&nbsp;
  <img src="assets/example_cows.jpg" width="260" alt="Example: pointing at cows in a field"/>
  &nbsp;&nbsp;
  <img src="assets/example_skiers.jpg" width="260" alt="Example: pointing at skiers on a slope"/>
</p>

> Dataset spans diverse real-world scenes across multiple domains and environments. Data sources include [BrowZine](https://browzine.com), [Real World Data](https://real-world-data.com), [Supplemental Platform](https://supplemental-platform.com), and Image Synthesis (~21,605 samples total).

---

## Benchmark Tasks

| Task | Description |
|------|-------------|
| **REC** | Referring Expression Comprehension — localize an object from a free-form expression |
| **POG** | Point-Of-Gaze grounding — localize the object indicated by a hand bbox |
| **EDG** | Egocentric Deictic Grounding — grounding with deictic language in ego context |
| **D-VQA** | Directional Visual Question Answering — answer questions about the pointed-at object |
| **METHOD** | Our proposed SV-CoT baseline with Spatial Anchor tokens |

---

## Evaluated Models

| Model | REC | POG | EDG | D-VQA | METHOD |
|-------|:---:|:---:|:---:|:-----:|:------:|
| DeepSeek-OCR | ✓ | ✓ | | | |
| DeepSeek-VL2 | ✓ | ✓ | ✓ | ✓ | |
| Ferret | ✓ | ✓ | ✓ | ✓ | |
| Florence2 | ✓ | ✓ | ✓ | ✓ | |
| GroundingGPT | ✓ | ✓ | ✓ | ✓ | |
| InternVL | ✓ | ✓ | ✓ | ✓ | |
| LLaVA-OneVision | ✓ | ✓ | ✓ | ✓ | |
| LLaVA-v1.5 | ✓ | ✓ | ✓ | ✓ | |
| Qwen | ✓ | ✓ | ✓ | ✓ | ✓ |

---

## SV-CoT: Spatial-Reasoning Visual Chain-of-Thought

Our proposed baseline (available for Qwen) decomposes pointing grounding into three explicit reasoning steps:

```
Step 1 — r_dir:   Infer pointing direction from hand orientation
Step 2 — r_path:  Trace a virtual ray from hand center; prune candidate regions
Step 3 — r_ref:   Verify semantic consistency with the language query; pick final target
```

A **Spatial Anchor** encodes the hand bounding box as quantized bin tokens `<bin_N>` (N=1000) to bridge coordinate-to-token alignment. The model outputs a structured JSON:

```json
{
  "reasoning": {
    "r_dir": "The index finger points to the upper-right direction...",
    "r_path": "Tracing a ray from hand center, the most prominent object is...",
    "r_ref": "The target matches the query description..."
  },
  "confidence": 0.92,
  "bbox_2d": [312, 145, 598, 490]
}
```

If confidence falls below threshold `--tau` (default 0.30), `bbox_2d` is set to `null` (explicit reject).

---

## Repository Structure

```
.
├── <Model>/
│   └── benchmark_eval/
│       ├── REC/main.py        # Referring Expression Comprehension
│       ├── POG/main.py        # Point-Of-Gaze grounding
│       ├── EDG/main.py        # Egocentric Deictic Grounding
│       ├── D-VQA/main.py      # Directional VQA
│       └── METHOD/main.py     # SV-CoT baseline (Qwen only)
├── eval-utils/
│   ├── recompute_iou_on_RealData.py   # Recompute IoU metrics on data subsets
│   └── recompute_acc_on_RealData.py   # Recompute accuracy on data subsets
└── assets/                            # README figures
```

Models: `DeepSeek-OCR` · `DeepSeek-VL2` · `Ferret` · `Florence2` · `GroundingGPT` · `InternVL` · `LLaVA-OneVision` · `LLaVA-v1.5` · `Qwen`

---

## Installation

```bash
pip install torch transformers Pillow tqdm
```

Each model may require its own environment. Please refer to the respective model's official repository for environment setup before running the scripts.

---

## Running Evaluations

All scripts share a common interface. Bounding box coordinates use a [0, 1000] relative scale unless noted.

### REC / EDG

```bash
python <Model>/benchmark_eval/REC/main.py \
  --model_dir  /path/to/model \
  --json_root  /path/to/labeled_json \
  --image_root /path/to/images \
  --output_json ./results/rec_result.json \
  [--max_new_tokens 64] [--start 0] [--end -1] [--bf16]
```

### POG

```bash
python <Model>/benchmark_eval/POG/main.py \
  --model_dir  /path/to/model \
  --data_path  /path/to/data_json \
  --output_json ./results/pog_result.json \
  [--max_new_tokens 64] [--start 0] [--end -1] [--bf16]
```

### D-VQA

```bash
python <Model>/benchmark_eval/D-VQA/main.py \
  --model_dir  /path/to/model \
  --json_root  /path/to/labeled_json \
  --image_root /path/to/images \
  --output_json ./results/dvqa_result.json \
  [--max_new_tokens 64] [--start 0] [--end -1] [--bf16]
```

### METHOD (SV-CoT, Qwen only)

```bash
python Qwen/benchmark_eval/METHOD/main.py \
  --model_dir   /path/to/model \
  --json_root   /path/to/labeled_json \
  --image_root  /path/to/images \
  --output_json ./results/method_result.json \
  --tau 0.30 \
  [--coord_mode auto] [--max_new_tokens 128] [--bf16]
```

`--tau` is the explicit reject threshold — samples with predicted confidence below this are treated as no-prediction.

### Common Arguments

| Argument | Description | Default |
|----------|-------------|---------|
| `--model_dir` | Path to the pretrained model | required |
| `--json_root` | Root directory of annotation JSONs | `/path/to/labeled_json` |
| `--image_root` | Root directory of images | `/path/to/images` |
| `--output_json` | Output result file path | required |
| `--max_new_tokens` | Max tokens to generate | 64 |
| `--start` / `--end` | Evaluate a slice of the dataset | 0 / -1 (all) |
| `--bf16` | Use bfloat16 precision | False |

---

## Output Format

Each evaluation script produces a JSON file:

```json
{
  "meta": { "model_dir": "...", "count": 1000, "valid_iou_count": 950, ... },
  "metrics": {
    "iou@0.3": 0.72,
    "iou@0.5": 0.61,
    "iou@0.7": 0.44,
    "iou_avg": 0.58
  },
  "results": [
    {
      "index": 0,
      "json_path": "...",
      "image": "...",
      "gt":   { "bbox_2d_abs": [x1,y1,x2,y2], "bbox_2d": [rel...] },
      "pred": { "bbox_2d_abs": [x1,y1,x2,y2], "bbox_2d": [rel...] },
      "iou": 0.83,
      "raw_text": "...",
      "error": null
    }
  ]
}
```

---

## Recomputing Metrics on Data Subsets

After running any evaluation, use `eval-utils` to filter and recompute metrics on **RealData** and **ClearData** subsets.

### IoU Metrics (REC / POG / EDG / METHOD)

```bash
python eval-utils/recompute_iou_on_RealData.py \
  --root /path/to/result_dir \
  --real-meta /path/to/real_data_meta.json
```

Produces two new files per input JSON:
- `<name>-on_RealData.json` — real-image-only subset
- `<name>-on_ClearData.json` — clear/real combined subset

### Accuracy Metrics (D-VQA)

```bash
python eval-utils/recompute_acc_on_RealData.py \
  --root /path/to/result_dir_or_file \
  --real-meta /path/to/real_data_meta.json
```

---

## Citation

If you find this work useful, please cite:

```bibtex
@inproceedings{egopoint2026,
  title     = {EgoPoint-Ground: Egocentric Deictic Visual Grounding},
  booktitle = {European Conference on Computer Vision (ECCV)},
  year      = {2026},
}
```

> Citation will be updated with the full paper title and author list upon publication.

---

## License

This project is released for research purposes.

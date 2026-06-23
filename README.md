# EgoPoint-Ground: Egocentric Deictic Visual Grounding

**EgoPoint-Ground** is the first large-scale multimodal dataset and benchmark for egocentric deictic visual grounding — localizing the object a person is pointing at, given hand position and a language query in first-person video frames.

> **ECCV 2026** · Paper #4558

---

## Overview

Egocentric pointing grounding requires a model to:
1. Receive a first-person image with an annotated **hand bounding box**
2. Understand a natural-language query (the "underspecified referent")
3. Predict the **bounding box of the pointed-at object**

This repository provides evaluation code for **9 state-of-the-art multimodal LLMs** across **5 benchmark tasks**, along with our proposed **SV-CoT** baseline.

### Benchmark Tasks

| Task | Description |
|------|-------------|
| **REC** | Referring Expression Comprehension — localize an object from a free-form expression |
| **POG** | Point-Of-Gaze grounding — localize the object indicated by a hand bbox |
| **EDG** | Egocentric Deictic Grounding — grounding with deictic language in ego context |
| **D-VQA** | Directional Visual Question Answering — classify / answer questions about pointed objects |
| **METHOD** | Our SV-CoT baseline with Spatial Anchor tokens |

### Evaluated Models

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

Our proposed baseline (available for Qwen) decomposes the grounding problem into three explicit reasoning steps:

1. **r_dir** — Infer the pointing direction from hand orientation
2. **r_path** — Trace a virtual ray from the hand center and prune candidate regions
3. **r_ref** — Verify semantic consistency with the language query and pick the final target

A **Spatial Anchor** encodes the hand bounding box as quantized bin tokens `<bin_N>` (N=1000) to bridge coordinate-to-token alignment. The model outputs a structured JSON:

```json
{
  "reasoning": {
    "r_dir": "...",
    "r_path": "...",
    "r_ref": "..."
  },
  "confidence": 0.92,
  "bbox_2d": [x1, y1, x2, y2]
}
```

If confidence falls below threshold `tau`, `bbox_2d` is set to `null` (explicit reject).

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
└── eval-utils/
    ├── recompute_iou_on_RealData.py   # Recompute IoU metrics on RealData/ClearData subsets
    └── recompute_acc_on_RealData.py   # Recompute accuracy on RealData/ClearData subsets
```

Models: `DeepSeek-OCR` · `DeepSeek-VL2` · `Ferret` · `Florence2` · `GroundingGPT` · `InternVL` · `LLaVA-OneVision` · `LLaVA-v1.5` · `Qwen`

---

## Installation

```bash
pip install torch transformers Pillow tqdm
```

Each model may require its own environment. Please refer to the respective model's official repository for environment setup.

---

## Running Evaluations

All scripts share a common interface. Coordinate outputs use a [0, 1000] relative scale unless noted.

### REC / EDG

```bash
python <Model>/benchmark_eval/REC/main.py \
  --model_dir /path/to/model \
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

`--tau` controls the explicit reject threshold; samples with predicted confidence below `tau` are treated as no-prediction.

### Common Arguments

| Argument | Description | Default |
|----------|-------------|---------|
| `--model_dir` | Path to the pretrained model | required |
| `--json_root` | Root directory of annotation JSONs | `/path/to/labeled_json` |
| `--image_root` | Root directory of images | `/path/to/images` |
| `--output_json` | Path for the output result file | required |
| `--max_new_tokens` | Max tokens to generate | 64 |
| `--start` / `--end` | Evaluate a slice of the dataset | 0 / -1 (all) |
| `--bf16` | Use bfloat16 precision | False |

---

## Output Format

Each script saves a JSON file with the following structure:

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

After running any evaluation, use `eval-utils` to split and recompute metrics on the **RealData** and **ClearData** subsets.

### IoU Metrics (REC / POG / EDG / METHOD)

```bash
python eval-utils/recompute_iou_on_RealData.py \
  --root /path/to/result_dir \
  --real-meta /path/to/real_data_meta.json
```

Outputs two new files per input JSON:
- `<name>-on_RealData.json` — real-image subset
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
  title     = {EgoPoint-Ground: Egocentric Deictic Visual Grounding with Multimodal Benchmarks and SV-CoT},
  booktitle = {European Conference on Computer Vision (ECCV)},
  year      = {2026},
}
```

> Citation will be updated upon paper publication.

---

## License

This project is released for research purposes. See [LICENSE](LICENSE) for details.

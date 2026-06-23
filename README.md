# Beyond Language: Grounding Referring Expressions with Hand Pointing in Egocentric Vision

> **ECCV 2026** · Anonymous Submission #4558

---

## Overview

<p align="center">
  <img src="assets/fig1_dataset_overview.png" width="800" alt="Fig. 1: EgoPoint Ground Dataset overview"/>
</p>

**EgoPoint-Ground** is the first large-scale multimodal dataset for **egocentric deictic visual grounding** — localizing the object a person is pointing at from a first-person perspective, combining hand gesture cues with natural language.

Traditional Visual Grounding (VG) relies solely on text descriptions, which inherently struggles with linguistic ambiguity (e.g., *"Give me that cake"* when multiple cakes are visible). Our work explicitly treats the hand gesture as a grounding signal, studying the tripartite relationship between **language**, **gesture**, and **visual target**.

---

## Dataset

Each sample contains rich multi-modal annotations:
- **Hand bounding box** and **2D pose keypoints** (21 joints)
- **Target object bounding box**
- **Fine-grained captions** for the hand, the target object, and the full scene
- **Visual QA pairs** about the pointed-at object
- **Underspecified referent** — a natural language query with intentional ambiguity

### Data Collection & Annotation Pipeline

<p align="center">
  <img src="assets/fig4_annotation_pipeline.png" width="800" alt="Fig. 4: Multi-stage data collection and annotation pipeline"/>
</p>

The dataset uses a **Hybrid Data Generation Paradigm** combining three source types:
1. **Real-World Capture** — Researchers wearing smart glasses recorded natural egocentric pointing moments (Stage 1)
2. **Synthetic Generation** — LMM-aided synthesis of challenging referential scenarios with occlusions and complex lighting (Stage 2)
3. **Image Editing** — Third-person images edited via LMM to inject egocentric pointing context (Stage 3)

All samples undergo expert human annotation, LLM-based caption rewriting, and multi-round quality filtering.

---

## Benchmark Tasks

| Task | Input | Output | Description |
|------|-------|--------|-------------|
| **REC** | Image + text description | Object bbox | Referring Expression Comprehension |
| **POG** | Image + hand bbox | Object bbox | Physical Pointing-Only Grounding |
| **EDG** | Image + hand bbox + text | Object bbox | Egocentric Deictic Grounding |
| **D-VQA** | Image + hand bbox + question | Answer | Directional Visual Question Answering |
| **METHOD** | Image + hand bbox + query | Object bbox | Our SV-CoT baseline (Qwen) |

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
| Qwen3-VL | ✓ | ✓ | ✓ | ✓ | ✓ |

---

## SV-CoT: Spatial-Reasoning Visual Chain-of-Thought

Our proposed baseline (Qwen) decomposes pointing grounding into three explicit reasoning steps:

```
Step 1 — r_dir:   Infer pointing direction from hand orientation (directional estimation)
Step 2 — r_path:  Trace virtual ray L(t) = P_hand + t·v; prune candidate regions Ω
Step 3 — r_ref:   Verify semantic consistency with the language query; pick final target
```

A **Spatial Anchor** encodes the hand bounding box as discrete spatial tokens `<bin_N>` (N=1000) for coordinate-to-token alignment inside the MLLM. If predicted confidence falls below threshold `τ`, the prediction is explicitly rejected (`bbox_2d = null`).

Model output format:
```json
{
  "reasoning": {
    "r_dir": "The index finger is oriented toward the upper right...",
    "r_path": "Tracing the ray, the dominant region contains...",
    "r_ref": "This matches the query description..."
  },
  "confidence": 0.92,
  "bbox_2d": [312, 145, 598, 490]
}
```

---

## Repository Structure

```
.
├── <Model>/
│   └── benchmark_eval/
│       ├── REC/main.py        # Referring Expression Comprehension
│       ├── POG/main.py        # Physical Pointing-Only Grounding
│       ├── EDG/main.py        # Egocentric Deictic Grounding
│       ├── D-VQA/main.py      # Directional VQA
│       └── METHOD/main.py     # SV-CoT baseline (Qwen only)
├── eval-utils/
│   ├── recompute_iou_on_RealData.py   # Recompute IoU on RealData/ClearData subsets
│   └── recompute_acc_on_RealData.py   # Recompute accuracy on RealData/ClearData subsets
└── assets/                            # Paper figures
```

Models: `DeepSeek-OCR` · `DeepSeek-VL2` · `Ferret` · `Florence2` · `GroundingGPT` · `InternVL` · `LLaVA-OneVision` · `LLaVA-v1.5` · `Qwen`

---

## Installation

```bash
pip install torch transformers Pillow tqdm
```

Each model may require its own conda environment. Refer to the respective model's official repository for setup details.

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

`--tau` is the explicit reject threshold; samples with predicted confidence below this value are treated as no-prediction.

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

### IoU Metrics (REC / POG / EDG / METHOD)

```bash
python eval-utils/recompute_iou_on_RealData.py \
  --root /path/to/result_dir \
  --real-meta /path/to/real_data_meta.json
```

Outputs per input JSON:
- `<name>-on_RealData.json` — real-captured subset only
- `<name>-on_ClearData.json` — clear/real combined subset

### Accuracy Metrics (D-VQA)

```bash
python eval-utils/recompute_acc_on_RealData.py \
  --root /path/to/result_dir_or_file \
  --real-meta /path/to/real_data_meta.json
```

---

## Citation

```bibtex
@inproceedings{egopoint2026eccv,
  title     = {Beyond Language: Grounding Referring Expressions with Hand Pointing in Egocentric Vision},
  booktitle = {European Conference on Computer Vision (ECCV)},
  year      = {2026},
}
```

> Author list will be added upon paper publication.

---

## License

This project is released for research purposes.

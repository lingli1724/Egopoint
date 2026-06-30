# Beyond Language: Grounding Referring Expressions with Hand Pointing in Egocentric Vision

<p align="center">
  <a href="https://arxiv.org/abs/2603.26646"><img src="https://img.shields.io/badge/arXiv-2603.26646-b31b1b.svg" alt="arXiv"/></a>
  <a href="https://liubw20050702.github.io/ECCV26_EgoHand/#download"><img src="https://img.shields.io/badge/Dataset-EgoPoint--Ground-blue.svg" alt="Dataset"/></a>
  <a href="https://eccv.ecva.net/"><img src="https://img.shields.io/badge/ECCV-2026-green.svg" alt="ECCV 2026"/></a>
</p>

<p align="center">
  <b>Ling Li, Bowen Liu, Zinuo Zhan, Peng Jie, Jianhui Zhong, Kenglun Chang, Zhidong Deng</b>
</p>

---

## Overview

<p align="center">
  <img src="assets/fig1_dataset_overview.png" width="800" alt="Fig. 1: EgoPoint-Ground dataset overview"/>
</p>

Traditional Visual Grounding (VG) relies solely on textual descriptions to localize objects, a paradigm that inherently struggles with **linguistic ambiguity** — e.g., *"Give me that cake"* when multiple cakes are visible. This work explicitly treats the hand pointing gesture as a grounding signal, studying the tripartite relationship between **language**, **gesture**, and **visual target**.

We introduce **EgoPoint-Ground**, the first large-scale multimodal dataset for egocentric deictic visual grounding, comprising over **15,000 interactive samples** captured in complex real-world scenes. Building on this dataset, we propose **SV-CoT**, a Spatial-Reasoning Visual Chain-of-Thought framework that synergizes gestural and linguistic cues, achieving an **11.7% improvement** over existing methods.

> **[Paper (arXiv)](https://arxiv.org/abs/2603.26646)** | **[Dataset introduction](https://liubw20050702.github.io/ECCV26_EgoHand/#download)** | **[Dataset Download] (https://drive.google.com/drive/folders/1a5S6rdP2tOaL1l5aU-2eiphVi4N38vFS?usp=sharing)**
---

## Dataset

### Annotations

Each sample in EgoPoint-Ground provides rich multi-modal supervision:

| Annotation | Description |
|---|---|
| Hand bounding box | Pixel-level localization of the pointing hand |
| Hand 2D pose | 21 keypoints (fingertips, joints, wrist) |
| Target object bounding box | Ground-truth localization of the pointed-at object |
| Hand caption | Fine-grained natural language description of the hand |
| Object caption | Fine-grained description of the target object |
| Scene caption | Full-image description with spatial context |
| Visual QA pairs | Question–answer pairs about the pointed-at object |
| Underspecified referent | Ambiguous language query requiring gesture to resolve |

### Data Collection and Annotation Pipeline

<p align="center">
  <img src="assets/fig4_annotation_pipeline.png" width="800" alt="Fig. 4: Multi-stage data collection and annotation pipeline"/>
</p>

The dataset is built via a **Hybrid Data Generation Paradigm** combining three complementary sources:

1. **Real-World Capture** — Researchers wearing smart glasses recorded natural first-person pointing moments across diverse environments (supermarkets, homes, outdoors).
2. **Synthetic Generation** — An LMM-aided pipeline synthesizes challenging referential scenarios involving occlusions, cluttered scenes, and complex lighting conditions.
3. **Image Editing** — Third-person images from existing datasets are edited via LMM-guided prompts to inject a plausible egocentric pointing context.

All samples undergo expert human annotation, LLM-based caption rewriting, and multi-round quality filtering to ensure annotation accuracy and linguistic diversity.

**[Download the dataset →](https://liubw20050702.github.io/ECCV26_EgoHand/#download)\(https://drive.google.com/drive/folders/1a5S6rdP2tOaL1l5aU-2eiphVi4N38vFS?usp=sharing)**

---

## Benchmark Tasks

We define five evaluation tasks of increasing complexity:

| Task | Input | Output | Description |
|------|-------|--------|-------------|
| **D-REC** | Image + text description | Object bbox | Language-only baseline; tests linguistic grounding without gesture |
| **POG** | Image + hand bbox | Object bbox | Physical Pointing-Only Grounding; tests pure gestural grounding |
| **EDG** | Image + hand bbox + text | Object bbox | Egocentric Deictic Grounding; joint gestural + linguistic grounding |
| **D-VQA** | Image + hand bbox + question | Answer | Directional VQA over the pointed-at object |
| **METHOD** | Image + hand bbox + query | Object bbox | Our SV-CoT baseline (Qwen3-VL) |

---

## Evaluated Models

| Model | D-REC | POG | EDG | D-VQA | SV-CoT |
|-------|:-----:|:---:|:---:|:-----:|:------:|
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

## Method: SV-CoT

The **Spatial-Reasoning Visual Chain-of-Thought (SV-CoT)** framework reformulates pointing grounding as a structured three-step inference process:

```
r_dir  →  r_path  →  r_ref
```

1. **Directional Estimation (`r_dir`)** — Infers the 3D pointing direction **v** from the hand orientation in the image.
2. **Geometric Trajectory Simulation (`r_path`)** — Traces a virtual ray *L(t) = P_hand + t·**v*** from the hand centroid and identifies a candidate set Ω of intersecting visual regions.
3. **Semantic Verification (`r_ref`)** — Scores each candidate region against the language query Q and selects *argmax\_ω Ψ(ω, Q)* as the final prediction.

**Spatial Anchor tokens** encode the hand bounding box as discrete bin tokens `<bin_N>` (N = 1000) aligned to the model's vocabulary, bridging coordinate representation and language token space. If the predicted confidence falls below threshold τ, the sample is explicitly rejected (`bbox_2d = null`).

Model output schema:
```json
{
  "reasoning": {
    "r_dir":  "The index finger is oriented toward the upper-right...",
    "r_path": "Tracing the ray, the dominant intersecting region contains...",
    "r_ref":  "This region matches the query description, confidence 0.92..."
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
│       ├── REC/main.py        # D-REC: language-only grounding baseline
│       ├── POG/main.py        # POG: physical pointing-only grounding
│       ├── EDG/main.py        # EDG: egocentric deictic grounding
│       ├── D-VQA/main.py      # D-VQA: directional visual question answering
│       └── METHOD/main.py     # SV-CoT baseline (Qwen3-VL only)
├── eval-utils/
│   ├── recompute_iou_on_RealData.py   # Filter & recompute IoU on data subsets
│   └── recompute_acc_on_RealData.py   # Filter & recompute accuracy on data subsets
└── assets/                            # Paper figures used in this README
```

Models: `DeepSeek-OCR` · `DeepSeek-VL2` · `Ferret` · `Florence2` · `GroundingGPT` · `InternVL` · `LLaVA-OneVision` · `LLaVA-v1.5` · `Qwen`

---

## Installation

```bash
pip install torch transformers Pillow tqdm
```

> Each model requires its own environment. Please refer to the respective model's official repository for detailed setup instructions before running evaluation.

---

## Running Evaluations

All scripts accept a common set of arguments. Bounding box coordinates use a normalized [0, 1000] scale relative to image dimensions unless otherwise noted.

### D-REC / EDG

```bash
python <Model>/benchmark_eval/REC/main.py \
  --model_dir  /path/to/model \
  --json_root  /path/to/labeled_json \
  --image_root /path/to/images \
  --output_json results/rec_result.json \
  [--max_new_tokens 64] [--start 0] [--end -1] [--bf16]
```

### POG

```bash
python <Model>/benchmark_eval/POG/main.py \
  --model_dir  /path/to/model \
  --data_path  /path/to/data_json \
  --output_json results/pog_result.json \
  [--max_new_tokens 64] [--start 0] [--end -1] [--bf16]
```

### D-VQA

```bash
python <Model>/benchmark_eval/D-VQA/main.py \
  --model_dir  /path/to/model \
  --json_root  /path/to/labeled_json \
  --image_root /path/to/images \
  --output_json results/dvqa_result.json \
  [--max_new_tokens 64] [--start 0] [--end -1] [--bf16]
```

### SV-CoT / METHOD (Qwen3-VL only)

```bash
python Qwen/benchmark_eval/METHOD/main.py \
  --model_dir   /path/to/model \
  --json_root   /path/to/labeled_json \
  --image_root  /path/to/images \
  --output_json results/method_result.json \
  --tau 0.30 \
  [--coord_mode auto] [--max_new_tokens 128] [--bf16]
```

`--tau` sets the explicit reject threshold τ. Predictions with confidence below this value are treated as abstentions.

### Argument Reference

| Argument | Description | Default |
|----------|-------------|---------|
| `--model_dir` | Path to the pretrained model weights | required |
| `--json_root` | Root directory of annotation JSON files | `/path/to/labeled_json` |
| `--image_root` | Root directory of images | `/path/to/images` |
| `--output_json` | Path for the output results file | required |
| `--max_new_tokens` | Maximum number of tokens to generate | 64 |
| `--start` / `--end` | Evaluate a contiguous slice of the dataset | 0 / -1 (all) |
| `--bf16` | Run inference in bfloat16 precision | False |
| `--tau` | Confidence threshold for explicit reject (METHOD only) | 0.30 |
| `--coord_mode` | Coordinate output mode: `auto`, `relative`, `absolute` (METHOD only) | `auto` |

---

## Output Format

Each evaluation script writes a structured JSON result file:

```json
{
  "meta": {
    "model_dir": "...",
    "count": 1000,
    "valid_iou_count": 950,
    "gt_iou_count": 1000,
    "parsed_ok": 960
  },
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
      "image_size": [640, 480],
      "gt":   { "bbox_2d_abs": [x1, y1, x2, y2], "bbox_2d": [r1, r2, r3, r4] },
      "pred": { "bbox_2d_abs": [x1, y1, x2, y2], "bbox_2d": [r1, r2, r3, r4] },
      "iou": 0.83,
      "raw_text": "...",
      "error": null
    }
  ]
}
```

---

## Recomputing Metrics on Data Subsets

After running any evaluation, use `eval-utils` to isolate results on the **RealData** (real-captured only) and **ClearData** (real + clear synthetic) subsets and recompute metrics accordingly.

### IoU-based Tasks (D-REC / POG / EDG / METHOD)

```bash
python eval-utils/recompute_iou_on_RealData.py \
  --root      /path/to/result_dir \
  --real-meta /path/to/real_data_meta.json
```

Generates two filtered output files per input:
- `<name>-on_RealData.json` — real-captured images only
- `<name>-on_ClearData.json` — clear/real combined subset

### Accuracy-based Tasks (D-VQA)

```bash
python eval-utils/recompute_acc_on_RealData.py \
  --root      /path/to/result_dir_or_file \
  --real-meta /path/to/real_data_meta.json
```

---

## Citation

If you find this work useful in your research, please consider citing:

```bibtex
@inproceedings{li2026beyond,
  title     = {Beyond Language: Grounding Referring Expressions with Hand Pointing in Egocentric Vision},
  author    = {Li, Ling and Liu, Bowen and Zhan, Zinuo and Jie, Peng and Zhong, Jianhui and Chang, Kenglun and Deng, Zhidong},
  booktitle = {European Conference on Computer Vision (ECCV)},
  year      = {2026},
  eprint    = {2603.26646},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url       = {https://arxiv.org/abs/2603.26646}
}
```

---

## License

This project is released for research purposes only. The dataset is accessible via the [project page](https://liubw20050702.github.io/ECCV26_EgoHand/#download). If you use the data, please comply with the dataset's terms of use.

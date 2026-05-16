<div align="center">

# PolyStrokeGraph v2

### Trajectory-first curve extraction for chemical spectrum charts

<p>
  <img alt="task" src="https://img.shields.io/badge/task-chart%20curve%20extraction-00A67E?style=for-the-badge">
  <img alt="model" src="https://img.shields.io/badge/model-PolyStrokeGraph%20v2-2563EB?style=for-the-badge">
  <img alt="output" src="https://img.shields.io/badge/output-ordered%20polylines-7C3AED?style=for-the-badge">
  <img alt="framework" src="https://img.shields.io/badge/framework-PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white">
</p>

**From a published chemical chart image to instance-separated, ordered curve coordinates.**

</div>

---

## Overview

PolyStrokeGraph v2 is a compact, research-oriented model for extracting curves from chemical spectra and scientific plots. Instead of treating the task as only semantic segmentation, the model predicts each curve as an **ordered polyline**:

```text
curve_i = [(x1, y1), (x2, y2), ..., (xN, yN)]
```

This makes the output directly usable for downstream chart digitization, physical coordinate conversion, peak analysis, and curve-level comparison.

The repository is intentionally lean. It keeps only the current model implementation, dataset/metric utilities, and local visualization tools. Checkpoints, datasets, cluster submission scripts, training logs, and report documents are excluded.

---

## Highlights

| Capability | Implementation | Why It Matters |
| --- | --- | --- |
| Trajectory-first output | Direct ordered polyline regression | Produces curve coordinates rather than only masks |
| Instance-aware decoding | Learned curve queries with count/rank calibration | Reduces duplicate curves and missing instances |
| Geometry-guided refinement | Dense centerline prior, centerline pull, optional snap | Keeps predicted points close to real strokes |
| Fine chart detail | RGB + HSV + Scharr gradient input stream | Helps separate thin colored curves from text, axes, and markers |
| Robust evaluation | point accuracy, success rate, Chamfer, instance F1 | Handles inconsistent manual polyline density |
| Lightweight release | Model code only, no server scripts or generated reports | Easier to review, clone, and reproduce |

---

## Workflow

```mermaid
flowchart LR
    A["Input chart image"] --> B["LabelMe annotations<br/>curve_id polyline<br/>legend_id rectangle"]
    B --> C["Preprocessing<br/>resize + coordinate normalization"]
    C --> D["Stroke-context encoder<br/>RGB / HSV / Scharr features"]
    D --> E["Dense geometry priors<br/>centerline, curve area, direction, boundary"]
    E --> F["Centerline-guided query decoder"]
    F --> G["Ordered polyline prediction"]
    G --> H["Query-component extraction<br/>dynamic top-k + NMS + centerline snap"]
    H --> I["Evaluation<br/>coordinate score, trajectory score,<br/>point accuracy, success rate, Chamfer"]
```

---

## Repository Layout

```text
.
|-- dataset.py                         # LabelMe parsing, target construction, augmentation, dataloaders
|-- evaluate.py                        # shared curve-level and centerline metrics
|-- curve_coordinates.py               # coordinate, mask, and polyline utilities
|-- split_labelme_dataset.py           # train / val / test split utility
|-- check_resize_alignment.py          # resize and target-alignment sanity check
|-- test_polystrokegraph_accuracy.py   # local visualization and accuracy diagnostic script
|-- requirements.txt
`-- polystrokegraph_v2/
    |-- polystrokegraph_net_v2.py          # model architecture and losses
    |-- polystrokegraph_targets.py         # base target utilities
    |-- polystrokegraph_targets_v2.py      # v2 target enrichment
    |-- train_polystrokegraph_v2.py        # training / validation entry
    |-- evaluate_polystrokegraph.py        # v2 extraction and evaluation
    |-- curve_coordinates.py               # local coordinate helpers
    `-- local_polystrokegraph_eval_sweep.py# local inference-threshold sweep
```

---

## Model Architecture

### 1. Input Feature Stream

The model starts from an RGB chart image and can augment the input with:

- **HSV features** for color-sensitive curve separation
- **Scharr gradient features** for thin line and edge enhancement

The default configuration therefore gives the encoder access to raw appearance, color-space contrast, and local stroke boundaries.

### 2. Stroke-Context Encoder

The encoder is a lightweight high-resolution convolutional pyramid:

| Stage | Resolution | Channels | Role |
| --- | --- | ---: | --- |
| stem | `H/2` | 48 | preserve thin-stroke details |
| block1 | `H/4` | 96 | local curve texture and markers |
| block2 | `H/8` | 160 | mid-level chart context |
| block3 | `H/16` | 256 | global layout and long-range structure |

Each stage uses residual convolution blocks. Multi-scale features are projected to the decoder dimension and fused into a shared `H/4` representation. An optional external context adapter is supported but disabled by default so the model can run without additional pretrained weights.

### 3. Dense Geometry Priors

Dense heads provide pixel-level geometric guidance:

| Head | Output | Purpose |
| --- | --- | --- |
| `centerline_head` | thin curve centerline logits | anchors query points to true curve strokes |
| `curve_head` | curve-area logits | auxiliary region-level curve evidence |
| `direction_head` | local 2D direction field | encourages trajectory orientation consistency |
| `crossing_head` | crossing likelihood | helps diagnose overlaps and intersections |
| `boundary_head` | boundary likelihood | supports separation of close parallel curves |

The centerline head fuses semantic `H/4` features with the high-resolution `H/2` stroke stream, which is important because a few pixels of drift can strongly affect coordinate accuracy.

### 4. Centerline-Guided Query Decoder

The decoder predicts a set of curve instances using learned queries. Each query represents one candidate curve.

Core mechanisms:

- **centerline-guided query initialization**: dense centerline evidence biases query attention toward likely curve strokes
- **query band prior**: encourages diversity across vertically stacked spectra and reduces query collapse
- **ordered point tokens**: each curve query owns a sequence of point tokens
- **Fourier point encoding**: gives the decoder explicit start/middle/end awareness along the 1D curve parameter
- **multi-scale deformable curve sampling**: samples visual features around each point along tangent and normal offsets
- **iterative point refinement**: decoder layers progressively update curve coordinates

Main decoder outputs:

| Output | Shape / Meaning |
| --- | --- |
| `pred_logits` | curve / background classification for each query |
| `pred_quality` | query confidence calibration |
| `pred_count_logits` | predicted number of curves |
| `pred_polylines` | ordered normalized coordinates, the primary output |
| `pred_visibility_logits` | visible vs. hidden stroke sequence |
| `pred_tangent` | local curve tangent vectors |
| `pred_width` | predicted stroke width |
| `pred_uncertainty` | point-level uncertainty |
| junction outputs | optional crossing / relation information |

### 5. Differentiable Polyline Rasterizer

Predicted polylines are softly rasterized into low-resolution masks. This creates vector-to-pixel consistency losses without replacing the main coordinate objective.

The rasterizer helps the model learn that a predicted sequence of points should also explain the visible curve pixels.

### 6. Training Objectives

Training uses Hungarian matching between predicted queries and ground-truth curves. The loss system is stage-aware:

| Stage | Goal | Dominant Signals |
| --- | --- | --- |
| `centerline` | verify dense target alignment | dense centerline loss |
| `geometry` | learn curve trajectories | geometry, endpoint, Chamfer, rendered geometry |
| `query_refine` | improve ordered coordinate quality | polyline geometry, endpoint, centerline pull, instance separation |
| `calibration` | tune confidence/count behavior | classification, quality, count, score-rank |

Important loss terms:

- **geometry loss**: direct ordered point regression
- **endpoint loss**: start/end localization
- **Chamfer loss**: set-level curve distance, tolerant of uneven annotation density
- **centerline pull**: attracts query points toward dense centerline evidence
- **smoothness loss**: regularizes local curvature
- **count loss**: improves predicted curve count
- **score-rank loss**: makes better queries rank above weaker duplicates
- **instance separation**: discourages multiple queries from explaining the same curve

### 7. Inference and Post-processing

The evaluation pipeline converts raw query predictions into final curve instances:

1. rank candidate queries by curve confidence and optional geometry scores
2. select curves using fixed or dynamic top-k
3. apply NMS to remove duplicate trajectories
4. optionally snap polyline points toward the dense centerline map
5. use query-component extraction to keep the main curve path and remove small fragments
6. output ordered pixel coordinates for each predicted curve

---

## Data Format

Each image should have a paired LabelMe JSON file.

| Label | Shape Type | Meaning |
| --- | --- | --- |
| `curve_id` | `line` or `polyline` | curve path annotation |
| `curve_id_1`, `curve_id_2`, ... | `line` or `polyline` | numbered curve path annotations |
| `legend_id` | `rectangle` | optional legend box |
| `legend_id_1`, `legend_id_2`, ... | `rectangle` | optional numbered legend boxes |

Unnumbered `curve_id` annotations are supported and are treated as independent curve instances. This is necessary because many real charts do not contain legends or explicit curve IDs.

Split a LabelMe dataset:

```bash
python split_labelme_dataset.py \
  --src /path/to/labelme_dataset \
  --out /path/to/dataset_split \
  --train_ratio 0.8 \
  --val_ratio 0.1 \
  --test_ratio 0.1
```

Expected structure:

```text
dataset_split/
|-- train/
|-- val/
`-- test/
```

---

## Installation

```bash
pip install -r requirements.txt
```

For GPU training, install a CUDA-compatible PyTorch build first.

---

## Training

Basic training command:

```bash
python polystrokegraph_v2/train_polystrokegraph_v2.py \
  --train_dir /path/to/dataset_split/train \
  --val_dir /path/to/dataset_split/val \
  --output_dir checkpoints_polystrokegraph_v2 \
  --img_size 512 \
  --batch_size 4 \
  --epochs 30 \
  --lr 2e-4 \
  --num_queries 12 \
  --polyline_points 192 \
  --stage query_refine
```

Checkpoints and logs should stay outside version control. They are ignored by `.gitignore`.

---

## Local Visualization and Accuracy Check

```bash
python test_polystrokegraph_accuracy.py \
  --data_dir /path/to/labelme_dataset \
  --weights /path/to/best.pth \
  --output_dir accuracy_vis \
  --score_thresh 0.04 \
  --top_k 12
```

This script produces overlay visualizations and per-image metrics. It is useful for diagnosing:

- duplicate curve predictions
- missing curve instances
- endpoint drift
- horizontal-shape collapse
- noisy low-confidence queries
- mismatch between dense centerline quality and ordered polyline quality

---

## Evaluation Metrics

| Metric | Meaning |
| --- | --- |
| `extract_success_3px / 5px` | fraction of ground-truth curves recovered within a relaxed extraction tolerance |
| `centerline_point_acc_2px / 3px / 5px / 8px` | fraction of sampled points whose nearest predicted point is within the pixel threshold |
| `centerline_success_rate_3px / 5px` | fraction of curves whose average matched-point error is within the threshold |
| `centerline_strict_success_rate_3px / 5px` | stricter curve-level success rate with endpoint and coverage constraints |
| `centerline_instance_f1_5px` | instance-level F1 at 5 px tolerance |
| `centerline_chamfer_px` | bidirectional nearest-neighbor distance between predicted and annotated point sets |
| `curve_count_error` | relative error between predicted and ground-truth curve counts |
| `coordinate_score` | composite score emphasizing coordinate-level accuracy |
| `trajectory_score` | composite score emphasizing ordered polyline quality and instance recovery |

Chamfer-based metrics are important here because manual polyline annotations may have uneven point density. A model should not be penalized only because its sampled points are not one-to-one aligned with the annotator's points.

---

## What Is Not Included

This repository does not include:

- datasets
- trained weights
- training logs
- cluster or server submission scripts
- generated reports, slides, or manuscript drafts
- old experimental model branches

That separation keeps the repository focused on the current reproducible model code.

---

## Citation / Status

This codebase is under active research development for chemical chart curve extraction and digitization. The current public version is intended for code review, reproduction, and further model iteration.

<div align="center">

# Dense-First Curve Segmentation

### Ordered centerline extraction for chemical spectra and scientific line plots

<p>
  <img alt="task" src="https://img.shields.io/badge/task-curve%20trajectory%20extraction-00A67E?style=for-the-badge">
  <img alt="model" src="https://img.shields.io/badge/model-PolyStrokeGraph%20dense--first-2563EB?style=for-the-badge">
  <img alt="output" src="https://img.shields.io/badge/output-separated%20centerlines-7C3AED?style=for-the-badge">
  <img alt="framework" src="https://img.shields.io/badge/framework-PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white">
</p>

**From a raster chart image to instance-separated, ordered curve centerline polylines.**

</div>

---

## Overview

This repository contains the current research code for extracting curves from chemical spectra and scientific line charts. The target output is not a thick segmentation mask, but an ordered polyline for each visible curve:

```text
curve_i = [(x1, y1), (x2, y2), ..., (xN, yN)]
```

The project originally tested direct query-based trajectory regression. Later diagnostics showed that raw query polylines often failed to bind reliably to the real curves. The current public code therefore follows a **dense-first** design:

1. predict dense curve evidence maps;
2. skeletonize and trace the dense centerline field;
3. use color consistency, endpoint evidence, direction continuity, and guard penalties to select final curve paths.

This representation is intended for downstream chart digitization, axis calibration, peak analysis, and comparison with vision-language-model assisted extraction.

---

## Current Status

The current implementation is still an active research prototype. It is strongest at locating likely curve pixels through dense centerline evidence, and the main remaining bottlenecks are:

- over-extraction of multiple paths from one real curve;
- endpoint localization;
- branch choice at crossings and overlaps;
- dashed-curve gap recovery;
- legend-like short segments and annotation artifacts.

Datasets, checkpoints, logs, generated reports, and local cluster submission scripts are intentionally excluded from this repository.

---

## Highlights

| Capability | Implementation | Why It Matters |
| --- | --- | --- |
| Dense-first curve evidence | Centerline, endpoint, direction, edge, foreground, and crossing heads | Separates "where curves are" from "how to trace each curve" |
| Ordered trajectory output | Final prediction is a per-curve centerline polyline | Better suited to chart digitization than a binary mask |
| Color-aware tracing | Candidate paths are scored with color consistency and duplicate suppression | Helps separate stacked or overlapping colored curves |
| Crossing/legend guards | Soft penalties for implausible branches, short false positives, and legend-like paths | Reduces common scientific-plot artifacts |
| Trajectory-level metrics | Chamfer distance, endpoint error, strict success rate, instance F1, count error | Diagnoses geometry failures that mask IoU can miss |
| Lightweight release | Source code and documentation only | Avoids publishing private datasets or large training artifacts |

---

## Workflow

```mermaid
flowchart LR
    A["Input chart image"] --> B["LabelMe annotations<br/>curve polyline<br/>optional legend box"]
    B --> C["Dataset parser<br/>resize + target generation"]
    C --> D["Stroke-preserving encoder<br/>RGB / HSV / gradient cues"]
    D --> E["Dense evidence heads<br/>centerline, endpoint, direction,<br/>edge, foreground, crossing"]
    E --> F["Graph tracing over<br/>dense centerline field"]
    F --> G["Path scoring<br/>centerline + endpoint + color<br/>direction + guard penalties"]
    G --> H["Final ordered<br/>per-curve polylines"]
    H --> I["Evaluation<br/>Chamfer, endpoint MAE,<br/>F1, strict success, count error"]
```

---

## Repository Layout

```text
.
|-- dataset.py                         # LabelMe parsing, dense targets, dataloaders
|-- evaluate.py                        # shared curve-level and centerline metrics
|-- curve_coordinates.py               # coordinate, mask, and polyline utilities
|-- split_labelme_dataset.py           # train / val / test split utility
|-- check_resize_alignment.py          # resize and target-alignment sanity check
|-- test_polystrokegraph_accuracy.py   # local visualization and accuracy diagnostic script
|-- requirements.txt
`-- polystrokegraph_v2/
    |-- polystrokegraph_net_v2.py              # dense-first PolyStrokeGraph model and losses
    |-- polystrokegraph_targets.py             # base target utilities
    |-- polystrokegraph_targets_v2.py          # enriched trajectory / dense-evidence targets
    |-- train_polystrokegraph_v2.py            # training / validation entry
    |-- evaluate_polystrokegraph.py            # dense graph-tracing extraction and metrics
    |-- visualize_polystrokegraph_diagnostics.py # diagnostic panels and random validation outputs
    |-- curve_coordinates.py                   # local coordinate helpers
    `-- local_polystrokegraph_eval_sweep.py    # local inference-threshold sweep
```

---

## Model Design

### 1. Input Feature Stream

The model receives resized RGB chart images and can use color/edge cues such as HSV features and gradient-like stroke evidence. This is important for scientific plots where curves, labels, axes, legends, and gridlines can be visually close.

### 2. Stroke-Preserving Encoder

The encoder keeps high-resolution stroke information while building multi-scale context. Thin curves can shift by only a few pixels, so the architecture avoids relying only on heavily downsampled features.

### 3. Dense Evidence Heads

The current dense-first model predicts several pixel-level evidence maps:

| Evidence head | Purpose |
| --- | --- |
| centerline probability | locate likely curve skeleton pixels |
| endpoint evidence | identify possible visible start/end points |
| local direction field | guide path continuity and branch selection |
| thin-line edge support | reinforce fine strokes and peaks |
| curve foreground support | distinguish curve-like pixels from background |
| crossing / branch cues | diagnose intersections and ambiguous topology |

### 4. Query Decoder Compatibility

The code still contains query-related components for compatibility and ablation. In the current dense-first configuration, the final predictions do **not** rely on raw query trajectory regression. Queries are retained mainly for legacy checkpoint compatibility and diagnostic comparison.

### 5. Graph Tracing and Candidate Scoring

At inference time, the dense centerline field is thresholded, skeletonized, and converted into graph-like components. Candidate paths are ranked by a project-defined scoring rule:

```text
score(path) =
  centerline evidence
+ endpoint support
+ color consistency
+ direction continuity
- guard penalties
```

Guard penalties down-rank duplicate paths, short false positives, legend-like segments, implausible jumps, and branch switches near crossings.

---

## Data Format

Each image should have a paired LabelMe JSON file.

| Label | Shape Type | Meaning |
| --- | --- | --- |
| `curve_id` | `line` or `polyline` | curve path annotation |
| `curve_id_1`, `curve_id_2`, ... | `line` or `polyline` | numbered curve path annotations |
| `legend_id` | `rectangle` | optional legend box |
| `legend_id_1`, `legend_id_2`, ... | `rectangle` | optional numbered legend boxes |

Unnumbered curve annotations are supported and are treated as independent curve instances. This is necessary because many real charts do not contain legends or explicit curve IDs.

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

Example dense-first training command:

```bash
python polystrokegraph_v2/train_polystrokegraph_v2.py \
  --train_dir /path/to/dataset_split/train \
  --val_dir /path/to/dataset_split/val \
  --output_dir checkpoints_polystrokegraph_dense_first \
  --img_size 512 \
  --batch_size 4 \
  --epochs 30 \
  --lr 4e-6 \
  --num_queries 12 \
  --polyline_points 192 \
  --stage query_refine \
  --dense_only
```

Checkpoints and logs should stay outside version control. They are ignored by `.gitignore`.

---

## Diagnostics

Render validation diagnostics after training:

```bash
python polystrokegraph_v2/visualize_polystrokegraph_diagnostics.py \
  --ckpt /path/to/best.pth \
  --val_dir /path/to/dataset_split/val \
  --out_dir diagnostics_curve_trace \
  --selection_mode random \
  --num_visualize 10 \
  --final_only
```

The diagnostic script can export:

- image + ground-truth overlay;
- dense centerline heatmap;
- dense endpoint heatmap;
- final predictions on a faded image with curve IDs;
- guard/crossing heatmap;
- per-sample metrics in CSV/JSON.

---

## Evaluation Metrics

| Metric | Meaning |
| --- | --- |
| Dense centerline F1 at 5 px | tolerance-based overlap between predicted dense evidence and true centerlines |
| Centerline Chamfer (px) | bidirectional nearest-neighbor point-set distance between prediction and annotation |
| Endpoint MAE (px) | start/end point localization error |
| Strict curve success rate at 5 px | curve-level usability under stricter geometry and endpoint checks |
| Instance F1 at 5 px | whether each physical curve is recovered as a separate instance |
| Curve-count error | over-extraction or missing-curve behavior |
| Trajectory shape error (px) | composite trajectory deviation used for diagnostics |

Chamfer-based metrics are important because manual polyline annotations may have uneven point density. A useful extractor should follow the same visual trajectory without requiring one-to-one point correspondence with the annotator.

---

## What Is Not Included

This repository does not include:

- datasets;
- trained weights;
- training logs;
- cluster/server submission scripts;
- generated reports, slides, or manuscript drafts;
- old experiment ZIPs or local smoke-test outputs.

That separation keeps the repository focused on reproducible model code.

---

## Citation / Status

This codebase is under active research development for chemical chart curve extraction and digitization. The current public version is intended for code review, reproduction, and further model iteration.

# PolyStrokeGraph v2 for Chemical Chart Curve Extraction

This repository contains the current curve-extraction model used for chemical spectrum and scientific chart digitization. The active model is **PolyStrokeGraph v2**, which predicts each curve as an ordered polyline instead of only producing a binary curve mask.

The repository is intentionally kept compact: it includes only the latest model code, dataset/metric utilities, and local visualization tools. Cluster submission scripts, old model variants, training logs, checkpoints, and report documents are not included.

## Current Model

PolyStrokeGraph v2 is designed for chart images annotated with LabelMe polylines:

- `curve_id`: ordered curve path annotations. Numbered and unnumbered `curve_id` labels are both supported.
- `legend_id`: optional rectangle annotations for legends. If present, legend indices can correspond to curve indices.

The model uses:

- a lightweight visual encoder for chart texture and axis-context features
- learned curve queries for instance-level curve prediction
- ordered polyline regression for direct coordinate output
- dense centerline priors to guide trajectory refinement
- count/rank calibration to reduce duplicate curve predictions
- query-component extraction, NMS, dynamic top-k, and centerline snap during evaluation

## Repository Layout

```text
.
├── dataset.py                         # LabelMe parsing, augmentation, dataloaders
├── evaluate.py                        # shared curve metrics
├── curve_coordinates.py               # curve coordinate / mask utilities
├── split_labelme_dataset.py           # train/val/test dataset splitting
├── check_resize_alignment.py          # preprocessing alignment sanity check
├── test_polystrokegraph_accuracy.py   # local accuracy and visualization script
├── requirements.txt
└── 新版模型/
    ├── polystrokegraph_net_v2.py
    ├── polystrokegraph_targets.py
    ├── polystrokegraph_targets_v2.py
    ├── train_polystrokegraph_v2.py
    ├── evaluate_polystrokegraph.py
    ├── curve_coordinates.py
    └── local_polystrokegraph_eval_sweep.py
```

## Installation

```bash
pip install -r requirements.txt
```

Use a CUDA-enabled PyTorch build when training on GPU.

## Dataset Format

Each chart image should have a paired LabelMe JSON file. The main supported labels are:

- `curve_id`, `curve_id_1`, `curve_id_2`, ... with `shape_type: "line"` or `shape_type: "polyline"`
- `legend_id`, `legend_id_1`, `legend_id_2`, ... with `shape_type: "rectangle"`

Unnumbered curves are treated as independent curve instances. This is intentional because some images do not contain legends or ordered curve IDs.

Example split command:

```bash
python split_labelme_dataset.py \
  --src /path/to/labelme_dataset \
  --out /path/to/dataset_split \
  --train_ratio 0.8 \
  --val_ratio 0.1 \
  --test_ratio 0.1
```

Expected split layout:

```text
dataset_split/
├── train/
├── val/
└── test/
```

## Training Entry

The active training entry is:

```bash
python 新版模型/train_polystrokegraph_v2.py \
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

For long training, checkpoints should be stored outside the Git repository. The `.gitignore` excludes checkpoint and log outputs by default.

## Local Visualization / Accuracy Check

```bash
python test_polystrokegraph_accuracy.py \
  --data_dir /path/to/labelme_dataset \
  --weights /path/to/best.pth \
  --output_dir accuracy_vis \
  --score_thresh 0.04 \
  --top_k 12
```

The script overlays ground-truth and predicted curves, reports pixel-level point accuracy, and helps diagnose duplicate predictions, endpoint drift, and curve-shape errors.

## Main Evaluation Metrics

- `extract_success_3px / extract_success_5px`: fraction of ground-truth curves recovered within the relaxed 3 px or 5 px extraction tolerance.
- `centerline_point_acc_2px / 3px / 5px / 8px`: fraction of sampled curve points whose nearest prediction is within the pixel tolerance.
- `centerline_success_rate_3px / 5px`: fraction of curves whose average matched-point error is within the tolerance.
- `centerline_strict_success_rate_3px / 5px`: stricter success rate that also considers endpoint and coverage constraints.
- `centerline_instance_f1_5px`: instance-level F1 for predicted curve instances at 5 px tolerance.
- `centerline_chamfer_px`: bidirectional nearest-neighbor distance between predicted and annotated curve point sets.
- `curve_count_error`: relative error between predicted and ground-truth curve counts.
- `coordinate_score` and `trajectory_score`: composite model-selection scores balancing curve localization, instance separation, and ordered trajectory quality.

## Notes

This repository does not include datasets, trained weights, cluster scripts, or generated reports. Place datasets and checkpoints outside the repository before running experiments.

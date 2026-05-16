# Top-Journal Upgrade Protocol

This checklist turns the repository from a curve instance segmentation prototype
into a publishable chemical-spectrum digitization system.

## 1. Dataset Protocol

- Split by paper/source, not by image, to avoid layout and publisher-style leakage.
- Report three subsets: real-only, synthetic-only, and synthetic-pretrain plus real-finetune.
- Keep a legend/no-legend split and report both separately.
- Store explicit `curve_id_*` and `legend_id_*` links when legends exist.
- Accept `legend_id_*` as LabelMe rectangles around legend handles; ignore `legend_region` boxes during curve training.
- Use overlap-preserving `instance_masks` as query supervision; keep `instance_ids` only as a dense auxiliary map.

## 2. Synthetic Spectrum Generator Targets

Cover these controlled factors so the simulator is a real contribution rather
than only data augmentation:

- Spectrum families: Raman, IR, UV-Vis, XRD, NMR-like traces.
- Peak models: Gaussian, Lorentzian, Voigt, asymmetric peaks, shoulders.
- Baseline: drift, polynomial background, fluorescence-like humps.
- Rendering: solid/dashed/dotted lines, markers, antialiasing, compression, scan blur.
- Chart clutter: grid lines, ticks, legends, overlapping labels, low contrast, multi-panel crops.
- Failure cases: near-parallel curves, true crossings, tangencies, same-colour curves with different line style.

## 3. Metrics To Report

Primary coordinate metrics:

- Mean absolute pixel error after x-axis resampling.
- Data-coordinate NRMSE when axis calibration is available.
- Chamfer and Hausdorff distance for traced polylines.
- Endpoint error.
- Legend-curve matching accuracy for legend subset.

Secondary structure metrics:

- Curve mAP/PQ for instance separation.
- clDice and skeleton recall for topology.
- Split/merge rate and instance count error.
- Crossing F1.

## 4. Ablation Matrix

Minimum paper table:

- Base dense model vs query model.
- RGB vs RGB+HSV+Scharr.
- Without overlap-preserving `instance_masks`.
- Without legend patches.
- Without centerline-assisted recovery.
- Without crossing/boundary-aware NMS.
- Without direct `polyline_head`.
- Without CAPE/PCC/snake-offset losses.
- Synthetic pretrain off/on.

## 5. Output Contract

Every inference run should export:

- Per-curve mask score.
- Ordered `points_px` from the query `polyline_head` when available, with mask skeleton tracing as fallback.
- Optional calibrated `points_data`.
- Optional legend/curve id if a legend annotation or recognizer is available.
- Overlay image for visual QA.

Use `predict.py` for this path:

```bash
python predict.py --image test.png --checkpoint checkpoints/best.pth \
  --output test_curves.json --overlay test_overlay.png
```

If tick/value boxes come from the existing YOLO model, build calibration first:

```bash
python axis_calibration.py --detections yolo_ticks.json --output calibration.json
python predict.py --image test.png --checkpoint checkpoints/best.pth \
  --calibration calibration.json --output test_curves.json --overlay test_overlay.png
```

The main training schema should stay `curve_legend`: only `curve_id` and
`legend_id` annotations are assumed. Keep `style_head`, `layering_head`,
`grid_suppression`, and `EFD` disabled in the main paper model; move them to
appendix-only research switches if future labels exist. Keep `polyline_head`
enabled because it is supervised from existing curve paths/masks and matches
the final coordinate-output objective.

The axis detector interface assumes four labels:

- `x mark`: tick location, `shape_type: point`
- `y mark`: tick location, `shape_type: point`
- `x text`: tick-value region, `shape_type: rectangle`
- `y text`: tick-value region, `shape_type: rectangle`

The calibration builder pairs each text box to the nearest same-axis mark and
uses the mark point as the pixel reference. The text rectangle still needs a
numeric OCR result in `text`, `description`, `value`, or `ocr`.
The synthetic generator can export these four labels directly; it stores the
numeric tick value in `description`, and samples both legend and no-legend
charts through `--legend-prob`.

The trained YOLO detector stays outside Mamba3 training.  Use it only after a
curve checkpoint exists:

```bash
python yolo_axis_detector.py \
  --weights "F:/Spectral Scale Inspection/chart_training/mixed_L_Final_v4_DoubleY(fourth)/weights/best.pt" \
  --source test.png \
  --output_dir digitization_check \
  --save_overlay
```

For the full post-training path, `predict.py` can run Mamba3 curve extraction
and YOLO axis detection in one command.  Use PaddleOCR as the preferred OCR
backend for tick text.  If OCR is disabled, it saves pixel curves and YOLO axis
detections; if OCR/text values are available, it also exports calibrated
data-coordinate points:

```bash
python predict.py --image test.png --checkpoint checkpoints/best.pth \
  --axis_yolo_weights "F:/Spectral Scale Inspection/chart_training/mixed_L_Final_v4_DoubleY(fourth)/weights/best.pt" \
  --axis_ocr paddleocr \
  --axis_output test_axis_yolo.json \
  --calibration_output test_calibration.json \
  --output test_curves.json \
  --overlay test_overlay.png
```

With axis calibration:

```json
{
  "plot_bbox_px": [72, 42, 612, 455],
  "x_range": [400.0, 4000.0],
  "y_range": [0.0, 1.0],
  "x_log": false,
  "y_log": false
}
```

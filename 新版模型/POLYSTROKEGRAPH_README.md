# PolyStrokeGraph-Net v2

This package is the v2 trajectory-first implementation.  Use:

```bash
python train_polystrokegraph_v2.py --train_dir data/train --val_dir data/val --stage geometry
```

or the compatibility entry:

```bash
python train_polystrokegraph.py --train_dir data/train --val_dir data/val --stage geometry
```

Both commands instantiate `PolyStrokeGraphNetV2`, `PolyStrokeGraphCriterionV2`,
and `enrich_targets_for_polystrokegraph_v2`.

Required files:

- `polystrokegraph_net_v2.py` — v2 model and criterion.
- `polystrokegraph_targets.py` — shared/base geometry target helpers required by v2.
- `polystrokegraph_targets_v2.py` — v2 visibility-state and junction-membership targets.
- `train_polystrokegraph_v2.py` — v2 trainer.
- `train_polystrokegraph_v2_cluster.sh` — v2 cluster launcher.
- `evaluate_polystrokegraph.py` and `curve_coordinates.py` — shared centerline-first evaluation utilities.

The generic files `polystrokegraph_net.py`, `train_polystrokegraph.py`, and
`train_polystrokegraph_cluster.sh` are wrappers that redirect to v2 to avoid
accidental use of v1.

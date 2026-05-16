"""Fast local eval sweep for PolyStrokeGraph v2.

This script is meant for laptop/desktop diagnosis.  It loads one checkpoint,
runs the validation set through the model once, caches outputs on CPU, then
replays the metric postprocessor over a grid of extraction parameters.
"""
from __future__ import annotations

import argparse
import csv
import itertools
import sys
from argparse import Namespace
from pathlib import Path
from typing import Dict, Iterable, List

import torch


ROOT = Path(__file__).resolve().parents[1]
MODEL_ROOT = Path(__file__).resolve().parent
for p in (str(MODEL_ROOT), str(ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from evaluate import aggregate_metrics  # noqa: E402
from evaluate_polystrokegraph import evaluate_polystrokegraph_batch  # noqa: E402
from train_polystrokegraph_v2 import (  # noqa: E402
    build_model_and_criterion,
    build_training_loaders,
    forward_step,
    init_model_from_checkpoint,
    set_seed,
)


def _float_list(text: str) -> List[float]:
    return [float(x.strip()) for x in text.split(",") if x.strip()]


def _int_list(text: str) -> List[int]:
    return [int(x.strip()) for x in text.split(",") if x.strip()]


def _to_cpu(obj):
    if torch.is_tensor(obj):
        return obj.detach().cpu()
    if isinstance(obj, dict):
        return {k: _to_cpu(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(_to_cpu(v) for v in obj)
    return obj


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Local cached eval sweep for PolyStrokeGraph v2")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--train_dir", default=str(MODEL_ROOT / "quick_test_split" / "train"))
    p.add_argument("--val_dir", default=str(MODEL_ROOT / "quick_test_split" / "val"))
    p.add_argument("--out_csv", default=str(MODEL_ROOT / "local_eval_sweep.csv"))
    p.add_argument("--img_size", type=int, default=512)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--num_queries", type=int, default=12)
    p.add_argument("--polyline_points", type=int, default=192)
    p.add_argument("--decoder_dim", type=int, default=128)
    p.add_argument("--decoder_layers", type=int, default=4)
    p.add_argument("--render_size", type=int, default=128)
    p.add_argument("--max_junctions", type=int, default=16)
    p.add_argument("--amp", action="store_true", default=True)
    p.add_argument("--no_amp", dest="amp", action="store_false")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--score_thresh", default="0.04,0.06,0.08,0.10,0.12,0.16,0.20,0.25")
    p.add_argument("--top_k", default="5,6,7,8,10,12")
    p.add_argument("--quality_power", default="0.0,0.5,1.0")
    p.add_argument("--nms_thresh", default="0.02,0.03,0.04,0.05,0.06")
    p.add_argument("--centerline_score_power", default="0.0,0.25,0.5")
    p.add_argument("--overlap_nms", default="0")
    p.add_argument("--dynamic_top_k", default="0")
    p.add_argument("--dynamic_top_k_margin", default="0")
    p.add_argument("--extract_mode", choices=["query", "dense"], default="query")
    return p.parse_args()


def make_train_args(args: argparse.Namespace) -> Namespace:
    return Namespace(
        train_dir=args.train_dir,
        val_dir=args.val_dir,
        output_dir=str(MODEL_ROOT / "local_eval_tmp"),
        img_size=args.img_size,
        batch_size=args.batch_size,
        accum_steps=1,
        epochs=1,
        lr=1e-6,
        weight_decay=1e-5,
        warmup_epochs=1,
        num_workers=args.num_workers,
        stroke_width=2,
        num_queries=args.num_queries,
        polyline_points=args.polyline_points,
        decoder_dim=args.decoder_dim,
        decoder_layers=args.decoder_layers,
        context_encoder="none",
        context_model_name="",
        context_dim=768,
        unfreeze_context=False,
        render_size=args.render_size,
        max_junctions=args.max_junctions,
        stage="geometry",
        freeze_encoder=True,
        freeze_centerline_head=True,
        freeze_dense_heads=True,
        score_calibration_only=False,
        estimate_visibility=True,
        multi_scale=False,
        no_train_augment=True,
        keep_last_batch=True,
        strict_curve_labels=False,
        amp=args.amp,
        grad_clip=1.0,
        ema_decay=0.0,
        eval_score_thresh=0.04,
        eval_mask_thresh=0.50,
        eval_top_k=5,
        eval_quality_power=0.0,
        eval_nms_thresh=0.03,
        eval_centerline_score_power=0.0,
        eval_overlap_nms=False,
        eval_dynamic_top_k=False,
        eval_dynamic_top_k_margin=0,
        eval_extract_mode=args.extract_mode,
        eval_centerline_thresh=0.35,
        eval_min_component_pixels=30,
        eval_only=True,
        best_metric="centerline_chamfer_px",
        best_mode="min",
        save_every=999,
        log_every=999,
        seed=args.seed,
        resume=None,
        init_from=args.checkpoint,
        init_use_ema=True,
        track_metrics="",
    )


@torch.no_grad()
def cache_validation_outputs(model, criterion, loader, device, use_amp: bool, train_args: Namespace):
    model.eval()
    cached = []
    total_loss = 0.0
    n = 0
    for images, targets in loader:
        targets.pop("legend_patches", None)
        targets.pop("legend_ids", None)
        outputs, losses, targets_d = forward_step(
            model,
            criterion,
            images,
            targets,
            device,
            use_amp,
            estimate_visibility=train_args.estimate_visibility,
        )
        total_loss += float(losses["total"].detach().cpu())
        n += 1
        cached.append((_to_cpu(outputs), _to_cpu(targets_d)))
    return cached, total_loss / max(n, 1)


def score_row(row: Dict[str, float]) -> float:
    # Same spirit as trajectory_score, with a small extra count penalty so the
    # local sweep picks practical operating points for visual verification.
    return (
        float(row.get("trajectory_score", 0.0))
        + 0.20 * float(row.get("centerline_instance_f1_5px", 0.0))
        + 0.10 * float(row.get("extract_centerline_f1_5px", 0.0))
        - 0.15 * float(row.get("curve_count_error", 1.0))
    )


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[LocalSweep] device={device} amp={args.amp}")
    if device.type == "cuda":
        print(f"[LocalSweep] gpu={torch.cuda.get_device_name(0)}")
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")

    train_args = make_train_args(args)
    _train_loader, val_loader = build_training_loaders(train_args)
    model, criterion = build_model_and_criterion(train_args)
    model = model.to(device)
    criterion = criterion.to(device)
    init_model_from_checkpoint(args.checkpoint, model, None, device, use_ema=True)
    amp_enabled = bool(args.amp and device.type == "cuda")

    cached, val_loss = cache_validation_outputs(model, criterion, val_loader, device, amp_enabled, train_args)
    print(f"[LocalSweep] cached_batches={len(cached)} val_loss={val_loss:.4f}")

    grid = itertools.product(
        _float_list(args.score_thresh),
        _int_list(args.top_k),
        _float_list(args.quality_power),
        _float_list(args.nms_thresh),
        _float_list(args.centerline_score_power),
        [bool(int(x.strip())) for x in args.overlap_nms.split(",") if x.strip()],
        [bool(int(x.strip())) for x in args.dynamic_top_k.split(",") if x.strip()],
        _int_list(args.dynamic_top_k_margin),
    )
    rows: List[Dict[str, float]] = []
    for i, (score_thresh, top_k, quality_power, nms_thresh, centerline_power, overlap_nms, dynamic_top_k, dynamic_margin) in enumerate(grid, start=1):
        all_metrics = []
        for outputs, targets_d in cached:
            all_metrics.append(
                evaluate_polystrokegraph_batch(
                    outputs,
                    targets_d,
                    torch.device("cpu"),
                    score_thresh=score_thresh,
                    mask_thresh=0.50,
                    top_k=top_k,
                    quality_power=quality_power,
                    nms_thresh=nms_thresh,
                    centerline_score_power=centerline_power,
                    overlap_nms=overlap_nms,
                    dynamic_top_k=dynamic_top_k,
                    dynamic_top_k_margin=dynamic_margin,
                    extract_mode=args.extract_mode,
                    centerline_thresh=0.35,
                    min_component_pixels=30,
                )
            )
        row: Dict[str, float] = aggregate_metrics(all_metrics)
        row.update({
            "val_loss": val_loss,
            "score_thresh": score_thresh,
            "top_k": float(top_k),
            "quality_power": quality_power,
            "nms_thresh": nms_thresh,
            "centerline_score_power": centerline_power,
            "overlap_nms": float(overlap_nms),
            "dynamic_top_k": float(dynamic_top_k),
            "dynamic_top_k_margin": float(dynamic_margin),
        })
        row["local_score"] = score_row(row)
        rows.append(row)
        if i % 50 == 0:
            best = max(rows, key=lambda r: r["local_score"])
            print(
                f"[LocalSweep] {i} combos; best local_score={best['local_score']:.4f} "
                f"chamfer={best.get('centerline_chamfer_px', 999):.2f} "
                f"count={best.get('pred_curve_count', -1):.2f}/{best.get('gt_curve_count', -1):.2f}"
            )

    rows.sort(key=lambda r: r["local_score"], reverse=True)
    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    keys = sorted({k for r in rows for k in r.keys()})
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)

    print(f"[LocalSweep] saved {out_csv}")
    print("[LocalSweep] top results:")
    show_keys = [
        "local_score", "trajectory_score", "centerline_chamfer_px", "centerline_instance_f1_5px",
        "extract_centerline_f1_5px", "curve_count_error", "pred_curve_count", "gt_curve_count",
        "score_thresh", "top_k", "quality_power", "nms_thresh", "centerline_score_power", "overlap_nms",
        "dynamic_top_k", "dynamic_top_k_margin",
    ]
    for rank, row in enumerate(rows[:12], start=1):
        print("#" + str(rank), " ".join(f"{k}={float(row.get(k, float('nan'))):.4f}" for k in show_keys))


if __name__ == "__main__":
    main()

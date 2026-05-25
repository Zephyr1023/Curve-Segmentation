#!/usr/bin/env python
"""Export trajectory-focused diagnostics for PolyStrokeGraph checkpoints."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Tuple

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAVE_MATPLOTLIB = True
except ModuleNotFoundError:
    plt = None
    HAVE_MATPLOTLIB = False

import cv2
import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
for path in (str(SCRIPT_DIR), str(PROJECT_ROOT)):
    if path not in sys.path:
        sys.path.insert(0, path)

from dataset import CurvePolylineDataset  # noqa: E402
from evaluate_polystrokegraph import (  # noqa: E402
    _polyline_centerline_scores,
    _polyline_pair_errors_px,
    _selected_query_indices,
    _targets_to_gt_polyline_list,
    evaluate_polystrokegraph_batch,
    extract_curve_graph_trace_predictions,
    extract_query_component_keep_rerank_predictions,
    extract_query_component_predictions,
    extract_query_rerank_snap_guard_predictions,
)
from train_polystrokegraph_v2 import build_model_and_criterion, init_model_from_checkpoint  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Visualize PolyStrokeGraph trajectory diagnostics.")
    p.add_argument("--ckpt", required=True, help="Checkpoint path, e.g. checkpoints.../best.pth")
    p.add_argument("--val_dir", required=True, help="Validation directory.")
    p.add_argument("--out_dir", default="diagnostics_polystrokegraph", help="Directory for PNG/CSV/JSON outputs.")
    p.add_argument("--num_samples", type=int, default=99, help="How many validation samples to scan.")
    p.add_argument("--num_visualize", type=int, default=24, help="How many worst samples to render.")
    p.add_argument("--selection_mode", choices=["worst", "random"], default="worst",
                   help="Choose visualized samples by metric ranking or random validation sampling.")
    p.add_argument("--selection_seed", type=int, default=42,
                   help="Random seed used when --selection_mode=random.")
    p.add_argument("--final_only", action="store_true", default=True,
                   help="Render a clean dense/final-output view without query diagnostic panels.")
    p.add_argument("--worst_by", default="trajectory_shape_error_px", help="Metric used to choose samples.")
    p.add_argument("--worst_mode", choices=["max", "min"], default="max")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--no_use_ema", action="store_true", default=False)
    p.add_argument("--no_auto_config_from_ckpt", action="store_true", default=False)

    p.add_argument("--img_size", type=int, default=512)
    p.add_argument("--stroke_width", type=int, default=2)
    p.add_argument("--num_queries", type=int, default=12)
    p.add_argument("--polyline_points", type=int, default=192)
    p.add_argument("--decoder_dim", type=int, default=128)
    p.add_argument("--decoder_layers", type=int, default=4)
    p.add_argument("--render_size", type=int, default=128)
    p.add_argument("--max_junctions", type=int, default=16)

    p.add_argument("--centerline_snap_strength", type=float, default=0.0)
    p.add_argument("--centerline_snap_radius", type=float, default=0.018)
    p.add_argument("--centerline_snap_grid", type=int, default=7)
    p.add_argument("--centerline_snap_iters", type=int, default=1)
    p.add_argument("--centerline_snap_min_prob", type=float, default=0.02)
    p.add_argument("--centerline_graph_refine_iters", type=int, default=2)
    p.add_argument("--centerline_graph_refine_radius", type=float, default=0.024)
    p.add_argument("--centerline_graph_refine_grid", type=int, default=7)
    p.add_argument("--centerline_graph_refine_step", type=float, default=0.014)
    p.add_argument("--centerline_graph_refine_strength", type=float, default=1.0)
    p.add_argument("--centerline_chamfer_refine_iters", type=int, default=2)
    p.add_argument("--centerline_chamfer_refine_radius", type=float, default=0.032)
    p.add_argument("--centerline_chamfer_refine_grid", type=int, default=9)
    p.add_argument("--centerline_chamfer_refine_step", type=float, default=0.008)
    p.add_argument("--centerline_chamfer_refine_strength", type=float, default=1.0)
    p.add_argument("--centerline_chamfer_refine_endpoint_boost", type=float, default=0.70)
    p.add_argument("--endpoint_refine_iters", type=int, default=0)
    p.add_argument("--endpoint_refine_radius", type=float, default=0.028)
    p.add_argument("--endpoint_refine_grid", type=int, default=7)
    p.add_argument("--endpoint_refine_step", type=float, default=0.010)
    p.add_argument("--endpoint_refine_strength", type=float, default=1.0)
    p.add_argument("--endpoint_refine_spread", type=float, default=0.080)
    p.add_argument("--enable_query_ownership", action="store_true", default=True)
    p.add_argument("--disable_query_ownership", dest="enable_query_ownership", action="store_false")
    p.add_argument("--dense_only", action="store_true", default=True,
                   help="Skip legacy query decoder/rasterizer when rendering dense final diagnostics.")
    p.add_argument("--no_dense_only", dest="dense_only", action="store_false")
    p.add_argument("--use_pdc_edge_adapter", action="store_true", default=True)
    p.add_argument("--disable_pdc_edge_adapter", dest="use_pdc_edge_adapter", action="store_false")
    p.add_argument("--pdc_edge_aux_only", action="store_true", default=True)
    p.add_argument("--pdc_edge_gate_init", type=float, default=-10.0)
    p.add_argument("--deformable_traj_refine_layers", type=int, default=2)
    p.add_argument("--deformable_traj_refine_points", type=int, default=4)
    p.add_argument("--deformable_traj_refine_radius", type=float, default=0.032)
    p.add_argument("--deformable_traj_refine_step", type=float, default=0.008)
    p.add_argument("--deformable_traj_refine_strength", type=float, default=1.0)
    p.add_argument("--deformable_traj_refine_gate_init", type=float, default=-2.0)
    p.add_argument("--deformable_traj_refine_min_gate", type=float, default=0.05)
    p.add_argument("--deformable_traj_refine_delta_init_std", type=float, default=0.0001)
    p.add_argument("--ordered_traj_refine_layers", type=int, default=0)
    p.add_argument("--ordered_traj_refine_step", type=float, default=0.018)
    p.add_argument("--ordered_traj_refine_strength", type=float, default=1.0)
    p.add_argument("--ordered_traj_refine_gate_init", type=float, default=-2.0)
    p.add_argument("--ordered_traj_refine_min_gate", type=float, default=0.05)
    p.add_argument("--ordered_traj_refine_delta_init_std", type=float, default=0.0005)
    p.add_argument("--ordered_traj_refine_endpoint_boost", type=float, default=1.5)
    p.add_argument("--ordered_traj_refine_local_window", type=int, default=0)

    p.add_argument("--eval_score_thresh", type=float, default=0.04)
    p.add_argument("--eval_top_k", type=int, default=12)
    p.add_argument("--eval_quality_power", type=float, default=0.5)
    p.add_argument("--eval_nms_thresh", type=float, default=0.030)
    p.add_argument("--eval_centerline_score_power", type=float, default=0.0)
    p.add_argument("--eval_dynamic_top_k", action="store_true", default=True)
    p.add_argument("--no_eval_dynamic_top_k", dest="eval_dynamic_top_k", action="store_false")
    p.add_argument("--eval_dynamic_top_k_margin", type=int, default=1)
    p.add_argument("--eval_dynamic_top_k_mode", default="blend")
    p.add_argument("--eval_extract_mode", default="curve_graph_trace")
    p.add_argument("--eval_centerline_thresh", type=float, default=0.34)
    p.add_argument("--eval_min_component_pixels", type=int, default=24)
    p.add_argument("--eval_trace_radius_px", type=int, default=48)
    return p.parse_args()


def checkpoint_state(path: str, use_ema: bool) -> Dict[str, torch.Tensor]:
    ckpt = torch.load(path, map_location="cpu")
    if isinstance(ckpt, dict) and use_ema and isinstance(ckpt.get("ema"), dict):
        return ckpt["ema"]
    if isinstance(ckpt, dict) and isinstance(ckpt.get("model"), dict):
        return ckpt["model"]
    if isinstance(ckpt, dict):
        return {k: v for k, v in ckpt.items() if torch.is_tensor(v)}
    return ckpt


def apply_checkpoint_shape_hints(args: argparse.Namespace) -> None:
    state = checkpoint_state(args.ckpt, use_ema=not args.no_use_ema)

    def count_layers(prefix: str) -> int:
        ids = []
        for key in state.keys():
            if key.startswith(prefix):
                rest = key[len(prefix):]
                layer_id = rest.split(".", 1)[0]
                if layer_id.isdigit():
                    ids.append(int(layer_id))
        return max(ids) + 1 if ids else 0

    query_base = state.get("decoder.query_base.weight")
    if torch.is_tensor(query_base) and query_base.ndim == 2:
        args.num_queries = int(query_base.shape[0])
        args.decoder_dim = int(query_base.shape[1])
    point_pos = state.get("decoder.point_pos")
    if torch.is_tensor(point_pos) and point_pos.ndim >= 1:
        args.polyline_points = int(point_pos.shape[0])
    layer_ids = []
    for key in state.keys():
        if key.startswith("decoder.layers."):
            parts = key.split(".")
            if len(parts) > 2 and parts[2].isdigit():
                layer_ids.append(int(parts[2]))
    if layer_ids:
        args.decoder_layers = max(layer_ids) + 1
    args.enable_query_ownership = any(key.startswith("query_ownership_head.") for key in state.keys())
    args.use_pdc_edge_adapter = any(key.startswith("encoder.line_edge_adapter.") for key in state.keys())
    args.pdc_edge_aux_only = args.use_pdc_edge_adapter and bool(args.pdc_edge_aux_only)
    args.deformable_traj_refine_layers = count_layers("decoder.deformable_traj_refiner.layers.")
    args.ordered_traj_refine_layers = count_layers("decoder.ordered_traj_refiner.layers.")
    if bool(getattr(args, "dense_only", False)):
        args.enable_query_ownership = False
    print(
        "[AutoConfig] "
        f"num_queries={args.num_queries} polyline_points={args.polyline_points} "
        f"decoder_dim={args.decoder_dim} decoder_layers={args.decoder_layers} "
        f"enable_query_ownership={args.enable_query_ownership} "
        f"dense_only={args.dense_only} "
        f"use_pdc_edge_adapter={args.use_pdc_edge_adapter} "
        f"deformable_layers={args.deformable_traj_refine_layers} "
        f"ordered_layers={args.ordered_traj_refine_layers}"
    )


def make_model_args(args: argparse.Namespace) -> SimpleNamespace:
    return SimpleNamespace(
        num_queries=args.num_queries,
        polyline_points=args.polyline_points,
        decoder_dim=args.decoder_dim,
        decoder_layers=args.decoder_layers,
        centerline_snap_strength=args.centerline_snap_strength,
        centerline_snap_radius=args.centerline_snap_radius,
        centerline_snap_grid=args.centerline_snap_grid,
        centerline_snap_iters=args.centerline_snap_iters,
        centerline_snap_detach=True,
        centerline_snap_min_prob=args.centerline_snap_min_prob,
        centerline_graph_refine_iters=args.centerline_graph_refine_iters,
        centerline_graph_refine_radius=args.centerline_graph_refine_radius,
        centerline_graph_refine_grid=args.centerline_graph_refine_grid,
        centerline_graph_refine_step=args.centerline_graph_refine_step,
        centerline_graph_refine_strength=args.centerline_graph_refine_strength,
        centerline_graph_refine_detach=True,
        centerline_chamfer_refine_iters=args.centerline_chamfer_refine_iters,
        centerline_chamfer_refine_radius=args.centerline_chamfer_refine_radius,
        centerline_chamfer_refine_grid=args.centerline_chamfer_refine_grid,
        centerline_chamfer_refine_step=args.centerline_chamfer_refine_step,
        centerline_chamfer_refine_strength=args.centerline_chamfer_refine_strength,
        centerline_chamfer_refine_endpoint_boost=args.centerline_chamfer_refine_endpoint_boost,
        centerline_chamfer_refine_detach=True,
        endpoint_refine_iters=args.endpoint_refine_iters,
        endpoint_refine_radius=args.endpoint_refine_radius,
        endpoint_refine_grid=args.endpoint_refine_grid,
        endpoint_refine_step=args.endpoint_refine_step,
        endpoint_refine_strength=args.endpoint_refine_strength,
        endpoint_refine_spread=args.endpoint_refine_spread,
        endpoint_refine_detach=True,
        enable_query_ownership=args.enable_query_ownership,
        dense_only=args.dense_only,
        use_pdc_edge_adapter=args.use_pdc_edge_adapter,
        pdc_edge_aux_only=args.pdc_edge_aux_only,
        pdc_edge_gate_init=args.pdc_edge_gate_init,
        deformable_traj_refine_layers=args.deformable_traj_refine_layers,
        deformable_traj_refine_points=args.deformable_traj_refine_points,
        deformable_traj_refine_radius=args.deformable_traj_refine_radius,
        deformable_traj_refine_step=args.deformable_traj_refine_step,
        deformable_traj_refine_strength=args.deformable_traj_refine_strength,
        deformable_traj_refine_gate_init=args.deformable_traj_refine_gate_init,
        deformable_traj_refine_min_gate=args.deformable_traj_refine_min_gate,
        deformable_traj_refine_delta_init_std=args.deformable_traj_refine_delta_init_std,
        ordered_traj_refine_layers=args.ordered_traj_refine_layers,
        ordered_traj_refine_step=args.ordered_traj_refine_step,
        ordered_traj_refine_strength=args.ordered_traj_refine_strength,
        ordered_traj_refine_gate_init=args.ordered_traj_refine_gate_init,
        ordered_traj_refine_min_gate=args.ordered_traj_refine_min_gate,
        ordered_traj_refine_delta_init_std=args.ordered_traj_refine_delta_init_std,
        ordered_traj_refine_endpoint_boost=args.ordered_traj_refine_endpoint_boost,
        ordered_traj_refine_local_window=args.ordered_traj_refine_local_window,
        render_size=args.render_size,
        max_junctions=args.max_junctions,
        context_encoder="none",
        context_model_name="",
        context_dim=768,
        unfreeze_context=False,
        stage="calibration",
        loss_overrides="",
        estimate_visibility=True,
    )


def batch_one(image: torch.Tensor, targets: Dict[str, torch.Tensor], device: torch.device) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    images = image.unsqueeze(0).to(device)
    batched: Dict[str, torch.Tensor] = {}
    for key, value in targets.items():
        if key in {"legend_patches", "legend_ids"}:
            continue
        if torch.is_tensor(value):
            batched[key] = value.unsqueeze(0).to(device)
    return images, batched


def normalized_to_px(poly: np.ndarray, width: int, height: int) -> np.ndarray:
    pts = np.asarray(poly, dtype=np.float32).copy()
    pts[..., 0] *= max(float(width - 1), 1.0)
    pts[..., 1] *= max(float(height - 1), 1.0)
    return pts


def plot_poly(ax, pts: np.ndarray, color: str, label: str = "", linewidth: float = 1.8, alpha: float = 1.0, style: str = "-") -> None:
    pts = np.asarray(pts, dtype=np.float32)
    if pts.ndim != 2 or pts.shape[0] < 2:
        return
    ax.plot(pts[:, 0], pts[:, 1], style, color=color, linewidth=linewidth, alpha=alpha, label=label)


def _rgb255(image: np.ndarray) -> np.ndarray:
    arr = np.asarray(image, dtype=np.float32)
    if arr.max() <= 1.5:
        arr = arr * 255.0
    return np.clip(arr, 0, 255).astype(np.uint8)


def _draw_poly_rgb(canvas: np.ndarray, pts: np.ndarray, color: Tuple[int, int, int], thickness: int = 2) -> None:
    pts = np.asarray(pts, dtype=np.float32)
    if pts.ndim != 2 or pts.shape[0] < 2:
        return
    pts_i = np.rint(pts).astype(np.int32)
    pts_i[:, 0] = np.clip(pts_i[:, 0], 0, canvas.shape[1] - 1)
    pts_i[:, 1] = np.clip(pts_i[:, 1], 0, canvas.shape[0] - 1)
    cv2.polylines(canvas, [pts_i], False, color, thickness=max(1, int(thickness)), lineType=cv2.LINE_AA)


def _curve_color_rgb(idx: int) -> Tuple[int, int, int]:
    palette = [
        (255, 0, 0), (0, 128, 255), (255, 0, 255), (0, 190, 255),
        (170, 0, 255), (0, 210, 120), (255, 170, 0), (0, 255, 255),
        (120, 255, 0), (255, 90, 160), (190, 190, 255), (255, 255, 255),
    ]
    return palette[int(idx) % len(palette)]


def _put_text_rgb(canvas: np.ndarray, text: str, xy: Tuple[int, int], scale: float = 0.42, color: Tuple[int, int, int] = (255, 255, 255)) -> None:
    x, y = int(xy[0]), int(xy[1])
    (tw, th), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    cv2.rectangle(canvas, (x - 2, y - th - 4), (x + tw + 2, y + baseline + 2), (0, 0, 0), -1)
    cv2.putText(canvas, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def _label_poly_rgb(canvas: np.ndarray, pts: np.ndarray, label: str, color: Tuple[int, int, int]) -> None:
    pts = np.asarray(pts, dtype=np.float32)
    if pts.ndim != 2 or pts.shape[0] < 2:
        return
    idx = min(max(0, pts.shape[0] // 2), pts.shape[0] - 1)
    x = int(np.clip(round(float(pts[idx, 0])), 4, canvas.shape[1] - 44))
    y = int(np.clip(round(float(pts[idx, 1])), 18, canvas.shape[0] - 6))
    _put_text_rgb(canvas, label, (x, y), scale=0.48, color=color)


def _soft_background_rgb(img: np.ndarray) -> np.ndarray:
    base = _rgb255(img)
    blur = cv2.GaussianBlur(base, (0, 0), sigmaX=2.0, sigmaY=2.0)
    white = np.full_like(base, 255)
    return cv2.addWeighted(blur, 0.34, white, 0.66, 0)


def _panel_title_rgb(panel: np.ndarray, title: str) -> np.ndarray:
    out = panel.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 26), (0, 0, 0), -1)
    cv2.putText(out, title[:80], (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def _sparse_display_heat(heat: np.ndarray) -> np.ndarray:
    arr = np.asarray(heat, dtype=np.float32)
    if arr.size == 0:
        return arr
    lo = float(np.percentile(arr, 55))
    hi = float(np.percentile(arr, 99.5))
    if hi - lo < 0.03:
        return np.zeros_like(arr, dtype=np.float32)
    out = (arr - lo) / max(hi - lo, 1e-6)
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def _heat_overlay_rgb(img: np.ndarray, heat: np.ndarray, cmap: int) -> np.ndarray:
    base = _rgb255(img)
    if heat.shape[:2] != base.shape[:2]:
        heat = cv2.resize(
            np.asarray(heat, dtype=np.float32),
            (base.shape[1], base.shape[0]),
            interpolation=cv2.INTER_LINEAR,
        )
    heat_u8 = np.clip(np.asarray(heat, dtype=np.float32) * 255.0, 0, 255).astype(np.uint8)
    colored_bgr = cv2.applyColorMap(heat_u8, cmap)
    colored = cv2.cvtColor(colored_bgr, cv2.COLOR_BGR2RGB)
    return cv2.addWeighted(base, 0.48, colored, 0.52, 0)


def _score_color(score: float, s_min: float, s_max: float) -> Tuple[int, int, int]:
    t = (float(score) - float(s_min)) / max(float(s_max) - float(s_min), 1e-6)
    t = float(np.clip(t, 0.0, 1.0))
    return (int(60 + 195 * t), int(220 * (1.0 - abs(t - 0.5) * 1.4)), int(255 * (1.0 - t)))


def _text_panel_rgb(lines: List[str], height: int, width: int) -> np.ndarray:
    panel = np.full((height, width, 3), 245, dtype=np.uint8)
    y = 24
    for line in lines[:36]:
        cv2.putText(panel, str(line)[:92], (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (25, 25, 25), 1, cv2.LINE_AA)
        y += 18
        if y > height - 10:
            break
    return panel


def score_order(outputs: Dict[str, torch.Tensor], args: argparse.Namespace) -> Tuple[np.ndarray, np.ndarray]:
    scores, count_pred = _selected_query_indices(
        outputs,
        score_thresh=args.eval_score_thresh,
        top_k=args.eval_top_k,
        quality_power=args.eval_quality_power,
        dynamic_top_k=args.eval_dynamic_top_k,
        dynamic_top_k_margin=args.eval_dynamic_top_k_margin,
        dynamic_top_k_mode=args.eval_dynamic_top_k_mode,
    )
    if float(args.eval_centerline_score_power) != 0.0:
        line_scores = _polyline_centerline_scores(outputs, outputs["pred_polylines"])
        if line_scores is not None:
            scores = scores * (0.75 + 0.25 * line_scores).pow(float(args.eval_centerline_score_power))
    scores_np = scores[0].detach().float().cpu().numpy()
    order = np.argsort(-scores_np)
    return scores_np, order


def oracle_query_indices(outputs: Dict[str, torch.Tensor], targets: Dict[str, torch.Tensor]) -> List[Tuple[int, int, float, float]]:
    gt_list = _targets_to_gt_polyline_list(targets)
    if not gt_list:
        return []
    gt = gt_list[0]
    if gt is None or gt.shape[0] == 0:
        return []
    h = int(targets["instance_masks"].shape[-2]) if "instance_masks" in targets else int(outputs["centerline_logits"].shape[-2])
    w = int(targets["instance_masks"].shape[-1]) if "instance_masks" in targets else int(outputs["centerline_logits"].shape[-1])
    fallback = float(np.hypot(h, w))
    pred = outputs["pred_polylines"][0].detach().float().cpu().numpy()
    pred_px = normalized_to_px(pred, w, h)
    out: List[Tuple[int, int, float, float]] = []
    for g in range(int(gt.shape[0])):
        best_q = 0
        best_shape = fallback
        best_endpoint = fallback
        for q in range(pred_px.shape[0]):
            err = _polyline_pair_errors_px(pred_px[q], gt[g], pred_px.shape[1], fallback)
            if float(err["shape"]) < best_shape:
                best_q = q
                best_shape = float(err["shape"])
                best_endpoint = float(err["endpoint"])
        out.append((g, best_q, best_shape, best_endpoint))
    return out


def _collect_render_data(
    image: torch.Tensor,
    targets: Dict[str, torch.Tensor],
    outputs: Dict[str, torch.Tensor],
    args: argparse.Namespace,
) -> Dict[str, object]:
    img = image.detach().cpu().permute(1, 2, 0).numpy().clip(0.0, 1.0)
    height, width = img.shape[:2]
    gt_list = _targets_to_gt_polyline_list(targets)
    gt = gt_list[0] if gt_list else np.zeros((0, args.polyline_points, 2), dtype=np.float32)
    if getattr(args, "final_only", False):
        pred_px = np.zeros((0, args.polyline_points, 2), dtype=np.float32)
        scores = np.zeros((0,), dtype=np.float32)
        order = np.zeros((0,), dtype=np.int64)
        oracle: List[Tuple[int, int, float, float]] = []
    else:
        pred = outputs["pred_polylines"][0].detach().float().cpu().numpy()
        pred_px = normalized_to_px(pred, width, height)
        scores, order = score_order(outputs, args)
        oracle = oracle_query_indices(outputs, targets)

    final_polys: List[np.ndarray] = []
    try:
        if args.eval_extract_mode in {
            "curve_graph_trace",
            "dense_graph_trace",
            "curve_first_graph",
        }:
            _curve_probs, _masks_list, _scores_list, poly_list = extract_curve_graph_trace_predictions(
                outputs,
                centerline_thresh=args.eval_centerline_thresh,
                top_k=args.eval_top_k,
                min_component_pixels=args.eval_min_component_pixels,
                polyline_points=args.polyline_points,
                thickness=args.stroke_width,
                nms_thresh=args.eval_nms_thresh,
                images=image.unsqueeze(0),
                score_thresh=args.eval_score_thresh,
            )
        elif args.eval_extract_mode in {
            "query_rerank_snap_guard",
            "query_snap_guard",
            "rerank_snap_guard",
            "query_keep_snap_guard",
        }:
            _curve_probs, _masks_list, _scores_list, poly_list = extract_query_rerank_snap_guard_predictions(
                outputs,
                score_thresh=args.eval_score_thresh,
                top_k=args.eval_top_k,
                quality_power=args.eval_quality_power,
                nms_thresh=args.eval_nms_thresh,
                centerline_score_power=args.eval_centerline_score_power,
                dynamic_top_k=args.eval_dynamic_top_k,
                dynamic_top_k_margin=args.eval_dynamic_top_k_margin,
                dynamic_top_k_mode=args.eval_dynamic_top_k_mode,
                centerline_thresh=args.eval_centerline_thresh,
                trace_radius_px=args.eval_trace_radius_px,
                min_component_pixels=args.eval_min_component_pixels,
                thickness=args.stroke_width,
            )
        elif args.eval_extract_mode in {
            "query_component_keep_rerank",
            "query_keep_rerank",
            "component_keep_rerank",
            "query_component_rerank",
        }:
            _curve_probs, _masks_list, _scores_list, poly_list = extract_query_component_keep_rerank_predictions(
                outputs,
                score_thresh=args.eval_score_thresh,
                top_k=args.eval_top_k,
                quality_power=args.eval_quality_power,
                nms_thresh=args.eval_nms_thresh,
                centerline_score_power=args.eval_centerline_score_power,
                dynamic_top_k=args.eval_dynamic_top_k,
                dynamic_top_k_margin=args.eval_dynamic_top_k_margin,
                dynamic_top_k_mode=args.eval_dynamic_top_k_mode,
                centerline_thresh=args.eval_centerline_thresh,
                trace_radius_px=args.eval_trace_radius_px,
                min_component_pixels=args.eval_min_component_pixels,
                soft_ownership=True,
                endpoint_trace=True,
                thickness=args.stroke_width,
            )
        else:
            _curve_probs, _masks_list, _scores_list, poly_list = extract_query_component_predictions(
                outputs,
                score_thresh=args.eval_score_thresh,
                top_k=args.eval_top_k,
                quality_power=args.eval_quality_power,
                nms_thresh=args.eval_nms_thresh,
                dynamic_top_k=args.eval_dynamic_top_k,
                dynamic_top_k_margin=args.eval_dynamic_top_k_margin,
                dynamic_top_k_mode=args.eval_dynamic_top_k_mode,
                centerline_thresh=args.eval_centerline_thresh,
                trace_radius_px=args.eval_trace_radius_px,
                min_component_pixels=args.eval_min_component_pixels,
                soft_ownership=True,
                thickness=args.stroke_width,
            )
        final_polys = [normalized_to_px(p.detach().cpu().numpy(), width, height) for p in poly_list[0]]
    except Exception as exc:
        print(f"[Visualize] final extraction failed: {type(exc).__name__}: {exc}")
        final_polys = []
    return {
        "img": img,
        "height": height,
        "width": width,
        "gt": gt,
        "pred_px": pred_px,
        "scores": scores,
        "order": order,
        "oracle": oracle,
        "final_polys": final_polys,
    }


def render_sample_cv2(
    out_path: Path,
    image: torch.Tensor,
    targets: Dict[str, torch.Tensor],
    outputs: Dict[str, torch.Tensor],
    metrics: Dict[str, float],
    args: argparse.Namespace,
    title: str,
) -> None:
    data = _collect_render_data(image, targets, outputs, args)
    img = _rgb255(data["img"])
    height, width = int(data["height"]), int(data["width"])
    gt = data["gt"]
    pred_px = data["pred_px"]
    scores = data["scores"]
    order = data["order"]
    oracle = data["oracle"]
    final_polys = data["final_polys"]

    if getattr(args, "final_only", False):
        panels: List[np.ndarray] = []

        p = img.copy()
        for g in range(int(gt.shape[0])):
            _draw_poly_rgb(p, gt[g], (0, 255, 0), 1)
        panels.append(_panel_title_rgb(p, "image + GT"))

        center = torch.sigmoid(outputs["centerline_logits"][0, 0]).detach().float().cpu().numpy()
        panels.append(_panel_title_rgb(_heat_overlay_rgb(img, center, cv2.COLORMAP_MAGMA), "dense centerline heatmap"))

        if "endpoint_logits" in outputs:
            endpoint = torch.sigmoid(outputs["endpoint_logits"][0, 0]).detach().float().cpu().numpy()
            endpoint_panel = _heat_overlay_rgb(img, _sparse_display_heat(endpoint), cv2.COLORMAP_TURBO)
        else:
            endpoint_panel = img.copy()
        panels.append(_panel_title_rgb(endpoint_panel, "dense endpoint heatmap"))

        p = _soft_background_rgb(img)
        for i, pts in enumerate(final_polys, start=1):
            color = _curve_color_rgb(i - 1)
            _draw_poly_rgb(p, pts, color, 1)
            _label_poly_rgb(p, pts, f"P{i}", color)
        panels.append(_panel_title_rgb(p, "final predictions on faded image (1px + IDs)"))

        legend_panel = img.copy()
        crossing_panel = img.copy()
        has_legend = False
        has_crossing = False
        if "legend_logits" in outputs:
            legend = torch.sigmoid(outputs["legend_logits"][0, 0]).detach().float().cpu().numpy()
            legend_panel = _heat_overlay_rgb(img, _sparse_display_heat(legend), cv2.COLORMAP_PLASMA)
            has_legend = True
        if "crossing_logits" in outputs:
            crossing = torch.sigmoid(outputs["crossing_logits"][0, 0]).detach().float().cpu().numpy()
            crossing_panel = _heat_overlay_rgb(img, _sparse_display_heat(crossing), cv2.COLORMAP_TURBO)
            has_crossing = True
        half_w = max(1, width // 2)
        legend_half = cv2.resize(legend_panel, (half_w, height), interpolation=cv2.INTER_AREA)
        crossing_half = cv2.resize(crossing_panel, (width - half_w, height), interpolation=cv2.INTER_AREA)
        guard_panel = np.concatenate([legend_half, crossing_half], axis=1)
        panels.append(_panel_title_rgb(
            guard_panel,
            "legend heatmap | crossing heatmap" if (has_legend or has_crossing) else "guard heatmap unavailable",
        ))

        keys = [
            "trajectory_error_px", "trajectory_shape_error_px",
            "centerline_chamfer_px", "centerline_endpoint_mae_px",
            "centerline_point_acc_5px", "centerline_strict_success_rate_5px",
            "extract_success_5px", "extract_centerline_f1_5px",
            "curve_count_error", "pred_curve_count", "gt_curve_count",
            "debug_gt_centerline_score_mean", "debug_gt_centerline_score_p10",
            "debug_legend_prob_max", "debug_legend_area_05",
        ]
        lines = [title, f"predicted curves: {len(final_polys)}"]
        for key in keys:
            if key in metrics:
                lines.append(f"{key}: {metrics[key]:.4f}")
        panels.append(_panel_title_rgb(_text_panel_rgb(lines, height, width), "final dense metrics"))

        blank = _panel_title_rgb(img.copy(), "reserved")
        while len(panels) < 6:
            panels.append(blank.copy())
        row1 = np.concatenate(panels[:3], axis=1)
        row2 = np.concatenate(panels[3:6], axis=1)
        canvas = np.concatenate([row1, np.zeros((8, row1.shape[1], 3), dtype=np.uint8), row2], axis=0)
        bgr = cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR)
        cv2.imwrite(str(out_path), bgr)
        return

    panels: List[np.ndarray] = []

    p = img.copy()
    for g in range(int(gt.shape[0])):
        _draw_poly_rgb(p, gt[g], (0, 255, 0), 1)
    panels.append(_panel_title_rgb(p, "image + GT"))

    center = torch.sigmoid(outputs["centerline_logits"][0, 0]).detach().float().cpu().numpy()
    panels.append(_panel_title_rgb(_heat_overlay_rgb(img, center, cv2.COLORMAP_MAGMA), "dense centerline heatmap"))
    if "endpoint_logits" in outputs:
        endpoint = torch.sigmoid(outputs["endpoint_logits"][0, 0]).detach().float().cpu().numpy()
        panels.append(_panel_title_rgb(_heat_overlay_rgb(img, _sparse_display_heat(endpoint), cv2.COLORMAP_TURBO), "dense endpoint heatmap"))

    p = img.copy()
    s_min, s_max = float(scores.min()), float(scores.max())
    for q in range(pred_px.shape[0]):
        color = _score_color(float(scores[q]), s_min, s_max)
        _draw_poly_rgb(p, pred_px[q], color, 1)
        mid = pred_px[q, pred_px.shape[1] // 2]
        _put_text_rgb(p, f"{q}:{scores[q]:.2f}", (int(mid[0]), int(mid[1])), scale=0.36)
    panels.append(_panel_title_rgb(p, "all raw queries + final scores"))

    p = img.copy()
    for g in range(int(gt.shape[0])):
        _draw_poly_rgb(p, gt[g], (0, 255, 0), 1)
    for rank, q in enumerate(order[: min(args.eval_top_k, pred_px.shape[0])]):
        _draw_poly_rgb(p, pred_px[q], (255, 0, 0) if rank == 0 else (255, 170, 0), 2 if rank == 0 else 1)
    panels.append(_panel_title_rgb(p, "score-selected raw queries"))

    p = img.copy()
    colors = [(0, 255, 255), (255, 255, 0), (255, 0, 255), (0, 190, 255), (255, 255, 255), (255, 130, 210)]
    for g in range(int(gt.shape[0])):
        _draw_poly_rgb(p, gt[g], (0, 255, 0), 1)
    for i, (g, q, shape, endpoint) in enumerate(oracle):
        _draw_poly_rgb(p, pred_px[q], colors[i % len(colors)], 2)
        mid = pred_px[q, pred_px.shape[1] // 2]
        _put_text_rgb(p, f"g{g}->q{q} s={shape:.1f} ep={endpoint:.1f}", (int(mid[0]), int(mid[1])), scale=0.34, color=(255, 255, 255))
    panels.append(_panel_title_rgb(p, "oracle raw query per GT"))

    p = img.copy()
    for g in range(int(gt.shape[0])):
        _draw_poly_rgb(p, gt[g], (120, 120, 120), 1)
    for i, pts in enumerate(final_polys, start=1):
        color = _curve_color_rgb(i - 1)
        _draw_poly_rgb(p, pts, color, 1)
        _label_poly_rgb(p, pts, f"P{i}", color)
    panels.append(_panel_title_rgb(p, "final predictions with faint GT reference"))

    if "query_ownership_logits" in outputs and len(order) > 0:
        top_q = int(order[0])
        own = torch.sigmoid(outputs["query_ownership_logits"][0, top_q]).detach().float().cpu().numpy()
        p = _heat_overlay_rgb(img, own, cv2.COLORMAP_PLASMA)
        _draw_poly_rgb(p, pred_px[top_q], (0, 255, 255), 2)
        panels.append(_panel_title_rgb(p, f"ownership heatmap top q{top_q}"))
    else:
        panels.append(_panel_title_rgb(img.copy(), "ownership heatmap unavailable"))

    keys = [
        "trajectory_error_px", "trajectory_shape_error_px", "centerline_chamfer_px",
        "centerline_endpoint_mae_px", "query_trajectory_error_px",
        "query_top1_oracle_shape_gap_px", "query_oracle_rank_mean",
        "query_oracle_top3_rate", "query_score_shape_corr",
        "debug_gt_centerline_score_mean", "debug_gt_centerline_score_p10",
        "debug_score_mean", "debug_quality_mean",
    ]
    lines = [title]
    for key in keys:
        if key in metrics:
            lines.append(f"{key}: {metrics[key]:.4f}")
    if oracle:
        lines += ["", "oracle mapping:"]
        for g, q, shape, endpoint in oracle[:8]:
            rank = int(np.where(order == q)[0][0]) + 1
            lines.append(f"GT {g}: q{q}, rank {rank}, shape {shape:.1f}, endpoint {endpoint:.1f}")
    panels.append(_panel_title_rgb(_text_panel_rgb(lines, height, width), "metrics"))

    gap = 8
    row1 = np.concatenate([panels[i] for i in range(4)], axis=1)
    row2 = np.concatenate([panels[i] for i in range(4, 8)], axis=1)
    canvas = np.concatenate([
        row1,
        np.full((gap, row1.shape[1], 3), 20, dtype=np.uint8),
        row2,
    ], axis=0)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))


def render_sample(
    out_path: Path,
    image: torch.Tensor,
    targets: Dict[str, torch.Tensor],
    outputs: Dict[str, torch.Tensor],
    metrics: Dict[str, float],
    args: argparse.Namespace,
    title: str,
) -> None:
    if getattr(args, "final_only", False) or not HAVE_MATPLOTLIB:
        render_sample_cv2(out_path, image, targets, outputs, metrics, args, title)
        return

    data = _collect_render_data(image, targets, outputs, args)
    img = data["img"]
    height, width = int(data["height"]), int(data["width"])
    gt = data["gt"]
    pred_px = data["pred_px"]
    scores = data["scores"]
    order = data["order"]
    oracle = data["oracle"]
    final_polys = data["final_polys"]

    fig, axes = plt.subplots(2, 4, figsize=(22, 11))
    for ax in axes.flat:
        ax.set_xlim(0, width - 1)
        ax.set_ylim(height - 1, 0)
        ax.set_xticks([])
        ax.set_yticks([])

    ax = axes[0, 0]
    ax.imshow(img)
    for g in range(int(gt.shape[0])):
        plot_poly(ax, gt[g], "lime", linewidth=2.0, alpha=0.9)
    ax.set_title("image + GT")

    ax = axes[0, 1]
    ax.imshow(img)
    center = torch.sigmoid(outputs["centerline_logits"][0, 0]).detach().float().cpu().numpy()
    ax.imshow(center, cmap="magma", alpha=0.62, vmin=0.0, vmax=1.0)
    ax.set_title("dense centerline heatmap")

    ax = axes[0, 2]
    ax.imshow(img)
    cmap = plt.get_cmap("viridis")
    s_min, s_max = float(scores.min()), float(scores.max())
    denom = max(s_max - s_min, 1e-6)
    for q in range(pred_px.shape[0]):
        color = cmap((float(scores[q]) - s_min) / denom)
        plot_poly(ax, pred_px[q], color, linewidth=1.3, alpha=0.80)
        mid = pred_px[q, pred_px.shape[1] // 2]
        ax.text(mid[0], mid[1], f"{q}:{scores[q]:.2f}", color="white", fontsize=7,
                bbox=dict(facecolor="black", alpha=0.45, edgecolor="none", pad=1.0))
    ax.set_title("all raw queries + final scores")

    ax = axes[0, 3]
    ax.imshow(img)
    for g in range(int(gt.shape[0])):
        plot_poly(ax, gt[g], "lime", linewidth=1.6, alpha=0.75)
    for rank, q in enumerate(order[: min(args.eval_top_k, pred_px.shape[0])]):
        plot_poly(ax, pred_px[q], "red" if rank == 0 else "orange", linewidth=2.2 if rank == 0 else 1.3, alpha=0.90)
    ax.set_title("score-selected raw queries")

    ax = axes[1, 0]
    ax.imshow(img)
    colors = ["cyan", "yellow", "magenta", "deepskyblue", "white", "tab:pink"]
    for g in range(int(gt.shape[0])):
        plot_poly(ax, gt[g], "lime", linewidth=1.4, alpha=0.65)
    for i, (g, q, shape, endpoint) in enumerate(oracle):
        plot_poly(ax, pred_px[q], colors[i % len(colors)], linewidth=2.1, alpha=0.95)
        pt = pred_px[q, pred_px.shape[1] // 2]
        ax.text(pt[0], pt[1], f"g{g}->q{q} s={shape:.1f} ep={endpoint:.1f}", fontsize=7,
                color="black", bbox=dict(facecolor="white", alpha=0.65, edgecolor="none", pad=1.0))
    ax.set_title("oracle raw query per GT")

    ax = axes[1, 1]
    ax.imshow(img)
    for g in range(int(gt.shape[0])):
        plot_poly(ax, gt[g], "0.65", linewidth=1.1, alpha=0.55, style="--")
    mpl_colors = ["red", "tab:orange", "magenta", "deepskyblue", "purple", "lime", "yellow", "cyan", "white", "hotpink"]
    for i, pts in enumerate(final_polys, start=1):
        color = mpl_colors[(i - 1) % len(mpl_colors)]
        plot_poly(ax, pts, color, linewidth=2.0, alpha=0.95)
        pts_arr = np.asarray(pts, dtype=np.float32)
        if pts_arr.ndim == 2 and pts_arr.shape[0] >= 2:
            pt = pts_arr[pts_arr.shape[0] // 2]
            ax.text(pt[0], pt[1], f"P{i}", color=color, fontsize=9,
                    bbox=dict(facecolor="black", alpha=0.65, edgecolor="none", pad=1.2))
    ax.set_title("final predictions with faint GT reference")

    ax = axes[1, 2]
    ax.imshow(img)
    if "query_ownership_logits" in outputs and len(order) > 0:
        top_q = int(order[0])
        own = torch.sigmoid(outputs["query_ownership_logits"][0, top_q]).detach().float().cpu().numpy()
        ax.imshow(own, cmap="plasma", alpha=0.65, vmin=0.0, vmax=1.0)
        plot_poly(ax, pred_px[top_q], "cyan", linewidth=2.0)
        ax.set_title(f"ownership heatmap top q{top_q}")
    else:
        ax.set_title("ownership heatmap unavailable")

    ax = axes[1, 3]
    ax.axis("off")
    keys = [
        "trajectory_error_px",
        "trajectory_shape_error_px",
        "centerline_chamfer_px",
        "centerline_endpoint_mae_px",
        "query_trajectory_error_px",
        "query_top1_oracle_shape_gap_px",
        "query_oracle_rank_mean",
        "query_oracle_top3_rate",
        "query_score_shape_corr",
        "debug_gt_centerline_score_mean",
        "debug_gt_centerline_score_p10",
        "debug_score_mean",
        "debug_quality_mean",
    ]
    lines = [title]
    for key in keys:
        if key in metrics:
            lines.append(f"{key}: {metrics[key]:.4f}")
    if oracle:
        lines.append("")
        lines.append("oracle mapping:")
        for g, q, shape, endpoint in oracle[:8]:
            rank = int(np.where(order == q)[0][0]) + 1
            lines.append(f"GT {g}: q{q}, rank {rank}, shape {shape:.1f}, endpoint {endpoint:.1f}")
    ax.text(0.02, 0.98, "\n".join(lines), va="top", ha="left", fontsize=10, family="monospace")

    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def sample_name(dataset: CurvePolylineDataset, idx: int) -> str:
    pairs = getattr(dataset, "pairs", None)
    if pairs is None or idx >= len(pairs):
        return f"sample_{idx:04d}"
    img_path = Path(pairs[idx][0])
    return img_path.stem


def safe_name(name: object) -> str:
    text = str(name)
    safe = "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in text)
    return safe[:120] if safe else "sample"


def main() -> None:
    args = parse_args()
    if not HAVE_MATPLOTLIB:
        print("[Visualize] matplotlib is not installed; using OpenCV fallback renderer.")
    if not args.no_auto_config_from_ckpt:
        apply_checkpoint_shape_hints(args)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)

    model_args = make_model_args(args)
    model, _criterion = build_model_and_criterion(model_args)
    model.to(device)
    init_model_from_checkpoint(args.ckpt, model, None, device, use_ema=not args.no_use_ema)
    model.eval()

    dataset = CurvePolylineDataset(
        args.val_dir,
        img_size=(args.img_size, args.img_size),
        stroke_width=args.stroke_width,
        augment=False,
        eval_polyline_points=args.polyline_points,
    )
    n_scan = min(int(args.num_samples), len(dataset))
    records: List[Dict[str, object]] = []

    with torch.no_grad():
        for idx in range(n_scan):
            image, targets = dataset[idx]
            images, batched_targets = batch_one(image, targets, device)
            outputs = model(images)
            metrics = evaluate_polystrokegraph_batch(
                outputs,
                batched_targets,
                device,
                score_thresh=args.eval_score_thresh,
                top_k=args.eval_top_k,
                quality_power=args.eval_quality_power,
                nms_thresh=args.eval_nms_thresh,
                centerline_score_power=args.eval_centerline_score_power,
                dynamic_top_k=args.eval_dynamic_top_k,
                dynamic_top_k_margin=args.eval_dynamic_top_k_margin,
                dynamic_top_k_mode=args.eval_dynamic_top_k_mode,
                extract_mode=args.eval_extract_mode,
                centerline_thresh=args.eval_centerline_thresh,
                min_component_pixels=args.eval_min_component_pixels,
                trace_radius_px=args.eval_trace_radius_px,
                images=images,
            )
            rec: Dict[str, object] = {
                "sample_idx": idx,
                "sample_name": sample_name(dataset, idx),
            }
            pairs = getattr(dataset, "pairs", None)
            if pairs is not None and idx < len(pairs):
                rec["image_path"] = str(pairs[idx][0])
                rec["json_path"] = str(pairs[idx][1])
            metric_items = {
                k: float(v)
                for k, v in metrics.items()
                if isinstance(v, (float, int, np.floating))
            }
            if getattr(args, "final_only", False):
                metric_items = {k: v for k, v in metric_items.items() if not k.startswith("query_")}
            rec.update(metric_items)
            records.append(rec)
            print(f"[{idx+1}/{n_scan}] {rec['sample_name']} {args.worst_by}={float(rec.get(args.worst_by, 0.0)):.4f}")

    json_path = out_dir / "diagnostics_metrics.json"
    json_path.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")

    csv_path = out_dir / "diagnostics_metrics.csv"
    fieldnames = sorted({key for rec in records for key in rec.keys()})
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)

    reverse = args.worst_mode == "max"
    if records and args.worst_by not in records[0]:
        print(f"[Warn] worst_by={args.worst_by!r} is missing; falling back to trajectory_error_px.")
        args.worst_by = "trajectory_error_px"

    if args.selection_mode == "random":
        rng = np.random.default_rng(int(args.selection_seed))
        n_pick = min(max(0, int(args.num_visualize)), len(records))
        order = rng.choice(len(records), size=n_pick, replace=False) if n_pick > 0 else []
        selected = [records[int(i)] for i in order]
        print(f"[Select] random n={len(selected)} seed={int(args.selection_seed)}")
    else:
        selected = sorted(
            records,
            key=lambda r: float(r.get(args.worst_by, 0.0)),
            reverse=reverse,
        )[: max(0, int(args.num_visualize))]
        print(f"[Select] worst_by={args.worst_by} mode={args.worst_mode} n={len(selected)}")

    with torch.no_grad():
        for rank, rec in enumerate(selected):
            idx = int(rec["sample_idx"])
            image, targets = dataset[idx]
            images, batched_targets = batch_one(image, targets, device)
            outputs = model(images)
            out_path = out_dir / f"{rank:02d}_idx{idx:04d}_{safe_name(rec['sample_name'])}.png"
            render_sample(
                out_path,
                image,
                batched_targets,
                outputs,
                {k: float(v) for k, v in rec.items() if isinstance(v, (float, int, np.floating))},
                args,
                title=f"rank={rank} idx={idx} {rec['sample_name']}",
            )
            print(f"[render] {out_path}")

    print(f"Saved metrics: {json_path}")
    print(f"Saved CSV: {csv_path}")
    print(f"Saved visualizations: {out_dir}")


if __name__ == "__main__":
    main()

"""
Training entry for PolyStrokeGraph-Net v2.

Example:
  python train_polystrokegraph_v2.py --train_dir data/train --val_dir data/val \
      --img_size 512 --batch_size 4 --epochs 120 --stage geometry
"""

from __future__ import annotations

import argparse
import copy
import inspect
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.utils.data import DataLoader

MODEL_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = MODEL_ROOT.parent
for _path in (str(MODEL_ROOT), str(PROJECT_ROOT)):
    while _path in sys.path:
        sys.path.remove(_path)
sys.path.insert(0, str(MODEL_ROOT))
sys.path.insert(0, str(PROJECT_ROOT))

import dataset as dataset_module
from dataset import CurvePolylineDataset, build_dataloaders, curve_collate_fn
import evaluate_polystrokegraph as eval_module
from evaluate_polystrokegraph import aggregate_metrics, evaluate_polystrokegraph_batch
import polystrokegraph_net_v2 as psgv2_module
from polystrokegraph_net_v2 import (
    PolyStrokeGraphV2Config,
    PolyStrokeGraphCriterionV2,
    PolyStrokeGraphNetV2,
    PolyStrokeLossWeightsV2,
)
from polystrokegraph_targets_v2 import enrich_targets_for_polystrokegraph_v2


class ModelEMA:
    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.decay = float(decay)
        self.shadow = copy.deepcopy(model).eval()
        for p in self.shadow.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        msd = model.state_dict()
        for k, v in self.shadow.state_dict().items():
            src = msd[k]
            if v.dtype.is_floating_point:
                v.copy_(v * self.decay + src.detach() * (1.0 - self.decay))
            else:
                v.copy_(src)

    def state_dict(self) -> dict:
        return self.shadow.state_dict()

    def load_state_dict(self, state: dict) -> None:
        self.shadow.load_state_dict(state, strict=False)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train PolyStrokeGraph-Net v2")
    p.add_argument("--train_dir", required=True)
    p.add_argument("--val_dir", default=None)
    p.add_argument("--output_dir", default="checkpoints_polystrokegraph_v2")
    p.add_argument("--img_size", type=int, default=512)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--epochs", type=int, default=120)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--warmup_epochs", type=int, default=5)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--stroke_width", type=int, default=2)
    p.add_argument("--num_queries", type=int, default=32)
    p.add_argument("--polyline_points", type=int, default=128)
    p.add_argument("--decoder_dim", type=int, default=128)
    p.add_argument("--decoder_layers", type=int, default=4)
    p.add_argument("--centerline_snap_strength", type=float, default=0.0,
                   help="Differentiable local attraction from query points to dense centerline logits.")
    p.add_argument("--centerline_snap_radius", type=float, default=0.018,
                   help="Normalized radius of the centerline attraction search window.")
    p.add_argument("--centerline_snap_grid", type=int, default=7,
                   help="Odd local grid size used by centerline attraction.")
    p.add_argument("--centerline_snap_iters", type=int, default=1,
                   help="Number of local attraction iterations.")
    p.add_argument("--centerline_snap_min_prob", type=float, default=0.02,
                   help="Minimum centerline probability before attraction is gated down.")
    p.add_argument("--no_centerline_snap_detach", dest="centerline_snap_detach", action="store_false",
                   help="Allow attraction gradients into centerline logits. Default keeps dense head as a fixed guide.")
    p.set_defaults(centerline_snap_detach=True)
    p.add_argument("--centerline_graph_refine_iters", type=int, default=0,
                   help="Enable DeformCL-style point graph refinement for this many iterations.")
    p.add_argument("--centerline_graph_refine_radius", type=float, default=0.020,
                   help="Normalized local centerline search radius for the graph refiner.")
    p.add_argument("--centerline_graph_refine_grid", type=int, default=7,
                   help="Odd local window size for graph-refiner centerline evidence.")
    p.add_argument("--centerline_graph_refine_step", type=float, default=0.020,
                   help="Maximum normalized learned offset per graph-refiner iteration.")
    p.add_argument("--centerline_graph_refine_strength", type=float, default=1.0,
                   help="Multiplier for graph-refiner offsets.")
    p.add_argument("--no_centerline_graph_refine_detach", dest="centerline_graph_refine_detach", action="store_false",
                   help="Allow graph-refiner gradients into dense centerline logits.")
    p.set_defaults(centerline_graph_refine_detach=True)
    p.add_argument("--centerline_chamfer_refine_iters", type=int, default=0,
                   help="Enable fine tangent/normal Chamfer detail refinement for this many iterations.")
    p.add_argument("--centerline_chamfer_refine_radius", type=float, default=0.030,
                   help="Normalized local search radius for Chamfer detail refinement.")
    p.add_argument("--centerline_chamfer_refine_grid", type=int, default=9,
                   help="Odd local window size for Chamfer detail refinement.")
    p.add_argument("--centerline_chamfer_refine_step", type=float, default=0.012,
                   help="Maximum normalized learned offset per Chamfer detail iteration.")
    p.add_argument("--centerline_chamfer_refine_strength", type=float, default=1.0,
                   help="Multiplier for Chamfer detail refinement offsets.")
    p.add_argument("--centerline_chamfer_refine_endpoint_boost", type=float, default=0.75,
                   help="Extra endpoint movement multiplier for Chamfer detail refinement.")
    p.add_argument("--no_centerline_chamfer_refine_detach", dest="centerline_chamfer_refine_detach", action="store_false",
                   help="Allow Chamfer detail refinement gradients into dense centerline logits.")
    p.set_defaults(centerline_chamfer_refine_detach=True)
    p.add_argument("--endpoint_refine_iters", type=int, default=0,
                   help="Endpoint-specific start/end refinement iterations.")
    p.add_argument("--endpoint_refine_radius", type=float, default=0.028,
                   help="Normalized centerline search radius for endpoint refinement.")
    p.add_argument("--endpoint_refine_grid", type=int, default=7,
                   help="Odd local window size for endpoint centerline evidence.")
    p.add_argument("--endpoint_refine_step", type=float, default=0.010,
                   help="Maximum learned endpoint offset per iteration.")
    p.add_argument("--endpoint_refine_strength", type=float, default=1.0,
                   help="Multiplier for endpoint refinement updates.")
    p.add_argument("--endpoint_refine_spread", type=float, default=0.080,
                   help="Normalized distance over which endpoint offsets diffuse into nearby points.")
    p.add_argument("--no_endpoint_refine_detach", dest="endpoint_refine_detach", action="store_false",
                   help="Allow endpoint refinement gradients into dense centerline logits.")
    p.set_defaults(endpoint_refine_detach=True)
    p.add_argument("--enable_query_ownership", action="store_true", default=False,
                   help="Enable query-to-centerline ownership head and its optional losses.")
    p.add_argument("--dense_only", action="store_true", default=False,
                   help="Skip query decoder/rasterizer forward for dense centerline/endpoint/direction training.")
    p.add_argument("--use_pdc_edge_adapter", action="store_true", default=False,
                   help="Enable PiDiNet-lite/PDC line-edge adapter in the image encoder.")
    p.add_argument("--pdc_edge_aux_only", action="store_true", default=False,
                   help="Use the PDC branch only for edge logits/deformable evidence; do not inject it into encoder features.")
    p.add_argument("--pdc_edge_gate_init", type=float, default=-4.0,
                   help="Initial logit gate for PDC edge features; negative keeps checkpoint transfer stable.")
    p.add_argument("--deformable_traj_refine_layers", type=int, default=0,
                   help="Number of learned-offset Deformable-DETR style trajectory refinement layers.")
    p.add_argument("--deformable_traj_refine_points", type=int, default=4,
                   help="Learned sampling points per feature scale in the deformable trajectory refiner.")
    p.add_argument("--deformable_traj_refine_radius", type=float, default=0.035,
                   help="Maximum normalized learned sampling radius for trajectory refinement.")
    p.add_argument("--deformable_traj_refine_step", type=float, default=0.008,
                   help="Maximum normalized coordinate update per deformable trajectory layer.")
    p.add_argument("--deformable_traj_refine_strength", type=float, default=1.0,
                   help="Multiplier for deformable trajectory refinement offsets.")
    p.add_argument("--deformable_traj_refine_gate_init", type=float, default=-5.0,
                   help="Initial gate bias for deformable trajectory residuals; less negative moves points sooner.")
    p.add_argument("--deformable_traj_refine_min_gate", type=float, default=0.0,
                   help="Minimum residual gate floor for deformable trajectory updates.")
    p.add_argument("--deformable_traj_refine_delta_init_std", type=float, default=0.0,
                   help="Optional std for the final deformable delta layer; 0 keeps exact no-op init.")
    p.add_argument("--ordered_traj_refine_layers", type=int, default=0,
                   help="Number of ordered-point Transformer trajectory refinement layers.")
    p.add_argument("--ordered_traj_refine_step", type=float, default=0.018,
                   help="Maximum normalized coordinate update per ordered trajectory layer.")
    p.add_argument("--ordered_traj_refine_strength", type=float, default=1.0,
                   help="Multiplier for ordered trajectory refinement offsets.")
    p.add_argument("--ordered_traj_refine_gate_init", type=float, default=-2.0,
                   help="Initial gate bias for ordered trajectory residuals.")
    p.add_argument("--ordered_traj_refine_min_gate", type=float, default=0.05,
                   help="Minimum residual gate floor for ordered trajectory updates.")
    p.add_argument("--ordered_traj_refine_delta_init_std", type=float, default=0.0005,
                   help="Optional std for the final ordered-refiner delta layer.")
    p.add_argument("--ordered_traj_refine_endpoint_boost", type=float, default=1.5,
                   help="Extra movement multiplier near the start/end points.")
    p.add_argument("--ordered_traj_refine_local_window", type=int, default=0,
                   help="If >0, restrict ordered-point attention to this index radius plus start/end tokens.")
    p.add_argument("--context_encoder", choices=["none", "hf"], default="none",
                   help="Optional universal/EUPE-style context adapter. Keep none unless weights are local.")
    p.add_argument("--context_model_name", default="",
                   help="Local or HuggingFace model id for optional context encoder.")
    p.add_argument("--context_dim", type=int, default=768)
    p.add_argument("--unfreeze_context", action="store_true", default=False)
    p.add_argument("--render_size", type=int, default=128)
    p.add_argument("--max_junctions", type=int, default=32)
    p.add_argument("--stage", choices=["centerline", "geometry", "query_refine", "calibration", "visible", "full"], default="geometry")
    p.add_argument(
        "--loss_overrides",
        default="",
        help=(
            "Comma-separated loss weight overrides, e.g. "
            "centerline_pull=0.2,quality=0,count=0.02. "
            "Used for full-data low-disturbance refinement without editing model code."
        ),
    )
    p.add_argument("--freeze_encoder", action="store_true", default=False,
                   help="Freeze the image encoder. Useful for centerline->polyline refinement.")
    p.add_argument("--freeze_centerline_head", action="store_true", default=False,
                   help="Freeze the dense centerline head so query training cannot erase it.")
    p.add_argument("--freeze_dense_heads", action="store_true", default=False,
                   help="Freeze auxiliary dense heads except the query decoder.")
    p.add_argument("--score_calibration_only", action="store_true", default=False,
                   help="Freeze all geometry modules and train only decoder class/quality heads.")
    p.add_argument("--train_query_selector_only", action="store_true", default=False,
                   help="Freeze trajectory geometry and train only query selection, count, and ownership heads.")
    p.add_argument("--train_v3_heads_only", action="store_true", default=False,
                   help="Freeze the v2 base and train only decoder.graph_refiner/query_ownership_head.")
    p.add_argument("--train_trajectory_refine_only", action="store_true", default=False,
                   help="Freeze most modules and train only trajectory coordinate/refinement modules.")
    p.add_argument("--train_deformable_refine_only", action="store_true", default=False,
                   help="Freeze the base model and train only the new deformable trajectory refiner plus optional PDC edge adapter.")
    p.add_argument("--train_ordered_refine_only", action="store_true", default=False,
                   help="Freeze the base model and train only the ordered-point Transformer trajectory refiner plus optional PDC edge adapter.")
    p.add_argument("--trajectory_refine_decoder_layers", type=int, default=1,
                   help="How many final decoder layers to unfreeze with --train_trajectory_refine_only.")
    p.add_argument("--estimate_visibility", action="store_true", default=True)
    p.add_argument("--no_estimate_visibility", dest="estimate_visibility", action="store_false")
    p.add_argument("--multi_scale", action="store_true", default=False)
    p.add_argument("--no_train_augment", action="store_true", default=False,
                   help="Disable train-time geometric/color augmentation. Useful for small-set overfit probes.")
    p.add_argument("--keep_last_batch", action="store_true", default=False,
                   help="Do not drop the final incomplete train batch. Useful for tiny overfit probes.")
    p.add_argument("--strict_curve_labels", action="store_true", default=False)
    p.add_argument("--amp", action="store_true", default=True)
    p.add_argument("--no_amp", dest="amp", action="store_false")
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--accum_steps", type=int, default=1)
    p.add_argument("--ema_decay", type=float, default=0.999)
    p.add_argument("--eval_score_thresh", type=float, default=0.04)
    p.add_argument("--eval_mask_thresh", type=float, default=0.50)
    p.add_argument("--eval_top_k", type=int, default=5)
    p.add_argument("--eval_quality_power", type=float, default=0.0)
    p.add_argument("--eval_nms_thresh", type=float, default=0.030)
    p.add_argument("--eval_centerline_score_power", type=float, default=0.0,
                   help="Multiply query scores by dense-centerline agreement along the predicted polyline.")
    p.add_argument("--eval_overlap_nms", action="store_true", default=False,
                   help="Enable stricter overlap-aware polyline NMS. Keep off when preserving best geometry.")
    p.add_argument("--eval_dynamic_top_k", action="store_true", default=False,
                   help="Use the learned count head to choose how many query polylines to keep.")
    p.add_argument("--eval_dynamic_top_k_margin", type=int, default=0,
                   help="Extra queries kept beyond the predicted count when dynamic top-k is enabled.")
    p.add_argument("--eval_dynamic_top_k_mode",
                   choices=["expected", "ceil", "hybrid", "argmax", "argmax_plus1", "floor", "blend", "soft"],
                   default="expected",
                   help="Count estimate used by dynamic top-k. Expected is safer than argmax for this dataset.")
    p.add_argument(
        "--eval_extract_mode",
        choices=[
            "dense", "query", "query_trace", "query_snap",
            "query_component", "query_component_assign",
            "query_ownership_component", "query_component_soft_ownership",
            "query_rerank_snap_guard",
            "curve_graph_trace",
            "dense_graph_trace",
            "curve_first_graph",
            "query_component_keep_rerank",
            "query_component_soft_ownership_color",
            "query_component_soft_ownership_endpoint",
        ],
        default="query",
    )
    p.add_argument("--eval_centerline_thresh", type=float, default=0.35)
    p.add_argument("--eval_min_component_pixels", type=int, default=12)
    p.add_argument("--eval_trace_radius_px", type=int, default=32,
                   help="Pixel corridor radius for query-guided centerline path tracing.")
    p.add_argument("--eval_only", action="store_true", default=False,
                   help="Load/init the model, run validation once, and exit without optimizer updates.")
    p.add_argument("--eval_before_train", action="store_true", default=False,
                   help="Run validation immediately after init/resume and checkpoint it if it is already best.")
    p.add_argument("--early_stop_patience", type=int, default=0,
                   help="Stop after this many epochs without improving --best_metric. 0 disables early stop.")
    p.add_argument(
        "--best_metric",
        default="centerline_chamfer_px",
        help="Metric used to choose best.pth. Use val_loss only for loss debugging.",
    )
    p.add_argument("--best_mode", choices=["min", "max"], default="min")
    p.add_argument("--save_every", type=int, default=10)
    p.add_argument("--log_every", type=int, default=20)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--resume", default=None)
    p.add_argument("--init_from", default=None,
                   help="Load model weights only and start a fresh run. Use this for centerline->geometry stage transfer.")
    p.add_argument("--init_use_ema", action="store_true", default=True,
                   help="When init_from points to a training checkpoint, initialize from EMA weights when available.")
    p.add_argument("--no_init_use_ema", dest="init_use_ema", action="store_false")
    p.add_argument(
        "--track_metrics",
        default=(
            "trajectory_score:max,"
            "coordinate_score:max,"
            "centerline_success_rate_5px:max,"
            "centerline_strict_success_rate_5px:max,"
            "centerline_instance_f1_5px:max,"
            "centerline_point_acc_5px:max,"
            "centerline_chamfer_px:min,"
            "centerline_endpoint_mae_px:min,"
            "centerline_endpoint_acc_5px:max,"
            "trajectory_error_px:min,"
            "trajectory_shape_error_px:min,"
            "extract_centerline_f1_5px:max"
        ),
        help="Comma-separated metric:mode list. Each metric saves best_<metric>.pth in addition to best.pth.",
    )
    return p.parse_args()


def set_seed(seed: int) -> None:
    import random
    import numpy as np
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_calibration_weights() -> PolyStrokeLossWeightsV2:
    """Build score-calibration weights with a defensive fallback.

    Some cluster runs can mix updated training code with an older imported
    ``polystrokegraph_net_v2`` module.  Keep the stage runnable and print the
    imported module path so stale-file issues are visible in the log.
    """
    has_method = hasattr(PolyStrokeLossWeightsV2, "calibration_stage")
    print(
        "[ImportCheck] polystrokegraph_net_v2="
        f"{getattr(psgv2_module, '__file__', 'unknown')} "
        f"has_calibration_stage={has_method}"
    )
    if has_method:
        return PolyStrokeLossWeightsV2.calibration_stage()

    print("[ImportCheck] using inline calibration weight fallback")
    w = PolyStrokeLossWeightsV2()
    w.cls = 1.00
    w.no_object = 0.80
    w.quality = 0.20
    w.count = 0.80
    if hasattr(w, "score_rank"):
        w.score_rank = 0.25
    for name in (
        "mode", "geom", "endpoint", "endpoint_band", "chamfer", "tangent", "uncertainty", "smooth",
        "visible", "stroke_state", "render_geo", "render_visible", "centerline_pull",
        "query_coverage", "endpoint_coverage", "dense_centerline", "dense_endpoint", "line_edge",
        "dense_curve", "direction", "dense_crossing", "dense_legend", "legend_suppress", "junction_pair", "junction_point",
        "junction_membership", "style",
    ):
        setattr(w, name, 0.0)
    return w


def apply_loss_overrides(weights: PolyStrokeLossWeightsV2, spec: str) -> PolyStrokeLossWeightsV2:
    """Apply comma-separated loss-weight overrides with explicit logging."""
    spec = str(spec or "").strip()
    if not spec:
        return weights
    applied: List[str] = []
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        if "=" not in item:
            raise ValueError(f"Invalid --loss_overrides item {item!r}; expected name=value")
        name, value = item.split("=", 1)
        name = name.strip()
        if not hasattr(weights, name):
            raise ValueError(f"Unknown loss weight override {name!r}")
        val = float(value.strip())
        setattr(weights, name, val)
        applied.append(f"{name}={val:g}")
    if applied:
        print("[LossOverrides] " + ", ".join(applied))
    return weights


def build_model_and_criterion(args: argparse.Namespace) -> Tuple[nn.Module, nn.Module]:
    cfg = PolyStrokeGraphV2Config(
        num_queries=args.num_queries,
        num_points=args.polyline_points,
        decoder_dim=args.decoder_dim,
        decoder_layers=args.decoder_layers,
        centerline_snap_strength=args.centerline_snap_strength,
        centerline_snap_radius=args.centerline_snap_radius,
        centerline_snap_grid=args.centerline_snap_grid,
        centerline_snap_iters=args.centerline_snap_iters,
        centerline_snap_detach=args.centerline_snap_detach,
        centerline_snap_min_prob=args.centerline_snap_min_prob,
        centerline_graph_refine_iters=args.centerline_graph_refine_iters,
        centerline_graph_refine_radius=args.centerline_graph_refine_radius,
        centerline_graph_refine_grid=args.centerline_graph_refine_grid,
        centerline_graph_refine_step=args.centerline_graph_refine_step,
        centerline_graph_refine_strength=args.centerline_graph_refine_strength,
        centerline_graph_refine_detach=args.centerline_graph_refine_detach,
        centerline_chamfer_refine_iters=args.centerline_chamfer_refine_iters,
        centerline_chamfer_refine_radius=args.centerline_chamfer_refine_radius,
        centerline_chamfer_refine_grid=args.centerline_chamfer_refine_grid,
        centerline_chamfer_refine_step=args.centerline_chamfer_refine_step,
        centerline_chamfer_refine_strength=args.centerline_chamfer_refine_strength,
        centerline_chamfer_refine_endpoint_boost=args.centerline_chamfer_refine_endpoint_boost,
        centerline_chamfer_refine_detach=args.centerline_chamfer_refine_detach,
        endpoint_refine_iters=args.endpoint_refine_iters,
        endpoint_refine_radius=args.endpoint_refine_radius,
        endpoint_refine_grid=args.endpoint_refine_grid,
        endpoint_refine_step=args.endpoint_refine_step,
        endpoint_refine_strength=args.endpoint_refine_strength,
        endpoint_refine_spread=args.endpoint_refine_spread,
        endpoint_refine_detach=args.endpoint_refine_detach,
        enable_query_ownership=bool(args.enable_query_ownership) and not bool(getattr(args, "dense_only", False)),
        dense_only=bool(getattr(args, "dense_only", False)),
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
        context_encoder=args.context_encoder,
        context_model_name=args.context_model_name,
        context_dim=args.context_dim,
        context_freeze=not args.unfreeze_context,
    )
    model = PolyStrokeGraphNetV2(cfg)
    if bool(getattr(args, "dense_only", False)):
        frozen = []
        for module_name in ("decoder", "rasterizer", "query_ownership_head"):
            module = getattr(model, module_name, None)
            if module is None:
                continue
            for p in module.parameters():
                p.requires_grad_(False)
            frozen.append(module_name)
        print("[DenseOnly] skip query decoder/rasterizer; frozen=" + ", ".join(frozen))
    if args.stage == "centerline":
        weights = PolyStrokeLossWeightsV2.centerline_stage()
    elif args.stage == "geometry":
        weights = PolyStrokeLossWeightsV2.geometry_stage()
    elif args.stage == "query_refine":
        weights = PolyStrokeLossWeightsV2.query_refine_stage()
    elif args.stage == "calibration":
        weights = make_calibration_weights()
    elif args.stage == "visible":
        weights = PolyStrokeLossWeightsV2.visible_stage()
    else:
        weights = PolyStrokeLossWeightsV2.full_stage()
    weights = apply_loss_overrides(weights, args.loss_overrides)
    if bool(getattr(args, "dense_only", False)):
        for name in (
            "cls", "quality", "count", "score_rank", "instance_sep",
            "centerline_pull", "query_coverage", "endpoint_coverage",
            "geom", "endpoint", "endpoint_band", "chamfer", "tangent",
            "uncertainty", "render_geo", "render_visible", "smooth",
            "ownership", "ownership_skeleton", "visible", "stroke_state",
            "mode", "style", "junction_pair", "junction_membership",
        ):
            if hasattr(weights, name):
                setattr(weights, name, 0.0)
    criterion = PolyStrokeGraphCriterionV2(cfg, weights=weights, estimate_visibility=args.estimate_visibility)
    return model, criterion


def _freeze_module(module: nn.Module) -> None:
    module.eval()
    for p in module.parameters():
        p.requires_grad_(False)


def _unfreeze_module(module: Optional[nn.Module]) -> bool:
    if module is None:
        return False
    module.train()
    for p in module.parameters():
        p.requires_grad_(True)
    return True


def apply_training_freeze(model: nn.Module, args: argparse.Namespace) -> None:
    frozen: List[str] = []
    if args.score_calibration_only:
        for p in model.parameters():
            p.requires_grad_(False)
        trainable: List[str] = []
        decoder = getattr(model, "decoder", None)
        for name in ("class_head", "quality_head", "count_head"):
            module = getattr(decoder, name, None) if decoder is not None else None
            if module is not None:
                for p in module.parameters():
                    p.requires_grad_(True)
                trainable.append(f"decoder.{name}")
        print("[Freeze] score_calibration_only; trainable=" + ", ".join(trainable))
        return
    if args.train_query_selector_only:
        for p in model.parameters():
            p.requires_grad_(False)
        trainable: List[str] = []
        decoder = getattr(model, "decoder", None)
        for name in ("class_head", "quality_head", "count_head"):
            module = getattr(decoder, name, None) if decoder is not None else None
            if _unfreeze_module(module):
                trainable.append(f"decoder.{name}")
        module = getattr(model, "query_ownership_head", None)
        if _unfreeze_module(module):
            trainable.append("query_ownership_head")
        print("[Freeze] train_query_selector_only; trainable=" + ", ".join(trainable))
        return
    if args.train_ordered_refine_only:
        for p in model.parameters():
            p.requires_grad_(False)
        trainable: List[str] = []
        decoder = getattr(model, "decoder", None)
        module = getattr(decoder, "ordered_traj_refiner", None) if decoder is not None else None
        if _unfreeze_module(module):
            trainable.append("decoder.ordered_traj_refiner")
        encoder = getattr(model, "encoder", None)
        if encoder is not None:
            edge_adapter = getattr(encoder, "line_edge_adapter", None)
            if _unfreeze_module(edge_adapter):
                trainable.append("encoder.line_edge_adapter")
            gate = getattr(encoder, "line_edge_gate", None)
            if edge_adapter is not None and (not bool(args.pdc_edge_aux_only)) and isinstance(gate, nn.Parameter):
                gate.requires_grad_(True)
                trainable.append("encoder.line_edge_gate")
        print("[Freeze] train_ordered_refine_only; trainable=" + ", ".join(trainable))
        return
    if args.train_deformable_refine_only:
        for p in model.parameters():
            p.requires_grad_(False)
        trainable: List[str] = []
        decoder = getattr(model, "decoder", None)
        module = getattr(decoder, "deformable_traj_refiner", None) if decoder is not None else None
        if _unfreeze_module(module):
            trainable.append("decoder.deformable_traj_refiner")
        encoder = getattr(model, "encoder", None)
        if encoder is not None:
            edge_adapter = getattr(encoder, "line_edge_adapter", None)
            if _unfreeze_module(edge_adapter):
                trainable.append("encoder.line_edge_adapter")
            gate = getattr(encoder, "line_edge_gate", None)
            if edge_adapter is not None and (not bool(args.pdc_edge_aux_only)) and isinstance(gate, nn.Parameter):
                gate.requires_grad_(True)
                trainable.append("encoder.line_edge_gate")
        print("[Freeze] train_deformable_refine_only; trainable=" + ", ".join(trainable))
        return
    if args.train_trajectory_refine_only:
        for p in model.parameters():
            p.requires_grad_(False)
        trainable: List[str] = []
        decoder = getattr(model, "decoder", None)
        if decoder is not None:
            last_n = max(0, int(args.trajectory_refine_decoder_layers))
            if hasattr(decoder, "layers") and last_n > 0:
                total_layers = len(decoder.layers)
                for idx in range(max(0, total_layers - last_n), total_layers):
                    if _unfreeze_module(decoder.layers[idx]):
                        trainable.append(f"decoder.layers.{idx}")
            for name in (
                "point_pos", "class_head", "quality_head", "count_head",
                "span_head", "init_offset_head", "y_head", "xy_refine_head",
                "tangent_head", "graph_refiner", "chamfer_refiner", "deformable_traj_refiner",
                "ordered_traj_refiner", "endpoint_refiner",
            ):
                module_or_param = getattr(decoder, name, None)
                if isinstance(module_or_param, nn.Parameter):
                    module_or_param.requires_grad_(True)
                    trainable.append(f"decoder.{name}")
                elif _unfreeze_module(module_or_param):
                    trainable.append(f"decoder.{name}")
        module = getattr(model, "query_ownership_head", None)
        if _unfreeze_module(module):
            trainable.append("query_ownership_head")
        encoder = getattr(model, "encoder", None)
        if encoder is not None:
            edge_adapter = getattr(encoder, "line_edge_adapter", None)
            if _unfreeze_module(edge_adapter):
                trainable.append("encoder.line_edge_adapter")
            gate = getattr(encoder, "line_edge_gate", None)
            if edge_adapter is not None and isinstance(gate, nn.Parameter):
                gate.requires_grad_(True)
                trainable.append("encoder.line_edge_gate")
        print("[Freeze] train_trajectory_refine_only; trainable=" + ", ".join(trainable))
        return
    if args.train_v3_heads_only:
        for p in model.parameters():
            p.requires_grad_(False)
        trainable: List[str] = []
        decoder = getattr(model, "decoder", None)
        module = getattr(decoder, "graph_refiner", None) if decoder is not None else None
        if module is not None:
            for p in module.parameters():
                p.requires_grad_(True)
            trainable.append("decoder.graph_refiner")
        module = getattr(decoder, "chamfer_refiner", None) if decoder is not None else None
        if module is not None:
            for p in module.parameters():
                p.requires_grad_(True)
            trainable.append("decoder.chamfer_refiner")
        module = getattr(decoder, "endpoint_refiner", None) if decoder is not None else None
        if module is not None:
            for p in module.parameters():
                p.requires_grad_(True)
            trainable.append("decoder.endpoint_refiner")
        module = getattr(decoder, "deformable_traj_refiner", None) if decoder is not None else None
        if module is not None:
            for p in module.parameters():
                p.requires_grad_(True)
            trainable.append("decoder.deformable_traj_refiner")
        module = getattr(decoder, "ordered_traj_refiner", None) if decoder is not None else None
        if module is not None:
            for p in module.parameters():
                p.requires_grad_(True)
            trainable.append("decoder.ordered_traj_refiner")
        module = getattr(model, "query_ownership_head", None)
        if module is not None:
            for p in module.parameters():
                p.requires_grad_(True)
            trainable.append("query_ownership_head")
        print("[Freeze] train_v3_heads_only; trainable=" + ", ".join(trainable))
        return
    if args.freeze_encoder and hasattr(model, "encoder"):
        _freeze_module(model.encoder)
        frozen.append("encoder")
    if args.freeze_centerline_head and hasattr(model, "centerline_head"):
        _freeze_module(model.centerline_head)
        frozen.append("centerline_head")
    if args.freeze_dense_heads:
        for name in ("endpoint_head", "curve_head", "direction_head", "crossing_head", "legend_head", "boundary_head"):
            if hasattr(model, name):
                _freeze_module(getattr(model, name))
                frozen.append(name)
    if frozen:
        print("[Freeze] " + ", ".join(frozen))


def keep_frozen_modules_eval(model: nn.Module, args: argparse.Namespace) -> None:
    if args.score_calibration_only:
        model.eval()
        decoder = getattr(model, "decoder", None)
        for name in ("class_head", "quality_head", "count_head"):
            module = getattr(decoder, name, None) if decoder is not None else None
            if module is not None:
                module.train()
        return
    if args.train_query_selector_only:
        model.eval()
        decoder = getattr(model, "decoder", None)
        for name in ("class_head", "quality_head", "count_head"):
            module = getattr(decoder, name, None) if decoder is not None else None
            if module is not None:
                module.train()
        module = getattr(model, "query_ownership_head", None)
        if module is not None:
            module.train()
        return
    if args.train_ordered_refine_only:
        model.eval()
        decoder = getattr(model, "decoder", None)
        module = getattr(decoder, "ordered_traj_refiner", None) if decoder is not None else None
        if module is not None:
            module.train()
        encoder = getattr(model, "encoder", None)
        if encoder is not None and getattr(encoder, "line_edge_adapter", None) is not None:
            encoder.line_edge_adapter.train()
        return
    if args.train_deformable_refine_only:
        model.eval()
        decoder = getattr(model, "decoder", None)
        module = getattr(decoder, "deformable_traj_refiner", None) if decoder is not None else None
        if module is not None:
            module.train()
        encoder = getattr(model, "encoder", None)
        if encoder is not None and getattr(encoder, "line_edge_adapter", None) is not None:
            encoder.line_edge_adapter.train()
        return
    if args.train_trajectory_refine_only:
        model.eval()
        decoder = getattr(model, "decoder", None)
        if decoder is not None:
            last_n = max(0, int(args.trajectory_refine_decoder_layers))
            if hasattr(decoder, "layers") and last_n > 0:
                total_layers = len(decoder.layers)
                for idx in range(max(0, total_layers - last_n), total_layers):
                    decoder.layers[idx].train()
            for name in (
                "class_head", "quality_head", "count_head",
                "span_head", "init_offset_head", "y_head", "xy_refine_head",
                "tangent_head", "graph_refiner", "chamfer_refiner", "deformable_traj_refiner",
                "ordered_traj_refiner", "endpoint_refiner",
            ):
                module = getattr(decoder, name, None)
                if module is not None and hasattr(module, "train"):
                    module.train()
        module = getattr(model, "query_ownership_head", None)
        if module is not None:
            module.train()
        encoder = getattr(model, "encoder", None)
        if encoder is not None and getattr(encoder, "line_edge_adapter", None) is not None:
            encoder.line_edge_adapter.train()
        return
    if args.train_v3_heads_only:
        model.eval()
        decoder = getattr(model, "decoder", None)
        module = getattr(decoder, "graph_refiner", None) if decoder is not None else None
        if module is not None:
            module.train()
        module = getattr(decoder, "chamfer_refiner", None) if decoder is not None else None
        if module is not None:
            module.train()
        module = getattr(decoder, "endpoint_refiner", None) if decoder is not None else None
        if module is not None:
            module.train()
        module = getattr(decoder, "deformable_traj_refiner", None) if decoder is not None else None
        if module is not None:
            module.train()
        module = getattr(decoder, "ordered_traj_refiner", None) if decoder is not None else None
        if module is not None:
            module.train()
        module = getattr(model, "query_ownership_head", None)
        if module is not None:
            module.train()
        return
    if args.freeze_encoder and hasattr(model, "encoder"):
        model.encoder.eval()
    if args.freeze_centerline_head and hasattr(model, "centerline_head"):
        model.centerline_head.eval()
    if args.freeze_dense_heads:
        for name in ("endpoint_head", "curve_head", "direction_head", "crossing_head", "legend_head", "boundary_head"):
            if hasattr(model, name):
                getattr(model, name).eval()


def build_optimizer_scheduler(model: nn.Module, args: argparse.Namespace, steps_per_epoch: int):
    trainable = [p for p in model.parameters() if p.requires_grad]
    if not trainable:
        raise RuntimeError("No trainable parameters remain after applying freeze options.")
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.999))
    accum = max(1, int(args.accum_steps))
    updates_per_epoch = max(1, math.ceil(steps_per_epoch / accum))
    total_steps = max(1, args.epochs * updates_per_epoch)
    warmup_steps = max(1, args.warmup_epochs * updates_per_epoch)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return max(0.02, float(step + 1) / warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        # Keep a small floor without ever raising LR above the requested base.
        # The previous 1e-6/args.lr floor made runs with lr<1e-6 actually train
        # at 1e-6, which is too aggressive for late-stage coordinate tuning.
        min_lr = min(1e-6, max(float(args.lr) * 0.10, 1e-12))
        min_factor = min(1.0, min_lr / max(float(args.lr), 1e-12))
        return max(min_factor, 0.5 * (1.0 + math.cos(math.pi * progress)))

    return optimizer, torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def move_targets(targets: Dict[str, Tensor], device: torch.device) -> Dict[str, Tensor]:
    return {k: v.to(device, non_blocking=True) for k, v in targets.items() if torch.is_tensor(v)}


def forward_step(
    model: nn.Module,
    criterion: nn.Module,
    images: Tensor,
    targets: Dict[str, Tensor],
    device: torch.device,
    use_amp: bool,
    estimate_visibility: bool,
):
    images = images.to(device, non_blocking=True)
    targets = move_targets(targets, device)
    targets = enrich_targets_for_polystrokegraph_v2(
        images,
        targets,
        max_junctions=getattr(model, "cfg").max_junctions,
        estimate_visibility=estimate_visibility,
        num_points=getattr(model, "cfg").num_points,
    )
    amp_ctx = torch.amp.autocast(device.type, enabled=(use_amp and device.type == "cuda"))
    with amp_ctx:
        outputs = model(images)
        losses = criterion(outputs, targets)
    return outputs, losses, targets


@torch.no_grad()
def validate(
    model: nn.Module,
    criterion: nn.Module,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool,
    args: argparse.Namespace,
) -> Dict[str, float]:
    was_training = model.training
    model.eval()
    total_loss = 0.0
    n = 0
    all_metrics = []
    for images, targets in loader:
        # Drop variable-length legend lists; PSG uses style bank later but does not require them now.
        targets.pop("legend_patches", None)
        targets.pop("legend_ids", None)
        outputs, losses, targets_d = forward_step(
            model,
            criterion,
            images,
            targets,
            device,
            use_amp,
            estimate_visibility=args.estimate_visibility,
        )
        total_loss += float(losses["total"].detach().cpu())
        n += 1
        eval_kwargs = dict(
            score_thresh=args.eval_score_thresh,
            mask_thresh=args.eval_mask_thresh,
            top_k=args.eval_top_k,
            quality_power=args.eval_quality_power,
            extract_mode=args.eval_extract_mode,
            centerline_thresh=args.eval_centerline_thresh,
            min_component_pixels=args.eval_min_component_pixels,
            trace_radius_px=args.eval_trace_radius_px,
        )
        eval_params = inspect.signature(evaluate_polystrokegraph_batch).parameters
        if "nms_thresh" in eval_params:
            eval_kwargs["nms_thresh"] = args.eval_nms_thresh
        if "centerline_score_power" in eval_params:
            eval_kwargs["centerline_score_power"] = args.eval_centerline_score_power
        if "overlap_nms" in eval_params:
            eval_kwargs["overlap_nms"] = args.eval_overlap_nms
        if "dynamic_top_k" in eval_params:
            eval_kwargs["dynamic_top_k"] = args.eval_dynamic_top_k
        if "dynamic_top_k_margin" in eval_params:
            eval_kwargs["dynamic_top_k_margin"] = args.eval_dynamic_top_k_margin
        if "dynamic_top_k_mode" in eval_params:
            eval_kwargs["dynamic_top_k_mode"] = args.eval_dynamic_top_k_mode
        if "images" in eval_params:
            eval_kwargs["images"] = images
        all_metrics.append(
            evaluate_polystrokegraph_batch(
                outputs,
                targets_d,
                device,
                **eval_kwargs,
            )
        )
    if was_training:
        model.train()
    result = {"val_loss": total_loss / max(n, 1)}
    result.update(aggregate_metrics(all_metrics))
    return result


def save_checkpoint(path: Path, model: nn.Module, optimizer, scheduler, scaler, epoch: int, best: float, ema: Optional[ModelEMA]) -> None:
    payload = {
        "epoch": epoch,
        "best_val_loss": best,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "scaler": scaler.state_dict() if scaler is not None else None,
        "ema": ema.state_dict() if ema is not None else None,
    }
    torch.save(payload, str(path))


def _filter_signature_kwargs(fn, kwargs: Dict) -> Dict:
    params = inspect.signature(fn).parameters
    return {k: v for k, v in kwargs.items() if k in params}


def build_training_loaders(args: argparse.Namespace):
    """Build dataloaders, even when an older project dataset.py is imported."""
    img_size = (args.img_size, args.img_size)
    train_augment = not args.no_train_augment
    train_drop_last = not args.keep_last_batch
    print(f"[Data] dataset_module={getattr(dataset_module, '__file__', 'unknown')}")

    common = dict(
        train_dir=args.train_dir,
        val_dir=args.val_dir,
        img_size=img_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        stroke_width=args.stroke_width,
        multi_scale=args.multi_scale,
        strict_curve_labels=args.strict_curve_labels,
        polyline_points=args.polyline_points,
    )
    build_params = inspect.signature(build_dataloaders).parameters
    if "train_augment" in build_params and "train_drop_last" in build_params:
        return build_dataloaders(
            **common,
            train_augment=train_augment,
            train_drop_last=train_drop_last,
        )

    print(
        "[Data] build_dataloaders has no train_augment/train_drop_last; "
        "using direct Dataset fallback."
    )
    ds_kwargs = dict(
        img_size=img_size,
        stroke_width=args.stroke_width,
        augment=train_augment,
        multi_scale=args.multi_scale,
        strict_curve_labels=args.strict_curve_labels,
        eval_polyline_points=args.polyline_points,
    )
    train_ds = CurvePolylineDataset(args.train_dir, **_filter_signature_kwargs(CurvePolylineDataset, ds_kwargs))
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=train_drop_last,
        persistent_workers=(args.num_workers > 0),
        collate_fn=curve_collate_fn,
    )

    val_loader = None
    if args.val_dir and Path(args.val_dir).exists():
        val_kwargs = dict(ds_kwargs)
        val_kwargs["augment"] = False
        val_kwargs["multi_scale"] = False
        val_ds = CurvePolylineDataset(args.val_dir, **_filter_signature_kwargs(CurvePolylineDataset, val_kwargs))
        val_workers = max(0, args.num_workers // 2)
        val_loader = DataLoader(
            val_ds,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=val_workers,
            pin_memory=True,
            drop_last=False,
            persistent_workers=(val_workers > 0),
            collate_fn=curve_collate_fn,
        )
    return train_loader, val_loader


def load_checkpoint(path: str, model: nn.Module, optimizer, scheduler, scaler, ema: Optional[ModelEMA], device: torch.device):
    ckpt = torch.load(path, map_location=device)
    model.load_state_dict(ckpt.get("model", ckpt), strict=False)
    if "optimizer" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer"])
    if "scheduler" in ckpt:
        scheduler.load_state_dict(ckpt["scheduler"])
    if scaler is not None and ckpt.get("scaler") is not None:
        scaler.load_state_dict(ckpt["scaler"])
    if ema is not None and ckpt.get("ema") is not None:
        ema.load_state_dict(ckpt["ema"])
    return int(ckpt.get("epoch", -1)) + 1, float(ckpt.get("best_val_loss", float("inf")))


def _adapt_init_state_dict(state: Dict[str, Tensor], model: nn.Module) -> Tuple[Dict[str, Tensor], Dict[str, str]]:
    """Keep only checkpoint tensors that can safely initialize this model.

    ``strict=False`` ignores missing/unexpected keys, but it still raises on
    same-name shape mismatches.  Stage transfer intentionally changes
    ``num_queries`` or ``polyline_points``, so adapt tiny positional/query
    tables and skip the rest instead of aborting before encoder/centerline
    weights are loaded.
    """
    model_state = model.state_dict()
    adapted: Dict[str, Tensor] = {}
    skipped: Dict[str, str] = {}

    for key, value in state.items():
        if key not in model_state:
            skipped[key] = "unexpected"
            continue
        target = model_state[key]
        if tuple(value.shape) == tuple(target.shape):
            adapted[key] = value
            continue

        if key == "decoder.point_pos" and value.ndim == 2 and target.ndim == 2 and value.shape[1] == target.shape[1]:
            src = value.detach().float().transpose(0, 1).unsqueeze(0)
            resized = F.interpolate(src, size=int(target.shape[0]), mode="linear", align_corners=True)
            adapted[key] = resized.squeeze(0).transpose(0, 1).to(dtype=target.dtype)
            skipped[key] = f"resized {tuple(value.shape)}->{tuple(target.shape)}"
            continue

        if key in {"decoder.query_base.weight", "decoder.query_init_scorer.1.weight", "decoder.query_init_scorer.1.bias"}:
            new_value = target.detach().clone()
            common = tuple(min(a, b) for a, b in zip(value.shape, target.shape))
            slices = tuple(slice(0, n) for n in common)
            new_value[slices] = value.detach().to(device=new_value.device, dtype=new_value.dtype)[slices]
            adapted[key] = new_value
            skipped[key] = f"partially copied {tuple(value.shape)}->{tuple(target.shape)}"
            continue

        skipped[key] = f"shape mismatch {tuple(value.shape)}->{tuple(target.shape)}"

    return adapted, skipped


def init_model_from_checkpoint(path: str, model: nn.Module, ema: Optional[ModelEMA], device: torch.device, use_ema: bool = True) -> None:
    ckpt = torch.load(path, map_location=device)
    if isinstance(ckpt, dict) and use_ema and isinstance(ckpt.get("ema"), dict):
        state = ckpt["ema"]
        state_name = "ema"
    elif isinstance(ckpt, dict) and isinstance(ckpt.get("model"), dict):
        state = ckpt["model"]
        state_name = "model"
    else:
        state = ckpt
        state_name = "raw"
    state, skipped = _adapt_init_state_dict(state, model)
    missing, unexpected = model.load_state_dict(state, strict=False)
    if ema is not None:
        ema.shadow.load_state_dict(model.state_dict(), strict=False)
    print(
        f"[InitFrom] loaded {state_name} weights from {path} "
        f"(loaded={len(state)}, missing={len(missing)}, unexpected={len(unexpected)}, skipped_or_adapted={len(skipped)})"
    )
    if skipped:
        preview = ", ".join(f"{k}: {v}" for k, v in list(skipped.items())[:8])
        print(f"[InitFrom] skipped/adapted preview: {preview}")


def parse_metric_trackers(spec: str, best_metric: str, best_mode: str) -> Dict[str, Dict[str, float | str]]:
    trackers: Dict[str, Dict[str, float | str]] = {}
    items = [s.strip() for s in str(spec or "").split(",") if s.strip()]
    items.append(f"{best_metric}:{best_mode}")
    for item in items:
        if ":" in item:
            metric, mode = item.split(":", 1)
        else:
            metric, mode = item, "min" if item in {
                "val_loss",
                "centerline_chamfer_px",
                "centerline_mae_px",
                "centerline_rmse_px",
                "centerline_endpoint_mae_px",
                "centerline_endpoint_rmse_px",
                "trajectory_error_px",
            } else "max"
        metric = metric.strip()
        mode = mode.strip().lower()
        if not metric or mode not in {"min", "max"}:
            continue
        init = float("inf") if mode == "min" else -float("inf")
        trackers[metric] = {"mode": mode, "best": init}
    return trackers


def _safe_metric_filename(metric: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in metric)


def _save_metric_improvements(
    metrics: Dict[str, float],
    metric_trackers: Dict[str, Dict[str, float | str]],
    out_dir: Path,
    model: nn.Module,
    optimizer,
    scheduler,
    scaler,
    epoch: int,
    ema: Optional[ModelEMA],
) -> None:
    for metric_name, tracker in metric_trackers.items():
        if metric_name not in metrics:
            continue
        value = float(metrics[metric_name])
        mode = str(tracker["mode"])
        current_best = float(tracker["best"])
        better = value < current_best if mode == "min" else value > current_best
        if better:
            tracker["best"] = value
            safe = _safe_metric_filename(metric_name)
            save_checkpoint(out_dir / f"best_{safe}.pth", model, optimizer, scheduler, scaler, epoch, value, ema)
            print(f"[BestMetric] saved best_{safe}.pth {metric_name}={value:.4f} mode={mode}")


def train(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dense_modes = {"dense", "curve_graph_trace", "dense_graph_trace", "curve_first_graph"}
    if bool(getattr(args, "dense_only", False)) and str(args.eval_extract_mode) not in dense_modes:
        print(
            f"[DenseOnly] overriding eval_extract_mode={args.eval_extract_mode} "
            "to curve_graph_trace because query outputs are disabled."
        )
        args.eval_extract_mode = "curve_graph_trace"
    print(f"[PolyStrokeGraph] device={device} amp={args.amp} stage={args.stage} dense_only={getattr(args, 'dense_only', False)}")
    print(
        "[ImportCheck] evaluate_polystrokegraph="
        f"{getattr(eval_module, '__file__', 'unknown')} "
        f"has_nms_thresh={'nms_thresh' in inspect.signature(evaluate_polystrokegraph_batch).parameters}"
    )
    print(
        f"[Data] train_augment={not args.no_train_augment} "
        f"train_drop_last={not args.keep_last_batch}"
    )

    train_loader, val_loader = build_training_loaders(args)
    model, criterion = build_model_and_criterion(args)
    model = model.to(device)
    criterion = criterion.to(device)
    apply_training_freeze(model, args)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[Model] params={total_params/1e6:.2f}M trainable={trainable_params/1e6:.4f}M ({trainable_params} params)")

    optimizer, scheduler = build_optimizer_scheduler(model, args, len(train_loader))
    amp_enabled = args.amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    ema = ModelEMA(model, decay=args.ema_decay)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    start_epoch = 0
    best_val = float("inf") if args.best_mode == "min" else -float("inf")
    metric_trackers = parse_metric_trackers(args.track_metrics, args.best_metric, args.best_mode)
    if args.resume and Path(args.resume).exists():
        start_epoch, best_val = load_checkpoint(args.resume, model, optimizer, scheduler, scaler, ema, device)
        print(f"[Resume] start_epoch={start_epoch} best_val={best_val:.4f}")
    elif args.init_from and Path(args.init_from).exists():
        init_model_from_checkpoint(args.init_from, model, ema, device, use_ema=args.init_use_ema)
    elif args.init_from:
        print(f"[InitFrom] skipped; checkpoint not found: {args.init_from}")

    if args.eval_only:
        if val_loader is None:
            print("[EvalOnly] skipped; no validation loader was built.")
            return
        metrics = validate(ema.shadow, criterion, val_loader, device, amp_enabled, args)
        msg = " ".join(f"{k}={v:.4f}" for k, v in metrics.items())
        print(f"[Val-EMA] {msg}")
        print("[EvalOnly] done.")
        return

    last_best_epoch = start_epoch - 1
    if args.eval_before_train and val_loader is not None:
        metrics = validate(ema.shadow, criterion, val_loader, device, amp_enabled, args)
        msg = " ".join(f"{k}={v:.4f}" for k, v in metrics.items())
        print(f"[Val-EMA-Init] {msg}")
        metric_value = float(metrics.get(args.best_metric, metrics["val_loss"]))
        is_better = metric_value < best_val if args.best_mode == "min" else metric_value > best_val
        if is_better:
            best_val = metric_value
            last_best_epoch = start_epoch - 1
            save_checkpoint(out_dir / "best.pth", model, optimizer, scheduler, scaler, start_epoch - 1, best_val, ema)
            print(f"[Best] saved best.pth {args.best_metric}={best_val:.4f} at init")
        _save_metric_improvements(
            metrics, metric_trackers, out_dir, model, optimizer, scheduler, scaler, start_epoch - 1, ema
        )

    for epoch in range(start_epoch, args.epochs):
        stop_training = False
        if hasattr(train_loader.dataset, "set_epoch_scale"):
            train_loader.dataset.set_epoch_scale(epoch)
        model.train()
        keep_frozen_modules_eval(model, args)
        t0 = time.time()
        optimizer.zero_grad(set_to_none=True)
        epoch_loss = 0.0
        for step, (images, targets) in enumerate(train_loader):
            targets.pop("legend_patches", None)
            targets.pop("legend_ids", None)
            outputs, losses, _targets_d = forward_step(
                model,
                criterion,
                images,
                targets,
                device,
                amp_enabled,
                estimate_visibility=args.estimate_visibility,
            )
            raw_loss = losses["total"]
            loss = raw_loss / max(1, args.accum_steps)
            scaler.scale(loss).backward()
            if (step + 1) % args.accum_steps == 0 or (step + 1) == len(train_loader):
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                scale_before = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                if (not amp_enabled) or scaler.get_scale() >= scale_before:
                    scheduler.step()
                    ema.update(model)
                optimizer.zero_grad(set_to_none=True)
            epoch_loss += float(raw_loss.detach().cpu())
            if step % args.log_every == 0:
                detail_keys = (
                    "cls", "quality", "count", "score_rank", "instance_sep", "centerline_pull", "ownership", "ownership_skeleton",
                    "query_coverage", "endpoint_coverage", "geom", "endpoint", "endpoint_band", "chamfer", "render_geo",
                    "dense_centerline", "dense_endpoint", "line_edge", "dense_curve", "direction", "visible", "smooth",
                )
                detail = " ".join(f"{k}:{float(losses[k].detach().cpu()):.3f}" for k in detail_keys if k in losses)
                print(f"  E{epoch+1:03d}/{args.epochs} S{step+1:04d}/{len(train_loader)} loss={float(raw_loss.detach().cpu()):.4f} lr={optimizer.param_groups[0]['lr']:.2e} {detail}")
        print(f"[Epoch {epoch+1}] train_loss={epoch_loss/max(1,len(train_loader)):.4f} time={time.time()-t0:.1f}s")

        if val_loader is not None:
            metrics = validate(ema.shadow, criterion, val_loader, device, amp_enabled, args)
            msg = " ".join(f"{k}={v:.4f}" for k, v in metrics.items())
            print(f"[Val-EMA] {msg}")
            metric_value = float(metrics.get(args.best_metric, metrics["val_loss"]))
            is_better = metric_value < best_val if args.best_mode == "min" else metric_value > best_val
            if is_better:
                best_val = metric_value
                last_best_epoch = epoch
                save_checkpoint(out_dir / "best.pth", model, optimizer, scheduler, scaler, epoch, best_val, ema)
                print(f"[Best] saved best.pth {args.best_metric}={best_val:.4f}")
            _save_metric_improvements(metrics, metric_trackers, out_dir, model, optimizer, scheduler, scaler, epoch, ema)

            if args.early_stop_patience > 0 and (epoch - last_best_epoch) >= int(args.early_stop_patience):
                print(
                    f"[EarlyStop] no {args.best_metric} improvement for "
                    f"{epoch - last_best_epoch} epochs; stopping at epoch {epoch+1}."
                )
                stop_training = True

        save_checkpoint(out_dir / "last.pth", model, optimizer, scheduler, scaler, epoch, best_val, ema)
        if (epoch + 1) % args.save_every == 0:
            save_checkpoint(out_dir / f"epoch_{epoch+1:04d}.pth", model, optimizer, scheduler, scaler, epoch, best_val, ema)
        if stop_training:
            break

    print(f"Training done. best_{args.best_metric}={best_val:.4f}. ckpt={out_dir/'best.pth'}")


if __name__ == "__main__":
    train(parse_args())

"""Target enrichment utilities for PolyStrokeGraph-Net v2.

Adds v2 supervision on top of ``polystrokegraph_targets.py``:
  - gt_visibility_state: 0 visible, 1 gap, 2 occluded, 3 uncertain/ignore.
  - gt_visibility_conf: confidence for weak visibility pseudo labels.
  - gt_junction_curve: per-junction curve membership matrix.
  - gt_junction_tangent: local tangent of each curve at each junction.

These targets are derived from existing polyline annotations; no extra manual
labels are required.
"""
from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor

from polystrokegraph_targets import (
    build_junction_targets,
    enrich_targets_for_polystrokegraph,
    normalize_polylines_xy,
    polyline_tangents,
    monotonic_mode_labels,
)


def _resample_scalar(seq: Tensor, num_points: int, mode: str = "linear") -> Tensor:
    if seq.shape[-1] == num_points:
        return seq
    flat = seq.reshape(-1, 1, seq.shape[-1]).float()
    if mode == "nearest":
        out = F.interpolate(flat, size=num_points, mode="nearest").squeeze(1)
    else:
        out = F.interpolate(flat, size=num_points, mode="linear", align_corners=True).squeeze(1)
    return out.reshape(*seq.shape[:-1], num_points)


def visibility_to_states(
    visibility: Tensor,
    valid: Tensor,
    visible_thr: float = 0.55,
    gap_thr: float = 0.25,
) -> Tuple[Tensor, Tensor]:
    """Convert weak point-wise visibility to 4-state labels and confidence."""
    vis = visibility.float().clamp(0.0, 1.0)
    states = torch.full(vis.shape, 3, dtype=torch.long, device=vis.device)
    states = torch.where(vis >= visible_thr, torch.zeros_like(states), states)
    states = torch.where(vis <= gap_thr, torch.ones_like(states), states)
    conf = torch.ones_like(vis)
    conf = torch.where(states == 3, conf.new_full(conf.shape, 0.25), conf)
    conf = conf * valid.float().unsqueeze(-1)
    return states, conf


def _curve_distance_to_points(polys: Tensor, points: Tensor) -> Tuple[Tensor, Tensor]:
    """Approximate distance from each curve to each junction point.

    polys:  (N,K,2), normalized.
    points: (M,2), normalized.
    Returns:
      dists: (M,N) min sampled-point distance.
      idx:   (M,N) nearest sampled-point index.
    """
    if polys.numel() == 0 or points.numel() == 0:
        return polys.new_zeros((points.shape[0], polys.shape[0])), torch.zeros((points.shape[0], polys.shape[0]), dtype=torch.long, device=polys.device)
    n, k = polys.shape[:2]
    d = torch.cdist(points.unsqueeze(0), polys.reshape(1, n * k, 2)).squeeze(0)
    d = d.view(points.shape[0], n, k)
    vals, idx = d.min(dim=-1)
    return vals, idx


def build_junction_membership_targets(
    polylines_norm: Tensor,
    valid: Tensor,
    junction_points: Tensor,
    junction_valid: Tensor,
    distance_thr: float = 0.012,
) -> Tuple[Tensor, Tensor]:
    """Build per-junction curve membership and tangent targets."""
    b, n, _k, _ = polylines_norm.shape
    m = junction_points.shape[1]
    device = polylines_norm.device
    membership = torch.zeros((b, m, n), dtype=polylines_norm.dtype, device=device)
    tangents_out = torch.zeros((b, m, n, 2), dtype=polylines_norm.dtype, device=device)
    tangents = polyline_tangents(polylines_norm)

    for bi in range(b):
        curve_keep = valid[bi].float() > 0.5
        j_keep = junction_valid[bi].float() > 0.5
        if not bool(curve_keep.any()) or not bool(j_keep.any()):
            continue
        polys = polylines_norm[bi, curve_keep]
        jpts = junction_points[bi, j_keep]
        dist, idx = _curve_distance_to_points(polys, jpts)
        curve_ids = torch.where(curve_keep)[0]
        junction_ids = torch.where(j_keep)[0]
        for local_j, global_j in enumerate(junction_ids):
            near = dist[local_j] <= distance_thr
            if int(near.float().sum().item()) < 2 and dist.shape[1] > 0:
                top = torch.argsort(dist[local_j])[: min(2, dist.shape[1])]
                near[top] = True
            for local_c in torch.where(near)[0]:
                global_c = curve_ids[local_c]
                sample_idx = idx[local_j, local_c].clamp(0, polylines_norm.shape[2] - 1)
                membership[bi, global_j, global_c] = 1.0
                tangents_out[bi, global_j, global_c] = tangents[bi, global_c, sample_idx]
    return membership, tangents_out


@torch.no_grad()
def enrich_targets_for_polystrokegraph_v2(
    images: Tensor,
    targets: Dict[str, Tensor],
    max_junctions: int = 32,
    estimate_visibility: bool = True,
    num_points: int | None = None,
) -> Dict[str, Tensor]:
    """Add v2 targets to a batch target dict.

    ``num_points`` is accepted for API compatibility with the v2 trainer.  The
    criterion still performs final resampling to the model output length, so this
    function only resamples weak 1D labels when explicitly requested.
    """
    out = enrich_targets_for_polystrokegraph(
        images,
        targets,
        max_junctions=max_junctions,
        estimate_visibility=estimate_visibility,
    )
    if "gt_polylines" not in out:
        return out

    h, w = images.shape[-2:]
    valid = out.get("gt_polyline_valid", out.get("instance_valid"))
    if valid is None:
        valid = (out["gt_polylines"].abs().sum(dim=(2, 3)) > 0).float()
    valid = valid.to(images.device).float()
    out["gt_polyline_valid"] = valid

    poly_norm = out.get("gt_polylines_norm")
    if poly_norm is None:
        poly_norm = normalize_polylines_xy(out["gt_polylines"].to(images.device).float(), h, w)
        out["gt_polylines_norm"] = poly_norm
    else:
        poly_norm = poly_norm.to(images.device).float()
        out["gt_polylines_norm"] = poly_norm

    out["gt_tangents"] = polyline_tangents(poly_norm)
    out["gt_mode_labels"] = monotonic_mode_labels(poly_norm, valid)

    # Rebuild junctions using the current v2 max_junctions, then add membership.
    if "gt_pair_rel" not in out or "gt_junction_points" not in out or "gt_junction_valid" not in out:
        pair_rel, jpts, jvalid = build_junction_targets(poly_norm, valid, max_junctions=max_junctions)
        out["gt_pair_rel"] = pair_rel
        out["gt_junction_points"] = jpts
        out["gt_junction_valid"] = jvalid
    else:
        out["gt_pair_rel"] = out["gt_pair_rel"].to(images.device)
        out["gt_junction_points"] = out["gt_junction_points"].to(images.device).float()
        out["gt_junction_valid"] = out["gt_junction_valid"].to(images.device).float()

    membership, jtangent = build_junction_membership_targets(
        poly_norm,
        valid,
        out["gt_junction_points"],
        out["gt_junction_valid"],
    )
    out["gt_junction_curve"] = membership
    out["gt_junction_tangent"] = jtangent

    # Visibility states.  Synthetic generators may provide exact labels; keep
    # them when present.  Real data uses weak pseudo labels with confidence.
    vis = out.get("gt_visibility")
    if vis is None:
        vis = torch.ones(poly_norm.shape[:3], dtype=poly_norm.dtype, device=poly_norm.device) * valid.unsqueeze(-1)
        out["gt_visibility"] = vis
    else:
        vis = vis.to(images.device).float()
        out["gt_visibility"] = vis

    if "gt_visibility_state" not in out and "gt_stroke_state" not in out:
        states, conf = visibility_to_states(vis, valid)
        out["gt_visibility_state"] = states
        out["gt_visibility_conf"] = out.get("gt_visibility_conf", conf)
    else:
        key = "gt_stroke_state" if "gt_stroke_state" in out else "gt_visibility_state"
        out["gt_visibility_state"] = out[key].to(images.device).long()
        if "gt_visibility_conf" not in out:
            out["gt_visibility_conf"] = valid.unsqueeze(-1).expand_as(vis).float()

    out["gt_visibility_conf"] = out["gt_visibility_conf"].to(images.device).float()

    if num_points is not None and int(num_points) > 0:
        # Only resample 1D auxiliary labels here.  Geometry resampling remains in
        # the criterion to keep matching consistent with model outputs.
        if out["gt_visibility"].shape[-1] != int(num_points):
            out["gt_visibility"] = _resample_scalar(out["gt_visibility"], int(num_points), mode="linear")
            out["gt_visibility_conf"] = _resample_scalar(out["gt_visibility_conf"], int(num_points), mode="linear")
            out["gt_visibility_state"] = _resample_scalar(out["gt_visibility_state"].float(), int(num_points), mode="nearest").long()
    return out

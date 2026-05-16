"""Shared target utilities for PolyStrokeGraph models.

This base file is required by ``polystrokegraph_targets_v2.py`` and
``polystrokegraph_net_v2.py``.  It converts the batch emitted by ``dataset.py``
into normalized polyline, tangent, visibility, and weak junction targets.

The v2-specific file adds stroke-state labels and junction-curve membership on
top of these shared targets.
"""
from __future__ import annotations

import math
from typing import Dict, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor


# ---------------------------------------------------------------------------
# Low-level geometry helpers
# ---------------------------------------------------------------------------


def normalize_polylines_xy(polylines: Tensor, height: int, width: int) -> Tensor:
    """Convert xy polylines to normalized [0, 1] coordinates.

    ``dataset.py`` emits resized pixel coordinates.  Some synthetic utilities may
    already emit normalized coordinates; this function detects that case and
    avoids dividing twice.
    """
    pts = polylines.float().clone()
    if pts.numel() == 0:
        return pts
    max_val = float(pts.detach().amax().cpu())
    min_val = float(pts.detach().amin().cpu())
    if max_val <= 1.5 and min_val >= -0.5:
        return pts.clamp(0.0, 1.0)
    pts[..., 0] = pts[..., 0] / max(float(width - 1), 1.0)
    pts[..., 1] = pts[..., 1] / max(float(height - 1), 1.0)
    return pts.clamp(0.0, 1.0)


def polyline_tangents(polylines: Tensor, eps: float = 1e-6) -> Tensor:
    """Central-difference unit tangents for (..., K, 2) polylines."""
    pts = polylines.float()
    if pts.shape[-2] < 2:
        return torch.zeros_like(pts)
    tan = torch.zeros_like(pts)
    tan[..., 0, :] = pts[..., 1, :] - pts[..., 0, :]
    tan[..., -1, :] = pts[..., -1, :] - pts[..., -2, :]
    if pts.shape[-2] > 2:
        tan[..., 1:-1, :] = pts[..., 2:, :] - pts[..., :-2, :]
    return F.normalize(tan, dim=-1, eps=eps)


def monotonic_mode_labels(polylines_norm: Tensor, valid: Tensor, threshold: float = 0.90) -> Tensor:
    """Return 0 for x-monotonic chart curves and 1 for freeform curves.

    The label is intentionally conservative: it only activates the monotonic
    branch when the curve is mostly ordered along x.  Both increasing and
    decreasing traces are accepted because the loss handles reverse point order.
    """
    if polylines_norm.numel() == 0:
        return torch.zeros(polylines_norm.shape[:2], dtype=torch.long, device=polylines_norm.device)
    dx = polylines_norm[..., 1:, 0] - polylines_norm[..., :-1, 0]
    frac_pos = (dx >= -1e-4).float().mean(dim=-1)
    frac_neg = (dx <= 1e-4).float().mean(dim=-1)
    mono = torch.maximum(frac_pos, frac_neg) >= float(threshold)
    labels = torch.where(mono, torch.zeros_like(frac_pos, dtype=torch.long), torch.ones_like(frac_pos, dtype=torch.long))
    return torch.where(valid.float() > 0.5, labels, torch.zeros_like(labels))


def _cross2(a: Tensor, b: Tensor) -> Tensor:
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def _safe_div(num: Tensor, den: Tensor, eps: float = 1e-7) -> Tensor:
    den_safe = torch.where(den >= 0, den.clamp_min(eps), den.clamp_max(-eps))
    return num / den_safe


def _segment_intersections_vectorized(
    a: Tensor,
    b: Tensor,
    eps: float = 1e-7,
    max_points: int = 16,
) -> Tensor:
    """Return normalized intersection points between two polylines."""
    if a.shape[0] < 2 or b.shape[0] < 2:
        return a.new_zeros((0, 2))
    p = a[:-1]
    r = a[1:] - a[:-1]
    q = b[:-1]
    s = b[1:] - b[:-1]

    p_b = p[:, None, :]
    r_b = r[:, None, :]
    q_b = q[None, :, :]
    s_b = s[None, :, :]
    qmp = q_b - p_b
    denom = _cross2(r_b, s_b)
    non_parallel = denom.abs() > eps
    t = _safe_div(_cross2(qmp, s_b), denom, eps=eps)
    u = _safe_div(_cross2(qmp, r_b), denom, eps=eps)
    hit = non_parallel & (t >= -1e-4) & (t <= 1.0 + 1e-4) & (u >= -1e-4) & (u <= 1.0 + 1e-4)
    if not bool(hit.any()):
        return a.new_zeros((0, 2))

    pts = p_b + t[..., None] * r_b
    pts = pts[hit].clamp(0.0, 1.0)
    if pts.shape[0] <= 1:
        return pts[:max_points]

    kept = []
    for point in pts:
        if len(kept) >= max_points:
            break
        if not kept:
            kept.append(point)
            continue
        prev = torch.stack(kept, dim=0)
        if float(torch.cdist(point.view(1, 2), prev).min()) > 2e-3:
            kept.append(point)
    return torch.stack(kept, dim=0) if kept else a.new_zeros((0, 2))


# ---------------------------------------------------------------------------
# Visibility pseudo target
# ---------------------------------------------------------------------------


def _scharr_magnitude(images: Tensor) -> Tensor:
    """Scharr gradient magnitude with local max pooling, shape (B,1,H,W)."""
    r, g, b = images[:, 0:1], images[:, 1:2], images[:, 2:3]
    gray = 0.2989 * r + 0.5870 * g + 0.1140 * b
    kx = torch.tensor(
        [[-3.0, 0.0, 3.0], [-10.0, 0.0, 10.0], [-3.0, 0.0, 3.0]],
        dtype=images.dtype,
        device=images.device,
    ).view(1, 1, 3, 3)
    ky = torch.tensor(
        [[-3.0, -10.0, -3.0], [0.0, 0.0, 0.0], [3.0, 10.0, 3.0]],
        dtype=images.dtype,
        device=images.device,
    ).view(1, 1, 3, 3)
    gx = F.conv2d(gray, kx, padding=1)
    gy = F.conv2d(gray, ky, padding=1)
    mag = torch.sqrt(gx.square() + gy.square() + 1e-8)
    return F.max_pool2d(mag, kernel_size=5, stride=1, padding=2)


@torch.no_grad()
def estimate_visibility_from_image(
    images: Tensor,
    polylines: Tensor,
    valid: Tensor,
    min_visible_fraction: float = 0.10,
) -> Tensor:
    """Estimate weak point-wise visible-stroke labels from image edge evidence."""
    b, _c, h, w = images.shape
    if polylines.numel() == 0:
        return torch.zeros(polylines.shape[:3], device=images.device, dtype=images.dtype)
    poly_norm = normalize_polylines_xy(polylines, h, w)
    grid = poly_norm.mul(2.0).sub(1.0).view(b, -1, 1, 2)
    mag = _scharr_magnitude(images.float())
    sampled = F.grid_sample(mag, grid, mode="bilinear", padding_mode="zeros", align_corners=True)
    sampled = sampled.view(b, polylines.shape[1], polylines.shape[2])

    vals = sampled.detach()
    max_v = vals.amax(dim=-1, keepdim=True).clamp_min(1e-6)
    mean_v = vals.mean(dim=-1, keepdim=True)
    thresh = torch.maximum(0.30 * max_v, 1.25 * mean_v)
    visibility = (vals >= thresh).float()

    frac = visibility.mean(dim=-1, keepdim=True)
    visibility = torch.where(frac < float(min_visible_fraction), torch.ones_like(visibility), visibility)
    return visibility * (valid.float() > 0.5).unsqueeze(-1)


# ---------------------------------------------------------------------------
# Junction graph targets
# ---------------------------------------------------------------------------


@torch.no_grad()
def build_junction_targets(
    polylines_norm: Tensor,
    valid: Tensor,
    max_junctions: int = 32,
    max_segments_per_curve: int = 96,
) -> Tuple[Tensor, Tensor, Tensor]:
    """Build curve-pair crossing relations and junction point targets."""
    b, n, k, _ = polylines_norm.shape
    device = polylines_norm.device
    pair_rel = torch.zeros(b, n, n, dtype=torch.long, device=device)
    junction_points = torch.zeros(b, max_junctions, 2, dtype=polylines_norm.dtype, device=device)
    junction_valid = torch.zeros(b, max_junctions, dtype=polylines_norm.dtype, device=device)

    step = max(1, math.ceil(max(k - 1, 1) / max_segments_per_curve))
    for bi in range(b):
        valid_idx = torch.where(valid[bi].float() > 0.5)[0]
        collected = []
        for ii in range(int(valid_idx.numel())):
            i = int(valid_idx[ii])
            a = polylines_norm[bi, i]
            if step > 1:
                a = a[::step]
                if not torch.allclose(a[-1], polylines_norm[bi, i, -1]):
                    a = torch.cat([a, polylines_norm[bi, i, -1:].clone()], dim=0)
            for jj in range(ii + 1, int(valid_idx.numel())):
                j = int(valid_idx[jj])
                bp = polylines_norm[bi, j]
                if step > 1:
                    bp = bp[::step]
                    if not torch.allclose(bp[-1], polylines_norm[bi, j, -1]):
                        bp = torch.cat([bp, polylines_norm[bi, j, -1:].clone()], dim=0)
                pts = _segment_intersections_vectorized(a, bp, max_points=4)
                if pts.numel() == 0:
                    continue
                pair_rel[bi, i, j] = 1
                pair_rel[bi, j, i] = 1
                for p in pts:
                    if len(collected) >= max_junctions:
                        break
                    if not collected:
                        collected.append(p)
                    else:
                        prev = torch.stack(collected, dim=0)
                        if float(torch.cdist(p.view(1, 2), prev).min()) > 2e-3:
                            collected.append(p)
                if len(collected) >= max_junctions:
                    break
            if len(collected) >= max_junctions:
                break
        if collected:
            pts_cat = torch.stack(collected[:max_junctions], dim=0)
            m = pts_cat.shape[0]
            junction_points[bi, :m] = pts_cat
            junction_valid[bi, :m] = 1.0
    return pair_rel, junction_points, junction_valid


# ---------------------------------------------------------------------------
# Public batch enrichment entry
# ---------------------------------------------------------------------------


@torch.no_grad()
def enrich_targets_for_polystrokegraph(
    images: Tensor,
    targets: Dict[str, Tensor],
    max_junctions: int = 32,
    estimate_visibility: bool = True,
) -> Dict[str, Tensor]:
    """Add base PolyStrokeGraph trajectory targets to a batch target dict."""
    out = dict(targets)
    if "gt_polylines" not in out:
        return out

    h, w = images.shape[-2:]
    valid = out.get("gt_polyline_valid", out.get("instance_valid"))
    if valid is None:
        valid = (out["gt_polylines"].abs().sum(dim=(2, 3)) > 0).float()
    valid = valid.to(images.device).float()

    polylines = out["gt_polylines"].to(images.device).float()
    poly_norm = normalize_polylines_xy(polylines, h, w)

    out["gt_polyline_valid"] = valid
    out.setdefault("gt_polylines_norm", poly_norm)
    out.setdefault("gt_tangents", polyline_tangents(poly_norm))
    out.setdefault("gt_mode_labels", monotonic_mode_labels(poly_norm, valid))

    if "gt_visibility" not in out:
        if estimate_visibility:
            out["gt_visibility"] = estimate_visibility_from_image(images, polylines, valid)
        else:
            out["gt_visibility"] = torch.ones(poly_norm.shape[:3], dtype=poly_norm.dtype, device=poly_norm.device) * valid.unsqueeze(-1)
    else:
        out["gt_visibility"] = out["gt_visibility"].to(images.device).float()

    if "gt_pair_rel" not in out or "gt_junction_points" not in out or "gt_junction_valid" not in out:
        pair_rel, jpts, jvalid = build_junction_targets(poly_norm, valid, max_junctions=max_junctions)
        out.setdefault("gt_pair_rel", pair_rel)
        out.setdefault("gt_junction_points", jpts)
        out.setdefault("gt_junction_valid", jvalid)
    return out

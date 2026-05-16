"""Centerline-first validation for PolyStrokeGraph-Net v2.

This evaluator does not use the old query-mask postprocessor.  It extracts
predicted ordered polylines directly, rasterizes them only for metrics, and
keeps validation aligned with the final task: curve trajectory extraction.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from evaluate import (
    aggregate_metrics,
    compute_centerline_extraction_metrics,
    compute_centerline_instance_metrics,
    compute_cldice,
    compute_connectivity_metrics,
    compute_count_metrics,
    compute_tolerant_centerline_metrics,
)


def _ensure_channel_first(mask: Tensor) -> Tensor:
    if mask.dim() == 3:
        return mask.unsqueeze(1)
    return mask


def _targets_to_gt_mask_list(targets: Dict[str, Tensor], device: torch.device) -> List[Tensor]:
    if "instance_masks" in targets:
        masks_b = targets["instance_masks"].to(device) > 0.5
        valid = targets.get("instance_valid", targets.get("gt_polyline_valid"))
        if valid is None:
            valid_b = masks_b.flatten(2).sum(dim=-1) > 0
        else:
            valid_b = valid.to(device) > 0.5
        return [masks_b[b, valid_b[b]] for b in range(masks_b.shape[0])]

    ids = targets["instance_ids"].to(device).long()
    out: List[Tensor] = []
    for b in range(ids.shape[0]):
        uids = torch.unique(ids[b])
        uids = uids[uids > 0]
        if uids.numel() > 0:
            out.append(torch.stack([(ids[b] == uid) for uid in uids], dim=0))
        else:
            h, w = ids.shape[-2:]
            out.append(torch.zeros(0, h, w, dtype=torch.bool, device=device))
    return out


def _targets_to_gt_polyline_list(targets: Dict[str, Tensor]) -> Optional[List[np.ndarray]]:
    if "gt_polylines" not in targets:
        return None
    polylines = targets["gt_polylines"].detach().cpu().float()
    valid = targets.get("gt_polyline_valid", targets.get("instance_valid"))
    if valid is None:
        valid = polylines.abs().sum(dim=(2, 3)) > 0
    else:
        valid = valid.detach().cpu() > 0.5
    return [polylines[b, valid[b]].numpy().astype(np.float32) for b in range(polylines.shape[0])]


def _rasterize_one_polyline(polyline: Tensor, height: int, width: int, thickness: int = 2) -> Tensor:
    pts = polyline.detach().float().clamp(0.0, 1.0).cpu().numpy()
    canvas = np.zeros((height, width), dtype=np.uint8)
    if pts.ndim != 2 or pts.shape[0] < 1:
        return torch.zeros(height, width, dtype=torch.bool, device=polyline.device)
    pts[:, 0] *= max(width - 1, 1)
    pts[:, 1] *= max(height - 1, 1)
    pts_i = np.rint(pts).astype(np.int32)
    if pts_i.shape[0] >= 2:
        cv2.polylines(canvas, [pts_i], False, 1, thickness=max(1, int(thickness)), lineType=cv2.LINE_AA)
    else:
        x, y = int(np.clip(pts_i[0, 0], 0, width - 1)), int(np.clip(pts_i[0, 1], 0, height - 1))
        canvas[y, x] = 1
    return torch.from_numpy(canvas > 0).to(polyline.device)


def _polyline_distance(a: Tensor, b: Tensor) -> Tensor:
    """Symmetric normalized distance between two resampled polylines."""
    direct = (a - b).abs().mean()
    rev = (a - b.flip(0)).abs().mean()
    pointwise = torch.minimum(direct, rev)
    # Chamfer catches duplicated curves with slightly shifted sampling or
    # endpoint order.  Use L1 so the threshold remains interpretable in
    # normalized image coordinates.
    dmat = torch.cdist(a.float().unsqueeze(0), b.float().unsqueeze(0), p=1).squeeze(0)
    chamfer = 0.5 * (dmat.min(dim=1).values.mean() + dmat.min(dim=0).values.mean())
    return torch.minimum(pointwise, chamfer.to(dtype=pointwise.dtype, device=pointwise.device))


def _polyline_duplicate(
    new_poly: Tensor,
    kept: List[Tensor],
    thresh: float = 0.030,
    use_overlap: bool = False,
) -> bool:
    if not kept:
        return False
    thresh = float(thresh)
    close_tol = max(0.006, 0.45 * thresh)
    for poly in kept:
        dist = _polyline_distance(poly, new_poly)
        if bool(dist < thresh):
            return True
        if not use_overlap:
            continue

        # Duplicate query curves often differ at noisy endpoints or on a short
        # partial segment, so a pure mean distance can keep many copies.  Use a
        # mutual-overlap test as a second pass while requiring substantial
        # pointwise agreement; this avoids merging truly parallel nearby curves.
        dmat = torch.cdist(poly.float(), new_poly.float(), p=2)
        a_close = (dmat.min(dim=1).values < close_tol).float().mean()
        b_close = (dmat.min(dim=0).values < close_tol).float().mean()
        overlap = torch.minimum(a_close, b_close)
        if bool(overlap > 0.72 and dist < 1.35 * thresh):
            return True
    return False


def _polyline_centerline_scores(outputs: Dict[str, Tensor], polylines: Tensor) -> Optional[Tensor]:
    """Score each query by sampling dense centerline probability along it."""
    if "centerline_logits" not in outputs:
        return None
    center = torch.sigmoid(outputs["centerline_logits"]).float()
    if center.dim() != 4 or polylines.dim() != 4:
        return None
    b, q, k, _ = polylines.shape
    grid = polylines.detach().float().clamp(0.0, 1.0) * 2.0 - 1.0
    grid = grid.reshape(b, q * k, 1, 2)
    sampled = F.grid_sample(center, grid, mode="bilinear", padding_mode="zeros", align_corners=True)
    sampled = sampled[:, 0, :, 0].reshape(b, q, k)
    # A trimmed mean is less sensitive to endpoints and tiny annotation gaps.
    if k >= 8:
        sorted_vals = sampled.sort(dim=-1).values
        lo = max(1, int(0.10 * k))
        hi = max(lo + 1, int(0.90 * k))
        sampled = sorted_vals[..., lo:hi]
    return sampled.mean(dim=-1).clamp(0.0, 1.0).to(dtype=polylines.dtype)


def _resample_polyline_exact(points_xy: np.ndarray, num_points: int) -> np.ndarray:
    pts = np.asarray(points_xy, dtype=np.float32)
    if pts.ndim != 2 or pts.shape[0] == 0:
        return np.zeros((int(num_points), 2), dtype=np.float32)
    if pts.shape[0] == 1:
        return np.repeat(pts[:1], int(num_points), axis=0).astype(np.float32)
    seg = np.linalg.norm(pts[1:] - pts[:-1], axis=1)
    arc = np.concatenate([[0.0], np.cumsum(seg)]).astype(np.float32)
    total = float(arc[-1])
    if total <= 1e-6:
        return np.repeat(pts[:1], int(num_points), axis=0).astype(np.float32)
    sample = np.linspace(0.0, total, int(num_points), dtype=np.float32)
    x = np.interp(sample, arc, pts[:, 0])
    y = np.interp(sample, arc, pts[:, 1])
    return np.stack([x, y], axis=1).astype(np.float32)


@torch.no_grad()
def extract_dense_centerline_predictions(
    outputs: Dict[str, Tensor],
    centerline_thresh: float = 0.35,
    top_k: int = 16,
    min_component_pixels: int = 12,
    polyline_points: int = 128,
    thickness: int = 2,
) -> Tuple[Tensor, List[Tensor], List[Tensor], List[Tensor]]:
    """Trace predicted dense centerline components into ordered polylines.

    This is the primary extraction path for the current annotation schema.  It
    avoids forcing final coordinates through query proposals before the dense
    curve geometry has been learned.
    """
    if "centerline_logits" not in outputs:
        return extract_polystroke_predictions(outputs, score_thresh=centerline_thresh, top_k=top_k, thickness=thickness)

    from curve_coordinates import mask_to_polyline

    center_prob = torch.sigmoid(outputs["centerline_logits"]).float()
    # Use the centerline head directly for tracing.  The wider curve-mask head
    # is supervised as auxiliary context, but early in training it can cover a
    # large foreground area and would amplify false positives if used as a gate.
    prob = center_prob

    bsz, _c, height, width = prob.shape
    merged: List[Tensor] = []
    masks_list: List[Tensor] = []
    scores_list: List[Tensor] = []
    poly_list: List[Tensor] = []
    kernel = np.ones((3, 3), dtype=np.uint8)

    for b in range(bsz):
        prob_np = prob[b, 0].detach().cpu().numpy().astype(np.float32)
        comps: List[Tuple[float, np.ndarray, np.ndarray]] = []
        thresholds = [
            float(centerline_thresh),
            max(0.05, float(centerline_thresh) * 0.85),
            max(0.05, float(centerline_thresh) * 0.70),
            0.20,
        ]
        seen_thresholds = []
        for thr in thresholds:
            if any(abs(thr - old) < 1e-6 for old in seen_thresholds):
                continue
            seen_thresholds.append(thr)
            binary = (prob_np >= thr).astype(np.uint8)
            if binary.any():
                binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
            num_labels, labels, stats, _cent = cv2.connectedComponentsWithStats(binary, connectivity=8)

            comps = []
            for idx in range(1, num_labels):
                area = int(stats[idx, cv2.CC_STAT_AREA])
                if area < int(min_component_pixels):
                    continue
                comp = labels == idx
                pts_xy = mask_to_polyline(torch.from_numpy(comp.astype(np.float32)), simplify_epsilon=0.5, max_points=max(256, int(polyline_points)))
                if pts_xy.ndim != 2 or pts_xy.shape[0] < 2:
                    continue
                mean_score = float(prob_np[comp].mean())
                length_bonus = min(1.0, float(pts_xy.shape[0]) / 128.0)
                score = 0.75 * mean_score + 0.25 * length_bonus
                comps.append((score, comp, pts_xy))
            if comps:
                break

        comps.sort(key=lambda x: x[0], reverse=True)
        comps = comps[: int(top_k)]

        kept_masks: List[Tensor] = []
        kept_scores: List[Tensor] = []
        kept_polys: List[Tensor] = []
        for score, comp, pts_xy in comps:
            pts_xy = _resample_polyline_exact(pts_xy, int(polyline_points))
            pts_norm = pts_xy.copy()
            pts_norm[:, 0] /= max(float(width - 1), 1.0)
            pts_norm[:, 1] /= max(float(height - 1), 1.0)
            poly = torch.from_numpy(np.clip(pts_norm, 0.0, 1.0)).to(device=prob.device, dtype=prob.dtype)
            if _polyline_duplicate(poly, kept_polys, thresh=0.010):
                continue
            kept_polys.append(poly)
            kept_masks.append(torch.from_numpy(comp).to(device=prob.device, dtype=torch.bool))
            kept_scores.append(torch.tensor(score, device=prob.device, dtype=prob.dtype))

        if kept_masks:
            masks = torch.stack(kept_masks, dim=0)
            sc = torch.stack(kept_scores, dim=0)
            polys = torch.stack(kept_polys, dim=0)
            merge = masks.any(dim=0, keepdim=True).float()
        else:
            masks = torch.zeros(0, height, width, dtype=torch.bool, device=prob.device)
            sc = torch.zeros(0, dtype=prob.dtype, device=prob.device)
            polys = torch.zeros(0, int(polyline_points), 2, dtype=prob.dtype, device=prob.device)
            merge = torch.zeros(1, height, width, dtype=prob.dtype, device=prob.device)

        masks_list.append(masks)
        scores_list.append(sc)
        poly_list.append(polys)
        merged.append(merge)

    return torch.stack(merged, dim=0), masks_list, scores_list, poly_list


@torch.no_grad()
def extract_polystroke_predictions(
    outputs: Dict[str, Tensor],
    score_thresh: float = 0.04,
    top_k: int = 5,
    quality_power: float = 0.0,
    nms_thresh: float = 0.030,
    centerline_score_power: float = 0.0,
    overlap_nms: bool = False,
    dynamic_top_k: bool = False,
    dynamic_top_k_margin: int = 0,
    dynamic_top_k_mode: str = "expected",
    thickness: int = 2,
) -> Tuple[Tensor, List[Tensor], List[Tensor], List[Tensor]]:
    """Extract ordered polylines and rasterized centerline masks from v2 outputs."""
    logits = outputs["pred_logits"]
    scores = logits.softmax(dim=-1)[..., 1]
    if "pred_quality" in outputs:
        scores = scores * torch.sigmoid(outputs["pred_quality"]).pow(float(quality_power))
    polylines = outputs["pred_polylines"]
    count_pred: Optional[Tensor] = None
    if bool(dynamic_top_k) and "pred_count_logits" in outputs:
        count_prob = outputs["pred_count_logits"].softmax(dim=-1)
        classes = torch.arange(count_prob.shape[-1], device=count_prob.device, dtype=count_prob.dtype)
        expected = (count_prob * classes.view(1, -1)).sum(dim=-1)
        argmax_count = count_prob.argmax(dim=-1).to(expected.dtype)
        mode = str(dynamic_top_k_mode or "expected").lower()
        if mode in {"argmax", "cls"}:
            count_pred = argmax_count
        elif mode in {"argmax_plus1", "argmax+1"}:
            count_pred = argmax_count + 1.0
        elif mode in {"floor", "expected_floor", "floor_expected"}:
            count_pred = torch.floor(expected)
        elif mode in {"blend", "soft", "soft_count"}:
            count_pred = torch.round(0.65 * expected + 0.35 * argmax_count)
        elif mode in {"ceil", "expected_ceil", "ceil_expected"}:
            count_pred = torch.ceil(expected)
        elif mode in {"hybrid", "max"}:
            count_pred = torch.maximum(torch.round(expected), argmax_count)
        else:
            # Expected count was much closer to the validation-set curve count
            # than argmax in the score-count probe; use it as the default.
            count_pred = torch.round(expected)
    line_scores = _polyline_centerline_scores(outputs, polylines)
    if line_scores is not None and float(centerline_score_power) != 0.0:
        # Centerline agreement is a weak re-ranking hint, not a hard gate.  The
        # dense head is usually well calibrated, but predicted query polylines
        # can be slightly off-center; a harsh multiplier suppresses every query.
        line_factor = (0.75 + 0.25 * line_scores).pow(float(centerline_score_power))
        scores = scores * line_factor

    if "pred_masks" in outputs:
        height, width = outputs["pred_masks"].shape[-2:]
    elif "centerline_logits" in outputs:
        height, width = outputs["centerline_logits"].shape[-2:]
    else:
        raise KeyError("Need pred_masks or centerline_logits to infer output size.")

    merged: List[Tensor] = []
    masks_list: List[Tensor] = []
    scores_list: List[Tensor] = []
    poly_list: List[Tensor] = []

    for b in range(scores.shape[0]):
        this_top_k = int(top_k) if int(top_k) > 0 else scores.shape[1]
        if count_pred is not None:
            this_top_k = int(count_pred[b].item()) + int(dynamic_top_k_margin)
            this_top_k = min(max(this_top_k, 1), int(top_k) if int(top_k) > 0 else scores.shape[1])
        order = torch.argsort(scores[b], descending=True)[: this_top_k]
        kept_masks: List[Tensor] = []
        kept_scores: List[Tensor] = []
        kept_polys: List[Tensor] = []
        for q in order:
            s = scores[b, q]
            if float(s) < float(score_thresh):
                continue
            poly = polylines[b, q].clamp(0.0, 1.0)
            if _polyline_duplicate(poly, kept_polys, thresh=float(nms_thresh), use_overlap=bool(overlap_nms)):
                continue
            mask = _rasterize_one_polyline(poly, height, width, thickness=thickness)
            if int(mask.sum()) < 4:
                continue
            kept_masks.append(mask)
            kept_scores.append(s)
            kept_polys.append(poly)

        if kept_masks:
            masks = torch.stack(kept_masks, dim=0)
            sc = torch.stack(kept_scores, dim=0)
            polys = torch.stack(kept_polys, dim=0)
            merge = masks.any(dim=0, keepdim=True).float()
        else:
            masks = torch.zeros(0, height, width, dtype=torch.bool, device=polylines.device)
            sc = torch.zeros(0, dtype=scores.dtype, device=scores.device)
            polys = torch.zeros(0, polylines.shape[2], 2, dtype=polylines.dtype, device=polylines.device)
            merge = torch.zeros(1, height, width, dtype=polylines.dtype, device=polylines.device)

        masks_list.append(masks)
        scores_list.append(sc)
        poly_list.append(polys)
        merged.append(merge)

    return torch.stack(merged, dim=0), masks_list, scores_list, poly_list


def _selected_query_indices(
    outputs: Dict[str, Tensor],
    score_thresh: float,
    top_k: int,
    quality_power: float,
    dynamic_top_k: bool,
    dynamic_top_k_margin: int,
    dynamic_top_k_mode: str,
) -> Tuple[Tensor, Optional[Tensor]]:
    logits = outputs["pred_logits"]
    scores = logits.softmax(dim=-1)[..., 1]
    if "pred_quality" in outputs:
        scores = scores * torch.sigmoid(outputs["pred_quality"]).pow(float(quality_power))
    count_pred: Optional[Tensor] = None
    if bool(dynamic_top_k) and "pred_count_logits" in outputs:
        count_prob = outputs["pred_count_logits"].softmax(dim=-1)
        classes = torch.arange(count_prob.shape[-1], device=count_prob.device, dtype=count_prob.dtype)
        expected = (count_prob * classes.view(1, -1)).sum(dim=-1)
        argmax_count = count_prob.argmax(dim=-1).to(expected.dtype)
        mode = str(dynamic_top_k_mode or "expected").lower()
        if mode in {"argmax", "cls"}:
            count_pred = argmax_count
        elif mode in {"argmax_plus1", "argmax+1"}:
            count_pred = argmax_count + 1.0
        elif mode in {"floor", "expected_floor", "floor_expected"}:
            count_pred = torch.floor(expected)
        elif mode in {"blend", "soft", "soft_count"}:
            count_pred = torch.round(0.65 * expected + 0.35 * argmax_count)
        elif mode in {"ceil", "expected_ceil", "ceil_expected"}:
            count_pred = torch.ceil(expected)
        elif mode in {"hybrid", "max"}:
            count_pred = torch.maximum(torch.round(expected), argmax_count)
        else:
            count_pred = torch.round(expected)
    return scores, count_pred


def _mask_to_polyline_guided(
    comp: np.ndarray,
    guide_xy: np.ndarray,
    max_points: int,
    skeletonize_fn,
    fallback_fn,
) -> np.ndarray:
    """Trace a component using query start/end points as soft anchors.

    The generic mask tracer follows the longest skeleton path.  That is good
    for isolated curves, but in chart images a query corridor can include a
    nearby curve segment or a small branch.  Anchoring the graph path to the
    query endpoints makes the ordered coordinates much closer to the intended
    instance while keeping a robust fallback for difficult masks.
    """
    skel = skeletonize_fn(comp.astype(np.float32))
    coords = np.argwhere(skel > 0)
    n = len(coords)
    if n < 2:
        return np.zeros((0, 2), dtype=np.float32)

    try:
        from scipy.sparse import csr_matrix
        from scipy.sparse.csgraph import dijkstra
    except Exception:
        return fallback_fn(torch.from_numpy(comp.astype(np.float32)), simplify_epsilon=0.25, max_points=max_points)

    h, w = skel.shape
    index = -np.ones((h, w), dtype=np.int64)
    index[coords[:, 0], coords[:, 1]] = np.arange(n)
    rows: List[int] = []
    cols: List[int] = []
    data: List[float] = []
    degrees = np.zeros(n, dtype=np.int32)
    for i, (y, x) in enumerate(coords):
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                yy, xx = int(y + dy), int(x + dx)
                if 0 <= yy < h and 0 <= xx < w:
                    j = int(index[yy, xx])
                    if j >= 0:
                        rows.append(i)
                        cols.append(j)
                        data.append(float(np.hypot(dy, dx)))
                        degrees[i] += 1

    if not rows:
        return fallback_fn(torch.from_numpy(comp.astype(np.float32)), simplify_epsilon=0.25, max_points=max_points)

    graph = csr_matrix((data, (rows, cols)), shape=(n, n))
    endpoints = np.where(degrees == 1)[0]
    candidates = endpoints if len(endpoints) >= 2 else np.arange(n)
    if len(candidates) > 512:
        pts = coords[candidates][:, [1, 0]].astype(np.float32)
        guide_mid = guide_xy[len(guide_xy) // 2]
        d_mid = np.linalg.norm(pts - guide_mid[None, :], axis=1)
        candidates = candidates[np.argsort(d_mid)[:512]]

    pts_xy = coords[candidates][:, [1, 0]].astype(np.float32)
    start = guide_xy[0].astype(np.float32)
    end = guide_xy[-1].astype(np.float32)
    k = min(12, len(candidates))
    start_candidates = candidates[np.argsort(np.linalg.norm(pts_xy - start[None, :], axis=1))[:k]]
    end_candidates = candidates[np.argsort(np.linalg.norm(pts_xy - end[None, :], axis=1))[:k]]
    if len(start_candidates) == 0 or len(end_candidates) == 0:
        return fallback_fn(torch.from_numpy(comp.astype(np.float32)), simplify_epsilon=0.25, max_points=max_points)

    dist, predecessors = dijkstra(
        graph,
        indices=start_candidates,
        return_predecessors=True,
        directed=False,
    )
    guide_len = float(np.linalg.norm(guide_xy[1:] - guide_xy[:-1], axis=1).sum())
    best = None
    best_cost = float("inf")
    for si, sidx in enumerate(start_candidates):
        for eidx in end_candidates:
            if int(sidx) == int(eidx):
                continue
            path_len = float(dist[si, int(eidx)])
            if not np.isfinite(path_len) or path_len <= 0:
                continue
            sxy = coords[int(sidx), [1, 0]].astype(np.float32)
            exy = coords[int(eidx), [1, 0]].astype(np.float32)
            endpoint_cost = float(np.linalg.norm(sxy - start) + np.linalg.norm(exy - end))
            length_cost = abs(path_len - guide_len) / max(guide_len, 1.0)
            cost = endpoint_cost + 8.0 * length_cost
            if cost < best_cost:
                best_cost = cost
                best = (si, int(sidx), int(eidx))

    if best is None:
        return fallback_fn(torch.from_numpy(comp.astype(np.float32)), simplify_epsilon=0.25, max_points=max_points)

    si, sidx, eidx = best
    pred_row = predecessors[si]
    path = [eidx]
    cur = eidx
    while cur != sidx and cur >= 0:
        cur = int(pred_row[cur])
        if cur >= 0:
            path.append(cur)
        if len(path) > n + 1:
            break
    if not path or path[-1] != sidx:
        return fallback_fn(torch.from_numpy(comp.astype(np.float32)), simplify_epsilon=0.25, max_points=max_points)

    path.reverse()
    out = coords[np.asarray(path, dtype=np.int64)][:, [1, 0]].astype(np.float32)
    return _resample_polyline_exact(out, max_points)


def _reconstruct_graph_path(predecessors: np.ndarray, start_idx: int, end_idx: int, max_len: int) -> Optional[np.ndarray]:
    path = [int(end_idx)]
    cur = int(end_idx)
    guard = 0
    while cur != int(start_idx) and cur >= 0 and guard <= int(max_len):
        cur = int(predecessors[cur])
        if cur >= 0:
            path.append(cur)
        guard += 1
    if not path or path[-1] != int(start_idx):
        return None
    path.reverse()
    return np.asarray(path, dtype=np.int64)


def _mask_to_polyline_mainpath(
    comp: np.ndarray,
    guide_xy: np.ndarray,
    max_points: int,
    skeletonize_fn,
    fallback_fn,
    center_prob: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Trace the dominant skeleton path, using query geometry only as a soft prior.

    Query endpoints can be biased early in training.  For query-component
    extraction we therefore prefer the longest high-coverage component path and
    only use the query to orient the path and break ties between plausible
    branches.
    """
    skel = skeletonize_fn(comp.astype(np.float32))
    coords = np.argwhere(skel > 0)
    n = len(coords)
    if n < 2:
        return np.zeros((0, 2), dtype=np.float32)

    try:
        from scipy.sparse import csr_matrix
        from scipy.sparse.csgraph import dijkstra
    except Exception:
        return fallback_fn(torch.from_numpy(comp.astype(np.float32)), simplify_epsilon=0.25, max_points=max_points)

    h, w = skel.shape
    index = -np.ones((h, w), dtype=np.int64)
    index[coords[:, 0], coords[:, 1]] = np.arange(n)
    rows: List[int] = []
    cols: List[int] = []
    data: List[float] = []
    degrees = np.zeros(n, dtype=np.int32)
    for i, (y, x) in enumerate(coords):
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                yy, xx = int(y + dy), int(x + dx)
                if 0 <= yy < h and 0 <= xx < w:
                    j = int(index[yy, xx])
                    if j >= 0:
                        rows.append(i)
                        cols.append(j)
                        data.append(float(np.hypot(dy, dx)))
                        degrees[i] += 1

    if not rows:
        return fallback_fn(torch.from_numpy(comp.astype(np.float32)), simplify_epsilon=0.25, max_points=max_points)

    graph = csr_matrix((data, (rows, cols)), shape=(n, n))
    endpoints = np.where(degrees <= 1)[0]
    candidates = endpoints if len(endpoints) >= 2 else np.arange(n)
    if len(candidates) < 2:
        return fallback_fn(torch.from_numpy(comp.astype(np.float32)), simplify_epsilon=0.25, max_points=max_points)

    pts_xy = coords[candidates][:, [1, 0]].astype(np.float32)
    guide = np.asarray(guide_xy, dtype=np.float32)
    if guide.ndim != 2 or guide.shape[0] < 2:
        guide = pts_xy
    guide_rs = _resample_polyline_exact(guide, int(max_points))
    guide_len = float(np.linalg.norm(guide[1:] - guide[:-1], axis=1).sum()) if len(guide) >= 2 else 0.0
    diag = float(np.hypot(h, w))
    graph_len = max(float(np.asarray(data, dtype=np.float32).sum()) * 0.5, 1.0)

    if len(candidates) > 96:
        anchors = [
            guide[0],
            guide[-1],
            guide[len(guide) // 2],
            np.asarray([pts_xy[:, 0].min(), pts_xy[:, 1].mean()], dtype=np.float32),
            np.asarray([pts_xy[:, 0].max(), pts_xy[:, 1].mean()], dtype=np.float32),
            np.asarray([pts_xy[:, 0].mean(), pts_xy[:, 1].min()], dtype=np.float32),
            np.asarray([pts_xy[:, 0].mean(), pts_xy[:, 1].max()], dtype=np.float32),
        ]
        chosen = set()
        for anchor in anchors:
            d = np.linalg.norm(pts_xy - anchor[None, :], axis=1)
            for idx in np.argsort(d)[:12]:
                chosen.add(int(idx))
        center = pts_xy.mean(axis=0, keepdims=True)
        far = np.argsort(np.linalg.norm(pts_xy - center, axis=1))[-24:]
        for idx in far:
            chosen.add(int(idx))
        keep = np.asarray(sorted(chosen), dtype=np.int64)
        candidates = candidates[keep]
        pts_xy = pts_xy[keep]

    dist, predecessors = dijkstra(graph, indices=candidates, return_predecessors=True, directed=False)
    pair_candidates: List[Tuple[float, int, int, float]] = []
    for si, sidx in enumerate(candidates):
        for ei, eidx in enumerate(candidates):
            if ei <= si or int(sidx) == int(eidx):
                continue
            path_len = float(dist[si, int(eidx)])
            if not np.isfinite(path_len) or path_len < max(8.0, 0.12 * max(guide_len, 1.0)):
                continue
            sxy = coords[int(sidx), [1, 0]].astype(np.float32)
            exy = coords[int(eidx), [1, 0]].astype(np.float32)
            endpoint_direct = float(np.linalg.norm(sxy - guide[0]) + np.linalg.norm(exy - guide[-1]))
            endpoint_reverse = float(np.linalg.norm(exy - guide[0]) + np.linalg.norm(sxy - guide[-1]))
            endpoint_cost = min(endpoint_direct, endpoint_reverse) / max(diag, 1.0)
            coverage = min(1.0, path_len / graph_len)
            length_ratio = path_len / max(guide_len, 1.0) if guide_len > 1e-6 else min(1.0, path_len / max(diag, 1.0))
            length_score = np.exp(-abs(np.log(max(length_ratio, 1e-3)))) if guide_len > 1e-6 else min(1.0, length_ratio)
            pre_score = 1.80 * coverage + 0.70 * float(length_score) - 0.35 * endpoint_cost
            pair_candidates.append((float(pre_score), int(si), int(eidx), path_len))

    if not pair_candidates:
        return _mask_to_polyline_guided(comp, guide, max_points=max_points, skeletonize_fn=skeletonize_fn, fallback_fn=fallback_fn)

    pair_candidates.sort(key=lambda x: x[0], reverse=True)
    best_path: Optional[np.ndarray] = None
    best_score = -float("inf")
    for pre_score, si, eidx, path_len in pair_candidates[:64]:
        path = _reconstruct_graph_path(predecessors[int(si)], int(candidates[int(si)]), int(eidx), max_len=n + 1)
        if path is None or len(path) < 2:
            continue
        pts = coords[path][:, [1, 0]].astype(np.float32)
        pts_rs = _resample_polyline_exact(pts, int(max_points))
        direct_dist = float(np.linalg.norm(pts_rs - guide_rs, axis=1).mean())
        reverse_dist = float(np.linalg.norm(pts_rs[::-1] - guide_rs, axis=1).mean())
        guide_dist = min(direct_dist, reverse_dist)
        guide_score = float(np.exp(-guide_dist / max(8.0, 0.08 * diag)))
        center_score = 0.5
        if center_prob is not None:
            yy = np.clip(np.rint(pts[:, 1]).astype(np.int32), 0, h - 1)
            xx = np.clip(np.rint(pts[:, 0]).astype(np.int32), 0, w - 1)
            vals = np.asarray(center_prob, dtype=np.float32)[yy, xx]
            if vals.size:
                center_score = float(np.clip(vals.mean(), 0.0, 1.0))
        coverage = min(1.0, float(path_len) / graph_len)
        score = float(pre_score) + 1.15 * guide_score + 0.45 * center_score + 0.80 * coverage
        if score > best_score:
            best_score = score
            best_path = pts

    if best_path is None:
        return _mask_to_polyline_guided(comp, guide, max_points=max_points, skeletonize_fn=skeletonize_fn, fallback_fn=fallback_fn)

    out = _resample_polyline_exact(best_path.astype(np.float32), int(max_points))
    direct = float(np.linalg.norm(out - guide_rs, axis=1).mean())
    reverse = float(np.linalg.norm(out[::-1] - guide_rs, axis=1).mean())
    if reverse < direct:
        out = out[::-1].copy()
    return out.astype(np.float32)


def _score_component_polyline_candidate(
    pts_xy: np.ndarray,
    guide_xy: np.ndarray,
    comp: np.ndarray,
    center_prob: np.ndarray,
    num_points: int,
) -> Tuple[float, np.ndarray]:
    pts = np.asarray(pts_xy, dtype=np.float32)
    guide = np.asarray(guide_xy, dtype=np.float32)
    if pts.ndim != 2 or pts.shape[0] < 2 or guide.ndim != 2 or guide.shape[0] < 2:
        return -float("inf"), np.zeros((int(num_points), 2), dtype=np.float32)

    h, w = comp.shape
    diag = float(np.hypot(h, w))
    pts_rs = _resample_polyline_exact(pts, int(num_points))
    guide_rs = _resample_polyline_exact(guide, int(num_points))
    direct_dist = float(np.linalg.norm(pts_rs - guide_rs, axis=1).mean())
    reverse_dist = float(np.linalg.norm(pts_rs[::-1] - guide_rs, axis=1).mean())
    if reverse_dist < direct_dist:
        pts_rs = pts_rs[::-1].copy()
        guide_dist = reverse_dist
    else:
        guide_dist = direct_dist

    cand_len = float(np.linalg.norm(pts_rs[1:] - pts_rs[:-1], axis=1).sum())
    guide_len = float(np.linalg.norm(guide_rs[1:] - guide_rs[:-1], axis=1).sum())
    if cand_len <= 1e-6:
        return -float("inf"), pts_rs

    yy = np.clip(np.rint(pts_rs[:, 1]).astype(np.int32), 0, h - 1)
    xx = np.clip(np.rint(pts_rs[:, 0]).astype(np.int32), 0, w - 1)
    vals = np.asarray(center_prob, dtype=np.float32)[yy, xx]
    if vals.size >= 8:
        vals_sorted = np.sort(vals)
        lo = max(1, int(0.10 * vals_sorted.size))
        hi = max(lo + 1, int(0.90 * vals_sorted.size))
        vals = vals_sorted[lo:hi]
    center_score = float(np.clip(vals.mean() if vals.size else 0.0, 0.0, 1.0))

    comp_coords = np.argwhere(np.asarray(comp) > 0)
    if comp_coords.shape[0] > 2048:
        take = np.linspace(0, comp_coords.shape[0] - 1, 2048).astype(np.int64)
        comp_coords = comp_coords[take]
    comp_xy = comp_coords[:, [1, 0]].astype(np.float32) if comp_coords.size else np.zeros((0, 2), dtype=np.float32)
    if comp_xy.shape[0] >= 2:
        d_comp = np.linalg.norm(comp_xy[:, None, :] - pts_rs[None, :, :], axis=-1)
        comp_recall = float((d_comp.min(axis=1) <= 3.5).mean())
        comp_precision = float((d_comp.min(axis=0) <= 3.5).mean())
    else:
        comp_recall = 0.0
        comp_precision = 0.0

    endpoint_direct = float(np.linalg.norm(pts_rs[0] - guide_rs[0]) + np.linalg.norm(pts_rs[-1] - guide_rs[-1]))
    endpoint_reverse = float(np.linalg.norm(pts_rs[-1] - guide_rs[0]) + np.linalg.norm(pts_rs[0] - guide_rs[-1]))
    endpoint_score = float(np.exp(-min(endpoint_direct, endpoint_reverse) / max(8.0, 0.08 * diag)))
    guide_score = float(np.exp(-guide_dist / max(8.0, 0.06 * diag)))
    if guide_len > 1e-6:
        length_ratio = cand_len / max(guide_len, 1.0)
        length_score = float(np.exp(-abs(np.log(max(length_ratio, 1e-3)))))
        overlong_penalty = max(0.0, length_ratio - 1.65)
        short_penalty = max(0.0, 0.40 - length_ratio)
    else:
        length_score = 0.5
        overlong_penalty = 0.0
        short_penalty = 0.0

    # Keep this score geometry-first.  The v5 endpoint-heavy score improved
    # count sanity, but it often chose trimmed candidates and degraded the final
    # coordinate metrics.  Endpoint agreement remains useful, just not dominant.
    score = (
        1.05 * center_score
        + 0.90 * comp_recall
        + 0.50 * comp_precision
        + 0.70 * guide_score
        + 0.30 * endpoint_score
        + 0.25 * length_score
        - 0.45 * overlong_penalty
        - 0.35 * short_penalty
    )
    return float(score), pts_rs.astype(np.float32)


def _trim_polyline_to_guide_endpoints(
    pts_xy: np.ndarray,
    guide_xy: np.ndarray,
    num_points: int,
) -> Optional[np.ndarray]:
    """Trim extra component tails using the query endpoints as soft anchors.

    Dense components often contain small tails, tick/legend contacts, or merged
    neighboring strokes.  Keeping the whole component gives good centerline F1
    but poor digitization endpoints.  This routine keeps the path interval
    between the nearest points to the query start/end, with a small arc-length
    margin so real curve ends are not cut too aggressively.
    """
    pts = np.asarray(pts_xy, dtype=np.float32)
    guide = np.asarray(guide_xy, dtype=np.float32)
    if pts.ndim != 2 or pts.shape[0] < 4 or guide.ndim != 2 or guide.shape[0] < 2:
        return None

    dense_n = max(int(num_points) * 3, 384)
    guide_n = max(min(int(num_points), 160), 64)
    pts_dense = _resample_polyline_exact(pts, dense_n)
    guide_rs = _resample_polyline_exact(guide, guide_n)

    direct = float(np.linalg.norm(_resample_polyline_exact(pts_dense, guide_n) - guide_rs, axis=1).mean())
    reverse = float(np.linalg.norm(_resample_polyline_exact(pts_dense[::-1], guide_n) - guide_rs, axis=1).mean())
    if reverse < direct:
        pts_dense = pts_dense[::-1].copy()

    seg = np.linalg.norm(pts_dense[1:] - pts_dense[:-1], axis=1)
    arc = np.concatenate([[0.0], np.cumsum(seg)]).astype(np.float32)
    total_len = float(arc[-1])
    guide_len = float(np.linalg.norm(guide_rs[1:] - guide_rs[:-1], axis=1).sum())
    if total_len <= 1e-6 or guide_len <= 1e-6:
        return None

    i0 = int(np.linalg.norm(pts_dense - guide_rs[0], axis=1).argmin())
    i1 = int(np.linalg.norm(pts_dense - guide_rs[-1], axis=1).argmin())
    if i0 > i1:
        pts_dense = pts_dense[::-1].copy()
        seg = np.linalg.norm(pts_dense[1:] - pts_dense[:-1], axis=1)
        arc = np.concatenate([[0.0], np.cumsum(seg)]).astype(np.float32)
        i0 = int(np.linalg.norm(pts_dense - guide_rs[0], axis=1).argmin())
        i1 = int(np.linalg.norm(pts_dense - guide_rs[-1], axis=1).argmin())

    if i1 <= i0:
        return None
    raw_span = float(arc[i1] - arc[i0])
    if raw_span < max(12.0, 0.30 * guide_len):
        return None

    margin = float(np.clip(0.06 * guide_len, 4.0, 18.0))
    start_s = max(0.0, float(arc[i0]) - margin)
    end_s = min(total_len, float(arc[i1]) + margin)
    if end_s - start_s < max(16.0, 0.35 * guide_len):
        return None

    lo = max(0, int(np.searchsorted(arc, start_s, side="left")) - 1)
    hi = min(len(pts_dense) - 1, int(np.searchsorted(arc, end_s, side="right")) + 1)
    if hi - lo < 3:
        return None
    trimmed = pts_dense[lo : hi + 1]

    trimmed_len = float(np.linalg.norm(trimmed[1:] - trimmed[:-1], axis=1).sum())
    # Avoid creating severe truncations.  This should remove tails, not replace
    # a full trajectory by a tiny middle segment.
    if trimmed_len < 0.60 * guide_len or trimmed_len < 0.65 * total_len:
        return None
    return _resample_polyline_exact(trimmed.astype(np.float32), int(num_points)).astype(np.float32)


def _select_component_polyline_hybrid(
    comp: np.ndarray,
    guide_xy: np.ndarray,
    center_prob: np.ndarray,
    num_points: int,
    skeletonize_fn,
    fallback_fn,
) -> np.ndarray:
    candidates: List[np.ndarray] = []
    main = _mask_to_polyline_mainpath(
        comp,
        guide_xy,
        max_points=max(256, int(num_points)),
        skeletonize_fn=skeletonize_fn,
        fallback_fn=fallback_fn,
        center_prob=center_prob,
    )
    if main.ndim == 2 and main.shape[0] >= 2:
        candidates.append(main)

    guided = _mask_to_polyline_guided(
        comp,
        guide_xy,
        max_points=max(256, int(num_points)),
        skeletonize_fn=skeletonize_fn,
        fallback_fn=fallback_fn,
    )
    if guided.ndim == 2 and guided.shape[0] >= 2:
        candidates.append(guided)

    fallback = fallback_fn(torch.from_numpy(comp.astype(np.float32)), simplify_epsilon=0.25, max_points=max(256, int(num_points)))
    if isinstance(fallback, np.ndarray) and fallback.ndim == 2 and fallback.shape[0] >= 2:
        candidates.append(fallback.astype(np.float32))

    best_score = -float("inf")
    best_pts = np.zeros((int(num_points), 2), dtype=np.float32)
    seen: List[np.ndarray] = []
    for cand in candidates:
        cand_arr = np.asarray(cand, dtype=np.float32)
        variants = [cand_arr]
        trimmed = _trim_polyline_to_guide_endpoints(cand_arr, guide_xy, int(num_points))
        if trimmed is not None and trimmed.ndim == 2 and trimmed.shape[0] >= 2:
            variants.append(trimmed)
        for variant in variants:
            cand_rs = _resample_polyline_exact(np.asarray(variant, dtype=np.float32), int(num_points))
            duplicate = False
            for old in seen:
                if min(
                    float(np.linalg.norm(cand_rs - old, axis=1).mean()),
                    float(np.linalg.norm(cand_rs[::-1] - old, axis=1).mean()),
                ) < 1.0:
                    duplicate = True
                    break
            if duplicate:
                continue
            seen.append(cand_rs)
            score, oriented = _score_component_polyline_candidate(
                cand_rs,
                guide_xy,
                comp,
                center_prob,
                int(num_points),
            )
            if score > best_score:
                best_score = score
                best_pts = oriented
    return best_pts.astype(np.float32)


def _trace_centerline_in_corridor(
    center_prob: np.ndarray,
    guide_poly_norm: Tensor,
    polyline_points: int,
    trace_radius_px: int,
    centerline_thresh: float,
    min_component_pixels: int,
    claimed_mask: Optional[np.ndarray] = None,
) -> Optional[np.ndarray]:
    """Trace the strongest centerline component inside a query-guided corridor."""
    from curve_coordinates import mask_to_polyline
    try:
        from curve_coordinates import skeletonize_mask
    except ImportError:
        def skeletonize_mask(mask):
            binary = np.asarray(mask) > 0.5
            try:
                from skimage.morphology import skeletonize
                return skeletonize(binary).astype(bool)
            except Exception:
                return binary.astype(bool)

    h, w = center_prob.shape
    guide = guide_poly_norm.detach().float().clamp(0.0, 1.0).cpu().numpy().astype(np.float32)
    if guide.ndim != 2 or guide.shape[0] < 2:
        return None
    guide_xy = guide.copy()
    guide_xy[:, 0] *= max(w - 1, 1)
    guide_xy[:, 1] *= max(h - 1, 1)
    guide_i = np.rint(guide_xy).astype(np.int32)

    radius = max(4, int(trace_radius_px))
    corridor = np.zeros((h, w), dtype=np.uint8)
    cv2.polylines(corridor, [guide_i], False, 1, thickness=radius * 2 + 1, lineType=cv2.LINE_AA)
    corridor = corridor > 0
    if not corridor.any():
        return None

    # Prefer confident centerline pixels, but relax the threshold inside the
    # corridor for low-contrast traces and antialiased publication figures.
    if claimed_mask is not None:
        claimed = np.asarray(claimed_mask).astype(bool)
        if claimed.shape == corridor.shape:
            corridor = corridor & (~claimed)
    local_prob = center_prob * corridor.astype(np.float32)
    thresholds = [
        float(centerline_thresh),
        max(0.08, 0.80 * float(centerline_thresh)),
        max(0.06, 0.60 * float(centerline_thresh)),
        0.12,
        0.08,
    ]
    kernel = np.ones((3, 3), dtype=np.uint8)
    best_poly: Optional[np.ndarray] = None
    best_score = -1.0
    best_len = 0.0
    guide_len = float(np.linalg.norm(guide_xy[1:] - guide_xy[:-1], axis=1).sum())

    for thr in thresholds:
        binary = (local_prob >= float(thr)).astype(np.uint8)
        # Guard against very broad probability maps.  Skeleton tracing a huge
        # corridor component is slow and usually means the threshold is too
        # permissive for this image.  Raise it adaptively inside the corridor.
        if int(binary.sum()) > max(6000, int(min_component_pixels) * 96):
            active = local_prob[corridor]
            if active.size:
                adaptive_thr = max(float(thr), float(np.quantile(active, 0.88)))
                binary = (local_prob >= adaptive_thr).astype(np.uint8)
        if not binary.any():
            continue
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=1)
        num_labels, labels, stats, _cent = cv2.connectedComponentsWithStats(binary, connectivity=8)
        candidates: List[Tuple[float, np.ndarray]] = []
        for idx in range(1, num_labels):
            area = int(stats[idx, cv2.CC_STAT_AREA])
            if area < int(min_component_pixels):
                continue
            comp = labels == idx
            if area > 10000:
                local_vals = center_prob[comp]
                if local_vals.size:
                    hi_thr = float(np.quantile(local_vals, 0.80))
                    comp = comp & (center_prob >= hi_thr)
                    area = int(comp.sum())
                    if area < int(min_component_pixels):
                        continue
            pts_xy = _mask_to_polyline_guided(
                comp,
                guide_xy,
                max_points=max(256, int(polyline_points)),
                skeletonize_fn=skeletonize_mask,
                fallback_fn=mask_to_polyline,
            )
            if pts_xy.ndim != 2 or pts_xy.shape[0] < 2:
                continue
            traced_len = float(np.linalg.norm(pts_xy[1:] - pts_xy[:-1], axis=1).sum())
            if traced_len < max(12.0, 0.18 * guide_len):
                continue
            pts_rs = _resample_polyline_exact(pts_xy.astype(np.float32), int(polyline_points))
            guide_rs = _resample_polyline_exact(guide_xy.astype(np.float32), int(polyline_points))
            direct_dist = float(np.mean(np.linalg.norm(pts_rs - guide_rs, axis=1)))
            reverse_dist = float(np.mean(np.linalg.norm(pts_rs[::-1] - guide_rs, axis=1)))
            guide_dist = min(direct_dist, reverse_dist)
            diag = float(np.hypot(h, w))
            guide_score = float(np.exp(-guide_dist / max(8.0, 0.05 * diag)))
            mean_score = float(center_prob[comp].mean())
            area_score = min(1.0, area / max(float(min_component_pixels) * 8.0, 1.0))
            length_score = min(1.0, traced_len / max(guide_len, 1.0))
            score = 0.45 * guide_score + 0.35 * mean_score + 0.15 * length_score + 0.05 * area_score
            candidates.append((score, pts_xy.astype(np.float32)))
        if not candidates:
            continue
        candidates.sort(key=lambda x: x[0], reverse=True)
        score, pts_xy = candidates[0]
        traced_len = float(np.linalg.norm(pts_xy[1:] - pts_xy[:-1], axis=1).sum())
        if score > best_score or (abs(score - best_score) < 1e-6 and traced_len > best_len):
            best_score = score
            best_len = traced_len
            best_poly = pts_xy
        if best_poly is not None:
            break

    if best_poly is None:
        return None

    pts = _resample_polyline_exact(best_poly, int(polyline_points))
    # Orient the traced path consistently with the query guide.
    guide_rs = _resample_polyline_exact(guide_xy, int(polyline_points))
    direct = np.mean(np.abs(pts - guide_rs))
    rev = np.mean(np.abs(pts[::-1] - guide_rs))
    if rev < direct:
        pts = pts[::-1].copy()
    pts_norm = pts.astype(np.float32)
    pts_norm[:, 0] /= max(float(w - 1), 1.0)
    pts_norm[:, 1] /= max(float(h - 1), 1.0)
    return np.clip(pts_norm, 0.0, 1.0).astype(np.float32)


@torch.no_grad()
def extract_query_guided_centerline_predictions(
    outputs: Dict[str, Tensor],
    score_thresh: float = 0.04,
    top_k: int = 5,
    quality_power: float = 0.0,
    nms_thresh: float = 0.030,
    dynamic_top_k: bool = False,
    dynamic_top_k_margin: int = 0,
    dynamic_top_k_mode: str = "expected",
    centerline_thresh: float = 0.35,
    trace_radius_px: int = 32,
    min_component_pixels: int = 12,
    thickness: int = 2,
) -> Tuple[Tensor, List[Tensor], List[Tensor], List[Tensor]]:
    """Use query identity/ranking, but trace final coordinates on centerline logits."""
    if "centerline_logits" not in outputs or "pred_polylines" not in outputs:
        return extract_polystroke_predictions(
            outputs,
            score_thresh=score_thresh,
            top_k=top_k,
            quality_power=quality_power,
            nms_thresh=nms_thresh,
            dynamic_top_k=dynamic_top_k,
            dynamic_top_k_margin=dynamic_top_k_margin,
            dynamic_top_k_mode=dynamic_top_k_mode,
            thickness=thickness,
        )

    scores, count_pred = _selected_query_indices(
        outputs,
        score_thresh=score_thresh,
        top_k=top_k,
        quality_power=quality_power,
        dynamic_top_k=dynamic_top_k,
        dynamic_top_k_margin=dynamic_top_k_margin,
        dynamic_top_k_mode=dynamic_top_k_mode,
    )
    polylines = outputs["pred_polylines"].clamp(0.0, 1.0)
    center_prob = torch.sigmoid(outputs["centerline_logits"]).float()
    bsz, _c, height, width = center_prob.shape

    merged: List[Tensor] = []
    masks_list: List[Tensor] = []
    scores_list: List[Tensor] = []
    poly_list: List[Tensor] = []

    for b in range(bsz):
        this_top_k = int(top_k) if int(top_k) > 0 else scores.shape[1]
        if count_pred is not None:
            this_top_k = int(count_pred[b].item()) + int(dynamic_top_k_margin)
            this_top_k = min(max(this_top_k, 1), int(top_k) if int(top_k) > 0 else scores.shape[1])
        order = torch.argsort(scores[b], descending=True)[: this_top_k]
        center_np = center_prob[b, 0].detach().cpu().numpy().astype(np.float32)
        claimed_np = np.zeros((height, width), dtype=bool)
        kept_masks: List[Tensor] = []
        kept_scores: List[Tensor] = []
        kept_polys: List[Tensor] = []

        for q in order:
            s = scores[b, q]
            if float(s) < float(score_thresh):
                continue
            guide = polylines[b, q].clamp(0.0, 1.0)
            traced = _trace_centerline_in_corridor(
                center_np,
                guide,
                polyline_points=int(polylines.shape[2]),
                trace_radius_px=int(trace_radius_px),
                centerline_thresh=float(centerline_thresh),
                min_component_pixels=int(min_component_pixels),
                claimed_mask=claimed_np,
            )
            if traced is None:
                poly = guide
            else:
                poly = torch.from_numpy(traced).to(device=polylines.device, dtype=polylines.dtype)
            if _polyline_duplicate(poly, kept_polys, thresh=float(nms_thresh), use_overlap=True):
                continue
            mask = _rasterize_one_polyline(poly, height, width, thickness=thickness)
            if int(mask.sum()) < 4:
                continue
            kept_masks.append(mask)
            kept_scores.append(s)
            kept_polys.append(poly)
            claim = mask.detach().cpu().numpy().astype(np.uint8)
            claim_radius = max(2, int(trace_radius_px) // 5)
            claim_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * claim_radius + 1, 2 * claim_radius + 1))
            claimed_np |= cv2.dilate(claim, claim_kernel, iterations=1).astype(bool)

        if kept_masks:
            masks = torch.stack(kept_masks, dim=0)
            sc = torch.stack(kept_scores, dim=0)
            polys = torch.stack(kept_polys, dim=0)
            merge = masks.any(dim=0, keepdim=True).float()
        else:
            masks = torch.zeros(0, height, width, dtype=torch.bool, device=polylines.device)
            sc = torch.zeros(0, dtype=scores.dtype, device=scores.device)
            polys = torch.zeros(0, polylines.shape[2], 2, dtype=polylines.dtype, device=polylines.device)
            merge = torch.zeros(1, height, width, dtype=polylines.dtype, device=polylines.device)

        masks_list.append(masks)
        scores_list.append(sc)
        poly_list.append(polys)
        merged.append(merge)

    return torch.stack(merged, dim=0), masks_list, scores_list, poly_list


def _snap_polyline_ordered_to_centerline(
    center_prob: np.ndarray,
    guide_poly_norm: Tensor,
    radius_px: int,
    centerline_thresh: float,
    smooth_iters: int = 1,
) -> np.ndarray:
    """Snap each query point to nearby centerline pixels while preserving order."""
    h, w = center_prob.shape
    guide = guide_poly_norm.detach().float().clamp(0.0, 1.0).cpu().numpy().astype(np.float32)
    pts = guide.copy()
    pts[:, 0] *= max(w - 1, 1)
    pts[:, 1] *= max(h - 1, 1)

    radius = max(3, int(radius_px))
    sigma = max(float(radius) * 0.45, 1.0)
    snapped = pts.copy()
    yy_grid, xx_grid = np.mgrid[-radius: radius + 1, -radius: radius + 1].astype(np.float32)
    dist2_kernel = xx_grid ** 2 + yy_grid ** 2
    dist_weight = np.exp(-dist2_kernel / (2.0 * sigma * sigma)).astype(np.float32)

    for i, (x, y) in enumerate(pts):
        xi = int(round(float(x)))
        yi = int(round(float(y)))
        x0 = max(0, xi - radius)
        x1 = min(w, xi + radius + 1)
        y0 = max(0, yi - radius)
        y1 = min(h, yi + radius + 1)
        if x1 <= x0 or y1 <= y0:
            continue
        kx0 = x0 - (xi - radius)
        ky0 = y0 - (yi - radius)
        patch = center_prob[y0:y1, x0:x1].astype(np.float32)
        weights = patch * dist_weight[ky0: ky0 + (y1 - y0), kx0: kx0 + (x1 - x0)]
        if float(patch.max()) < max(0.04, 0.35 * float(centerline_thresh)) or float(weights.sum()) <= 1e-8:
            continue
        # Soft-argmax is smoother than hard max and keeps the polyline stable.
        weights = weights ** 1.5
        total = float(weights.sum())
        if total <= 1e-8:
            continue
        ys, xs = np.mgrid[y0:y1, x0:x1].astype(np.float32)
        snapped[i, 0] = float((weights * xs).sum() / total)
        snapped[i, 1] = float((weights * ys).sum() / total)

    for _ in range(max(0, int(smooth_iters))):
        if len(snapped) >= 5:
            mid = snapped.copy()
            mid[1:-1] = 0.25 * snapped[:-2] + 0.50 * snapped[1:-1] + 0.25 * snapped[2:]
            snapped = mid

    out = snapped.astype(np.float32)
    out[:, 0] /= max(float(w - 1), 1.0)
    out[:, 1] /= max(float(h - 1), 1.0)
    return np.clip(out, 0.0, 1.0).astype(np.float32)


@torch.no_grad()
def extract_ordered_snap_predictions(
    outputs: Dict[str, Tensor],
    score_thresh: float = 0.04,
    top_k: int = 5,
    quality_power: float = 0.0,
    nms_thresh: float = 0.030,
    dynamic_top_k: bool = False,
    dynamic_top_k_margin: int = 0,
    dynamic_top_k_mode: str = "expected",
    centerline_thresh: float = 0.35,
    trace_radius_px: int = 32,
    thickness: int = 2,
) -> Tuple[Tensor, List[Tensor], List[Tensor], List[Tensor]]:
    """Preserve query point order and locally snap coordinates to centerline."""
    if "centerline_logits" not in outputs or "pred_polylines" not in outputs:
        return extract_polystroke_predictions(
            outputs,
            score_thresh=score_thresh,
            top_k=top_k,
            quality_power=quality_power,
            nms_thresh=nms_thresh,
            dynamic_top_k=dynamic_top_k,
            dynamic_top_k_margin=dynamic_top_k_margin,
            dynamic_top_k_mode=dynamic_top_k_mode,
            thickness=thickness,
        )

    scores, count_pred = _selected_query_indices(
        outputs,
        score_thresh=score_thresh,
        top_k=top_k,
        quality_power=quality_power,
        dynamic_top_k=dynamic_top_k,
        dynamic_top_k_margin=dynamic_top_k_margin,
        dynamic_top_k_mode=dynamic_top_k_mode,
    )
    polylines = outputs["pred_polylines"].clamp(0.0, 1.0)
    center_prob = torch.sigmoid(outputs["centerline_logits"]).float()
    bsz, _c, height, width = center_prob.shape

    merged: List[Tensor] = []
    masks_list: List[Tensor] = []
    scores_list: List[Tensor] = []
    poly_list: List[Tensor] = []

    for b in range(bsz):
        this_top_k = int(top_k) if int(top_k) > 0 else scores.shape[1]
        if count_pred is not None:
            this_top_k = int(count_pred[b].item()) + int(dynamic_top_k_margin)
            this_top_k = min(max(this_top_k, 1), int(top_k) if int(top_k) > 0 else scores.shape[1])
        order = torch.argsort(scores[b], descending=True)[: this_top_k]
        center_np = center_prob[b, 0].detach().cpu().numpy().astype(np.float32)
        kept_masks: List[Tensor] = []
        kept_scores: List[Tensor] = []
        kept_polys: List[Tensor] = []

        for q in order:
            s = scores[b, q]
            if float(s) < float(score_thresh):
                continue
            guide = polylines[b, q].clamp(0.0, 1.0)
            snapped = _snap_polyline_ordered_to_centerline(
                center_np,
                guide,
                radius_px=int(trace_radius_px),
                centerline_thresh=float(centerline_thresh),
                smooth_iters=1,
            )
            poly = torch.from_numpy(snapped).to(device=polylines.device, dtype=polylines.dtype)
            if _polyline_duplicate(poly, kept_polys, thresh=float(nms_thresh), use_overlap=True):
                continue
            mask = _rasterize_one_polyline(poly, height, width, thickness=thickness)
            if int(mask.sum()) < 4:
                continue
            kept_masks.append(mask)
            kept_scores.append(s)
            kept_polys.append(poly)

        if kept_masks:
            masks = torch.stack(kept_masks, dim=0)
            sc = torch.stack(kept_scores, dim=0)
            polys = torch.stack(kept_polys, dim=0)
            merge = masks.any(dim=0, keepdim=True).float()
        else:
            masks = torch.zeros(0, height, width, dtype=torch.bool, device=polylines.device)
            sc = torch.zeros(0, dtype=scores.dtype, device=scores.device)
            polys = torch.zeros(0, polylines.shape[2], 2, dtype=polylines.dtype, device=polylines.device)
            merge = torch.zeros(1, height, width, dtype=polylines.dtype, device=polylines.device)

        masks_list.append(masks)
        scores_list.append(sc)
        poly_list.append(polys)
        merged.append(merge)

    return torch.stack(merged, dim=0), masks_list, scores_list, poly_list


def _dense_centerline_components(
    center_np: np.ndarray,
    centerline_thresh: float,
    min_component_pixels: int,
    max_components: int,
) -> List[Tuple[float, np.ndarray]]:
    """Return high-confidence dense centerline components sorted by quality."""
    thresholds = [
        float(centerline_thresh),
        max(0.08, 0.80 * float(centerline_thresh)),
        max(0.06, 0.60 * float(centerline_thresh)),
        0.12,
        0.08,
    ]
    kernel = np.ones((3, 3), dtype=np.uint8)
    best: List[Tuple[float, np.ndarray]] = []
    seen_thresholds: List[float] = []
    for thr in thresholds:
        if any(abs(float(thr) - old) < 1e-6 for old in seen_thresholds):
            continue
        seen_thresholds.append(float(thr))
        binary = (center_np >= float(thr)).astype(np.uint8)
        if not binary.any():
            continue
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=1)
        num_labels, labels, stats, _cent = cv2.connectedComponentsWithStats(binary, connectivity=8)
        comps: List[Tuple[float, np.ndarray]] = []
        for idx in range(1, num_labels):
            area = int(stats[idx, cv2.CC_STAT_AREA])
            if area < int(min_component_pixels):
                continue
            comp = labels == idx
            mean_score = float(center_np[comp].mean()) if comp.any() else 0.0
            area_score = min(1.0, area / max(float(min_component_pixels) * 16.0, 1.0))
            score = 0.80 * mean_score + 0.20 * area_score
            comps.append((score, comp))
        if comps:
            comps.sort(key=lambda x: x[0], reverse=True)
            best = comps[: max(1, int(max_components))]
            break
    return best


@torch.no_grad()
def extract_query_component_predictions(
    outputs: Dict[str, Tensor],
    score_thresh: float = 0.04,
    top_k: int = 5,
    quality_power: float = 0.0,
    nms_thresh: float = 0.030,
    dynamic_top_k: bool = False,
    dynamic_top_k_margin: int = 0,
    dynamic_top_k_mode: str = "expected",
    centerline_thresh: float = 0.35,
    trace_radius_px: int = 36,
    min_component_pixels: int = 12,
    thickness: int = 2,
) -> Tuple[Tensor, List[Tensor], List[Tensor], List[Tensor]]:
    """Select full dense centerline components using query identity and count.

    query_trace confines tracing to a corridor around the predicted query.  That
    improves instance selection, but it can truncate endpoints when the query
    path is biased.  This mode uses the query only to choose a dense component,
    then traces the full component so curve length/endpoints are preserved.
    """
    if "centerline_logits" not in outputs or "pred_polylines" not in outputs:
        return extract_polystroke_predictions(
            outputs,
            score_thresh=score_thresh,
            top_k=top_k,
            quality_power=quality_power,
            nms_thresh=nms_thresh,
            dynamic_top_k=dynamic_top_k,
            dynamic_top_k_margin=dynamic_top_k_margin,
            dynamic_top_k_mode=dynamic_top_k_mode,
            thickness=thickness,
        )

    from curve_coordinates import mask_to_polyline
    try:
        from curve_coordinates import skeletonize_mask
    except ImportError:
        def skeletonize_mask(mask):
            binary = np.asarray(mask) > 0.5
            try:
                from skimage.morphology import skeletonize
                return skeletonize(binary).astype(bool)
            except Exception:
                return binary.astype(bool)

    scores, count_pred = _selected_query_indices(
        outputs,
        score_thresh=score_thresh,
        top_k=top_k,
        quality_power=quality_power,
        dynamic_top_k=dynamic_top_k,
        dynamic_top_k_margin=dynamic_top_k_margin,
        dynamic_top_k_mode=dynamic_top_k_mode,
    )
    polylines = outputs["pred_polylines"].clamp(0.0, 1.0)
    center_prob = torch.sigmoid(outputs["centerline_logits"]).float()
    bsz, _c, height, width = center_prob.shape

    merged: List[Tensor] = []
    masks_list: List[Tensor] = []
    scores_list: List[Tensor] = []
    poly_list: List[Tensor] = []

    for b in range(bsz):
        this_top_k = int(top_k) if int(top_k) > 0 else scores.shape[1]
        if count_pred is not None:
            this_top_k = int(count_pred[b].item()) + int(dynamic_top_k_margin)
            this_top_k = min(max(this_top_k, 1), int(top_k) if int(top_k) > 0 else scores.shape[1])
        order = torch.argsort(scores[b], descending=True)[: this_top_k]
        center_np = center_prob[b, 0].detach().cpu().numpy().astype(np.float32)
        comp_pool = _dense_centerline_components(
            center_np,
            centerline_thresh=float(centerline_thresh),
            min_component_pixels=int(min_component_pixels),
            max_components=max(int(top_k) * 4, this_top_k * 4, 12),
        )
        claimed_np = np.zeros((height, width), dtype=bool)
        used_comp: set[int] = set()
        kept_masks: List[Tensor] = []
        kept_scores: List[Tensor] = []
        kept_polys: List[Tensor] = []

        for q in order:
            s = scores[b, q]
            if float(s) < float(score_thresh):
                continue
            guide = polylines[b, q].clamp(0.0, 1.0)
            guide_np = guide.detach().float().cpu().numpy().astype(np.float32)
            guide_xy = guide_np.copy()
            guide_xy[:, 0] *= max(width - 1, 1)
            guide_xy[:, 1] *= max(height - 1, 1)
            guide_i = np.rint(guide_xy).astype(np.int32)
            radius = max(5, int(trace_radius_px))
            corridor = np.zeros((height, width), dtype=np.uint8)
            cv2.polylines(corridor, [guide_i], False, 1, thickness=radius * 2 + 1, lineType=cv2.LINE_AA)
            corridor = corridor.astype(bool)

            best_idx = -1
            best_score = -1.0
            for ci, (comp_score, comp) in enumerate(comp_pool):
                if ci in used_comp:
                    continue
                comp_available = comp & (~claimed_np)
                area = int(comp_available.sum())
                if area < int(min_component_pixels):
                    continue
                overlap = int((comp_available & corridor).sum())
                if overlap <= 0:
                    continue
                overlap_ratio = overlap / max(float(min(area, int(corridor.sum()))), 1.0)
                # Prefer components well covered by the query corridor, but
                # allow long full components if the dense head is confident.
                score = 0.65 * overlap_ratio + 0.25 * float(comp_score) + 0.10 * min(1.0, area / 512.0)
                if score > best_score:
                    best_score = score
                    best_idx = ci

            selected_comp_idx = -1
            if best_idx >= 0 and best_score >= 0.08:
                _score, comp_full = comp_pool[best_idx]
                # Trace the full component.  Claimed pixels are used to rank
                # and suppress duplicates, but subtracting them before tracing
                # can cut the true curve into a short fragment.
                comp = comp_full
                pts_xy = _select_component_polyline_hybrid(
                    comp,
                    guide_xy,
                    center_np,
                    int(polylines.shape[2]),
                    skeletonize_fn=skeletonize_mask,
                    fallback_fn=mask_to_polyline,
                )
                if pts_xy.ndim != 2 or pts_xy.shape[0] < 2:
                    pts_xy = mask_to_polyline(torch.from_numpy(comp.astype(np.float32)), simplify_epsilon=0.25, max_points=max(256, int(polylines.shape[2])))
                if pts_xy.ndim == 2 and pts_xy.shape[0] >= 2:
                    pts = _resample_polyline_exact(pts_xy.astype(np.float32), int(polylines.shape[2]))
                    guide_rs = _resample_polyline_exact(guide_xy.astype(np.float32), int(polylines.shape[2]))
                    if np.mean(np.abs(pts[::-1] - guide_rs)) < np.mean(np.abs(pts - guide_rs)):
                        pts = pts[::-1].copy()
                    pts[:, 0] /= max(float(width - 1), 1.0)
                    pts[:, 1] /= max(float(height - 1), 1.0)
                    poly = torch.from_numpy(np.clip(pts, 0.0, 1.0).astype(np.float32)).to(device=polylines.device, dtype=polylines.dtype)
                    mask = _rasterize_one_polyline(poly, height, width, thickness=thickness)
                    selected_comp_idx = best_idx
                else:
                    poly = guide
                    mask = _rasterize_one_polyline(poly, height, width, thickness=thickness)
            else:
                traced = _trace_centerline_in_corridor(
                    center_np,
                    guide,
                    polyline_points=int(polylines.shape[2]),
                    trace_radius_px=int(trace_radius_px),
                    centerline_thresh=float(centerline_thresh),
                    min_component_pixels=int(min_component_pixels),
                    claimed_mask=claimed_np,
                )
                if traced is None:
                    poly = guide
                else:
                    poly = torch.from_numpy(traced).to(device=polylines.device, dtype=polylines.dtype)
                mask = _rasterize_one_polyline(poly, height, width, thickness=thickness)

            if _polyline_duplicate(poly, kept_polys, thresh=float(nms_thresh), use_overlap=True):
                continue
            if int(mask.sum()) < 4:
                continue
            kept_masks.append(mask)
            kept_scores.append(s)
            kept_polys.append(poly)
            if selected_comp_idx >= 0:
                used_comp.add(selected_comp_idx)
            claim = mask.detach().cpu().numpy().astype(np.uint8)
            claim_radius = max(2, int(trace_radius_px) // 6)
            claim_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * claim_radius + 1, 2 * claim_radius + 1))
            claimed_np |= cv2.dilate(claim, claim_kernel, iterations=1).astype(bool)

        if kept_masks:
            masks = torch.stack(kept_masks, dim=0)
            sc = torch.stack(kept_scores, dim=0)
            polys = torch.stack(kept_polys, dim=0)
            merge = masks.any(dim=0, keepdim=True).float()
        else:
            masks = torch.zeros(0, height, width, dtype=torch.bool, device=polylines.device)
            sc = torch.zeros(0, dtype=scores.dtype, device=scores.device)
            polys = torch.zeros(0, polylines.shape[2], 2, dtype=polylines.dtype, device=polylines.device)
            merge = torch.zeros(1, height, width, dtype=polylines.dtype, device=polylines.device)

        masks_list.append(masks)
        scores_list.append(sc)
        poly_list.append(polys)
        merged.append(merge)

    return torch.stack(merged, dim=0), masks_list, scores_list, poly_list


@torch.no_grad()
def extract_query_component_assign_predictions(
    outputs: Dict[str, Tensor],
    score_thresh: float = 0.04,
    top_k: int = 5,
    quality_power: float = 0.0,
    nms_thresh: float = 0.030,
    dynamic_top_k: bool = False,
    dynamic_top_k_margin: int = 0,
    dynamic_top_k_mode: str = "floor",
    centerline_thresh: float = 0.35,
    trace_radius_px: int = 36,
    min_component_pixels: int = 12,
    thickness: int = 2,
) -> Tuple[Tensor, List[Tensor], List[Tensor], List[Tensor]]:
    """Assign dense components to query strokes before tracing coordinates.

    The previous query_component extractor iterated over queries and let each
    query claim the best dense component.  That preserves geometry, but it can
    keep extra false positives when many high-score queries overlap the chart.
    This variant scores all query/component pairs first, then greedily keeps a
    one-to-one assignment.  It is an inference-time change: the trained geometry
    stays untouched while duplicate instances are suppressed more cleanly.
    """
    if "centerline_logits" not in outputs or "pred_polylines" not in outputs:
        return extract_polystroke_predictions(
            outputs,
            score_thresh=score_thresh,
            top_k=top_k,
            quality_power=quality_power,
            nms_thresh=nms_thresh,
            dynamic_top_k=dynamic_top_k,
            dynamic_top_k_margin=dynamic_top_k_margin,
            dynamic_top_k_mode=dynamic_top_k_mode,
            thickness=thickness,
        )

    from curve_coordinates import mask_to_polyline
    try:
        from curve_coordinates import skeletonize_mask
    except ImportError:
        def skeletonize_mask(mask):
            binary = np.asarray(mask) > 0.5
            try:
                from skimage.morphology import skeletonize
                return skeletonize(binary).astype(bool)
            except Exception:
                return binary.astype(bool)

    scores, count_pred = _selected_query_indices(
        outputs,
        score_thresh=score_thresh,
        top_k=top_k,
        quality_power=quality_power,
        dynamic_top_k=dynamic_top_k,
        dynamic_top_k_margin=dynamic_top_k_margin,
        dynamic_top_k_mode=dynamic_top_k_mode,
    )
    polylines = outputs["pred_polylines"].clamp(0.0, 1.0)
    center_prob = torch.sigmoid(outputs["centerline_logits"]).float()
    bsz, _c, height, width = center_prob.shape

    merged: List[Tensor] = []
    masks_list: List[Tensor] = []
    scores_list: List[Tensor] = []
    poly_list: List[Tensor] = []

    for b in range(bsz):
        max_keep = int(top_k) if int(top_k) > 0 else scores.shape[1]
        if count_pred is not None:
            max_keep = int(count_pred[b].item()) + int(dynamic_top_k_margin)
            max_keep = min(max(max_keep, 1), int(top_k) if int(top_k) > 0 else scores.shape[1])

        # Look slightly beyond the target count when building assignments; the
        # final one-to-one stage still limits output count.
        query_budget = min(scores.shape[1], max(max_keep + 3, max_keep * 2, 8))
        order = torch.argsort(scores[b], descending=True)[:query_budget]
        center_np = center_prob[b, 0].detach().cpu().numpy().astype(np.float32)
        comp_pool = _dense_centerline_components(
            center_np,
            centerline_thresh=float(centerline_thresh),
            min_component_pixels=int(min_component_pixels),
            max_components=max(int(top_k) * 5, max_keep * 5, 16),
        )

        pair_candidates: List[Tuple[float, int, int, float]] = []
        guide_cache: Dict[int, np.ndarray] = {}
        radius = max(5, int(trace_radius_px))
        for qi_t in order:
            qi = int(qi_t.item())
            qs = float(scores[b, qi].detach().cpu())
            if qs < float(score_thresh):
                continue
            guide = polylines[b, qi].detach().float().cpu().numpy().astype(np.float32)
            guide_xy = guide.copy()
            guide_xy[:, 0] *= max(width - 1, 1)
            guide_xy[:, 1] *= max(height - 1, 1)
            guide_cache[qi] = guide_xy
            guide_i = np.rint(guide_xy).astype(np.int32)
            corridor = np.zeros((height, width), dtype=np.uint8)
            cv2.polylines(corridor, [guide_i], False, 1, thickness=radius * 2 + 1, lineType=cv2.LINE_AA)
            corridor_bool = corridor.astype(bool)
            corridor_area = int(corridor_bool.sum())
            if corridor_area <= 0:
                continue

            guide_len = float(np.linalg.norm(guide_xy[1:] - guide_xy[:-1], axis=1).sum())
            for ci, (comp_score, comp) in enumerate(comp_pool):
                area = int(comp.sum())
                if area < int(min_component_pixels):
                    continue
                overlap = int((comp & corridor_bool).sum())
                if overlap <= 0:
                    continue
                comp_cover = overlap / max(float(area), 1.0)
                corridor_cover = overlap / max(float(corridor_area), 1.0)
                overlap_score = min(1.0, 0.65 * comp_cover + 0.35 * corridor_cover)
                length_score = min(1.0, area / max(guide_len * max(1, thickness), 1.0)) if guide_len > 1e-6 else 0.5
                pair_score = (
                    0.45 * overlap_score
                    + 0.25 * float(comp_score)
                    + 0.20 * qs
                    + 0.10 * length_score
                )
                pair_candidates.append((float(pair_score), qi, ci, qs))

        pair_candidates.sort(key=lambda x: x[0], reverse=True)
        used_q: set[int] = set()
        used_c: set[int] = set()
        kept_masks: List[Tensor] = []
        kept_scores: List[Tensor] = []
        kept_polys: List[Tensor] = []

        for pair_score, qi, ci, qs in pair_candidates:
            if len(kept_polys) >= max_keep:
                break
            if qi in used_q or ci in used_c:
                continue
            if pair_score < 0.10 and len(kept_polys) >= max(1, max_keep - 1):
                continue
            guide_xy = guide_cache.get(qi)
            if guide_xy is None:
                continue
            _comp_score, comp = comp_pool[ci]
            pts_xy = _select_component_polyline_hybrid(
                comp,
                guide_xy,
                center_np,
                int(polylines.shape[2]),
                skeletonize_fn=skeletonize_mask,
                fallback_fn=mask_to_polyline,
            )
            if pts_xy.ndim != 2 or pts_xy.shape[0] < 2:
                pts_xy = mask_to_polyline(torch.from_numpy(comp.astype(np.float32)), simplify_epsilon=0.25, max_points=max(256, int(polylines.shape[2])))
            if pts_xy.ndim != 2 or pts_xy.shape[0] < 2:
                continue

            pts = _resample_polyline_exact(pts_xy.astype(np.float32), int(polylines.shape[2]))
            guide_rs = _resample_polyline_exact(guide_xy.astype(np.float32), int(polylines.shape[2]))
            if np.mean(np.abs(pts[::-1] - guide_rs)) < np.mean(np.abs(pts - guide_rs)):
                pts = pts[::-1].copy()
            pts[:, 0] /= max(float(width - 1), 1.0)
            pts[:, 1] /= max(float(height - 1), 1.0)
            poly = torch.from_numpy(np.clip(pts, 0.0, 1.0).astype(np.float32)).to(device=polylines.device, dtype=polylines.dtype)
            if _polyline_duplicate(poly, kept_polys, thresh=float(nms_thresh), use_overlap=True):
                continue
            mask = _rasterize_one_polyline(poly, height, width, thickness=thickness)
            if int(mask.sum()) < 4:
                continue

            kept_masks.append(mask)
            kept_scores.append(torch.tensor(qs, dtype=scores.dtype, device=scores.device))
            kept_polys.append(poly)
            used_q.add(qi)
            used_c.add(ci)

        if kept_masks:
            masks = torch.stack(kept_masks, dim=0)
            sc = torch.stack(kept_scores, dim=0)
            polys = torch.stack(kept_polys, dim=0)
            merge = masks.any(dim=0, keepdim=True).float()
        else:
            masks = torch.zeros(0, height, width, dtype=torch.bool, device=polylines.device)
            sc = torch.zeros(0, dtype=scores.dtype, device=scores.device)
            polys = torch.zeros(0, polylines.shape[2], 2, dtype=polylines.dtype, device=polylines.device)
            merge = torch.zeros(1, height, width, dtype=polylines.dtype, device=polylines.device)

        masks_list.append(masks)
        scores_list.append(sc)
        poly_list.append(polys)
        merged.append(merge)

    return torch.stack(merged, dim=0), masks_list, scores_list, poly_list


def _debug_metrics(
    outputs: Dict[str, Tensor],
    score_thresh: float,
    quality_power: float,
    centerline_score_power: float = 0.0,
) -> Dict[str, float]:
    metrics: Dict[str, float] = {}
    if "pred_logits" in outputs:
        cls_scores = outputs["pred_logits"].softmax(-1)[..., 1]
        scores = cls_scores
        metrics["debug_cls_curve_max"] = float(cls_scores.max().detach().cpu())
        if "pred_quality" in outputs:
            quality = torch.sigmoid(outputs["pred_quality"])
            metrics["debug_quality_max"] = float(quality.max().detach().cpu())
            scores = scores * quality.pow(float(quality_power))
        if "pred_polylines" in outputs and float(centerline_score_power) != 0.0:
            line_scores_for_debug = _polyline_centerline_scores(outputs, outputs["pred_polylines"])
            if line_scores_for_debug is not None:
                line_factor = (0.75 + 0.25 * line_scores_for_debug).pow(float(centerline_score_power))
                scores = scores * line_factor
        metrics["debug_score_max"] = float(scores.max().detach().cpu())
        metrics["debug_queries_over_thresh"] = float((scores > score_thresh).float().sum(dim=1).mean().detach().cpu())
    if "pred_count_logits" in outputs:
        count_prob = outputs["pred_count_logits"].softmax(dim=-1)
        classes = torch.arange(count_prob.shape[-1], device=count_prob.device, dtype=count_prob.dtype)
        expected = (count_prob * classes.view(1, -1)).sum(dim=-1)
        metrics["debug_count_pred_argmax"] = float(count_prob.argmax(dim=-1).float().mean().detach().cpu())
        metrics["debug_count_pred_expected"] = float(expected.mean().detach().cpu())
    if "pred_masks" in outputs:
        mask_probs = torch.sigmoid(outputs["pred_masks"])
        metrics["debug_mask_area_05"] = float((mask_probs > 0.5).float().mean().detach().cpu())
    if "pred_polylines" in outputs:
        polys = outputs["pred_polylines"].detach().float()
        metrics["debug_polyline_min"] = float(polys.min().cpu())
        metrics["debug_polyline_max"] = float(polys.max().cpu())
        metrics["debug_polyline_std"] = float(polys.std().cpu())
        if "pred_polylines_raw" in outputs:
            raw = outputs["pred_polylines_raw"].detach().float()
            metrics["debug_centerline_snap_delta"] = float((polys - raw).abs().mean().cpu())
        line_scores = _polyline_centerline_scores(outputs, outputs["pred_polylines"])
        if line_scores is not None:
            metrics["debug_polyline_center_score_mean"] = float(line_scores.mean().detach().cpu())
            metrics["debug_polyline_center_score_max"] = float(line_scores.max().detach().cpu())
            metrics["debug_polyline_center_score_min"] = float(line_scores.min().detach().cpu())
    if "pred_visibility_logits" in outputs:
        vis = torch.sigmoid(outputs["pred_visibility_logits"])
        metrics["debug_visibility_mean"] = float(vis.mean().detach().cpu())
    if "pred_stroke_state_logits" in outputs:
        state = outputs["pred_stroke_state_logits"].softmax(-1)
        metrics["debug_stroke_state_visible_mean"] = float(state[..., 0].mean().detach().cpu())
    if "junction_scores" in outputs:
        metrics["debug_junction_score_max"] = float(torch.sigmoid(outputs["junction_scores"]).max().detach().cpu())
    if "centerline_logits" in outputs:
        center_probs = torch.sigmoid(outputs["centerline_logits"])
        metrics["debug_center_area_05"] = float((center_probs > 0.5).float().mean().detach().cpu())
    if "curve_logits" in outputs:
        curve_probs = torch.sigmoid(outputs["curve_logits"])
        metrics["debug_curve_area_05"] = float((curve_probs > 0.5).float().mean().detach().cpu())
    if "direction_logits" in outputs:
        direction = outputs["direction_logits"].detach().float()
        metrics["debug_direction_norm_mean"] = float(direction.norm(dim=1).mean().cpu())
    return metrics


def _add_trajectory_scores(metrics: Dict[str, float]) -> None:
    """Add coordinate-oriented model-selection scores.

    Dense centerline F1 is useful for checking whether the network sees curve
    pixels, but it can prefer thick/merged predictions.  The final digitization
    task needs per-curve ordered coordinates, so checkpoint selection should
    reward instance success, point accuracy, count sanity, and low Chamfer.
    """
    success5 = float(metrics.get("centerline_success_rate_5px", 0.0))
    strict5 = float(metrics.get("centerline_strict_success_rate_5px", 0.0))
    inst_f1 = float(metrics.get("centerline_instance_f1_5px", 0.0))
    point5 = float(metrics.get("centerline_point_acc_5px", 0.0))
    extract_f1 = float(metrics.get("extract_centerline_f1_5px", 0.0))
    count_err = float(metrics.get("curve_count_error", 1.0))
    chamfer = float(metrics.get("centerline_chamfer_px", 724.0))
    mae = float(metrics.get("centerline_mae_px", chamfer))

    chamfer_score = 1.0 / (1.0 + max(0.0, min(chamfer, 724.0)) / 50.0)
    mae_score = 1.0 / (1.0 + max(0.0, min(mae, 724.0)) / 50.0)

    # Higher is better.  The scale is intentionally interpretable rather than
    # normalized: success terms dominate, while Chamfer/MAE break ties between
    # visually similar extractions.
    metrics["trajectory_score"] = (
        2.00 * success5
        + 1.25 * strict5
        + 1.00 * inst_f1
        + 0.75 * point5
        + 0.25 * extract_f1
        + 0.35 * chamfer_score
        + 0.15 * mae_score
        - 0.75 * count_err
    )
    metrics["coordinate_score"] = (
        success5
        + 0.50 * strict5
        + 0.50 * point5
        + 0.35 * chamfer_score
        + 0.15 * mae_score
        - 0.35 * count_err
    )


@torch.no_grad()
def evaluate_polystrokegraph_batch(
    outputs: Dict[str, Tensor],
    targets: Dict[str, Tensor],
    device: torch.device,
    score_thresh: float = 0.04,
    mask_thresh: float = 0.50,  # kept for API compatibility; not used by polyline extraction
    top_k: int = 5,
    quality_power: float = 0.0,
    nms_thresh: float = 0.030,
    centerline_score_power: float = 0.0,
    overlap_nms: bool = False,
    dynamic_top_k: bool = False,
    dynamic_top_k_margin: int = 0,
    dynamic_top_k_mode: str = "expected",
    thickness: int = 2,
    extract_mode: str = "dense",
    centerline_thresh: float = 0.35,
    min_component_pixels: int = 12,
    trace_radius_px: int = 32,
) -> Dict[str, float]:
    metrics: Dict[str, float] = {}
    metrics.update(_debug_metrics(
        outputs,
        score_thresh=score_thresh,
        quality_power=quality_power,
        centerline_score_power=centerline_score_power,
    ))

    if extract_mode == "dense" and "centerline_logits" in outputs:
        curve_probs, pred_masks_list, _scores_list, pred_polylines_list = extract_dense_centerline_predictions(
            outputs,
            centerline_thresh=centerline_thresh,
            top_k=top_k,
            min_component_pixels=min_component_pixels,
            polyline_points=int(outputs["pred_polylines"].shape[2]) if "pred_polylines" in outputs else 128,
            thickness=thickness,
        )
    elif extract_mode in {"query_snap", "snap", "ordered_snap"} and "centerline_logits" in outputs:
        curve_probs, pred_masks_list, _scores_list, pred_polylines_list = extract_ordered_snap_predictions(
            outputs,
            score_thresh=score_thresh,
            top_k=top_k,
            quality_power=quality_power,
            nms_thresh=nms_thresh,
            dynamic_top_k=dynamic_top_k,
            dynamic_top_k_margin=dynamic_top_k_margin,
            dynamic_top_k_mode=dynamic_top_k_mode,
            centerline_thresh=centerline_thresh,
            trace_radius_px=int(trace_radius_px),
            thickness=thickness,
        )
    elif extract_mode in {"query_component_assign", "component_assign", "assign"} and "centerline_logits" in outputs:
        curve_probs, pred_masks_list, _scores_list, pred_polylines_list = extract_query_component_assign_predictions(
            outputs,
            score_thresh=score_thresh,
            top_k=top_k,
            quality_power=quality_power,
            nms_thresh=nms_thresh,
            dynamic_top_k=dynamic_top_k,
            dynamic_top_k_margin=dynamic_top_k_margin,
            dynamic_top_k_mode=dynamic_top_k_mode,
            centerline_thresh=centerline_thresh,
            trace_radius_px=int(trace_radius_px),
            min_component_pixels=min_component_pixels,
            thickness=thickness,
        )
    elif extract_mode in {"query_component", "component", "dense_query"} and "centerline_logits" in outputs:
        curve_probs, pred_masks_list, _scores_list, pred_polylines_list = extract_query_component_predictions(
            outputs,
            score_thresh=score_thresh,
            top_k=top_k,
            quality_power=quality_power,
            nms_thresh=nms_thresh,
            dynamic_top_k=dynamic_top_k,
            dynamic_top_k_margin=dynamic_top_k_margin,
            dynamic_top_k_mode=dynamic_top_k_mode,
            centerline_thresh=centerline_thresh,
            trace_radius_px=int(trace_radius_px),
            min_component_pixels=min_component_pixels,
            thickness=thickness,
        )
    elif extract_mode in {"query_trace", "trace", "guided"} and "centerline_logits" in outputs:
        curve_probs, pred_masks_list, _scores_list, pred_polylines_list = extract_query_guided_centerline_predictions(
            outputs,
            score_thresh=score_thresh,
            top_k=top_k,
            quality_power=quality_power,
            nms_thresh=nms_thresh,
            dynamic_top_k=dynamic_top_k,
            dynamic_top_k_margin=dynamic_top_k_margin,
            dynamic_top_k_mode=dynamic_top_k_mode,
            centerline_thresh=centerline_thresh,
            trace_radius_px=int(trace_radius_px),
            min_component_pixels=min_component_pixels,
            thickness=thickness,
        )
    else:
        curve_probs, pred_masks_list, _scores_list, pred_polylines_list = extract_polystroke_predictions(
            outputs,
            score_thresh=score_thresh,
            top_k=top_k,
            quality_power=quality_power,
            nms_thresh=nms_thresh,
            centerline_score_power=centerline_score_power,
            overlap_nms=overlap_nms,
            dynamic_top_k=dynamic_top_k,
            dynamic_top_k_margin=dynamic_top_k_margin,
            dynamic_top_k_mode=dynamic_top_k_mode,
            thickness=thickness,
        )

    gt_masks_list: Optional[List[Tensor]] = None
    pred_counts: Optional[List[int]] = None
    gt_counts: Optional[List[int]] = None
    if "instance_masks" in targets or "instance_ids" in targets:
        gt_masks_list = _targets_to_gt_mask_list(targets, device)
        pred_counts = [int(m.shape[0]) for m in pred_masks_list]
        gt_counts = [int(m.shape[0]) for m in gt_masks_list]
        metrics.update(compute_count_metrics(pred_masks_list, gt_masks_list))

        gt_polylines_list = _targets_to_gt_polyline_list(targets)
        inst_all = compute_centerline_instance_metrics(
            pred_masks_list,
            gt_masks_list,
            pred_polylines_list=pred_polylines_list,
            gt_polylines_list=gt_polylines_list,
            polylines_normalized=True,
            tolerances=(2.0, 3.0, 5.0, 8.0),
            success_f1=0.50,
            success_recall=0.50,
            success_precision=0.30,
            strict_success_f1=0.70,
            strict_success_recall=0.70,
            strict_success_precision=0.50,
        )
        for key in (
            "centerline_mae_px",
            "centerline_rmse_px",
            "centerline_chamfer_px",
            "centerline_point_acc_2px",
            "centerline_point_acc_3px",
            "centerline_point_acc_5px",
            "centerline_point_acc_8px",
            "centerline_success_rate_3px",
            "centerline_success_rate_5px",
            "centerline_strict_success_rate_3px",
            "centerline_strict_success_rate_5px",
            "centerline_instance_f1_5px",
            "centerline_instance_precision_5px",
            "centerline_instance_recall_5px",
        ):
            if key in inst_all:
                metrics[key] = inst_all[key]

    if "centerline_mask" in targets:
        center_gt = _ensure_channel_first(targets["centerline_mask"].to(device).float())
        metrics.update(
            compute_centerline_extraction_metrics(
                curve_probs,
                center_gt,
                thresholds=(3, 5),
                prefix="extract_centerline",
                pred_counts=pred_counts,
                gt_counts=gt_counts,
            )
        )
        metrics["extract_cldice"] = compute_cldice(curve_probs, center_gt)
        metrics.update(compute_connectivity_metrics(curve_probs, center_gt, prefix="extract"))

        if "centerline_logits" in outputs:
            center_pred = _ensure_channel_first(torch.sigmoid(outputs["centerline_logits"]))
            head_metrics = compute_tolerant_centerline_metrics(center_pred, center_gt, thresholds=(3,), prefix="centerline_head")
            for key in ("centerline_head_f1_3px", "centerline_head_precision_3px", "centerline_head_recall_3px"):
                if key in head_metrics:
                    metrics[key] = head_metrics[key]

    _add_trajectory_scores(metrics)
    return metrics

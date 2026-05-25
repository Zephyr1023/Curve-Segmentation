"""Centerline-first validation for PolyStrokeGraph-Net v2.

This evaluator does not use the old query-mask postprocessor.  It extracts
predicted ordered polylines directly, rasterizes them only for metrics, and
keeps validation aligned with the final task: curve trajectory extraction.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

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
        cv2.polylines(canvas, [pts_i], False, 255, thickness=max(1, int(thickness)), lineType=cv2.LINE_8)
    else:
        x, y = int(np.clip(pts_i[0, 0], 0, width - 1)), int(np.clip(pts_i[0, 1], 0, height - 1))
        canvas[y, x] = 255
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
    return _polyline_duplicate_index(new_poly, kept, thresh=thresh, use_overlap=use_overlap) >= 0


def _polyline_duplicate_index(
    new_poly: Tensor,
    kept: List[Tensor],
    thresh: float = 0.030,
    use_overlap: bool = False,
) -> int:
    if not kept:
        return -1
    thresh = float(thresh)
    close_tol = max(0.006, 0.45 * thresh)
    for idx, poly in enumerate(kept):
        dist = _polyline_distance(poly, new_poly)
        if bool(dist < thresh):
            return idx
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
            return idx
        # Lower-score partial traces can ride on top of a longer accepted
        # curve.  Mutual overlap is small in that case, so also reject strong
        # one-sided containment while requiring a real shared span.
        containment = torch.maximum(a_close, b_close)
        shared = torch.minimum(a_close, b_close)
        if bool(containment > 0.84 and shared > 0.32 and dist < 2.10 * thresh):
            return idx
    return -1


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


@torch.no_grad()
def extract_all_query_polystroke_predictions(
    outputs: Dict[str, Tensor],
    thickness: int = 2,
) -> Tuple[Tensor, List[Tensor], List[Tensor], List[Tensor]]:
    """Return every raw query polyline, bypassing score threshold and NMS.

    This is an oracle-style diagnostic, not an inference path.  It answers a
    different question from the final extracted metrics: whether any query in
    the decoder already contains a plausible trajectory for each GT curve.
    If oracle raw-query geometry is good but final metrics are bad, the next
    bottleneck is score ranking, count calibration, or component assignment.
    """
    polylines = outputs["pred_polylines"]
    logits = outputs.get("pred_logits")
    if logits is not None:
        scores = logits.softmax(dim=-1)[..., 1]
    else:
        scores = polylines.new_ones(polylines.shape[:2])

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
    for b in range(polylines.shape[0]):
        kept_masks: List[Tensor] = []
        kept_scores: List[Tensor] = []
        kept_polys: List[Tensor] = []
        for q in range(polylines.shape[1]):
            poly = polylines[b, q].clamp(0.0, 1.0)
            mask = _rasterize_one_polyline(poly, height, width, thickness=thickness)
            if int(mask.sum()) < 4:
                continue
            kept_masks.append(mask)
            kept_scores.append(scores[b, q])
            kept_polys.append(poly)
        if kept_masks:
            masks = torch.stack(kept_masks, dim=0)
            sc = torch.stack(kept_scores)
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


def _add_prefixed_instance_metrics(
    metrics: Dict[str, float],
    prefix: str,
    pred_masks_list: List[Tensor],
    pred_polylines_list: List[Tensor],
    gt_masks_list: List[Tensor],
    gt_polylines_list: Optional[List[np.ndarray]],
    include_count: bool = True,
) -> None:
    if include_count:
        count_metrics = compute_count_metrics(pred_masks_list, gt_masks_list)
        for key, value in count_metrics.items():
            metrics[prefix + key] = value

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
    for key, value in inst_all.items():
        metrics[prefix + key] = value
    _add_trajectory_scores(metrics, prefix=prefix)


def _selected_query_indices(
    outputs: Dict[str, Tensor],
    score_thresh: float,
    top_k: int,
    quality_power: float,
    dynamic_top_k: bool,
    dynamic_top_k_margin: int,
    dynamic_top_k_mode: str,
    centerline_score_power: float = 0.0,
) -> Tuple[Tensor, Optional[Tensor]]:
    logits = outputs["pred_logits"]
    scores = logits.softmax(dim=-1)[..., 1]
    if "pred_quality" in outputs:
        scores = scores * torch.sigmoid(outputs["pred_quality"]).pow(float(quality_power))
    if float(centerline_score_power) != 0.0 and "pred_polylines" in outputs:
        line_scores = _polyline_centerline_scores(outputs, outputs["pred_polylines"])
        if line_scores is not None:
            line_factor = (0.65 + 0.35 * line_scores).pow(float(centerline_score_power))
            scores = scores * line_factor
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


def _polyline_chamfer_np(a: np.ndarray, b: np.ndarray, fallback: float) -> float:
    if a.ndim != 2 or b.ndim != 2 or a.shape[0] == 0 or b.shape[0] == 0:
        return float(fallback)
    d = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=-1)
    return float(0.5 * (d.min(axis=1).mean() + d.min(axis=0).mean()))


def _polyline_pair_errors_px(pred_xy: np.ndarray, gt_xy: np.ndarray, eval_points: int, fallback: float) -> Dict[str, float]:
    pred = _resample_polyline_exact(np.asarray(pred_xy, dtype=np.float32), int(eval_points))
    gt = _resample_polyline_exact(np.asarray(gt_xy, dtype=np.float32), int(eval_points))
    if pred.shape[0] == 0 or gt.shape[0] == 0:
        return {"mae": fallback, "chamfer": fallback, "endpoint": fallback, "shape": fallback}

    direct = np.linalg.norm(pred - gt, axis=1)
    reverse = np.linalg.norm(pred[::-1] - gt, axis=1)
    if float(reverse.mean()) < float(direct.mean()):
        pred = pred[::-1].copy()
        point_err = reverse
    else:
        point_err = direct

    endpoint = np.linalg.norm(pred[[0, -1]] - gt[[0, -1]], axis=1)
    mae = float(point_err.mean())
    chamfer = _polyline_chamfer_np(pred, gt, fallback=fallback)
    endpoint_mae = float(endpoint.mean())
    shape = float(chamfer + 0.25 * mae + 0.75 * endpoint_mae)
    return {"mae": mae, "chamfer": chamfer, "endpoint": endpoint_mae, "shape": shape}


def _safe_corrcoef(x: List[float], y: List[float]) -> Optional[float]:
    if len(x) < 3 or len(y) < 3:
        return None
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    if not np.isfinite(xa).all() or not np.isfinite(ya).all():
        return None
    if float(xa.std()) < 1e-8 or float(ya.std()) < 1e-8:
        return None
    return float(np.corrcoef(xa, ya)[0, 1])


def _query_selector_diagnostics(
    outputs: Dict[str, Tensor],
    targets: Dict[str, Tensor],
    score_thresh: float,
    top_k: int,
    quality_power: float,
    centerline_score_power: float,
    dynamic_top_k: bool,
    dynamic_top_k_margin: int,
    dynamic_top_k_mode: str,
) -> Dict[str, float]:
    """Measure whether query scoring surfaces the best existing trajectories.

    These metrics are intentionally raw-query diagnostics.  They do not judge
    dense component tracing; they ask whether the score/quality/count heads put
    the best decoder candidates near the top of the ranked list.
    """
    if "pred_polylines" not in outputs or "pred_logits" not in outputs:
        return {}
    gt_polylines_list = _targets_to_gt_polyline_list(targets)
    if not gt_polylines_list:
        return {}

    scores, count_pred = _selected_query_indices(
        outputs,
        score_thresh=score_thresh,
        top_k=top_k,
        quality_power=quality_power,
        dynamic_top_k=dynamic_top_k,
        dynamic_top_k_margin=dynamic_top_k_margin,
        dynamic_top_k_mode=dynamic_top_k_mode,
    )
    polylines = outputs["pred_polylines"].detach().float().clamp(0.0, 1.0)
    if float(centerline_score_power) != 0.0:
        line_scores = _polyline_centerline_scores(outputs, polylines)
        if line_scores is not None:
            scores = scores * (0.75 + 0.25 * line_scores).pow(float(centerline_score_power))

    quality = torch.sigmoid(outputs["pred_quality"]).detach().float() if "pred_quality" in outputs else None
    bsz, num_queries, num_points, _ = polylines.shape
    if "instance_masks" in targets:
        h = int(targets["instance_masks"].shape[-2])
        w = int(targets["instance_masks"].shape[-1])
    elif "centerline_logits" in outputs:
        h = int(outputs["centerline_logits"].shape[-2])
        w = int(outputs["centerline_logits"].shape[-1])
    else:
        h = w = 512
    fallback = float(np.hypot(h, w))

    ranks: List[float] = []
    oracle_shapes: List[float] = []
    oracle_endpoints: List[float] = []
    top1_shapes: List[float] = []
    top3_shapes: List[float] = []
    top5_shapes: List[float] = []
    top1_endpoints: List[float] = []
    top3_endpoints: List[float] = []
    top5_endpoints: List[float] = []
    top1_shape_gaps: List[float] = []
    top3_shape_gaps: List[float] = []
    top5_shape_gaps: List[float] = []
    top1_endpoint_gaps: List[float] = []
    top3_endpoint_gaps: List[float] = []
    top5_endpoint_gaps: List[float] = []
    keep_shapes: List[float] = []
    keep_endpoints: List[float] = []
    keep_shape_gaps: List[float] = []
    keep_endpoint_gaps: List[float] = []
    keep_hit: List[float] = []
    top1_hit: List[float] = []
    top3_hit: List[float] = []
    top5_hit: List[float] = []
    top1_shape50: List[float] = []
    top3_shape50: List[float] = []
    top5_shape50: List[float] = []
    top1_endpoint20: List[float] = []
    top3_endpoint20: List[float] = []
    top5_endpoint20: List[float] = []
    effective_keep: List[float] = []
    score_values: List[float] = []
    quality_values: List[float] = []
    neg_shape_values: List[float] = []

    for b in range(bsz):
        gt_b = gt_polylines_list[b] if b < len(gt_polylines_list) else np.zeros((0, num_points, 2), dtype=np.float32)
        if gt_b is None or int(gt_b.shape[0]) == 0:
            continue
        score_b = scores[b].detach().float().cpu().numpy()
        order = np.argsort(-score_b)
        if count_pred is not None:
            keep = int(count_pred[b].item()) + int(dynamic_top_k_margin)
            keep = min(max(keep, 1), int(top_k) if int(top_k) > 0 else num_queries)
        else:
            keep = int(top_k) if int(top_k) > 0 else num_queries
        effective_keep.append(float(keep))

        pred_b = polylines[b].detach().cpu().numpy().astype(np.float32)
        pred_px = pred_b.copy()
        pred_px[..., 0] *= max(float(w - 1), 1.0)
        pred_px[..., 1] *= max(float(h - 1), 1.0)

        best_shape_per_query = np.full((num_queries,), fallback, dtype=np.float32)
        for q in range(num_queries):
            best_shape = fallback
            for g in range(int(gt_b.shape[0])):
                err = _polyline_pair_errors_px(pred_px[q], gt_b[g], int(num_points), fallback)
                best_shape = min(best_shape, float(err["shape"]))
            best_shape_per_query[q] = float(best_shape)
        score_values.extend(score_b.astype(np.float64).tolist())
        neg_shape_values.extend((-best_shape_per_query).astype(np.float64).tolist())
        if quality is not None:
            quality_values.extend(quality[b].detach().cpu().numpy().astype(np.float64).tolist())

        for g in range(int(gt_b.shape[0])):
            shape = np.zeros((num_queries,), dtype=np.float32)
            endpoint = np.zeros((num_queries,), dtype=np.float32)
            for q in range(num_queries):
                err = _polyline_pair_errors_px(pred_px[q], gt_b[g], int(num_points), fallback)
                shape[q] = float(err["shape"])
                endpoint[q] = float(err["endpoint"])

            oracle_idx = int(np.argmin(shape))
            oracle_shape = float(shape[oracle_idx])
            oracle_endpoint = float(endpoint[oracle_idx])
            oracle_shapes.append(oracle_shape)
            oracle_endpoints.append(oracle_endpoint)
            rank = int(np.where(order == oracle_idx)[0][0]) + 1
            ranks.append(float(rank))
            top1_hit.append(1.0 if rank <= 1 else 0.0)
            top3_hit.append(1.0 if rank <= 3 else 0.0)
            top5_hit.append(1.0 if rank <= 5 else 0.0)

            top1 = order[:1]
            top3 = order[: min(3, num_queries)]
            top5 = order[: min(5, num_queries)]
            top_keep = order[: min(max(int(keep), 1), num_queries)]
            top1_shape = float(shape[top1].min())
            top3_shape = float(shape[top3].min())
            top5_shape = float(shape[top5].min())
            keep_shape = float(shape[top_keep].min())
            top1_endpoint = float(endpoint[top1].min())
            top3_endpoint = float(endpoint[top3].min())
            top5_endpoint = float(endpoint[top5].min())
            keep_endpoint = float(endpoint[top_keep].min())
            top1_shapes.append(top1_shape)
            top3_shapes.append(top3_shape)
            top5_shapes.append(top5_shape)
            keep_shapes.append(keep_shape)
            top1_endpoints.append(top1_endpoint)
            top3_endpoints.append(top3_endpoint)
            top5_endpoints.append(top5_endpoint)
            keep_endpoints.append(keep_endpoint)
            top1_shape_gaps.append(top1_shape - oracle_shape)
            top3_shape_gaps.append(top3_shape - oracle_shape)
            top5_shape_gaps.append(top5_shape - oracle_shape)
            keep_shape_gaps.append(keep_shape - oracle_shape)
            top1_endpoint_gaps.append(top1_endpoint - oracle_endpoint)
            top3_endpoint_gaps.append(top3_endpoint - oracle_endpoint)
            top5_endpoint_gaps.append(top5_endpoint - oracle_endpoint)
            keep_endpoint_gaps.append(keep_endpoint - oracle_endpoint)
            keep_hit.append(1.0 if rank <= int(top_keep.shape[0]) else 0.0)
            top1_shape50.append(1.0 if top1_shape <= 50.0 else 0.0)
            top3_shape50.append(1.0 if top3_shape <= 50.0 else 0.0)
            top5_shape50.append(1.0 if top5_shape <= 50.0 else 0.0)
            top1_endpoint20.append(1.0 if top1_endpoint <= 20.0 else 0.0)
            top3_endpoint20.append(1.0 if top3_endpoint <= 20.0 else 0.0)
            top5_endpoint20.append(1.0 if top5_endpoint <= 20.0 else 0.0)

    if not ranks:
        return {}

    out: Dict[str, float] = {
        "query_oracle_rank_mean": float(np.mean(ranks)),
        "query_oracle_rank_median": float(np.median(ranks)),
        "query_oracle_top1_rate": float(np.mean(top1_hit)),
        "query_oracle_top3_rate": float(np.mean(top3_hit)),
        "query_oracle_top5_rate": float(np.mean(top5_hit)),
        "query_oracle_keep_rate": float(np.mean(keep_hit)),
        "query_oracle_shape_error_px": float(np.mean(oracle_shapes)),
        "query_oracle_endpoint_error_px": float(np.mean(oracle_endpoints)),
        "query_top1_shape_error_px": float(np.mean(top1_shapes)),
        "query_top3_shape_error_px": float(np.mean(top3_shapes)),
        "query_top5_shape_error_px": float(np.mean(top5_shapes)),
        "query_keep_shape_error_px": float(np.mean(keep_shapes)),
        "query_top1_endpoint_error_px": float(np.mean(top1_endpoints)),
        "query_top3_endpoint_error_px": float(np.mean(top3_endpoints)),
        "query_top5_endpoint_error_px": float(np.mean(top5_endpoints)),
        "query_keep_endpoint_error_px": float(np.mean(keep_endpoints)),
        "query_top1_oracle_shape_gap_px": float(np.mean(top1_shape_gaps)),
        "query_top3_oracle_shape_gap_px": float(np.mean(top3_shape_gaps)),
        "query_top5_oracle_shape_gap_px": float(np.mean(top5_shape_gaps)),
        "query_keep_oracle_shape_gap_px": float(np.mean(keep_shape_gaps)),
        "query_top1_oracle_endpoint_gap_px": float(np.mean(top1_endpoint_gaps)),
        "query_top3_oracle_endpoint_gap_px": float(np.mean(top3_endpoint_gaps)),
        "query_top5_oracle_endpoint_gap_px": float(np.mean(top5_endpoint_gaps)),
        "query_keep_oracle_endpoint_gap_px": float(np.mean(keep_endpoint_gaps)),
        "query_shape_recall_at1_50px": float(np.mean(top1_shape50)),
        "query_shape_recall_at3_50px": float(np.mean(top3_shape50)),
        "query_shape_recall_at5_50px": float(np.mean(top5_shape50)),
        "query_endpoint_recall_at1_20px": float(np.mean(top1_endpoint20)),
        "query_endpoint_recall_at3_20px": float(np.mean(top3_endpoint20)),
        "query_endpoint_recall_at5_20px": float(np.mean(top5_endpoint20)),
        "debug_dynamic_keep_mean": float(np.mean(effective_keep)) if effective_keep else 0.0,
    }
    score_corr = _safe_corrcoef(score_values, neg_shape_values)
    if score_corr is not None:
        out["query_score_shape_corr"] = score_corr
    quality_corr = _safe_corrcoef(quality_values, neg_shape_values) if quality_values else None
    if quality_corr is not None:
        out["query_quality_shape_corr"] = quality_corr
    return out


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


def _largest_bool_component(
    mask: np.ndarray,
    min_pixels: int = 4,
    prefer_overlap: Optional[np.ndarray] = None,
) -> np.ndarray:
    binary = np.asarray(mask).astype(bool)
    if int(binary.sum()) < int(min_pixels):
        return np.zeros_like(binary, dtype=bool)
    num, labels, stats, _cent = cv2.connectedComponentsWithStats(binary.astype(np.uint8), connectivity=8)
    if num <= 1:
        return binary
    best_label = 0
    best_score = -float("inf")
    overlap = np.asarray(prefer_overlap).astype(bool) if prefer_overlap is not None else None
    for lab in range(1, num):
        area = int(stats[lab, cv2.CC_STAT_AREA])
        if area < int(min_pixels):
            continue
        comp = labels == lab
        ov = int((comp & overlap).sum()) if overlap is not None else 0
        score = float(area) + 6.0 * float(ov)
        if score > best_score:
            best_score = score
            best_label = lab
    if best_label <= 0:
        return np.zeros_like(binary, dtype=bool)
    return labels == best_label


def _query_owned_trace_component(
    comp: np.ndarray,
    owner_prob: Optional[np.ndarray],
    corridor: np.ndarray,
    min_component_pixels: int,
) -> np.ndarray:
    """Split a dense component into the part owned by one query.

    Dense centerline components often merge at crossings or near parallel
    curves.  Soft ownership is trained exactly to separate those cases, but the
    earlier extractor used ownership only for ranking.  Here we carve a
    query-owned trace component and keep the largest connected piece overlapping
    the query corridor, with conservative fallbacks to avoid truncating curves.
    """
    comp_bool = np.asarray(comp).astype(bool)
    if owner_prob is None or int(comp_bool.sum()) < int(min_component_pixels):
        return comp_bool
    own = np.asarray(owner_prob, dtype=np.float32)
    vals = own[comp_bool]
    if vals.size < int(min_component_pixels):
        return comp_bool

    # Adaptive threshold: high enough to drop neighboring curves, low enough to
    # keep weak endpoint evidence.  The floor prevents nearly-empty ownership
    # maps from erasing the component.
    thr = float(np.clip(np.percentile(vals, 45), 0.22, 0.42))
    core = comp_bool & (own >= thr)
    if int(core.sum()) < max(int(min_component_pixels), int(0.12 * comp_bool.sum())):
        thr = float(np.clip(np.percentile(vals, 32), 0.16, 0.34))
        core = comp_bool & (own >= thr)
    if int(core.sum()) < int(min_component_pixels):
        return comp_bool

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    core_u8 = cv2.morphologyEx(core.astype(np.uint8), cv2.MORPH_CLOSE, kernel, iterations=1)
    core_u8 = cv2.dilate(core_u8, kernel, iterations=1)
    owned = (core_u8.astype(bool) & comp_bool)
    owned = _largest_bool_component(owned, min_pixels=int(min_component_pixels), prefer_overlap=corridor)

    # If ownership made a tiny fragment, prefer the full component; endpoint
    # accuracy suffers more from truncation than from a small tail.
    if int(owned.sum()) < max(int(min_component_pixels), int(0.18 * comp_bool.sum())):
        return comp_bool
    if int((owned & np.asarray(corridor).astype(bool)).sum()) <= 0:
        return comp_bool
    return owned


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


def _mask_to_polyline_diameter_path(
    comp: np.ndarray,
    max_points: int,
    skeletonize_fn,
    fallback_fn,
) -> np.ndarray:
    """Trace the longest geodesic path in a component.

    This candidate is deliberately independent of query endpoints.  It is a
    useful guardrail when the query is close to the right curve but its start or
    end point is biased inward, because the graph diameter usually recovers the
    visible component endpoints.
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
    if len(candidates) > 384:
        pts = coords[candidates][:, [1, 0]].astype(np.float32)
        center = pts.mean(axis=0, keepdims=True)
        far = np.argsort(np.linalg.norm(pts - center, axis=1))[-384:]
        candidates = candidates[far]
    if len(candidates) < 2:
        return fallback_fn(torch.from_numpy(comp.astype(np.float32)), simplify_epsilon=0.25, max_points=max_points)

    dist, predecessors = dijkstra(graph, indices=candidates, return_predecessors=True, directed=False)
    cand_dist = dist[:, candidates]
    finite = np.isfinite(cand_dist)
    if not bool(finite.any()):
        return fallback_fn(torch.from_numpy(comp.astype(np.float32)), simplify_epsilon=0.25, max_points=max_points)
    flat = int(np.nanargmax(np.where(finite, cand_dist, -1.0)))
    si, end_col = divmod(flat, cand_dist.shape[1])
    sidx = int(candidates[int(si)])
    eidx = int(candidates[int(end_col)])
    path = _reconstruct_graph_path(predecessors[int(si)], sidx, eidx, max_len=n + 1)
    if path is None or len(path) < 2:
        return fallback_fn(torch.from_numpy(comp.astype(np.float32)), simplify_epsilon=0.25, max_points=max_points)
    pts = coords[path][:, [1, 0]].astype(np.float32)
    return _resample_polyline_exact(pts, int(max_points)).astype(np.float32)


def _mask_to_polyline_endpoint_path(
    comp: np.ndarray,
    endpoint_heat: Optional[np.ndarray],
    max_points: int,
    skeletonize_fn,
    fallback_fn,
) -> np.ndarray:
    """Trace a component by preferring graph endpoints with high endpoint heat.

    Unlike query-guided tracing, this is curve-first: the dense mask defines the
    graph, and the endpoint head only chooses the two visible ends of the path.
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
    graph_endpoints = np.where(degrees <= 1)[0]
    endpoint_scores = np.zeros(n, dtype=np.float32)
    if endpoint_heat is not None:
        heat = np.asarray(endpoint_heat, dtype=np.float32)
        if heat.shape[:2] != (h, w):
            heat = cv2.resize(heat, (w, h), interpolation=cv2.INTER_LINEAR)
        endpoint_scores = heat[coords[:, 0], coords[:, 1]].astype(np.float32)
    hot_count = min(max(8, int(0.04 * n)), min(n, 96))
    hot_nodes = np.argsort(endpoint_scores)[-hot_count:] if hot_count > 0 else np.zeros(0, dtype=np.int64)
    candidates = np.unique(np.concatenate([graph_endpoints, hot_nodes])).astype(np.int64)
    if len(candidates) > 512:
        cand_scores = endpoint_scores[candidates]
        pts = coords[candidates][:, [1, 0]].astype(np.float32)
        center = pts.mean(axis=0, keepdims=True)
        spread = np.linalg.norm(pts - center, axis=1)
        keep = np.argsort(cand_scores + 0.002 * spread)[-512:]
        candidates = candidates[keep]
    if len(candidates) < 2:
        return _mask_to_polyline_diameter_path(comp, max_points, skeletonize_fn, fallback_fn)

    dist, predecessors = dijkstra(graph, indices=candidates, return_predecessors=True, directed=False)
    cand_dist = dist[:, candidates]
    finite = np.isfinite(cand_dist)
    if not bool(finite.any()):
        return _mask_to_polyline_diameter_path(comp, max_points, skeletonize_fn, fallback_fn)

    cand_ep = endpoint_scores[candidates]
    min_len = max(8.0, 0.18 * float(np.sqrt(float(comp.sum()))))
    scores = cand_dist + 36.0 * (cand_ep[:, None] + cand_ep[None, :])
    scores = np.where(finite & (cand_dist >= min_len), scores, -1e9)
    np.fill_diagonal(scores, -1e9)
    if float(np.max(scores)) <= -1e8:
        return _mask_to_polyline_diameter_path(comp, max_points, skeletonize_fn, fallback_fn)

    flat = int(np.argmax(scores))
    si, end_col = divmod(flat, scores.shape[1])
    sidx = int(candidates[int(si)])
    eidx = int(candidates[int(end_col)])
    path = _reconstruct_graph_path(predecessors[int(si)], sidx, eidx, max_len=n + 1)
    if path is None or len(path) < 2:
        return _mask_to_polyline_diameter_path(comp, max_points, skeletonize_fn, fallback_fn)
    pts = coords[path][:, [1, 0]].astype(np.float32)
    return _resample_polyline_exact(pts, int(max_points)).astype(np.float32)


def _polyline_color_consistency_np(pts_xy: np.ndarray, color_lab: Optional[np.ndarray]) -> float:
    if color_lab is None:
        return 0.0
    pts = np.asarray(pts_xy, dtype=np.float32)
    if pts.ndim != 2 or pts.shape[0] < 4:
        return 0.0
    h, w = color_lab.shape[:2]
    rs = _resample_polyline_exact(pts, max(32, min(192, int(pts.shape[0]))))
    yy = np.clip(np.rint(rs[:, 1]).astype(np.int32), 0, h - 1)
    xx = np.clip(np.rint(rs[:, 0]).astype(np.int32), 0, w - 1)
    vals = np.asarray(color_lab, dtype=np.float32)[yy, xx]
    if vals.shape[0] < 4:
        return 0.0
    med = np.median(vals, axis=0, keepdims=True)
    dev = np.linalg.norm(vals - med, axis=1)
    step = np.linalg.norm(vals[1:] - vals[:-1], axis=1)
    dev_ref = float(np.percentile(dev, 75)) if dev.size else 0.0
    step_ref = float(np.percentile(step, 75)) if step.size else dev_ref
    dev_score = float(np.exp(-dev_ref / 0.16))
    step_score = float(np.exp(-step_ref / 0.10)) if step.size else dev_score
    return float(np.clip(0.65 * dev_score + 0.35 * step_score, 0.0, 1.0))


def _path_smoothness_np(pts_xy: np.ndarray) -> float:
    pts = np.asarray(pts_xy, dtype=np.float32)
    if pts.ndim != 2 or pts.shape[0] < 5:
        return 0.0
    rs = _resample_polyline_exact(pts, max(32, min(160, int(pts.shape[0]))))
    tang = rs[2:] - rs[:-2]
    norm = np.linalg.norm(tang, axis=1, keepdims=True)
    valid = norm[:, 0] > 1e-4
    if int(valid.sum()) < 3:
        return 0.0
    unit = tang[valid] / norm[valid]
    if unit.shape[0] < 2:
        return 0.0
    continuity = np.sum(unit[1:] * unit[:-1], axis=1)
    return float(np.clip(0.5 + 0.5 * float(np.mean(continuity)), 0.0, 1.0))


def _path_x_monotonicity_np(pts_xy: np.ndarray) -> float:
    pts = np.asarray(pts_xy, dtype=np.float32)
    if pts.ndim != 2 or pts.shape[0] < 4:
        return 0.0
    rs = _resample_polyline_exact(pts, max(32, min(160, int(pts.shape[0]))))
    dx = np.diff(rs[:, 0])
    total = float(np.sum(np.abs(dx)))
    if total <= 1e-4:
        return 0.0
    # Most target curves are y=f(x); this polarity-invariant score penalizes
    # looped/backtracking traces without assuming left-to-right ordering.
    return float(np.clip(abs(float(rs[-1, 0] - rs[0, 0])) / total, 0.0, 1.0))


def _path_direction_consistency_np(pts_xy: np.ndarray, direction_field: Optional[np.ndarray]) -> float:
    if direction_field is None:
        return 0.0
    dirs = np.asarray(direction_field, dtype=np.float32)
    if dirs.ndim != 3 or dirs.shape[0] < 2:
        return 0.0
    pts = np.asarray(pts_xy, dtype=np.float32)
    if pts.ndim != 2 or pts.shape[0] < 5:
        return 0.0
    h, w = dirs.shape[-2:]
    rs = _resample_polyline_exact(pts, max(32, min(160, int(pts.shape[0]))))
    tang = rs[2:] - rs[:-2]
    mid = rs[1:-1]
    tang_norm = np.linalg.norm(tang, axis=1, keepdims=True)
    valid_t = tang_norm[:, 0] > 1e-4
    if int(valid_t.sum()) < 3:
        return 0.0
    yy = np.clip(np.rint(mid[:, 1]).astype(np.int32), 0, h - 1)
    xx = np.clip(np.rint(mid[:, 0]).astype(np.int32), 0, w - 1)
    pred = dirs[:2, yy, xx].T
    pred_norm = np.linalg.norm(pred, axis=1, keepdims=True)
    valid = valid_t & (pred_norm[:, 0] > 1e-4)
    if int(valid.sum()) < 3:
        return 0.0
    tangent_unit = tang[valid] / tang_norm[valid]
    pred_unit = pred[valid] / pred_norm[valid]
    # The direction head is trained without arrow polarity, so both signs match.
    align = np.abs(np.sum(tangent_unit * pred_unit, axis=1))
    return float(np.clip(float(np.mean(align)), 0.0, 1.0))


def _polyline_length_np(pts_xy: np.ndarray) -> float:
    pts = np.asarray(pts_xy, dtype=np.float32)
    if pts.ndim != 2 or pts.shape[0] < 2:
        return 0.0
    return float(np.linalg.norm(pts[1:] - pts[:-1], axis=1).sum())


def _polyline_extent_np(pts_xy: np.ndarray) -> Tuple[float, float, float, float, float]:
    pts = np.asarray(pts_xy, dtype=np.float32)
    if pts.ndim != 2 or pts.shape[0] < 1:
        return 0.0, 0.0, 0.0, 0.0, 0.0
    x0, y0 = np.min(pts, axis=0)
    x1, y1 = np.max(pts, axis=0)
    return (
        float(max(0.0, x1 - x0)),
        float(max(0.0, y1 - y0)),
        float(0.5 * (x0 + x1)),
        float(0.5 * (y0 + y1)),
        _polyline_length_np(pts),
    )


def _legend_like_short_path_np(pts_xy: np.ndarray, height: int, width: int) -> bool:
    """Reject compact legend/marker samples without suppressing real traces.

    Real chart curves usually span a meaningful fraction of the plotting area.
    Legend samples and marker snippets are short, compact, and often live in
    the top/right caption region.  This intentionally avoids using validation
    labels; it only inspects the predicted path geometry.
    """
    span_x, span_y, cx, cy, length = _polyline_extent_np(pts_xy)
    h = max(float(height), 1.0)
    w = max(float(width), 1.0)
    compact = span_x < 0.22 * w and span_y < 0.18 * h and length < max(28.0, 0.18 * w)
    top_right = cx > 0.58 * w and cy < 0.34 * h
    top_caption = cy < 0.16 * h and span_y < 0.08 * h and span_x < 0.32 * w
    edge_snippet = (cx < 0.10 * w or cx > 0.90 * w or cy < 0.10 * h) and length < max(22.0, 0.11 * w)
    tiny = span_x < 0.10 * w and span_y < 0.10 * h and length < max(18.0, 0.08 * w)
    return bool((compact and (top_right or top_caption)) or edge_snippet or (tiny and (top_right or top_caption)))


def _polyline_color_proto_np(pts_xy: np.ndarray, color_lab: Optional[np.ndarray]) -> Tuple[Optional[np.ndarray], float]:
    if color_lab is None:
        return None, 0.0
    pts = np.asarray(pts_xy, dtype=np.float32)
    if pts.ndim != 2 or pts.shape[0] < 4:
        return None, 0.0
    h, w = color_lab.shape[:2]
    rs = _resample_polyline_exact(pts, max(24, min(128, int(pts.shape[0]))))
    yy = np.clip(np.rint(rs[:, 1]).astype(np.int32), 0, h - 1)
    xx = np.clip(np.rint(rs[:, 0]).astype(np.int32), 0, w - 1)
    vals = np.asarray(color_lab, dtype=np.float32)[yy, xx]
    if vals.shape[0] < 4:
        return None, 0.0
    med = np.median(vals, axis=0).astype(np.float32)
    dev = np.linalg.norm(vals - med.reshape(1, 3), axis=1)
    dev_ref = float(np.percentile(dev, 75)) if dev.size else 0.0
    reliability = float(np.exp(-dev_ref / 0.18))
    return med, float(np.clip(reliability, 0.0, 1.0))


def _same_color_group_np(
    proto: Optional[np.ndarray],
    color_rel: float,
    kept_protos: List[np.ndarray],
    thresh: float = 0.15,
) -> bool:
    if proto is None or float(color_rel) < 0.16 or not kept_protos:
        return False
    p = np.asarray(proto, dtype=np.float32)
    return any(float(np.linalg.norm(p - np.asarray(kp, dtype=np.float32))) < float(thresh) for kp in kept_protos)


def _endpoint_gap_np(a: np.ndarray, b: np.ndarray) -> float:
    aa = np.asarray(a, dtype=np.float32)
    bb = np.asarray(b, dtype=np.float32)
    if aa.ndim != 2 or bb.ndim != 2 or aa.shape[0] < 1 or bb.shape[0] < 1:
        return 1e9
    pts_a = (aa[0], aa[-1])
    pts_b = (bb[0], bb[-1])
    return float(min(np.linalg.norm(pa - pb) for pa in pts_a for pb in pts_b))


def _y_band_overlap_np(a: np.ndarray, b: np.ndarray, height: int) -> float:
    aa = np.asarray(a, dtype=np.float32)
    bb = np.asarray(b, dtype=np.float32)
    if aa.ndim != 2 or bb.ndim != 2 or aa.shape[0] < 1 or bb.shape[0] < 1:
        return 0.0
    ay0, ay1 = float(np.min(aa[:, 1])), float(np.max(aa[:, 1]))
    by0, by1 = float(np.min(bb[:, 1])), float(np.max(bb[:, 1]))
    inter = max(0.0, min(ay1, by1) - max(ay0, by0))
    denom = max(4.0, min(max(ay1 - ay0, 1.0), max(by1 - by0, 1.0)), 0.018 * float(max(height, 1)))
    return float(np.clip(inter / denom, 0.0, 1.0))


def _same_color_curve_conflict_np(
    pts: np.ndarray,
    proto: Optional[np.ndarray],
    color_rel: float,
    kept_items: List[Tuple[np.ndarray, np.ndarray]],
    height: int,
    color_thresh: float = 0.15,
) -> bool:
    """Suppress only same-color candidates that occupy the same y band.

    V39 used a strict one-curve-per-color rule.  That reduced duplicate count
    but deleted real curves on stacked charts where several traces share very
    similar colors.  A same-color candidate is now considered conflicting only
    when it also overlaps an already selected trajectory band.
    """
    if proto is None or float(color_rel) < 0.16:
        return False
    p = np.asarray(proto, dtype=np.float32)
    pts_arr = np.asarray(pts, dtype=np.float32)
    for kept_proto, kept_pts in kept_items:
        if float(np.linalg.norm(p - np.asarray(kept_proto, dtype=np.float32))) >= float(color_thresh):
            continue
        band_overlap = _y_band_overlap_np(pts_arr, kept_pts, int(height))
        gap = _endpoint_gap_np(pts_arr, kept_pts)
        if band_overlap >= 0.18 or gap <= max(8.0, 0.022 * float(max(height, 1))):
            return True
    return False


def _axis_like_path_np(pts_xy: np.ndarray, height: int, width: int) -> bool:
    pts = np.asarray(pts_xy, dtype=np.float32)
    if pts.ndim != 2 or pts.shape[0] < 2:
        return False
    span_x, span_y, cx, cy, length = _polyline_extent_np(pts)
    h = max(float(height), 1.0)
    w = max(float(width), 1.0)
    near_left_right = cx < 0.075 * w or cx > 0.925 * w
    near_top_bottom = cy < 0.075 * h or cy > 0.925 * h
    vertical_axis = near_left_right and span_y > 0.45 * h and span_x < 0.055 * w
    horizontal_axis = near_top_bottom and span_x > 0.45 * w and span_y < 0.055 * h
    long_frame = length > 0.50 * max(h, w) and (vertical_axis or horizontal_axis)
    return bool(long_frame)


def _estimate_distinct_candidate_count_np(
    candidates: Sequence[Tuple[float, np.ndarray, np.ndarray]],
    color_lab: Optional[np.ndarray],
    height: int,
    width: int,
    top_k: int,
) -> int:
    groups: List[Tuple[Optional[np.ndarray], np.ndarray]] = []
    max_groups = max(1, int(top_k))
    h = max(float(height), 1.0)
    for score, _comp, pts_xy in sorted(candidates, key=lambda x: float(x[0]), reverse=True):
        if len(groups) >= max_groups:
            break
        pts = np.asarray(pts_xy, dtype=np.float32)
        if pts.ndim != 2 or pts.shape[0] < 2:
            continue
        if _legend_like_short_path_np(pts, height, width) or _axis_like_path_np(pts, height, width):
            continue
        proto, color_rel = _polyline_color_proto_np(pts, color_lab)
        proto_keep: Optional[np.ndarray] = None
        if proto is not None and float(color_rel) >= 0.16:
            proto_keep = np.asarray(proto, dtype=np.float32)
        conflict = False
        for kept_proto, kept_pts in groups:
            band_overlap = _y_band_overlap_np(pts, kept_pts, int(height))
            gap = _endpoint_gap_np(pts, kept_pts)
            same_color = (
                proto_keep is not None
                and kept_proto is not None
                and float(np.linalg.norm(proto_keep - np.asarray(kept_proto, dtype=np.float32))) < 0.15
            )
            if same_color and (band_overlap >= 0.18 or gap <= max(8.0, 0.022 * h)):
                conflict = True
                break
            if band_overlap >= 0.58 and gap <= max(14.0, 0.040 * h):
                conflict = True
                break
        if not conflict:
            groups.append((proto_keep, pts))
    return int(len(groups))


def _sample_line_mean_np(field: Optional[np.ndarray], p0: np.ndarray, p1: np.ndarray, num: int = 24) -> float:
    if field is None:
        return 0.0
    arr = np.asarray(field, dtype=np.float32)
    if arr.ndim != 2:
        return 0.0
    h, w = arr.shape
    t = np.linspace(0.0, 1.0, max(2, int(num)), dtype=np.float32).reshape(-1, 1)
    pts = (1.0 - t) * np.asarray(p0, dtype=np.float32).reshape(1, 2) + t * np.asarray(p1, dtype=np.float32).reshape(1, 2)
    yy = np.clip(np.rint(pts[:, 1]).astype(np.int32), 0, h - 1)
    xx = np.clip(np.rint(pts[:, 0]).astype(np.int32), 0, w - 1)
    return float(arr[yy, xx].mean()) if yy.size else 0.0


def _polyline_heat_mean_np(pts_xy: np.ndarray, heat: Optional[np.ndarray]) -> float:
    if heat is None:
        return 0.0
    arr = np.asarray(heat, dtype=np.float32)
    if arr.ndim != 2:
        return 0.0
    pts = np.asarray(pts_xy, dtype=np.float32)
    if pts.ndim != 2 or pts.shape[0] < 1:
        return 0.0
    h, w = arr.shape
    rs = _resample_polyline_exact(pts, max(16, min(192, int(pts.shape[0]))))
    yy = np.clip(np.rint(rs[:, 1]).astype(np.int32), 0, h - 1)
    xx = np.clip(np.rint(rs[:, 0]).astype(np.int32), 0, w - 1)
    return float(arr[yy, xx].mean()) if yy.size else 0.0


def _heat_reliable_np(heat: Optional[np.ndarray], min_contrast: float = 0.12, min_peak: float = 0.45) -> bool:
    if heat is None:
        return False
    arr = np.asarray(heat, dtype=np.float32)
    if arr.ndim != 2 or arr.size == 0:
        return False
    p99 = float(np.percentile(arr, 99))
    p50 = float(np.percentile(arr, 50))
    return bool((p99 - p50) >= float(min_contrast) and p99 >= float(min_peak))


def _legend_heat_reliable_np(heat: Optional[np.ndarray]) -> bool:
    """Accept legend suppression only when the predicted heatmap is localized.

    The legend head is new in v39, so old checkpoints initialize it randomly.
    Random or globally high heatmaps must not suppress real curves during
    evaluation; a useful legend map should be high-contrast and occupy only a
    small fraction of the image.
    """
    if heat is None:
        return False
    arr = np.asarray(heat, dtype=np.float32)
    if arr.ndim != 2 or arr.size == 0:
        return False
    p99 = float(np.percentile(arr, 99))
    p50 = float(np.percentile(arr, 50))
    area05 = float((arr > 0.50).mean())
    area06 = float((arr > 0.60).mean())
    return bool(
        (p99 - p50) >= 0.12
        and p99 >= 0.55
        and 1e-5 <= area05 <= 0.12
        and area06 <= 0.08
    )


def _sample_line_color_affinity_np(
    color_lab: Optional[np.ndarray],
    p0: np.ndarray,
    p1: np.ndarray,
    proto: Optional[np.ndarray],
    num: int = 24,
) -> float:
    if color_lab is None or proto is None:
        return 0.0
    lab = np.asarray(color_lab, dtype=np.float32)
    if lab.ndim != 3 or lab.shape[2] < 3:
        return 0.0
    h, w = lab.shape[:2]
    t = np.linspace(0.0, 1.0, max(2, int(num)), dtype=np.float32).reshape(-1, 1)
    pts = (1.0 - t) * np.asarray(p0, dtype=np.float32).reshape(1, 2) + t * np.asarray(p1, dtype=np.float32).reshape(1, 2)
    yy = np.clip(np.rint(pts[:, 1]).astype(np.int32), 0, h - 1)
    xx = np.clip(np.rint(pts[:, 0]).astype(np.int32), 0, w - 1)
    vals = lab[yy, xx]
    if vals.size == 0:
        return 0.0
    dist = np.linalg.norm(vals - np.asarray(proto, dtype=np.float32).reshape(1, 3), axis=1)
    return float(np.clip(np.exp(-float(np.median(dist)) / 0.18), 0.0, 1.0))


def _endpoint_tangent_np(pts_xy: np.ndarray, side: int) -> np.ndarray:
    pts = np.asarray(pts_xy, dtype=np.float32)
    if pts.ndim != 2 or pts.shape[0] < 2:
        return np.zeros(2, dtype=np.float32)
    k = min(5, pts.shape[0] - 1)
    if int(side) <= 0:
        vec = pts[0] - pts[k]
    else:
        vec = pts[-1] - pts[-1 - k]
    norm = float(np.linalg.norm(vec))
    if norm <= 1e-6:
        return np.zeros(2, dtype=np.float32)
    return (vec / norm).astype(np.float32)


def _orient_for_endpoint_np(pts_xy: np.ndarray, endpoint_side: int, want_endpoint_at_end: bool) -> np.ndarray:
    pts = np.asarray(pts_xy, dtype=np.float32)
    if pts.ndim != 2:
        return pts
    side = 0 if int(endpoint_side) <= 0 else 1
    if bool(want_endpoint_at_end):
        return pts.copy() if side == 1 else pts[::-1].copy()
    return pts.copy() if side == 0 else pts[::-1].copy()


def _bridge_polyline_np(a: np.ndarray, b: np.ndarray, side_a: int, side_b: int) -> np.ndarray:
    aa = _orient_for_endpoint_np(a, side_a, want_endpoint_at_end=True)
    bb = _orient_for_endpoint_np(b, side_b, want_endpoint_at_end=False)
    if aa.ndim != 2 or bb.ndim != 2 or aa.shape[0] < 1 or bb.shape[0] < 1:
        return np.zeros((0, 2), dtype=np.float32)
    if np.linalg.norm(aa[-1] - bb[0]) <= 1e-3:
        return np.concatenate([aa, bb[1:]], axis=0).astype(np.float32)
    return np.concatenate([aa, bb], axis=0).astype(np.float32)


def _best_gap_link_np(
    a: np.ndarray,
    b: np.ndarray,
    proto: Optional[np.ndarray],
    center_prob: np.ndarray,
    direction_field: Optional[np.ndarray],
    color_lab: Optional[np.ndarray],
    diag: float,
) -> Tuple[float, int, int, float]:
    pts_a = np.asarray(a, dtype=np.float32)
    pts_b = np.asarray(b, dtype=np.float32)
    if pts_a.ndim != 2 or pts_b.ndim != 2 or pts_a.shape[0] < 2 or pts_b.shape[0] < 2:
        return -1.0, 1, 0, 1e9
    max_gap = max(10.0, min(42.0, 0.065 * float(diag)))
    corner_gap = max(7.0, min(24.0, 0.038 * float(diag)))
    best = (-1.0, 1, 0, 1e9)
    for side_a, pa in ((0, pts_a[0]), (1, pts_a[-1])):
        ta = _endpoint_tangent_np(pts_a, side_a)
        for side_b, pb in ((0, pts_b[0]), (1, pts_b[-1])):
            tb_in = -_endpoint_tangent_np(pts_b, side_b)
            gap_vec = np.asarray(pb - pa, dtype=np.float32)
            gap = float(np.linalg.norm(gap_vec))
            if gap <= 1e-4 or gap > max_gap:
                continue
            bridge = gap_vec / max(gap, 1e-6)
            dir_a = max(0.0, float(np.dot(ta, bridge))) if np.linalg.norm(ta) > 0 else 0.0
            dir_b = max(0.0, float(np.dot(tb_in, bridge))) if np.linalg.norm(tb_in) > 0 else 0.0
            tangent_compat = max(0.0, float(np.dot(ta, tb_in))) if np.linalg.norm(ta) > 0 and np.linalg.norm(tb_in) > 0 else 0.0
            direction_score = 0.42 * dir_a + 0.42 * dir_b + 0.16 * tangent_compat
            gap_score = float(np.exp(-gap / max(7.0, 0.022 * float(diag))))
            bridge_center = _sample_line_mean_np(center_prob, pa, pb, num=max(8, int(gap) + 1))
            bridge_color = _sample_line_color_affinity_np(color_lab, pa, pb, proto, num=max(8, int(gap) + 1))
            # A dashed gap often crosses white background, so low color affinity
            # is not fatal unless the gap also has high centerline support, which
            # suggests the bridge is riding along another curve.
            cross_color_penalty = max(0.0, bridge_center - 0.30) * max(0.0, 1.0 - bridge_color)
            smooth_link = (
                0.36 * direction_score
                + 0.24 * gap_score
                + 0.22 * bridge_color
                + 0.12 * bridge_center
                - 0.22 * cross_color_penalty
            )
            corner_bonus = 0.0
            if gap <= corner_gap:
                corner_bonus = 0.12 * bridge_color + 0.10 * gap_score + 0.06 * bridge_center
            score = float(smooth_link + corner_bonus)
            if score > best[0]:
                best = (score, int(side_a), int(side_b), gap)
    return best


def _color_grouped_coherent_candidates(
    candidates: List[Tuple[float, np.ndarray, np.ndarray]],
    center_prob: np.ndarray,
    direction_field: Optional[np.ndarray],
    color_lab: Optional[np.ndarray],
    score_floor: float,
    top_k: int,
) -> List[Tuple[float, np.ndarray, np.ndarray]]:
    if not candidates or color_lab is None:
        return candidates
    h, w = np.asarray(center_prob).shape[:2]
    diag = float(np.hypot(float(h), float(w)))
    props: List[Dict[str, object]] = []
    for idx, (score, comp, pts) in enumerate(candidates):
        pts_arr = np.asarray(pts, dtype=np.float32)
        length = _polyline_length_np(pts_arr)
        proto, color_rel = _polyline_color_proto_np(pts_arr, color_lab)
        smooth = _path_smoothness_np(pts_arr)
        direction = _path_direction_consistency_np(pts_arr, direction_field)
        props.append({
            "idx": idx,
            "score": float(score),
            "comp": comp,
            "pts": pts_arr,
            "length": float(length),
            "proto": proto,
            "color_rel": float(color_rel),
            "smooth": float(smooth),
            "direction": float(direction),
        })

    groups: List[Dict[str, object]] = []
    for item in sorted(props, key=lambda x: float(x["length"]) * max(float(x["score"]), 0.05), reverse=True):
        proto = item["proto"]
        if proto is None or float(item["color_rel"]) < 0.16:
            groups.append({"proto": proto, "items": [item]})
            continue
        best_g = -1
        best_d = 1e9
        for gi, group in enumerate(groups):
            gproto = group.get("proto")
            if gproto is None:
                continue
            d = float(np.linalg.norm(np.asarray(proto, dtype=np.float32) - np.asarray(gproto, dtype=np.float32)))
            if d < best_d:
                best_d = d
                best_g = gi
        # Keep color clusters fairly tight.  Low-reliability candidates are
        # kept separate, and same-color traces in clearly separated y-bands are
        # not merged; stacked charts often reuse very similar colors.
        merge_thresh = 0.14
        merge_by_band = False
        if best_g >= 0 and best_d <= merge_thresh:
            group_items = list(groups[best_g].get("items", []))
            merge_by_band = any(
                _y_band_overlap_np(np.asarray(item["pts"], dtype=np.float32), np.asarray(gitem["pts"], dtype=np.float32), h) >= 0.12
                or _endpoint_gap_np(np.asarray(item["pts"], dtype=np.float32), np.asarray(gitem["pts"], dtype=np.float32)) <= max(10.0, 0.025 * diag)
                for gitem in group_items
            )
        if best_g >= 0 and best_d <= merge_thresh and merge_by_band:
            group = groups[best_g]
            group["items"].append(item)
            protos = [np.asarray(it["proto"], dtype=np.float32) for it in group["items"] if it.get("proto") is not None]
            weights = [max(float(it.get("length", 1.0)), 1.0) * max(float(it.get("color_rel", 0.0)), 0.05) for it in group["items"] if it.get("proto") is not None]
            if protos and weights:
                group["proto"] = np.average(np.stack(protos, axis=0), axis=0, weights=np.asarray(weights, dtype=np.float32)).astype(np.float32)
        else:
            groups.append({"proto": proto, "items": [item]})

    out: List[Tuple[float, np.ndarray, np.ndarray]] = []
    blank_comp = np.zeros_like(np.asarray(center_prob), dtype=bool)
    min_chain_len = max(10.0, 0.05 * float(w))
    min_isolated_len = max(14.0, 0.08 * float(w))

    for group in groups:
        items = list(group["items"])
        proto = group.get("proto")
        unused = set(range(len(items)))
        chains: List[Tuple[float, float, np.ndarray, int, float]] = []
        while unused:
            seed_local = max(
                unused,
                key=lambda i: float(items[i]["score"]) + 0.0025 * float(items[i]["length"]) + 0.04 * float(items[i]["color_rel"]),
            )
            unused.remove(seed_local)
            chain_pts = np.asarray(items[seed_local]["pts"], dtype=np.float32)
            chain_scores = [float(items[seed_local]["score"])]
            chain_color = [float(items[seed_local]["color_rel"])]
            chain_parts = 1
            while unused and chain_parts < 24:
                best_link = (-1.0, -1, 1, 0, 1e9, np.zeros((0, 2), dtype=np.float32))
                for j in list(unused):
                    link_score, side_chain, side_j, gap = _best_gap_link_np(
                        chain_pts,
                        np.asarray(items[j]["pts"], dtype=np.float32),
                        proto if proto is not None else items[j].get("proto"),
                        center_prob,
                        direction_field,
                        color_lab,
                        diag,
                    )
                    if link_score > best_link[0]:
                        bridged = _bridge_polyline_np(chain_pts, np.asarray(items[j]["pts"], dtype=np.float32), side_chain, side_j)
                        best_link = (float(link_score), int(j), int(side_chain), int(side_j), float(gap), bridged)
                if best_link[1] < 0:
                    break
                # Direction and color are soft evidence: allow imperfect links
                # so dashed curves and sharp local turns can reconnect, but
                # still reject weak long bridges.
                if best_link[0] < 0.26:
                    break
                j = int(best_link[1])
                chain_pts = np.asarray(best_link[5], dtype=np.float32)
                chain_scores.append(float(items[j]["score"]) + 0.22 * float(best_link[0]))
                chain_color.append(float(items[j]["color_rel"]))
                chain_parts += 1
                unused.remove(j)
            chain_len = _polyline_length_np(chain_pts)
            chain_color_rel = float(np.mean(chain_color)) if chain_color else 0.0
            chain_score = float(np.mean(chain_scores)) + 0.0015 * min(chain_len, float(w)) + 0.04 * chain_color_rel
            chains.append((chain_score, chain_len, chain_pts, chain_parts, chain_color_rel))

        if not chains:
            continue
        group_main_len = max(length for _score, length, _pts, _parts, _color_rel in chains)
        best_chain: Optional[Tuple[float, np.ndarray]] = None
        for chain_score, chain_len, chain_pts, chain_parts, chain_color_rel in chains:
            if chain_len < max(6.0, 0.025 * float(w)):
                continue
            length_ratio = chain_len / max(group_main_len, 1.0)
            color_penalty = 0.06 * max(0.0, 0.22 - float(chain_color_rel)) / 0.22
            short_penalty = 0.08 * max(0.0, 1.0 - chain_len / max(min_chain_len, 1.0))
            dashed_bonus = 0.035 if int(chain_parts) >= 2 else 0.0
            isolated_bonus = 0.025 if chain_len >= min_isolated_len else 0.0
            adjusted = (
                float(chain_score)
                + 0.055 * min(1.0, float(length_ratio))
                + dashed_bonus
                + isolated_bonus
                - color_penalty
                - short_penalty
            )
            if best_chain is None or adjusted > best_chain[0]:
                best_chain = (float(adjusted), chain_pts.astype(np.float32))
        if best_chain is not None:
            out.append((float(best_chain[0]), blank_comp, best_chain[1]))

    if not out:
        return candidates
    out.sort(key=lambda x: x[0], reverse=True)
    kept: List[Tuple[float, np.ndarray, np.ndarray]] = []
    kept_norm: List[Tensor] = []
    kept_color_items: List[Tuple[np.ndarray, np.ndarray]] = []
    for score, comp, pts in out:
        rs = _resample_polyline_exact(np.asarray(pts, dtype=np.float32), 192)
        norm = rs.copy()
        norm[:, 0] /= max(float(w - 1), 1.0)
        norm[:, 1] /= max(float(h - 1), 1.0)
        poly_t = torch.from_numpy(np.clip(norm, 0.0, 1.0).astype(np.float32))
        if _polyline_duplicate(poly_t, kept_norm, thresh=0.014, use_overlap=True):
            continue
        proto, color_rel = _polyline_color_proto_np(np.asarray(pts, dtype=np.float32), color_lab)
        if _same_color_curve_conflict_np(np.asarray(pts, dtype=np.float32), proto, color_rel, kept_color_items, h, color_thresh=0.15):
            continue
        kept_norm.append(poly_t)
        kept.append((float(score), comp, pts))
        if proto is not None and float(color_rel) >= 0.16:
            kept_color_items.append((np.asarray(proto, dtype=np.float32), np.asarray(pts, dtype=np.float32)))
        if len(kept) >= max(1, int(top_k) * 2):
            break

    # Guard against color clustering failures.  If all candidates collapsed into
    # too few color groups, recover high-scoring raw paths with distinct color
    # prototypes instead of letting a single long curve suppress the rest.
    min_recover = min(max(2, int(top_k) // 3), int(top_k), len(candidates))
    if len(kept) < min_recover:
        for score, comp, pts in sorted(candidates, key=lambda x: float(x[0]), reverse=True):
            rs = _resample_polyline_exact(np.asarray(pts, dtype=np.float32), 192)
            norm = rs.copy()
            norm[:, 0] /= max(float(w - 1), 1.0)
            norm[:, 1] /= max(float(h - 1), 1.0)
            poly_t = torch.from_numpy(np.clip(norm, 0.0, 1.0).astype(np.float32))
            if _polyline_duplicate(poly_t, kept_norm, thresh=0.014, use_overlap=True):
                continue
            proto, color_rel = _polyline_color_proto_np(np.asarray(pts, dtype=np.float32), color_lab)
            if _same_color_curve_conflict_np(np.asarray(pts, dtype=np.float32), proto, color_rel, kept_color_items, h, color_thresh=0.15):
                continue
            kept_norm.append(poly_t)
            kept.append((float(score) * 0.98, comp, pts))
            if proto is not None and float(color_rel) >= 0.16:
                kept_color_items.append((np.asarray(proto, dtype=np.float32), np.asarray(pts, dtype=np.float32)))
            if len(kept) >= min_recover or len(kept) >= int(top_k):
                break
    return kept if kept else candidates


def _component_endpoint_pair_paths(
    comp: np.ndarray,
    center_prob: np.ndarray,
    endpoint_heat: Optional[np.ndarray],
    max_points: int,
    skeletonize_fn,
    fallback_fn,
    color_lab: Optional[np.ndarray] = None,
    direction_field: Optional[np.ndarray] = None,
    crossing_heat: Optional[np.ndarray] = None,
    max_paths: int = 12,
) -> List[Tuple[float, np.ndarray]]:
    """Return several plausible instance paths from one dense component.

    A single connected centerline component can contain multiple chart curves
    touching or crossing.  This helper enumerates endpoint-to-endpoint graph
    paths so final extraction can keep several per-curve candidates instead of
    collapsing the component into one diameter path.
    """
    skel = skeletonize_fn(comp.astype(np.float32))
    coords = np.argwhere(skel > 0)
    n = len(coords)
    if n < 2:
        return []
    try:
        from scipy.sparse import csr_matrix
        from scipy.sparse.csgraph import dijkstra
    except Exception:
        pts = _mask_to_polyline_endpoint_path(comp, endpoint_heat, max_points, skeletonize_fn, fallback_fn)
        return [(0.0, pts)] if pts.ndim == 2 and pts.shape[0] >= 2 else []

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
        pts = fallback_fn(torch.from_numpy(comp.astype(np.float32)), simplify_epsilon=0.25, max_points=max_points)
        return [(0.0, pts)] if pts.ndim == 2 and pts.shape[0] >= 2 else []

    graph = csr_matrix((data, (rows, cols)), shape=(n, n))
    endpoint_scores = np.zeros(n, dtype=np.float32)
    if endpoint_heat is not None:
        heat = np.asarray(endpoint_heat, dtype=np.float32)
        if heat.shape[:2] != (h, w):
            heat = cv2.resize(heat, (w, h), interpolation=cv2.INTER_LINEAR)
        endpoint_scores = heat[coords[:, 0], coords[:, 1]].astype(np.float32)
    center_vals = np.asarray(center_prob, dtype=np.float32)
    if center_vals.shape[:2] != (h, w):
        center_vals = cv2.resize(center_vals, (w, h), interpolation=cv2.INTER_LINEAR)
    crossing_vals = np.zeros(n, dtype=np.float32)
    node_cross = np.zeros(n, dtype=bool)
    if crossing_heat is not None:
        cross_arr = np.asarray(crossing_heat, dtype=np.float32)
        if cross_arr.shape[:2] != (h, w):
            cross_arr = cv2.resize(cross_arr, (w, h), interpolation=cv2.INTER_LINEAR)
        crossing_vals = cross_arr[coords[:, 0], coords[:, 1]].astype(np.float32)
        if _heat_reliable_np(cross_arr, min_contrast=0.08):
            hot_thr = max(0.35, float(np.percentile(crossing_vals, 92)) if crossing_vals.size else 0.35)
            node_cross = crossing_vals >= hot_thr

    graph_endpoints = np.where(degrees <= 1)[0]
    junctions = np.where((degrees >= 3) | node_cross)[0]
    ep_contrast = float(np.percentile(endpoint_scores, 98) - np.percentile(endpoint_scores, 50)) if n > 0 else 0.0
    hot_count = min(max(8, int(0.035 * n)), min(n, 72))
    hot_nodes = np.argsort(endpoint_scores)[-hot_count:] if ep_contrast >= 0.05 and hot_count > 0 else np.zeros(0, dtype=np.int64)
    candidates = np.unique(np.concatenate([graph_endpoints, hot_nodes])).astype(np.int64)
    if len(candidates) < 2:
        candidates = np.arange(n, dtype=np.int64)

    if len(candidates) > 56:
        pts = coords[candidates][:, [1, 0]].astype(np.float32)
        center = pts.mean(axis=0, keepdims=True)
        spread = np.linalg.norm(pts - center, axis=1)
        cand_scores = endpoint_scores[candidates] + 0.003 * spread + 0.02 * (degrees[candidates] <= 1)
        keep = np.argsort(cand_scores)[-56:]
        candidates = candidates[keep]
    if len(candidates) < 2:
        return []

    dist, predecessors = dijkstra(graph, indices=candidates, return_predecessors=True, directed=False)
    candidate_paths: List[Tuple[float, np.ndarray]] = []
    ys, xs = np.where(np.asarray(comp).astype(bool))
    if ys.size > 0:
        bbox_diag = float(np.hypot(float(xs.max() - xs.min() + 1), float(ys.max() - ys.min() + 1)))
    else:
        bbox_diag = float(np.sqrt(float(comp.sum())))
    min_len = max(10.0, 0.06 * bbox_diag)
    max_len = max(32.0, 2.20 * bbox_diag)
    for si, sidx in enumerate(candidates):
        # Use the most plausible endpoints for this source, not every pair.
        row = dist[si, candidates]
        finite = np.isfinite(row)
        if not bool(finite.any()):
            continue
        pair_score = row.copy()
        # Endpoint logits are still diffuse on many charts; use them as weak
        # hints, not as the dominant endpoint selector.
        pair_score += 10.0 * (endpoint_scores[int(sidx)] + endpoint_scores[candidates])
        pair_score += 3.0 * (float(degrees[int(sidx)] <= 1) + (degrees[candidates] <= 1).astype(np.float32))
        pair_score = np.where(finite & (row >= min_len) & (row <= max_len), pair_score, -1e9)
        pair_score[si] = -1e9
        for end_col in np.argsort(pair_score)[-6:]:
            if float(pair_score[int(end_col)]) <= -1e8:
                continue
            eidx = int(candidates[int(end_col)])
            path = _reconstruct_graph_path(predecessors[int(si)], int(sidx), eidx, max_len=n + 1)
            if path is None or len(path) < 2:
                continue
            path = np.asarray(path, dtype=np.int64)
            path_pts = coords[path][:, [1, 0]].astype(np.float32)
            rs = _resample_polyline_exact(path_pts, max(48, min(192, int(max_points))))
            yy = np.clip(np.rint(rs[:, 1]).astype(np.int32), 0, h - 1)
            xx = np.clip(np.rint(rs[:, 0]).astype(np.int32), 0, w - 1)
            c_score = float(center_vals[yy, xx].mean()) if yy.size else 0.0
            ep_pair = float(0.5 * (endpoint_scores[int(sidx)] + endpoint_scores[eidx]))
            color_score = _polyline_color_consistency_np(rs, color_lab)
            direction_score = _path_direction_consistency_np(rs, direction_field)
            smooth_score = _path_smoothness_np(rs)
            forward_score = _path_x_monotonicity_np(rs)
            crosses = int(np.isin(path, junctions).sum()) if len(junctions) else 0
            crossing_mean = float(crossing_vals[path].mean()) if crossing_vals.size else 0.0
            junction_penalty = min(0.30, 0.018 * float(crosses) + 0.08 * crossing_mean)
            path_len = float(row[int(end_col)])
            length_score = float(np.exp(-abs(path_len - 0.55 * max_len) / max(max_len, 1.0)))
            span_x, _span_y, _cx, _cy, _length = _polyline_extent_np(rs)
            backtrack_penalty = 0.0
            if span_x > 0.16 * float(w) and forward_score < 0.46:
                backtrack_penalty = 0.11 * (0.46 - forward_score) / 0.46
            score = (
                0.44 * c_score
                + 0.08 * ep_pair
                + 0.24 * color_score
                + 0.14 * direction_score
                + 0.06 * smooth_score
                + 0.04 * forward_score
                + 0.04 * length_score
                + 0.04 * float(degrees[int(sidx)] <= 1 and degrees[eidx] <= 1)
                - junction_penalty
                - backtrack_penalty
            )
            if crosses > 0:
                score += 0.10 * color_score + 0.07 * direction_score + 0.05 * smooth_score
            if crossing_mean > 0.20:
                score += 0.10 * color_score + 0.08 * direction_score
                score -= 0.12 * max(0.0, 1.0 - color_score) * max(crossing_mean, 0.30)
            candidate_paths.append((float(score), path_pts))

    if not candidate_paths:
        pts = _mask_to_polyline_endpoint_path(comp, endpoint_heat, max_points, skeletonize_fn, fallback_fn)
        return [(0.0, pts)] if pts.ndim == 2 and pts.shape[0] >= 2 else []

    candidate_paths.sort(key=lambda x: x[0], reverse=True)
    kept: List[Tuple[float, np.ndarray]] = []
    kept_norm: List[Tensor] = []
    for score, pts in candidate_paths:
        rs = _resample_polyline_exact(pts, int(max_points))
        norm = rs.copy()
        norm[:, 0] /= max(float(w - 1), 1.0)
        norm[:, 1] /= max(float(h - 1), 1.0)
        poly_t = torch.from_numpy(np.clip(norm, 0.0, 1.0).astype(np.float32))
        if _polyline_duplicate(poly_t, kept_norm, thresh=0.014, use_overlap=True):
            continue
        kept_norm.append(poly_t)
        kept.append((float(score), pts))
        if len(kept) >= int(max_paths):
            break
    return kept


@torch.no_grad()
def extract_curve_graph_trace_predictions(
    outputs: Dict[str, Tensor],
    centerline_thresh: float = 0.35,
    score_thresh: float = 0.35,
    top_k: int = 16,
    min_component_pixels: int = 12,
    polyline_points: int = 128,
    thickness: int = 2,
    nms_thresh: float = 0.014,
    images: Optional[Tensor] = None,
    use_morph_close: bool = False,
) -> Tuple[Tensor, List[Tensor], List[Tensor], List[Tensor]]:
    """Curve-first extraction from dense centerline, endpoint heat, and graph paths."""
    if "centerline_logits" not in outputs:
        return extract_polystroke_predictions(outputs, score_thresh=score_thresh, top_k=top_k, thickness=thickness)

    from curve_coordinates import mask_to_polyline
    try:
        from curve_coordinates import skeletonize_mask
    except Exception:
        def skeletonize_mask(mask):
            try:
                from skimage.morphology import skeletonize
                return skeletonize(np.asarray(mask) > 0.5).astype(bool)
            except Exception:
                return np.asarray(mask) > 0.5

    center_prob = torch.sigmoid(outputs["centerline_logits"]).float()
    endpoint_prob = torch.sigmoid(outputs["endpoint_logits"]).float() if "endpoint_logits" in outputs else None
    legend_prob = torch.sigmoid(outputs["legend_logits"]).float() if "legend_logits" in outputs else None
    crossing_prob = torch.sigmoid(outputs["crossing_logits"]).float() if "crossing_logits" in outputs else None
    if legend_prob is not None and legend_prob.shape[-2:] != center_prob.shape[-2:]:
        legend_prob = F.interpolate(legend_prob, size=center_prob.shape[-2:], mode="bilinear", align_corners=False)
    if crossing_prob is not None and crossing_prob.shape[-2:] != center_prob.shape[-2:]:
        crossing_prob = F.interpolate(crossing_prob, size=center_prob.shape[-2:], mode="bilinear", align_corners=False)
    direction_prob = None
    if "direction_logits" in outputs:
        direction_prob = F.normalize(outputs["direction_logits"].float(), dim=1, eps=1e-6)
        if direction_prob.shape[-2:] != center_prob.shape[-2:]:
            direction_prob = F.interpolate(direction_prob, size=center_prob.shape[-2:], mode="bilinear", align_corners=False)
    bsz, _c, height, width = center_prob.shape
    merged: List[Tensor] = []
    masks_list: List[Tensor] = []
    scores_list: List[Tensor] = []
    poly_list: List[Tensor] = []
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

    for b in range(bsz):
        prob_np = center_prob[b, 0].detach().cpu().numpy().astype(np.float32)
        legend_np = (
            legend_prob[b, 0].detach().cpu().numpy().astype(np.float32)
            if legend_prob is not None else None
        )
        crossing_np = (
            crossing_prob[b, 0].detach().cpu().numpy().astype(np.float32)
            if crossing_prob is not None else None
        )
        legend_reliable = _legend_heat_reliable_np(legend_np)
        # Never suppress the dense centerline field with the legend head.  V39
        # showed that even a mostly correct legend/crossing guard can erase real
        # curves.  Legend evidence is used only to down-rank compact candidates.
        trace_prob_np = prob_np
        crossing_trace_np = crossing_np if _heat_reliable_np(crossing_np, min_contrast=0.08) else None
        ep_np = (
            endpoint_prob[b, 0].detach().cpu().numpy().astype(np.float32)
            if endpoint_prob is not None else None
        )
        dir_np = (
            direction_prob[b].detach().cpu().numpy().astype(np.float32)
            if direction_prob is not None else None
        )
        color_lab = _image_to_lab_np(images[b], (height, width)) if images is not None else None
        base = float(centerline_thresh)
        thresholds = [
            max(base, 0.48),
            max(base, 0.42),
            base,
            max(0.24, base * 0.90),
            max(0.24, base * 0.82),
        ]
        candidates: List[Tuple[float, np.ndarray, np.ndarray]] = []
        seen: List[float] = []
        for thr in thresholds:
            thr = float(thr)
            if any(abs(thr - old) < 1e-6 for old in seen):
                continue
            seen.append(thr)
            binary = (trace_prob_np >= thr).astype(np.uint8)
            if use_morph_close and thr <= base and binary.any():
                binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=1)
            num_labels, labels, stats, _cent = cv2.connectedComponentsWithStats(binary, connectivity=8)
            for idx in range(1, num_labels):
                area = int(stats[idx, cv2.CC_STAT_AREA])
                if area < int(min_component_pixels):
                    continue
                comp = labels == idx
                path_candidates = _component_endpoint_pair_paths(
                    comp,
                    trace_prob_np,
                    ep_np,
                    max_points=max(256, int(polyline_points)),
                    skeletonize_fn=skeletonize_mask,
                    fallback_fn=mask_to_polyline,
                    color_lab=color_lab,
                    direction_field=dir_np,
                    crossing_heat=crossing_trace_np,
                    max_paths=max(2, min(int(top_k), 12)),
                )
                if not path_candidates:
                    pts_xy = _mask_to_polyline_diameter_path(
                        comp,
                        max_points=max(256, int(polyline_points)),
                        skeletonize_fn=skeletonize_mask,
                        fallback_fn=mask_to_polyline,
                    )
                    path_candidates = [(0.0, pts_xy)] if pts_xy.ndim == 2 and pts_xy.shape[0] >= 2 else []
                for path_score, pts_xy in path_candidates:
                    if pts_xy.ndim != 2 or pts_xy.shape[0] < 2:
                        continue
                    rs = _resample_polyline_exact(pts_xy, max(32, min(160, int(polyline_points))))
                    yy = np.clip(np.rint(rs[:, 1]).astype(np.int32), 0, height - 1)
                    xx = np.clip(np.rint(rs[:, 0]).astype(np.int32), 0, width - 1)
                    center_score = float(trace_prob_np[yy, xx].mean()) if yy.size else float(trace_prob_np[comp].mean())
                    ep_pair = 0.0
                    ep_mass = 0.0
                    if ep_np is not None:
                        ep_mass = float(ep_np[comp].max()) if int(comp.sum()) > 0 else 0.0
                        pair_vals = []
                        for p in (pts_xy[0], pts_xy[-1]):
                            x = int(np.clip(round(float(p[0])), 0, width - 1))
                            y = int(np.clip(round(float(p[1])), 0, height - 1))
                            y0, y1 = max(0, y - 3), min(height, y + 4)
                            x0, x1 = max(0, x - 3), min(width, x + 4)
                            pair_vals.append(float(ep_np[y0:y1, x0:x1].max()) if y1 > y0 and x1 > x0 else 0.0)
                        ep_pair = float(np.mean(pair_vals)) if pair_vals else 0.0
                    length = float(np.linalg.norm(rs[1:] - rs[:-1], axis=1).sum()) if rs.shape[0] >= 2 else 0.0
                    length_bonus = min(1.0, length / 180.0)
                    color_score = _polyline_color_consistency_np(rs, color_lab)
                    direction_score = _path_direction_consistency_np(rs, dir_np)
                    smooth_score = _path_smoothness_np(rs)
                    forward_score = _path_x_monotonicity_np(rs)
                    span_x, _span_y, _cx, _cy, _path_len = _polyline_extent_np(rs)
                    backtrack_penalty = 0.0
                    if span_x > 0.16 * float(width) and forward_score < 0.46:
                        backtrack_penalty = 0.10 * (0.46 - forward_score) / 0.46
                    score = (
                        0.31 * center_score
                        + 0.08 * ep_pair
                        + 0.02 * ep_mass
                        + 0.16 * float(path_score)
                        + 0.23 * color_score
                        + 0.16 * direction_score
                        + 0.05 * smooth_score
                        + 0.04 * forward_score
                        + 0.02 * length_bonus
                        + 0.01 * thr
                        - backtrack_penalty
                    )
                    if _legend_like_short_path_np(rs, height, width):
                        score -= 0.28
                    legend_score = _polyline_heat_mean_np(rs, legend_np) if legend_reliable else 0.0
                    if legend_score > 0.18:
                        compact_legend = _legend_like_short_path_np(rs, height, width) or length < max(28.0, 0.22 * float(width))
                        if compact_legend:
                            score -= 0.42 * min(1.0, legend_score / 0.45)
                    if _axis_like_path_np(rs, height, width):
                        score -= 0.35
                    candidates.append((float(score), comp, pts_xy))

        if candidates:
            candidates = _color_grouped_coherent_candidates(
                candidates,
                trace_prob_np,
                dir_np,
                color_lab,
                score_floor=float(score_thresh),
                top_k=int(top_k),
            )
        candidates.sort(key=lambda x: x[0], reverse=True)
        best_score = float(candidates[0][0]) if candidates else -1.0
        keep_score_floor = max(float(score_thresh), 0.28 * best_score) if candidates else float(score_thresh)
        kept_masks: List[Tensor] = []
        kept_scores: List[Tensor] = []
        kept_polys: List[Tensor] = []
        kept_color_items: List[Tuple[np.ndarray, np.ndarray]] = []
        for score, comp, pts_xy in candidates:
            if float(score) < keep_score_floor:
                continue
            if _legend_like_short_path_np(pts_xy, height, width) and len(candidates) > 2:
                continue
            if _axis_like_path_np(pts_xy, height, width) and len(candidates) > 2:
                continue
            legend_overlap = _polyline_heat_mean_np(pts_xy, legend_np) if legend_reliable else 0.0
            if legend_overlap > 0.34:
                path_len = _polyline_length_np(np.asarray(pts_xy, dtype=np.float32))
                if _legend_like_short_path_np(pts_xy, height, width) and path_len < max(30.0, 0.28 * float(width)):
                    continue
            proto, color_rel = _polyline_color_proto_np(np.asarray(pts_xy, dtype=np.float32), color_lab)
            if _same_color_curve_conflict_np(np.asarray(pts_xy, dtype=np.float32), proto, color_rel, kept_color_items, height, color_thresh=0.15):
                continue
            pts_xy = _resample_polyline_exact(pts_xy, int(polyline_points))
            pts_norm = pts_xy.copy()
            pts_norm[:, 0] /= max(float(width - 1), 1.0)
            pts_norm[:, 1] /= max(float(height - 1), 1.0)
            poly = torch.from_numpy(np.clip(pts_norm, 0.0, 1.0)).to(device=center_prob.device, dtype=center_prob.dtype)
            if _polyline_duplicate(poly, kept_polys, thresh=max(0.012, 1.15 * float(nms_thresh)), use_overlap=True):
                continue
            kept_polys.append(poly)
            kept_masks.append(_rasterize_one_polyline(poly, height, width, thickness=1).to(dtype=torch.bool))
            kept_scores.append(torch.tensor(score, device=center_prob.device, dtype=center_prob.dtype))
            if proto is not None and float(color_rel) >= 0.16:
                kept_color_items.append((np.asarray(proto, dtype=np.float32), np.asarray(pts_xy, dtype=np.float32)))
            if len(kept_polys) >= int(top_k):
                break

        # Conservative recovery pass: if the score floor or same-color logic
        # kept too few candidates, recover only as many independent bands/colors
        # as the candidate set actually supports.  This avoids forcing a second
        # curve on true single-curve charts.
        estimated_groups = _estimate_distinct_candidate_count_np(candidates, color_lab, height, width, int(top_k))
        min_keep = min(int(top_k), max(1, min(5, estimated_groups)))
        if len(kept_polys) < min_keep:
            for score, comp, pts_xy in candidates:
                if len(kept_polys) >= min_keep:
                    break
                if _legend_like_short_path_np(pts_xy, height, width) or _axis_like_path_np(pts_xy, height, width):
                    continue
                proto, color_rel = _polyline_color_proto_np(np.asarray(pts_xy, dtype=np.float32), color_lab)
                if _same_color_curve_conflict_np(np.asarray(pts_xy, dtype=np.float32), proto, color_rel, kept_color_items, height, color_thresh=0.15):
                    continue
                pts_rs = _resample_polyline_exact(pts_xy, int(polyline_points))
                pts_norm = pts_rs.copy()
                pts_norm[:, 0] /= max(float(width - 1), 1.0)
                pts_norm[:, 1] /= max(float(height - 1), 1.0)
                poly = torch.from_numpy(np.clip(pts_norm, 0.0, 1.0)).to(device=center_prob.device, dtype=center_prob.dtype)
                if _polyline_duplicate(poly, kept_polys, thresh=max(0.012, 1.15 * float(nms_thresh)), use_overlap=True):
                    continue
                kept_polys.append(poly)
                kept_masks.append(_rasterize_one_polyline(poly, height, width, thickness=1).to(dtype=torch.bool))
                kept_scores.append(torch.tensor(float(score) * 0.96, device=center_prob.device, dtype=center_prob.dtype))
                if proto is not None and float(color_rel) >= 0.16:
                    kept_color_items.append((np.asarray(proto, dtype=np.float32), np.asarray(pts_rs, dtype=np.float32)))

        if kept_masks:
            masks = torch.stack(kept_masks, dim=0)
            sc = torch.stack(kept_scores, dim=0)
            polys = torch.stack(kept_polys, dim=0)
            merge = masks.any(dim=0, keepdim=True).float()
        else:
            masks = torch.zeros(0, height, width, dtype=torch.bool, device=center_prob.device)
            sc = torch.zeros(0, dtype=center_prob.dtype, device=center_prob.device)
            polys = torch.zeros(0, int(polyline_points), 2, dtype=center_prob.dtype, device=center_prob.device)
            merge = torch.zeros(1, height, width, dtype=center_prob.dtype, device=center_prob.device)

        masks_list.append(masks)
        scores_list.append(sc)
        poly_list.append(polys)
        merged.append(merge)

    return torch.stack(merged, dim=0), masks_list, scores_list, poly_list


def _image_to_lab_np(image_chw: Tensor, out_hw: Tuple[int, int]) -> np.ndarray:
    img = image_chw.detach().float().cpu().clamp(0.0, 1.0)
    if img.dim() != 3 or img.shape[0] < 3:
        return np.zeros((int(out_hw[0]), int(out_hw[1]), 3), dtype=np.float32)
    img_np = img[:3].permute(1, 2, 0).numpy().astype(np.float32)
    h, w = int(out_hw[0]), int(out_hw[1])
    if img_np.shape[:2] != (h, w):
        img_np = cv2.resize(img_np, (w, h), interpolation=cv2.INTER_LINEAR)
    lab = cv2.cvtColor(np.clip(img_np, 0.0, 1.0), cv2.COLOR_RGB2LAB).astype(np.float32)
    lab[..., 0] /= 100.0
    lab[..., 1:] /= 128.0
    return lab


def _candidate_color_affinity(
    pts_xy: np.ndarray,
    color_lab: Optional[np.ndarray],
    color_proto: Optional[np.ndarray],
    reliability: float,
) -> float:
    if color_lab is None or color_proto is None or float(reliability) <= 0.0:
        return 0.0
    pts = np.asarray(pts_xy, dtype=np.float32)
    if pts.ndim != 2 or pts.shape[0] < 2:
        return 0.0
    h, w = color_lab.shape[:2]
    rs = _resample_polyline_exact(pts, max(32, min(160, int(pts.shape[0]))))
    yy = np.clip(np.rint(rs[:, 1]).astype(np.int32), 0, h - 1)
    xx = np.clip(np.rint(rs[:, 0]).astype(np.int32), 0, w - 1)
    vals = np.asarray(color_lab, dtype=np.float32)[yy, xx]
    if vals.size == 0:
        return 0.0
    dist = np.linalg.norm(vals - np.asarray(color_proto, dtype=np.float32).reshape(1, 3), axis=1)
    if dist.size >= 8:
        dist = np.sort(dist)[: max(4, int(0.80 * dist.size))]
    affinity = float(np.exp(-float(dist.mean()) / 0.13))
    return float(np.clip(affinity * float(reliability), 0.0, 1.0))


def _mask_color_affinity(
    mask: np.ndarray,
    color_lab: Optional[np.ndarray],
    color_proto: Optional[np.ndarray],
    reliability: float,
) -> float:
    if color_lab is None or color_proto is None or float(reliability) <= 0.0:
        return 0.0
    mask_b = np.asarray(mask).astype(bool)
    if int(mask_b.sum()) < 4:
        return 0.0
    vals = color_lab[mask_b].astype(np.float32)
    if vals.shape[0] > 512:
        take = np.linspace(0, vals.shape[0] - 1, 512).astype(np.int64)
        vals = vals[take]
    dist = np.linalg.norm(vals - np.asarray(color_proto, dtype=np.float32).reshape(1, 3), axis=1)
    if dist.size >= 8:
        dist = np.sort(dist)[: max(4, int(0.75 * dist.size))]
    affinity = float(np.exp(-float(dist.mean()) / 0.13))
    return float(np.clip(affinity * float(reliability), 0.0, 1.0))


def _estimate_query_color_proto(
    color_lab: Optional[np.ndarray],
    center_prob: np.ndarray,
    corridor: np.ndarray,
    owner_prob: Optional[np.ndarray] = None,
    centerline_thresh: float = 0.35,
) -> Tuple[Optional[np.ndarray], float]:
    if color_lab is None:
        return None, 0.0
    corridor_b = np.asarray(corridor).astype(bool)
    if not corridor_b.any():
        return None, 0.0
    center = np.asarray(center_prob, dtype=np.float32)
    mask = corridor_b & (center >= max(0.10, 0.70 * float(centerline_thresh)))
    if owner_prob is not None:
        own = np.asarray(owner_prob, dtype=np.float32)
        owner_mask = mask & (own >= 0.30)
        if int(owner_mask.sum()) >= 8:
            mask = owner_mask
    if int(mask.sum()) < 8:
        vals_center = center[corridor_b]
        if vals_center.size:
            thr = max(0.08, float(np.quantile(vals_center, 0.80)))
            mask = corridor_b & (center >= thr)
    if int(mask.sum()) < 8:
        return None, 0.0

    vals = color_lab[mask].astype(np.float32)
    if vals.shape[0] > 512:
        # Keep the most centerline-confident samples to avoid antialiasing and background.
        conf = center[mask].reshape(-1)
        take = np.argsort(conf)[-512:]
        vals = vals[take]
    proto = np.median(vals, axis=0).astype(np.float32)
    bg = np.median(color_lab.reshape(-1, 3), axis=0).astype(np.float32)
    contrast = float(np.linalg.norm(proto - bg))
    spread = float(np.median(np.linalg.norm(vals - proto.reshape(1, 3), axis=1)))
    reliability = np.clip((contrast - 0.045) / 0.16, 0.0, 1.0) * np.clip((0.24 - spread) / 0.18, 0.0, 1.0)
    if vals.shape[0] < 20:
        reliability *= vals.shape[0] / 20.0
    if float(reliability) < 0.12:
        return None, 0.0
    return proto, float(reliability)


def _mask_to_polyline_mainpath(
    comp: np.ndarray,
    guide_xy: np.ndarray,
    max_points: int,
    skeletonize_fn,
    fallback_fn,
    center_prob: Optional[np.ndarray] = None,
    color_lab: Optional[np.ndarray] = None,
    color_proto: Optional[np.ndarray] = None,
    color_reliability: float = 0.0,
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
        color_score = 0.0
        if color_lab is not None and color_proto is not None and float(color_reliability) > 0.0:
            color_score = _candidate_color_affinity(
                pts,
                color_lab,
                color_proto,
                reliability=float(color_reliability),
            )
        coverage = min(1.0, float(path_len) / graph_len)
        score = float(pre_score) + 1.15 * guide_score + 0.45 * center_score + 0.80 * coverage + 0.32 * color_score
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
    endpoint_focus: bool = False,
    color_lab: Optional[np.ndarray] = None,
    color_proto: Optional[np.ndarray] = None,
    color_reliability: float = 0.0,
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
    color_score = _candidate_color_affinity(
        pts_rs,
        color_lab,
        color_proto,
        reliability=float(color_reliability),
    )
    if guide_len > 1e-6:
        length_ratio = cand_len / max(guide_len, 1.0)
        length_score = float(np.exp(-abs(np.log(max(length_ratio, 1e-3)))))
        overlong_penalty = max(0.0, length_ratio - 1.65)
        short_penalty = max(0.0, 0.40 - length_ratio)
    else:
        length_score = 0.5
        overlong_penalty = 0.0
        short_penalty = 0.0

    if bool(endpoint_focus):
        # Endpoint-focused extraction is now conservative.  The guide still
        # anchors the intended instance; endpoint candidates only get a modest
        # boost for coverage and length.
        score = (
            1.05 * center_score
            + 1.00 * comp_recall
            + 0.55 * comp_precision
            + 0.65 * guide_score
            + 0.22 * endpoint_score
            + 0.35 * length_score
            + 0.10 * color_score
            - 0.45 * overlong_penalty
            - 0.50 * short_penalty
        )
    else:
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
            + 0.18 * color_score
            - 0.45 * overlong_penalty
            - 0.35 * short_penalty
        )
    return float(score), pts_rs.astype(np.float32)


def _polyline_candidate_stats(
    pts_xy: np.ndarray,
    guide_xy: np.ndarray,
    comp: np.ndarray,
    center_prob: np.ndarray,
    num_points: int,
) -> Optional[Dict[str, float]]:
    pts = np.asarray(pts_xy, dtype=np.float32)
    guide = np.asarray(guide_xy, dtype=np.float32)
    if pts.ndim != 2 or pts.shape[0] < 2 or guide.ndim != 2 or guide.shape[0] < 2:
        return None
    h, w = comp.shape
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
        return None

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
    return {
        "guide_dist": guide_dist,
        "center_score": center_score,
        "comp_recall": comp_recall,
        "comp_precision": comp_precision,
        "length": cand_len,
        "guide_len": guide_len,
        "length_ratio": cand_len / max(guide_len, 1.0) if guide_len > 1e-6 else 1.0,
        "endpoint_dist": min(endpoint_direct, endpoint_reverse),
    }


def _endpoint_candidate_is_safe(
    endpoint_pts: np.ndarray,
    baseline_pts: np.ndarray,
    guide_xy: np.ndarray,
    comp: np.ndarray,
    center_prob: np.ndarray,
    num_points: int,
) -> bool:
    cand = _polyline_candidate_stats(endpoint_pts, guide_xy, comp, center_prob, int(num_points))
    base = _polyline_candidate_stats(baseline_pts, guide_xy, comp, center_prob, int(num_points))
    if cand is None or base is None:
        return False

    # v17 showed that endpoint-first tracing can jump to a different curve.
    # Keep the old component result unless the new candidate stays close to the
    # query guide and preserves centerline coverage/length sanity.
    guide_limit = max(float(base["guide_dist"]) + 8.0, 1.25 * max(float(base["guide_dist"]), 1.0))
    guide_limit = min(36.0, guide_limit)
    if float(cand["guide_dist"]) > guide_limit:
        return False
    if float(cand["center_score"]) + 0.04 < float(base["center_score"]):
        return False
    if float(cand["comp_recall"]) + 0.08 < float(base["comp_recall"]):
        return False
    if float(cand["comp_precision"]) + 0.12 < float(base["comp_precision"]):
        return False
    if not (0.55 <= float(cand["length_ratio"]) <= 1.60):
        return False
    if float(cand["length"]) > max(float(base["length"]) * 1.35, float(base["length"]) + 48.0):
        return False
    if float(cand["length"]) < min(float(base["length"]) * 0.70, float(base["length"]) - 32.0):
        return False
    return True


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
    prefer_full_endpoints: bool = False,
    color_lab: Optional[np.ndarray] = None,
    color_proto: Optional[np.ndarray] = None,
    color_reliability: float = 0.0,
) -> np.ndarray:
    candidates: List[np.ndarray] = []
    main = _mask_to_polyline_mainpath(
        comp,
        guide_xy,
        max_points=max(256, int(num_points)),
        skeletonize_fn=skeletonize_fn,
        fallback_fn=fallback_fn,
        center_prob=center_prob,
        color_lab=color_lab,
        color_proto=color_proto,
        color_reliability=float(color_reliability),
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

    if bool(prefer_full_endpoints):
        diameter = _mask_to_polyline_diameter_path(
            comp,
            max_points=max(256, int(num_points)),
            skeletonize_fn=skeletonize_fn,
            fallback_fn=fallback_fn,
        )
        if diameter.ndim == 2 and diameter.shape[0] >= 2:
            candidates.append(diameter)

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
                endpoint_focus=bool(prefer_full_endpoints),
                color_lab=color_lab,
                color_proto=color_proto,
                color_reliability=float(color_reliability),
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
    use_morph_close: bool = False,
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
        if use_morph_close:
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


def _sample_centerline_xy_stats(center_np: np.ndarray, pts_xy: np.ndarray) -> Dict[str, float]:
    """Sample dense centerline confidence along a pixel-space polyline."""
    pts = np.asarray(pts_xy, dtype=np.float32)
    if pts.ndim != 2 or pts.shape[0] < 2:
        return {"mean": 0.0, "p10": 0.0, "endpoint": 0.0}
    center = np.asarray(center_np, dtype=np.float32)
    h, w = center.shape[:2]
    yy = np.clip(np.rint(pts[:, 1]).astype(np.int32), 0, h - 1)
    xx = np.clip(np.rint(pts[:, 0]).astype(np.int32), 0, w - 1)
    vals = center[yy, xx].astype(np.float32)
    if vals.size >= 8:
        vals_sorted = np.sort(vals)
        lo = max(1, int(0.10 * vals_sorted.size))
        hi = max(lo + 1, int(0.90 * vals_sorted.size))
        core = vals_sorted[lo:hi]
    else:
        core = vals
    mean_score = float(np.clip(core.mean() if core.size else 0.0, 0.0, 1.0))
    p10_score = float(np.clip(np.percentile(vals, 10) if vals.size else 0.0, 0.0, 1.0))

    endpoint_vals: List[float] = []
    radius = 3
    for x_f, y_f in (pts[0], pts[-1]):
        x = int(round(float(x_f)))
        y = int(round(float(y_f)))
        x0 = max(0, x - radius)
        x1 = min(w, x + radius + 1)
        y0 = max(0, y - radius)
        y1 = min(h, y + radius + 1)
        if x1 > x0 and y1 > y0:
            endpoint_vals.append(float(center[y0:y1, x0:x1].max()))
    endpoint_score = float(np.clip(np.mean(endpoint_vals) if endpoint_vals else 0.0, 0.0, 1.0))
    return {"mean": mean_score, "p10": p10_score, "endpoint": endpoint_score}


@torch.no_grad()
def extract_query_component_keep_rerank_predictions(
    outputs: Dict[str, Tensor],
    score_thresh: float = 0.04,
    top_k: int = 5,
    quality_power: float = 0.0,
    nms_thresh: float = 0.030,
    centerline_score_power: float = 2.0,
    dynamic_top_k: bool = False,
    dynamic_top_k_margin: int = 0,
    dynamic_top_k_mode: str = "expected",
    centerline_thresh: float = 0.35,
    trace_radius_px: int = 36,
    min_component_pixels: int = 12,
    thickness: int = 2,
    soft_ownership: bool = True,
    endpoint_trace: bool = True,
    color_affinity: bool = False,
    images: Optional[Tensor] = None,
) -> Tuple[Tensor, List[Tensor], List[Tensor], List[Tensor]]:
    """Rerank kept queries by dense geometry before assigning components.

    v26 showed that the oracle query is usually inside the keep set, but not at
    rank 1.  This extractor keeps the same trained geometry and changes only
    inference-time selection: every kept query/component pair gets a geometry
    score from dense centerline agreement, component overlap, ownership, and
    endpoint confidence; final curves are selected by that score instead of by
    the raw class/quality score order.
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
        centerline_score_power=float(centerline_score_power),
    )
    polylines = outputs["pred_polylines"].clamp(0.0, 1.0)
    center_prob = torch.sigmoid(outputs["centerline_logits"]).float()
    bsz, _c, height, width = center_prob.shape
    ownership_prob: Optional[Tensor] = None
    if bool(soft_ownership) and "query_ownership_logits" in outputs:
        ownership_prob = torch.sigmoid(outputs["query_ownership_logits"]).float()
        if ownership_prob.shape[-2:] != (height, width):
            ownership_prob = F.interpolate(ownership_prob, size=(height, width), mode="bilinear", align_corners=False)

    line_scores = _polyline_centerline_scores(outputs, polylines)
    image_labs: Optional[List[np.ndarray]] = None
    if bool(color_affinity) and images is not None and isinstance(images, torch.Tensor) and images.dim() == 4:
        image_labs = [
            _image_to_lab_np(images[b], (height, width))
            for b in range(min(int(images.shape[0]), int(bsz)))
        ]

    merged: List[Tensor] = []
    masks_list: List[Tensor] = []
    scores_list: List[Tensor] = []
    poly_list: List[Tensor] = []

    for b in range(bsz):
        max_keep = int(top_k) if int(top_k) > 0 else scores.shape[1]
        if count_pred is not None:
            max_keep = int(count_pred[b].item()) + int(dynamic_top_k_margin)
            max_keep = min(max(max_keep, 1), int(top_k) if int(top_k) > 0 else scores.shape[1])

        # Use the whole top-k candidate pool for reranking; dynamic count limits
        # final output count only.  This protects the good rank-5/7 candidates
        # seen in v26 diagnostics.
        query_budget = min(scores.shape[1], int(top_k) if int(top_k) > 0 else scores.shape[1])
        query_budget = max(query_budget, min(scores.shape[1], max(max_keep + 4, max_keep * 2, 8)))
        order = torch.argsort(scores[b], descending=True)[:query_budget]
        center_np = center_prob[b, 0].detach().cpu().numpy().astype(np.float32)
        own_np = ownership_prob[b].detach().cpu().numpy().astype(np.float32) if ownership_prob is not None else None
        color_lab_b = image_labs[b] if image_labs is not None and b < len(image_labs) else None
        comp_pool = _dense_centerline_components(
            center_np,
            centerline_thresh=float(centerline_thresh),
            min_component_pixels=int(min_component_pixels),
            max_components=max(int(top_k) * 5, max_keep * 5, 16),
        )

        pair_candidates: List[Tuple[float, int, int, float, float, float]] = []
        guide_cache: Dict[int, np.ndarray] = {}
        corridor_cache: Dict[int, np.ndarray] = {}
        color_cache: Dict[int, Tuple[Optional[np.ndarray], float]] = {}
        radius = max(5, int(trace_radius_px))
        internal_score_thresh = min(float(score_thresh), 0.020)

        for qi_t in order:
            qi = int(qi_t.item())
            qs = float(scores[b, qi].detach().cpu())
            guide = polylines[b, qi].detach().float().cpu().numpy().astype(np.float32)
            guide_xy = guide.copy()
            guide_xy[:, 0] *= max(width - 1, 1)
            guide_xy[:, 1] *= max(height - 1, 1)
            guide_stats = _sample_centerline_xy_stats(center_np, guide_xy)
            line_score = float(line_scores[b, qi].detach().cpu()) if line_scores is not None else float(guide_stats["mean"])
            if qs < internal_score_thresh and line_score < 0.10:
                continue

            guide_cache[qi] = guide_xy
            guide_i = np.rint(guide_xy).astype(np.int32)
            corridor = np.zeros((height, width), dtype=np.uint8)
            cv2.polylines(corridor, [guide_i], False, 1, thickness=radius * 2 + 1, lineType=cv2.LINE_AA)
            corridor_bool = corridor.astype(bool)
            corridor_cache[qi] = corridor_bool
            corridor_area = int(corridor_bool.sum())
            if corridor_area <= 0:
                continue

            guide_len = float(np.linalg.norm(guide_xy[1:] - guide_xy[:-1], axis=1).sum())
            own_q = own_np[qi] if own_np is not None and qi < own_np.shape[0] else None
            if bool(color_affinity):
                color_cache[qi] = _estimate_query_color_proto(
                    color_lab_b,
                    center_np,
                    corridor_bool,
                    owner_prob=own_q,
                    centerline_thresh=float(centerline_thresh),
                )

            for ci, (comp_score, comp) in enumerate(comp_pool):
                area = int(comp.sum())
                if area < int(min_component_pixels):
                    continue
                overlap = int((comp & corridor_bool).sum())
                if overlap <= 0 and own_q is None:
                    continue
                comp_cover = overlap / max(float(area), 1.0)
                corridor_cover = overlap / max(float(corridor_area), 1.0)
                overlap_score = min(1.0, 0.70 * comp_cover + 0.30 * corridor_cover)

                owner_score = 0.0
                if own_q is not None:
                    own_vals = own_q[comp]
                    if own_vals.size > 0:
                        own_mean = float(own_vals.mean())
                        own_peak = float(np.percentile(own_vals, 75))
                        own_cover = float((own_vals >= 0.35).mean())
                        owner_score = 0.50 * own_mean + 0.32 * own_peak + 0.18 * own_cover
                if overlap <= 0 and owner_score < 0.08:
                    continue

                color_score = 0.0
                if bool(color_affinity):
                    color_proto, color_reliability = color_cache.get(qi, (None, 0.0))
                    if color_proto is not None and float(color_reliability) > 0.0:
                        color_score = _mask_color_affinity(
                            comp & corridor_bool,
                            color_lab_b,
                            color_proto,
                            reliability=float(color_reliability),
                        )

                if guide_len > 1e-6:
                    length_ratio = area / max(guide_len * max(1, thickness), 1.0)
                    length_score = float(np.exp(-abs(np.log(max(length_ratio, 1e-3)))))
                else:
                    length_score = 0.5

                pair_score = (
                    0.95 * float(line_score)
                    + 0.25 * float(guide_stats["p10"])
                    + 0.20 * float(guide_stats["endpoint"])
                    + 0.55 * float(overlap_score)
                    + 0.28 * float(owner_score)
                    + 0.12 * float(comp_score)
                    + 0.08 * float(length_score)
                    + 0.05 * float(color_score)
                    + 0.04 * float(qs)
                )
                pair_candidates.append((float(pair_score), qi, ci, qs, owner_score, line_score))

        pair_candidates.sort(key=lambda x: x[0], reverse=True)
        used_q: set[int] = set()
        used_comp: set[int] = set()
        kept_masks: List[Tensor] = []
        kept_scores: List[Tensor] = []
        kept_polys: List[Tensor] = []
        kept_rank_scores: List[float] = []

        for pair_score, qi, ci, qs, owner_score, line_score in pair_candidates:
            if len(kept_polys) >= max_keep:
                break
            if qi in used_q:
                continue
            allow_component_reuse = bool(soft_ownership) and own_np is not None
            if ci in used_comp and not allow_component_reuse:
                continue
            if pair_score < 0.22 and len(kept_polys) >= max(1, max_keep - 1):
                continue

            guide_xy = guide_cache.get(qi)
            corridor_bool = corridor_cache.get(qi)
            if guide_xy is None or corridor_bool is None:
                continue
            _comp_score, comp_full = comp_pool[ci]
            own_q = own_np[qi] if own_np is not None and qi < own_np.shape[0] else None
            trace_comp = comp_full
            trace_center = center_np
            reusable_component = False
            if bool(soft_ownership) and own_q is not None:
                owned = _query_owned_trace_component(
                    comp_full,
                    own_q,
                    corridor_bool,
                    min_component_pixels=int(min_component_pixels),
                )
                if int(owned.sum()) >= int(min_component_pixels):
                    trace_comp = owned
                    trace_center = (center_np * np.clip(0.35 + 0.65 * own_q, 0.0, 1.0)).astype(np.float32)
                    reusable_component = True

            color_proto, color_reliability = color_cache.get(qi, (None, 0.0))
            pts_xy = _select_component_polyline_hybrid(
                trace_comp,
                guide_xy,
                trace_center,
                int(polylines.shape[2]),
                skeletonize_fn=skeletonize_mask,
                fallback_fn=mask_to_polyline,
                prefer_full_endpoints=bool(endpoint_trace),
                color_lab=color_lab_b if bool(color_affinity) else None,
                color_proto=color_proto if bool(color_affinity) else None,
                color_reliability=float(color_reliability) if bool(color_affinity) else 0.0,
            )
            pts_len = float(np.linalg.norm(pts_xy[1:] - pts_xy[:-1], axis=1).sum()) if pts_xy.ndim == 2 and pts_xy.shape[0] >= 2 else 0.0
            if pts_xy.ndim != 2 or pts_xy.shape[0] < 2 or pts_len < 2.0:
                pts_xy = mask_to_polyline(
                    torch.from_numpy(trace_comp.astype(np.float32)),
                    simplify_epsilon=0.25,
                    max_points=max(256, int(polylines.shape[2])),
                )
                pts_len = float(np.linalg.norm(pts_xy[1:] - pts_xy[:-1], axis=1).sum()) if pts_xy.ndim == 2 and pts_xy.shape[0] >= 2 else 0.0
            if pts_xy.ndim != 2 or pts_xy.shape[0] < 2 or pts_len < 2.0:
                continue

            geom_score, oriented_xy = _score_component_polyline_candidate(
                pts_xy,
                guide_xy,
                trace_comp,
                trace_center,
                int(polylines.shape[2]),
                endpoint_focus=bool(endpoint_trace),
                color_lab=color_lab_b if bool(color_affinity) else None,
                color_proto=color_proto if bool(color_affinity) else None,
                color_reliability=float(color_reliability) if bool(color_affinity) else 0.0,
            )
            pts = _resample_polyline_exact(oriented_xy.astype(np.float32), int(polylines.shape[2]))
            guide_rs = _resample_polyline_exact(guide_xy.astype(np.float32), int(polylines.shape[2]))
            if np.mean(np.abs(pts[::-1] - guide_rs)) < np.mean(np.abs(pts - guide_rs)):
                pts = pts[::-1].copy()
            pts[:, 0] /= max(float(width - 1), 1.0)
            pts[:, 1] /= max(float(height - 1), 1.0)
            poly = torch.from_numpy(np.clip(pts, 0.0, 1.0).astype(np.float32)).to(device=polylines.device, dtype=polylines.dtype)
            mask = _rasterize_one_polyline(poly, height, width, thickness=thickness)
            if int(mask.sum()) < 4:
                continue

            rank_score = float(pair_score) + 0.08 * float(geom_score) + 0.10 * float(line_score)
            out_score = torch.tensor(rank_score, dtype=scores.dtype, device=scores.device)
            dup_idx = _polyline_duplicate_index(poly, kept_polys, thresh=float(nms_thresh), use_overlap=True)
            if dup_idx >= 0:
                if dup_idx < len(kept_rank_scores) and rank_score > kept_rank_scores[dup_idx] + 0.002:
                    kept_masks[dup_idx] = mask
                    kept_scores[dup_idx] = out_score
                    kept_polys[dup_idx] = poly
                    kept_rank_scores[dup_idx] = rank_score
                    used_q.add(qi)
                    if not reusable_component:
                        used_comp.add(ci)
                continue

            kept_masks.append(mask)
            kept_scores.append(out_score)
            kept_polys.append(poly)
            kept_rank_scores.append(rank_score)
            used_q.add(qi)
            if not reusable_component:
                used_comp.add(ci)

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


def _norm_poly_np_to_xy(poly_norm: np.ndarray, width: int, height: int) -> np.ndarray:
    pts = np.asarray(poly_norm, dtype=np.float32).copy()
    if pts.ndim != 2 or pts.shape[0] < 1:
        return np.zeros((0, 2), dtype=np.float32)
    pts[:, 0] = np.clip(pts[:, 0], 0.0, 1.0) * max(width - 1, 1)
    pts[:, 1] = np.clip(pts[:, 1], 0.0, 1.0) * max(height - 1, 1)
    return pts.astype(np.float32)


def _guarded_trace_replacement_is_safe(
    traced_norm: np.ndarray,
    baseline_norm: np.ndarray,
    guide_norm: np.ndarray,
    center_np: np.ndarray,
) -> bool:
    h, w = center_np.shape[:2]
    traced = _norm_poly_np_to_xy(traced_norm, w, h)
    baseline = _norm_poly_np_to_xy(baseline_norm, w, h)
    guide = _norm_poly_np_to_xy(guide_norm, w, h)
    if traced.shape[0] < 2 or baseline.shape[0] < 2 or guide.shape[0] < 2:
        return False

    n = max(64, min(192, int(guide.shape[0])))
    traced_rs = _resample_polyline_exact(traced, n)
    baseline_rs = _resample_polyline_exact(baseline, n)
    guide_rs = _resample_polyline_exact(guide, n)

    direct = float(np.linalg.norm(traced_rs - guide_rs, axis=1).mean())
    reverse = float(np.linalg.norm(traced_rs[::-1] - guide_rs, axis=1).mean())
    if reverse < direct:
        traced_rs = traced_rs[::-1].copy()
        guide_dist = reverse
    else:
        guide_dist = direct
    baseline_dist = min(
        float(np.linalg.norm(baseline_rs - guide_rs, axis=1).mean()),
        float(np.linalg.norm(baseline_rs[::-1] - guide_rs, axis=1).mean()),
    )

    diag = float(np.hypot(h, w))
    if guide_dist > min(42.0, max(18.0, 0.075 * diag)):
        return False
    if guide_dist > max(baseline_dist + 10.0, 1.45 * max(baseline_dist, 1.0)):
        return False

    endpoint_direct = float(np.linalg.norm(traced_rs[[0, -1]] - guide_rs[[0, -1]], axis=1).mean())
    endpoint_reverse = float(np.linalg.norm(traced_rs[[-1, 0]] - guide_rs[[0, -1]], axis=1).mean())
    endpoint_dist = min(endpoint_direct, endpoint_reverse)
    if endpoint_dist > min(54.0, max(22.0, 0.10 * diag)):
        return False

    traced_len = float(np.linalg.norm(traced_rs[1:] - traced_rs[:-1], axis=1).sum())
    baseline_len = float(np.linalg.norm(baseline_rs[1:] - baseline_rs[:-1], axis=1).sum())
    guide_len = float(np.linalg.norm(guide_rs[1:] - guide_rs[:-1], axis=1).sum())
    ref_len = max(guide_len, baseline_len, 1.0)
    length_ratio = traced_len / ref_len
    if not (0.58 <= length_ratio <= 1.55):
        return False

    traced_center = _sample_centerline_xy_stats(center_np, traced_rs)
    baseline_center = _sample_centerline_xy_stats(center_np, baseline_rs)
    if float(traced_center["mean"]) + 0.04 < float(baseline_center["mean"]):
        return False
    if float(traced_center["p10"]) + 0.06 < float(baseline_center["p10"]):
        return False
    return True


@torch.no_grad()
def extract_query_rerank_snap_guard_predictions(
    outputs: Dict[str, Tensor],
    score_thresh: float = 0.04,
    top_k: int = 5,
    quality_power: float = 0.0,
    nms_thresh: float = 0.030,
    centerline_score_power: float = 2.0,
    dynamic_top_k: bool = False,
    dynamic_top_k_margin: int = 0,
    dynamic_top_k_mode: str = "expected",
    centerline_thresh: float = 0.35,
    trace_radius_px: int = 36,
    min_component_pixels: int = 12,
    thickness: int = 2,
) -> Tuple[Tensor, List[Tensor], List[Tensor], List[Tensor]]:
    """Rerank kept queries, then preserve ordered query geometry.

    This is a conservative follow-up to the keep-rerank extractor.  It uses
    dense centerline evidence to rank queries, but final coordinates stay on
    each query's ordered polyline with a small local snap.  A corridor trace is
    accepted only when it passes endpoint, length, and mean-distance guards.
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

    scores, count_pred = _selected_query_indices(
        outputs,
        score_thresh=score_thresh,
        top_k=top_k,
        quality_power=quality_power,
        dynamic_top_k=dynamic_top_k,
        dynamic_top_k_margin=dynamic_top_k_margin,
        dynamic_top_k_mode=dynamic_top_k_mode,
        centerline_score_power=float(centerline_score_power),
    )
    polylines = outputs["pred_polylines"].clamp(0.0, 1.0)
    center_prob = torch.sigmoid(outputs["centerline_logits"]).float()
    bsz, _c, height, width = center_prob.shape
    line_scores = _polyline_centerline_scores(outputs, polylines)
    ownership_prob: Optional[Tensor] = None
    if "query_ownership_logits" in outputs:
        ownership_prob = torch.sigmoid(outputs["query_ownership_logits"]).float()
        if ownership_prob.shape[-2:] != (height, width):
            ownership_prob = F.interpolate(ownership_prob, size=(height, width), mode="bilinear", align_corners=False)

    merged: List[Tensor] = []
    masks_list: List[Tensor] = []
    scores_list: List[Tensor] = []
    poly_list: List[Tensor] = []

    for b in range(bsz):
        max_keep = int(top_k) if int(top_k) > 0 else scores.shape[1]
        if count_pred is not None:
            max_keep = int(count_pred[b].item()) + int(dynamic_top_k_margin)
            max_keep = min(max(max_keep, 1), int(top_k) if int(top_k) > 0 else scores.shape[1])

        query_budget = min(scores.shape[1], int(top_k) if int(top_k) > 0 else scores.shape[1])
        query_budget = max(query_budget, min(scores.shape[1], max(max_keep + 3, max_keep * 2, 8)))
        base_order = torch.argsort(scores[b], descending=True)[:query_budget]
        center_np = center_prob[b, 0].detach().cpu().numpy().astype(np.float32)
        own_np = ownership_prob[b].detach().cpu().numpy().astype(np.float32) if ownership_prob is not None else None
        snap_radius = max(4, min(18, int(trace_radius_px) // 3))
        trace_radius = max(8, min(28, int(trace_radius_px) // 2))

        candidates: List[Tuple[float, int, Tensor, Tensor, Tensor, bool]] = []
        fallback_candidates: List[Tuple[float, int, Tensor, Tensor]] = []
        for q_t in base_order:
            qi = int(q_t.item())
            base_score = float(scores[b, qi].detach().cpu())
            guide = polylines[b, qi].clamp(0.0, 1.0)
            guide_np = guide.detach().float().cpu().numpy().astype(np.float32)
            guide_xy = _norm_poly_np_to_xy(guide_np, width, height)
            guide_stats = _sample_centerline_xy_stats(center_np, guide_xy)
            line_score = float(line_scores[b, qi].detach().cpu()) if line_scores is not None else float(guide_stats["mean"])
            if base_score < min(float(score_thresh), 0.020) and line_score < 0.08:
                continue

            snapped_np = _snap_polyline_ordered_to_centerline(
                center_np,
                guide,
                radius_px=int(snap_radius),
                centerline_thresh=float(centerline_thresh),
                smooth_iters=1,
            )
            snapped_xy = _norm_poly_np_to_xy(snapped_np, width, height)
            snap_stats = _sample_centerline_xy_stats(center_np, snapped_xy)
            poly = torch.from_numpy(snapped_np).to(device=polylines.device, dtype=polylines.dtype)
            used_trace = False

            traced_np = _trace_centerline_in_corridor(
                center_np,
                guide,
                polyline_points=int(polylines.shape[2]),
                trace_radius_px=int(trace_radius),
                centerline_thresh=float(centerline_thresh),
                min_component_pixels=int(min_component_pixels),
                claimed_mask=None,
            )
            if traced_np is not None and _guarded_trace_replacement_is_safe(
                traced_np,
                snapped_np,
                guide_np,
                center_np,
            ):
                poly = torch.from_numpy(traced_np).to(device=polylines.device, dtype=polylines.dtype)
                traced_xy = _norm_poly_np_to_xy(traced_np, width, height)
                snap_stats = _sample_centerline_xy_stats(center_np, traced_xy)
                used_trace = True

            owner_score = 0.0
            if own_np is not None and qi < own_np.shape[0]:
                pts_xy = _norm_poly_np_to_xy(poly.detach().float().cpu().numpy(), width, height)
                yy = np.clip(np.rint(pts_xy[:, 1]).astype(np.int32), 0, height - 1)
                xx = np.clip(np.rint(pts_xy[:, 0]).astype(np.int32), 0, width - 1)
                vals = own_np[qi][yy, xx] if pts_xy.shape[0] > 0 else np.zeros(0, dtype=np.float32)
                owner_score = float(np.clip(vals.mean() if vals.size else 0.0, 0.0, 1.0))

            rank_score = (
                0.28 * base_score
                + 0.42 * float(line_score)
                + 0.36 * float(snap_stats["mean"])
                + 0.18 * float(snap_stats["p10"])
                + 0.16 * float(snap_stats["endpoint"])
                + 0.10 * float(owner_score)
                + (0.03 if bool(used_trace) else 0.0)
            )
            score_t = torch.tensor(rank_score, device=scores.device, dtype=scores.dtype)
            candidates.append((float(rank_score), qi, poly, score_t, guide, bool(used_trace)))
            fallback_candidates.append((float(rank_score) - 0.06, qi, guide, score_t))

        candidates.sort(key=lambda x: x[0], reverse=True)
        fallback_candidates.sort(key=lambda x: x[0], reverse=True)
        dup_thresh = max(0.006, min(float(nms_thresh), 0.018))
        fallback_dup_thresh = max(0.004, min(dup_thresh * 0.75, 0.012))
        min_target = min(max_keep, max(1, int(round(0.70 * max_keep))))
        kept_masks: List[Tensor] = []
        kept_scores: List[Tensor] = []
        kept_polys: List[Tensor] = []
        used_q: set[int] = set()

        def try_add(poly: Tensor, score_t: Tensor, qi: int, duplicate_thresh: float) -> bool:
            if qi in used_q or len(kept_polys) >= max_keep:
                return False
            if _polyline_duplicate(poly, kept_polys, thresh=float(duplicate_thresh), use_overlap=True):
                return False
            mask = _rasterize_one_polyline(poly, height, width, thickness=thickness)
            if int(mask.sum()) < 4:
                return False
            kept_masks.append(mask)
            kept_scores.append(score_t)
            kept_polys.append(poly)
            used_q.add(qi)
            return True

        for _rank_score, qi, poly, score_t, _guide, _used_trace in candidates:
            if len(kept_polys) >= max_keep:
                break
            try_add(poly, score_t, qi, dup_thresh)

        if len(kept_polys) < min_target:
            for _rank_score, qi, raw_poly, score_t in fallback_candidates:
                if len(kept_polys) >= min_target:
                    break
                try_add(raw_poly, score_t, qi, fallback_dup_thresh)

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
    soft_ownership: bool = False,
    endpoint_trace: bool = False,
    color_affinity: bool = False,
    images: Optional[Tensor] = None,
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
    ownership_prob: Optional[Tensor] = None
    if bool(soft_ownership) and "query_ownership_logits" in outputs:
        ownership_prob = torch.sigmoid(outputs["query_ownership_logits"]).float()
        if ownership_prob.shape[-2:] != (height, width):
            ownership_prob = F.interpolate(ownership_prob, size=(height, width), mode="bilinear", align_corners=False)
    image_labs: Optional[List[np.ndarray]] = None
    if bool(color_affinity) and images is not None and isinstance(images, torch.Tensor) and images.dim() == 4:
        image_labs = [
            _image_to_lab_np(images[b], (height, width))
            for b in range(min(int(images.shape[0]), int(bsz)))
        ]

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
        color_lab_b = image_labs[b] if image_labs is not None and b < len(image_labs) else None
        own_np = None
        if ownership_prob is not None:
            own_np = ownership_prob[b].detach().cpu().numpy().astype(np.float32)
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
        kept_rank_scores: List[float] = []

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
            best_owner_score = 0.0
            qi_int = int(q.item()) if hasattr(q, "item") else int(q)
            own_q = own_np[qi_int] if own_np is not None and qi_int < own_np.shape[0] else None
            allow_component_reuse = bool(endpoint_trace) and own_q is not None
            color_proto, color_reliability = _estimate_query_color_proto(
                color_lab_b,
                center_np,
                corridor,
                owner_prob=own_q,
                centerline_thresh=float(centerline_thresh),
            ) if bool(color_affinity) else (None, 0.0)
            for ci, (comp_score, comp) in enumerate(comp_pool):
                if ci in used_comp and not bool(allow_component_reuse):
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
                owner_score = 0.0
                if own_q is not None:
                    own_vals = own_q[comp_available]
                    if own_vals.size > 0:
                        own_mean = float(own_vals.mean())
                        own_peak = float(np.percentile(own_vals, 75))
                        own_cover = float((own_vals >= 0.35).mean())
                        owner_score = 0.55 * own_mean + 0.30 * own_peak + 0.15 * own_cover
                color_comp_score = 0.0
                if color_proto is not None and float(color_reliability) > 0.0:
                    color_comp_score = _mask_color_affinity(
                        comp_available & corridor,
                        color_lab_b,
                        color_proto,
                        reliability=float(color_reliability),
                    )
                score = (
                    0.62 * overlap_ratio
                    + 0.23 * float(comp_score)
                    + 0.09 * min(1.0, area / 512.0)
                    + (0.06 * owner_score if bool(soft_ownership) else 0.0)
                    + (0.05 * color_comp_score if bool(color_affinity) else 0.0)
                )
                if score > best_score:
                    best_score = score
                    best_idx = ci
                    best_owner_score = owner_score

            selected_comp_idx = -1
            reuse_selected_component = False
            if best_idx >= 0 and best_score >= 0.08:
                _score, comp_full = comp_pool[best_idx]
                comp = comp_full
                baseline_xy = _select_component_polyline_hybrid(
                    comp_full,
                    guide_xy,
                    center_np,
                    int(polylines.shape[2]),
                    skeletonize_fn=skeletonize_mask,
                    fallback_fn=mask_to_polyline,
                    prefer_full_endpoints=False,
                )
                baseline_len = float(np.linalg.norm(baseline_xy[1:] - baseline_xy[:-1], axis=1).sum()) if baseline_xy.ndim == 2 and baseline_xy.shape[0] >= 2 else 0.0
                pts_xy = baseline_xy
                pts_len = baseline_len
                if bool(color_affinity) and color_proto is not None and float(color_reliability) > 0.0:
                    color_xy = _select_component_polyline_hybrid(
                        comp_full,
                        guide_xy,
                        center_np,
                        int(polylines.shape[2]),
                        skeletonize_fn=skeletonize_mask,
                        fallback_fn=mask_to_polyline,
                        prefer_full_endpoints=False,
                        color_lab=color_lab_b,
                        color_proto=color_proto,
                        color_reliability=float(color_reliability),
                    )
                    color_len = float(np.linalg.norm(color_xy[1:] - color_xy[:-1], axis=1).sum()) if color_xy.ndim == 2 and color_xy.shape[0] >= 2 else 0.0
                    if color_len >= 2.0 and baseline_len >= 2.0 and _endpoint_candidate_is_safe(
                        color_xy,
                        baseline_xy,
                        guide_xy,
                        comp_full,
                        center_np,
                        int(polylines.shape[2]),
                    ):
                        pts_xy = color_xy
                        pts_len = color_len
                if bool(endpoint_trace) and bool(soft_ownership) and own_q is not None:
                    # Try endpoint-aware alternatives, but accept them only
                    # when they remain as plausible as the old stable trace.
                    endpoint_candidates: List[Tuple[np.ndarray, np.ndarray, bool]] = []
                    owned = _query_owned_trace_component(
                        comp_full,
                        own_q,
                        corridor,
                        min_component_pixels=int(min_component_pixels),
                    )
                    if int(owned.sum()) >= int(min_component_pixels):
                        trace_center = (center_np * np.clip(0.35 + 0.65 * own_q, 0.0, 1.0)).astype(np.float32)
                        owned_xy = _select_component_polyline_hybrid(
                            owned,
                            guide_xy,
                            trace_center,
                            int(polylines.shape[2]),
                            skeletonize_fn=skeletonize_mask,
                            fallback_fn=mask_to_polyline,
                            prefer_full_endpoints=True,
                            color_lab=color_lab_b if bool(color_affinity) else None,
                            color_proto=color_proto if bool(color_affinity) else None,
                            color_reliability=float(color_reliability) if bool(color_affinity) else 0.0,
                        )
                        endpoint_candidates.append((owned_xy, owned, True))

                    full_endpoint_xy = _select_component_polyline_hybrid(
                        comp_full,
                        guide_xy,
                        center_np,
                        int(polylines.shape[2]),
                        skeletonize_fn=skeletonize_mask,
                        fallback_fn=mask_to_polyline,
                        prefer_full_endpoints=True,
                        color_lab=color_lab_b if bool(color_affinity) else None,
                        color_proto=color_proto if bool(color_affinity) else None,
                        color_reliability=float(color_reliability) if bool(color_affinity) else 0.0,
                    )
                    endpoint_candidates.append((full_endpoint_xy, comp_full, False))

                    for cand_xy, cand_comp, cand_reusable in endpoint_candidates:
                        cand_len = float(np.linalg.norm(cand_xy[1:] - cand_xy[:-1], axis=1).sum()) if cand_xy.ndim == 2 and cand_xy.shape[0] >= 2 else 0.0
                        if cand_len < 2.0 or baseline_len < 2.0:
                            continue
                        if _endpoint_candidate_is_safe(
                            cand_xy,
                            baseline_xy,
                            guide_xy,
                            comp_full,
                            center_np,
                            int(polylines.shape[2]),
                        ):
                            pts_xy = cand_xy
                            pts_len = cand_len
                            comp = cand_comp
                            reuse_selected_component = bool(cand_reusable)
                            break
                if pts_xy.ndim != 2 or pts_xy.shape[0] < 2 or pts_len < 2.0:
                    pts_xy = mask_to_polyline(torch.from_numpy(comp.astype(np.float32)), simplify_epsilon=0.25, max_points=max(256, int(polylines.shape[2])))
                    pts_len = float(np.linalg.norm(pts_xy[1:] - pts_xy[:-1], axis=1).sum()) if pts_xy.ndim == 2 and pts_xy.shape[0] >= 2 else 0.0
                if pts_xy.ndim == 2 and pts_xy.shape[0] >= 2 and pts_len >= 2.0:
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

            if int(mask.sum()) < 4:
                continue
            if bool(soft_ownership) and best_owner_score > 0.0:
                out_score = s * (1.0 + 0.03 * float(best_owner_score))
            else:
                out_score = s

            rank_score = float(out_score.detach().cpu())
            if bool(soft_ownership):
                rank_score += 0.02 * max(float(best_score), 0.0) + 0.04 * max(float(best_owner_score), 0.0)
            dup_idx = _polyline_duplicate_index(poly, kept_polys, thresh=float(nms_thresh), use_overlap=True)
            if dup_idx >= 0:
                if bool(soft_ownership) and dup_idx < len(kept_rank_scores) and rank_score > kept_rank_scores[dup_idx] + 0.002:
                    kept_masks[dup_idx] = mask
                    kept_scores[dup_idx] = out_score
                    kept_polys[dup_idx] = poly
                    kept_rank_scores[dup_idx] = rank_score
                    if selected_comp_idx >= 0:
                        if not bool(reuse_selected_component):
                            used_comp.add(selected_comp_idx)
                    claim = mask.detach().cpu().numpy().astype(np.uint8)
                    claim_radius = max(2, int(trace_radius_px) // 6)
                    claim_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * claim_radius + 1, 2 * claim_radius + 1))
                    claimed_np |= cv2.dilate(claim, claim_kernel, iterations=1).astype(bool)
                continue

            kept_masks.append(mask)
            kept_scores.append(out_score)
            kept_polys.append(poly)
            kept_rank_scores.append(rank_score)
            if selected_comp_idx >= 0:
                if not bool(reuse_selected_component):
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


@torch.no_grad()
def extract_query_ownership_component_predictions(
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
    """Assign dense components with learned query ownership maps.

    v11 trains query_ownership_logits to mark which centerline pixels belong to
    each query.  This extractor uses that learned ownership as the primary
    component-assignment cue, while keeping the old query corridor and dense
    component confidence as stabilizers.  The goal is to suppress duplicate or
    weak query/component matches without touching the trained geometry.
    """
    if (
        "centerline_logits" not in outputs
        or "pred_polylines" not in outputs
        or "query_ownership_logits" not in outputs
    ):
        return extract_query_component_assign_predictions(
            outputs,
            score_thresh=score_thresh,
            top_k=top_k,
            quality_power=quality_power,
            nms_thresh=nms_thresh,
            dynamic_top_k=dynamic_top_k,
            dynamic_top_k_margin=dynamic_top_k_margin,
            dynamic_top_k_mode=dynamic_top_k_mode,
            centerline_thresh=centerline_thresh,
            trace_radius_px=trace_radius_px,
            min_component_pixels=min_component_pixels,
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
    ownership_prob = torch.sigmoid(outputs["query_ownership_logits"]).float()
    if ownership_prob.shape[-2:] != (height, width):
        ownership_prob = F.interpolate(ownership_prob, size=(height, width), mode="bilinear", align_corners=False)

    merged: List[Tensor] = []
    masks_list: List[Tensor] = []
    scores_list: List[Tensor] = []
    poly_list: List[Tensor] = []

    for b in range(bsz):
        max_keep = int(top_k) if int(top_k) > 0 else scores.shape[1]
        if count_pred is not None:
            max_keep = int(count_pred[b].item()) + int(dynamic_top_k_margin)
            max_keep = min(max(max_keep, 1), int(top_k) if int(top_k) > 0 else scores.shape[1])

        query_budget = min(scores.shape[1], max(max_keep + 4, max_keep * 2, 8))
        order = torch.argsort(scores[b], descending=True)[:query_budget]
        center_np = center_prob[b, 0].detach().cpu().numpy().astype(np.float32)
        own_np = ownership_prob[b].detach().cpu().numpy().astype(np.float32)
        comp_pool = _dense_centerline_components(
            center_np,
            centerline_thresh=float(centerline_thresh),
            min_component_pixels=int(min_component_pixels),
            max_components=max(int(top_k) * 5, max_keep * 5, 16),
        )

        pair_candidates: List[Tuple[float, int, int, float, float]] = []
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
            guide_len = float(np.linalg.norm(guide_xy[1:] - guide_xy[:-1], axis=1).sum())
            own_q = own_np[qi] if qi < own_np.shape[0] else None

            for ci, (comp_score, comp) in enumerate(comp_pool):
                area = int(comp.sum())
                if area < int(min_component_pixels):
                    continue
                overlap = int((comp & corridor_bool).sum()) if corridor_area > 0 else 0
                comp_cover = overlap / max(float(area), 1.0)
                corridor_cover = overlap / max(float(corridor_area), 1.0) if corridor_area > 0 else 0.0
                overlap_score = min(1.0, 0.65 * comp_cover + 0.35 * corridor_cover)

                if own_q is not None:
                    own_vals = own_q[comp]
                    own_mean = float(own_vals.mean()) if own_vals.size > 0 else 0.0
                    own_peak = float(np.percentile(own_vals, 75)) if own_vals.size > 0 else 0.0
                    own_cover = float((own_vals >= 0.35).mean()) if own_vals.size > 0 else 0.0
                else:
                    own_mean = 0.0
                    own_peak = 0.0
                    own_cover = 0.0

                if overlap <= 0 and own_mean < 0.08 and own_cover < 0.02:
                    continue

                length_score = min(1.0, area / max(guide_len * max(1, thickness), 1.0)) if guide_len > 1e-6 else 0.5
                pair_score = (
                    0.28 * overlap_score
                    + 0.24 * own_peak
                    + 0.20 * own_mean
                    + 0.10 * own_cover
                    + 0.10 * float(comp_score)
                    + 0.05 * qs
                    + 0.03 * length_score
                )
                pair_candidates.append((float(pair_score), qi, ci, qs, own_mean))

        pair_candidates.sort(key=lambda x: x[0], reverse=True)
        used_q: set[int] = set()
        used_c: set[int] = set()
        kept_masks: List[Tensor] = []
        kept_scores: List[Tensor] = []
        kept_polys: List[Tensor] = []

        for pair_score, qi, ci, qs, own_mean in pair_candidates:
            if len(kept_polys) >= max_keep:
                break
            if qi in used_q or ci in used_c:
                continue
            if pair_score < 0.12:
                continue
            if own_mean < 0.015 and pair_score < 0.22:
                continue
            if pair_score < 0.20 and len(kept_polys) >= max(1, max_keep - 1):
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
        metrics["debug_cls_curve_mean"] = float(cls_scores.mean().detach().cpu())
        if "pred_quality" in outputs:
            quality = torch.sigmoid(outputs["pred_quality"])
            metrics["debug_quality_max"] = float(quality.max().detach().cpu())
            metrics["debug_quality_mean"] = float(quality.mean().detach().cpu())
            scores = scores * quality.pow(float(quality_power))
        if "pred_polylines" in outputs and float(centerline_score_power) != 0.0:
            line_scores_for_debug = _polyline_centerline_scores(outputs, outputs["pred_polylines"])
            if line_scores_for_debug is not None:
                line_factor = (0.75 + 0.25 * line_scores_for_debug).pow(float(centerline_score_power))
                scores = scores * line_factor
        metrics["debug_score_max"] = float(scores.max().detach().cpu())
        metrics["debug_score_mean"] = float(scores.mean().detach().cpu())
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
    if "legend_logits" in outputs:
        legend_probs = torch.sigmoid(outputs["legend_logits"])
        metrics["debug_legend_prob_max"] = float(legend_probs.max().detach().cpu())
        metrics["debug_legend_area_05"] = float((legend_probs > 0.5).float().mean().detach().cpu())
    if "query_ownership_logits" in outputs:
        own = torch.sigmoid(outputs["query_ownership_logits"])
        metrics["debug_ownership_max"] = float(own.max().detach().cpu())
        metrics["debug_ownership_area_05"] = float((own > 0.5).float().mean().detach().cpu())
    if "curve_logits" in outputs:
        curve_probs = torch.sigmoid(outputs["curve_logits"])
        metrics["debug_curve_area_05"] = float((curve_probs > 0.5).float().mean().detach().cpu())
    if "direction_logits" in outputs:
        direction = outputs["direction_logits"].detach().float()
        metrics["debug_direction_norm_mean"] = float(direction.norm(dim=1).mean().cpu())
    for key, value in outputs.items():
        if (key.startswith("debug_deformable_") or key.startswith("debug_ordered_")) and torch.is_tensor(value):
            metrics[key] = float(value.detach().float().mean().cpu())
    return metrics


def _gt_centerline_debug_metrics(outputs: Dict[str, Tensor], targets: Dict[str, Tensor]) -> Dict[str, float]:
    if "centerline_logits" not in outputs or "gt_polylines" not in targets:
        return {}
    center = torch.sigmoid(outputs["centerline_logits"]).float()
    gt = targets["gt_polylines"].to(center.device).float()
    valid = targets.get("gt_polyline_valid", targets.get("instance_valid"))
    if valid is None:
        valid = gt.abs().sum(dim=(2, 3)) > 0
    else:
        valid = valid.to(center.device) > 0.5
    if gt.dim() != 4 or center.dim() != 4:
        return {}
    bsz, _c, h, w = center.shape
    vals_all: List[Tensor] = []
    for b in range(min(bsz, gt.shape[0])):
        pts = gt[b, valid[b]]
        if pts.numel() == 0:
            continue
        grid = pts.clone()
        grid[..., 0] = grid[..., 0] / max(float(w - 1), 1.0) * 2.0 - 1.0
        grid[..., 1] = grid[..., 1] / max(float(h - 1), 1.0) * 2.0 - 1.0
        sampled = F.grid_sample(
            center[b : b + 1],
            grid.reshape(1, -1, 1, 2),
            mode="bilinear",
            padding_mode="zeros",
            align_corners=True,
        ).reshape(-1)
        vals_all.append(sampled.detach())
    if not vals_all:
        return {}
    vals = torch.cat(vals_all).float()
    return {
        "debug_gt_centerline_score_mean": float(vals.mean().cpu()),
        "debug_gt_centerline_score_min": float(vals.min().cpu()),
        "debug_gt_centerline_score_p10": float(torch.quantile(vals, 0.10).cpu()),
    }


def _add_trajectory_scores(metrics: Dict[str, float], prefix: str = "") -> None:
    """Add coordinate-oriented model-selection scores.

    Dense centerline F1 is useful for checking whether the network sees curve
    pixels, but it can prefer thick/merged predictions.  The final digitization
    task needs per-curve ordered coordinates, so checkpoint selection should
    reward instance success, point accuracy, count sanity, and low Chamfer.
    """
    success5 = float(metrics.get(prefix + "centerline_success_rate_5px", 0.0))
    strict5 = float(metrics.get(prefix + "centerline_strict_success_rate_5px", 0.0))
    inst_f1 = float(metrics.get(prefix + "centerline_instance_f1_5px", 0.0))
    point5 = float(metrics.get(prefix + "centerline_point_acc_5px", 0.0))
    extract_f1 = float(metrics.get(prefix + "extract_centerline_f1_5px", metrics.get("extract_centerline_f1_5px", 0.0)))
    count_err = float(metrics.get(prefix + "curve_count_error", metrics.get("curve_count_error", 1.0)))
    chamfer = float(metrics.get(prefix + "centerline_chamfer_px", 724.0))
    mae = float(metrics.get(prefix + "centerline_mae_px", chamfer))
    endpoint = float(metrics.get(prefix + "centerline_endpoint_mae_px", chamfer))

    chamfer_score = 1.0 / (1.0 + max(0.0, min(chamfer, 724.0)) / 50.0)
    mae_score = 1.0 / (1.0 + max(0.0, min(mae, 724.0)) / 50.0)
    endpoint_score = 1.0 / (1.0 + max(0.0, min(endpoint, 724.0)) / 35.0)
    shape_error = chamfer + 0.25 * mae + 0.75 * endpoint
    metrics[prefix + "trajectory_shape_error_px"] = shape_error
    metrics[prefix + "trajectory_error_px"] = shape_error + 15.0 * count_err

    # Higher is better.  The scale is intentionally interpretable rather than
    # normalized: success terms dominate, while Chamfer/MAE break ties between
    # visually similar extractions.
    metrics[prefix + "trajectory_score"] = (
        2.00 * success5
        + 1.25 * strict5
        + 1.00 * inst_f1
        + 0.75 * point5
        + 0.25 * extract_f1
        + 0.35 * chamfer_score
        + 0.15 * mae_score
        + 0.20 * endpoint_score
        - 0.75 * count_err
    )
    metrics[prefix + "coordinate_score"] = (
        success5
        + 0.50 * strict5
        + 0.50 * point5
        + 0.35 * chamfer_score
        + 0.15 * mae_score
        + 0.20 * endpoint_score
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
    images: Optional[Tensor] = None,
    include_query_diagnostics: bool = False,
) -> Dict[str, float]:
    metrics: Dict[str, float] = {}
    dense_modes = {"dense", "curve_graph_trace", "dense_graph_trace", "curve_first_graph"}
    query_outputs_available = "pred_logits" in outputs and "pred_quality" in outputs
    if str(extract_mode) not in dense_modes and not query_outputs_available and "centerline_logits" in outputs:
        extract_mode = "curve_graph_trace"
    if bool(include_query_diagnostics):
        metrics.update(_debug_metrics(
            outputs,
            score_thresh=score_thresh,
            quality_power=quality_power,
            centerline_score_power=centerline_score_power,
        ))
    metrics.update(_gt_centerline_debug_metrics(outputs, targets))

    if extract_mode == "dense" and "centerline_logits" in outputs:
        curve_probs, pred_masks_list, _scores_list, pred_polylines_list = extract_dense_centerline_predictions(
            outputs,
            centerline_thresh=centerline_thresh,
            top_k=top_k,
            min_component_pixels=min_component_pixels,
            polyline_points=int(outputs["pred_polylines"].shape[2]) if "pred_polylines" in outputs else 128,
            thickness=thickness,
        )
    elif extract_mode in {"curve_graph_trace", "dense_graph_trace", "curve_first_graph"} and "centerline_logits" in outputs:
        curve_probs, pred_masks_list, _scores_list, pred_polylines_list = extract_curve_graph_trace_predictions(
            outputs,
            centerline_thresh=centerline_thresh,
            top_k=top_k,
            min_component_pixels=min_component_pixels,
            polyline_points=int(outputs["pred_polylines"].shape[2]) if "pred_polylines" in outputs else 128,
            thickness=thickness,
            nms_thresh=nms_thresh,
            images=images,
            score_thresh=score_thresh,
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
    elif extract_mode in {"query_ownership_component", "ownership_component", "owned_component"} and "centerline_logits" in outputs:
        curve_probs, pred_masks_list, _scores_list, pred_polylines_list = extract_query_ownership_component_predictions(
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
    elif extract_mode in {
        "query_rerank_snap_guard",
        "query_snap_guard",
        "rerank_snap_guard",
        "query_keep_snap_guard",
    } and "centerline_logits" in outputs:
        curve_probs, pred_masks_list, _scores_list, pred_polylines_list = extract_query_rerank_snap_guard_predictions(
            outputs,
            score_thresh=score_thresh,
            top_k=top_k,
            quality_power=quality_power,
            nms_thresh=nms_thresh,
            centerline_score_power=centerline_score_power,
            dynamic_top_k=dynamic_top_k,
            dynamic_top_k_margin=dynamic_top_k_margin,
            dynamic_top_k_mode=dynamic_top_k_mode,
            centerline_thresh=centerline_thresh,
            trace_radius_px=int(trace_radius_px),
            min_component_pixels=min_component_pixels,
            thickness=thickness,
        )
    elif extract_mode in {
        "query_component_keep_rerank",
        "query_keep_rerank",
        "component_keep_rerank",
        "query_component_rerank",
    } and "centerline_logits" in outputs:
        curve_probs, pred_masks_list, _scores_list, pred_polylines_list = extract_query_component_keep_rerank_predictions(
            outputs,
            score_thresh=score_thresh,
            top_k=top_k,
            quality_power=quality_power,
            nms_thresh=nms_thresh,
            centerline_score_power=centerline_score_power,
            dynamic_top_k=dynamic_top_k,
            dynamic_top_k_margin=dynamic_top_k_margin,
            dynamic_top_k_mode=dynamic_top_k_mode,
            centerline_thresh=centerline_thresh,
            trace_radius_px=int(trace_radius_px),
            min_component_pixels=min_component_pixels,
            thickness=thickness,
            soft_ownership=True,
            endpoint_trace=True,
            images=images,
        )
    elif extract_mode in {
        "query_component_soft_ownership_color",
        "soft_ownership_component_color",
        "component_soft_ownership_color",
        "query_component_color",
    } and "centerline_logits" in outputs:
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
            soft_ownership=True,
            color_affinity=True,
            images=images,
        )
    elif extract_mode in {
        "query_component_soft_ownership_endpoint",
        "soft_ownership_component_endpoint",
        "component_soft_ownership_endpoint",
        "query_component_endpoint",
    } and "centerline_logits" in outputs:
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
            soft_ownership=True,
            endpoint_trace=True,
        )
    elif extract_mode in {"query_component_soft_ownership", "soft_ownership_component", "component_soft_ownership"} and "centerline_logits" in outputs:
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
            soft_ownership=True,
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
            "centerline_endpoint_mae_px",
            "centerline_endpoint_rmse_px",
            "centerline_start_mae_px",
            "centerline_end_mae_px",
            "centerline_endpoint_acc_2px",
            "centerline_endpoint_acc_3px",
            "centerline_endpoint_acc_5px",
            "centerline_endpoint_acc_8px",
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

        # Legacy raw-query diagnostics are disabled by default.  The current
        # trajectory pipeline keeps query outputs only for checkpoint
        # compatibility; final metrics should describe dense graph tracing.
        if bool(include_query_diagnostics) and "pred_polylines" in outputs:
            gt_polylines_list = _targets_to_gt_polyline_list(targets)
            _query_curve_probs, query_masks_list, _query_scores, query_polylines_list = extract_polystroke_predictions(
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
            _add_prefixed_instance_metrics(
                metrics,
                "query_",
                query_masks_list,
                query_polylines_list,
                gt_masks_list,
                gt_polylines_list,
                include_count=True,
            )
            _oracle_curve_probs, oracle_masks_list, _oracle_scores, oracle_polylines_list = extract_all_query_polystroke_predictions(
                outputs,
                thickness=thickness,
            )
            _add_prefixed_instance_metrics(
                metrics,
                "query_oracle_",
                oracle_masks_list,
                oracle_polylines_list,
                gt_masks_list,
                gt_polylines_list,
                include_count=False,
            )
            metrics.update(_query_selector_diagnostics(
                outputs,
                targets,
                score_thresh=score_thresh,
                top_k=top_k,
                quality_power=quality_power,
                centerline_score_power=centerline_score_power,
                dynamic_top_k=dynamic_top_k,
                dynamic_top_k_margin=dynamic_top_k_margin,
                dynamic_top_k_mode=dynamic_top_k_mode,
            ))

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
    if bool(include_query_diagnostics) and "query_trajectory_error_px" in metrics and "trajectory_error_px" in metrics:
        metrics["query_minus_extract_trajectory_error_px"] = (
            float(metrics["query_trajectory_error_px"]) - float(metrics["trajectory_error_px"])
        )
    if bool(include_query_diagnostics) and "query_oracle_trajectory_shape_error_px" in metrics and "trajectory_shape_error_px" in metrics:
        metrics["query_oracle_minus_extract_shape_error_px"] = (
            float(metrics["query_oracle_trajectory_shape_error_px"]) - float(metrics["trajectory_shape_error_px"])
        )
    return metrics

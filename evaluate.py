"""
Centerline-first evaluation for chart curve extraction.

This module intentionally keeps validation metrics compact and focused on the
actual goal of the project: extracting ordered curve centerlines.  Region-style
metrics such as COCO AP/PQ are omitted from the training log because thin curves
are fundamentally 1D objects and those metrics were noisy for this task.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from torch import Tensor


# ---------------------------------------------------------------------------
# Metric ordering used by aggregate_metrics() and train.py's dict iteration
# ---------------------------------------------------------------------------

CORE_METRIC_ORDER: Tuple[str, ...] = (
    # Primary final extraction metrics over GT centerlines
    "extract_success_3px",
    "extract_success_5px",
    "extract_centerline_f1_3px",
    "extract_centerline_precision_3px",
    "extract_centerline_recall_3px",
    "extract_centerline_f1_5px",
    "extract_centerline_precision_5px",
    "extract_centerline_recall_5px",
    # Per-instance centerline success after matching predicted/GT curves
    "centerline_mae_px",
    "centerline_rmse_px",
    "centerline_chamfer_px",
    "centerline_endpoint_mae_px",
    "centerline_endpoint_rmse_px",
    "centerline_start_mae_px",
    "centerline_end_mae_px",
    "centerline_endpoint_acc_3px",
    "centerline_endpoint_acc_5px",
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
    # Topology of the merged extracted centerline
    "extract_cldice",
    "extract_connectivity",
    "extract_fragmentation",
    "extract_endpoint_error",
    # Count sanity
    "curve_count_error",
    "pred_curve_count",
    "gt_curve_count",
    # Auxiliary dense centerline head
    "centerline_head_f1_3px",
    "centerline_head_precision_3px",
    "centerline_head_recall_3px",
    # Minimal query/mask diagnostics
    "debug_queries_over_thresh",
    "debug_score_max",
    "debug_cls_curve_max",
    "debug_quality_max",
    "debug_mask_area_05",
    "debug_polyline_min",
    "debug_polyline_max",
    "debug_polyline_std",
    "debug_ref_min",
    "debug_ref_max",
    "debug_ref_std",
    "debug_center_area_05",
)


# ---------------------------------------------------------------------------
# Basic helpers
# ---------------------------------------------------------------------------

def _ensure_channel_first(mask: Tensor) -> Tensor:
    if mask.dim() == 3:
        return mask.unsqueeze(1)
    return mask


def _to_bool_2d(mask: Tensor) -> np.ndarray:
    arr = mask.detach().float().cpu().numpy()
    if arr.ndim == 3:
        arr = arr[0]
    return arr > 0.5


def compute_pixel_metrics(pred: Tensor, gt: Tensor, eps: float = 1e-6) -> Dict[str, float]:
    """Pixel IoU/Dice/precision/recall for binary masks; kept for internal use."""
    p = (_ensure_channel_first(pred) > 0.5).float().flatten()
    g = (_ensure_channel_first(gt) > 0.5).float().flatten()
    tp = (p * g).sum()
    fp = (p * (1.0 - g)).sum()
    fn = ((1.0 - p) * g).sum()
    union = tp + fp + fn
    return {
        "iou": float((tp + eps) / (union + eps)),
        "dice": float((2 * tp + eps) / (2 * tp + fp + fn + eps)),
        "precision": float((tp + eps) / (tp + fp + eps)),
        "recall": float((tp + eps) / (tp + fn + eps)),
    }


def compute_tolerant_centerline_metrics(
    pred: Tensor,
    gt: Tensor,
    thresholds: Tuple[int, ...] = (3, 5),
    prefix: str = "centerline",
    eps: float = 1e-6,
) -> Dict[str, float]:
    """Centerline precision/recall/F1 with pixel tolerance bands."""
    pred_np = (_ensure_channel_first(pred).detach().cpu().numpy() > 0.5)
    gt_np = (_ensure_channel_first(gt).detach().cpu().numpy() > 0.5)
    metrics: Dict[str, float] = {}

    try:
        from scipy import ndimage as ndi

        def dist_to(mask: np.ndarray) -> np.ndarray:
            return ndi.distance_transform_edt(~mask)

    except Exception:
        def dist_to(mask: np.ndarray) -> np.ndarray:
            inv = (~mask).astype(np.uint8)
            return cv2.distanceTransform(inv, cv2.DIST_L2, 3)

    for tol in thresholds:
        precisions: List[float] = []
        recalls: List[float] = []
        f1s: List[float] = []
        for b in range(pred_np.shape[0]):
            p = pred_np[b, 0]
            g = gt_np[b, 0]
            p_count = float(p.sum())
            g_count = float(g.sum())

            if p_count < 1 and g_count < 1:
                precisions.append(1.0)
                recalls.append(1.0)
                f1s.append(1.0)
                continue
            if p_count < 1 or g_count < 1:
                precisions.append(0.0)
                recalls.append(0.0)
                f1s.append(0.0)
                continue

            d_to_gt = dist_to(g)
            d_to_pred = dist_to(p)
            precision = float(((p & (d_to_gt <= tol)).sum() + eps) / (p_count + eps))
            recall = float(((g & (d_to_pred <= tol)).sum() + eps) / (g_count + eps))
            f1 = float(2.0 * precision * recall / max(precision + recall, eps))
            precisions.append(precision)
            recalls.append(recall)
            f1s.append(f1)

        metrics[f"{prefix}_precision_{tol}px"] = float(np.mean(precisions)) if precisions else 0.0
        metrics[f"{prefix}_recall_{tol}px"] = float(np.mean(recalls)) if recalls else 0.0
        metrics[f"{prefix}_f1_{tol}px"] = float(np.mean(f1s)) if f1s else 0.0

    return metrics


# ---------------------------------------------------------------------------
# Skeleton / topology metrics centered on final extracted centerlines
# ---------------------------------------------------------------------------


def compute_centerline_extraction_metrics(
    pred: Tensor,
    gt: Tensor,
    thresholds: Tuple[int, ...] = (3, 5),
    prefix: str = "extract_centerline",
    pred_counts: Optional[List[int]] = None,
    gt_counts: Optional[List[int]] = None,
    eps: float = 1e-6,
) -> Dict[str, float]:
    """Merged-output centerline metrics plus practical success rates.

    ``extract_success_Tpx`` is image-level.  A validation image is successful
    when the merged prediction has tolerant F1 >= 0.45, recall >= 0.50,
    precision >= 0.30, and the predicted instance count is not off by more than
    50%.  This rejects both empty predictions and many-duplicate predictions.
    """
    pred_np = (_ensure_channel_first(pred).detach().cpu().numpy() > 0.5)
    gt_np = (_ensure_channel_first(gt).detach().cpu().numpy() > 0.5)
    metrics: Dict[str, float] = {}

    try:
        from scipy import ndimage as ndi

        def dist_to(mask: np.ndarray) -> np.ndarray:
            return ndi.distance_transform_edt(~mask)

    except Exception:
        def dist_to(mask: np.ndarray) -> np.ndarray:
            inv = (~mask).astype(np.uint8)
            return cv2.distanceTransform(inv, cv2.DIST_L2, 3)

    for tol in thresholds:
        precisions: List[float] = []
        recalls: List[float] = []
        f1s: List[float] = []
        successes: List[float] = []
        for b in range(pred_np.shape[0]):
            p = pred_np[b, 0]
            g = gt_np[b, 0]
            p_count = float(p.sum())
            g_count = float(g.sum())
            if p_count < 1 and g_count < 1:
                precision = recall = f1 = 1.0
            elif p_count < 1 or g_count < 1:
                precision = recall = f1 = 0.0
            else:
                d_to_gt = dist_to(g)
                d_to_pred = dist_to(p)
                precision = float(((p & (d_to_gt <= tol)).sum() + eps) / (p_count + eps))
                recall = float(((g & (d_to_pred <= tol)).sum() + eps) / (g_count + eps))
                f1 = float(2.0 * precision * recall / max(precision + recall, eps))
            precisions.append(precision)
            recalls.append(recall)
            f1s.append(f1)

            count_ok = True
            if pred_counts is not None and gt_counts is not None and b < len(pred_counts) and b < len(gt_counts):
                gt_n = max(int(gt_counts[b]), 1)
                count_ok = (abs(int(pred_counts[b]) - int(gt_counts[b])) / gt_n) <= 0.5
            successes.append(1.0 if (f1 >= 0.45 and recall >= 0.50 and precision >= 0.30 and count_ok) else 0.0)

        metrics[f"{prefix}_precision_{tol}px"] = float(np.mean(precisions)) if precisions else 0.0
        metrics[f"{prefix}_recall_{tol}px"] = float(np.mean(recalls)) if recalls else 0.0
        metrics[f"{prefix}_f1_{tol}px"] = float(np.mean(f1s)) if f1s else 0.0
        if prefix == "extract_centerline":
            metrics[f"extract_success_{tol}px"] = float(np.mean(successes)) if successes else 0.0
    return metrics


def _skeletonize_np(mask: np.ndarray) -> np.ndarray:
    try:
        from skimage.morphology import skeletonize
        return skeletonize(mask > 0.5).astype(np.float32)
    except Exception:
        try:
            from scipy import ndimage as ndi
            binary = mask > 0.5
            skel = np.zeros_like(binary, dtype=bool)
            elem = np.ones((3, 3), dtype=bool)
            temp = binary.copy()
            while temp.any():
                eroded = ndi.binary_erosion(temp, structure=elem, border_value=0)
                opened = ndi.binary_dilation(eroded, structure=elem)
                skel |= temp & ~opened
                temp = eroded
            return skel.astype(np.float32)
        except Exception:
            # Conservative fallback: use the input as a skeleton-like mask.
            return (mask > 0.5).astype(np.float32)


def compute_cldice(pred: Tensor, gt: Tensor, eps: float = 1e-8) -> float:
    """clDice using skeletons; suitable for centerline-like structures."""
    pred_np = _ensure_channel_first(pred).detach().cpu().numpy()
    gt_np = _ensure_channel_first(gt).detach().cpu().numpy()
    tprec_total = tprec_denom = 0.0
    tsens_total = tsens_denom = 0.0

    for b in range(pred_np.shape[0]):
        p = (pred_np[b, 0] > 0.5).astype(np.float32)
        g = (gt_np[b, 0] > 0.5).astype(np.float32)
        if g.sum() < 1:
            continue
        skel_p = _skeletonize_np(p)
        skel_g = _skeletonize_np(g)
        tprec_total += float((skel_p * g).sum())
        tprec_denom += float(skel_p.sum()) + eps
        tsens_total += float((skel_g * p).sum())
        tsens_denom += float(skel_g.sum()) + eps

    if tprec_denom <= eps or tsens_denom <= eps:
        return 0.0
    tprec = tprec_total / tprec_denom
    tsens = tsens_total / tsens_denom
    return float(2.0 * tprec * tsens / max(tprec + tsens, eps))


def _count_components_np(mask: np.ndarray) -> int:
    binary = mask > 0.5
    if not binary.any():
        return 0
    try:
        from scipy import ndimage as ndi
        _, count = ndi.label(binary)
        return int(count)
    except Exception:
        num_labels, _labels = cv2.connectedComponents(binary.astype(np.uint8), connectivity=8)
        return max(int(num_labels) - 1, 0)


def _count_endpoints_np(mask: np.ndarray) -> int:
    binary = (mask > 0.5).astype(np.uint8)
    if binary.sum() == 0:
        return 0
    padded = np.pad(binary, ((1, 1), (1, 1)), mode="constant")
    h, w = binary.shape
    neighbours = np.zeros_like(binary, dtype=np.int32)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            neighbours += padded[1 + dy:1 + dy + h, 1 + dx:1 + dx + w]
    return int(((binary > 0) & (neighbours == 1)).sum())


def compute_connectivity_metrics(pred: Tensor, gt: Tensor, prefix: str = "extract") -> Dict[str, float]:
    pred_np = _ensure_channel_first(pred).detach().cpu().numpy()
    gt_np = _ensure_channel_first(gt).detach().cpu().numpy()
    connectivity_scores: List[float] = []
    fragmentation_scores: List[float] = []
    endpoint_errors: List[float] = []

    for b in range(pred_np.shape[0]):
        p = (pred_np[b, 0] > 0.5).astype(np.float32)
        g = (gt_np[b, 0] > 0.5).astype(np.float32)
        if g.sum() < 1:
            continue
        pred_skel = _skeletonize_np(p)
        gt_skel = _skeletonize_np(g)
        pred_components = _count_components_np(pred_skel)
        gt_components = max(_count_components_np(gt_skel), 1)
        pred_endpoints = _count_endpoints_np(pred_skel)
        gt_endpoints = max(_count_endpoints_np(gt_skel), 1)

        if pred_components == 0:
            connectivity_scores.append(0.0)
            fragmentation_scores.append(1.0)
            endpoint_errors.append(1.0)
            continue
        connectivity_scores.append(min(gt_components / pred_components, 1.0))
        fragmentation_scores.append(max(pred_components - gt_components, 0) / gt_components)
        endpoint_errors.append(min(abs(pred_endpoints - gt_endpoints) / gt_endpoints, 1.0))

    return {
        f"{prefix}_connectivity": float(np.mean(connectivity_scores)) if connectivity_scores else 0.0,
        f"{prefix}_fragmentation": float(np.mean(fragmentation_scores)) if fragmentation_scores else 0.0,
        f"{prefix}_endpoint_error": float(np.mean(endpoint_errors)) if endpoint_errors else 0.0,
    }


# ---------------------------------------------------------------------------
# Instance/coordinate centerline success metrics
# ---------------------------------------------------------------------------

def _threshold_name(threshold: float) -> str:
    return str(int(threshold)) if float(threshold).is_integer() else str(threshold).replace(".", "p")


def _resample_points_np(points: np.ndarray, num_points: int) -> np.ndarray:
    points = np.asarray(points, dtype=np.float32)
    if num_points <= 0:
        return np.zeros((0, 2), dtype=np.float32)
    if points.shape[0] == 0:
        return np.zeros((num_points, 2), dtype=np.float32)
    if points.shape[0] == 1:
        return np.repeat(points[:1], num_points, axis=0).astype(np.float32)
    seg = np.linalg.norm(points[1:] - points[:-1], axis=1)
    arc = np.concatenate([[0.0], np.cumsum(seg)])
    total = float(arc[-1])
    if total <= 1e-6:
        return np.repeat(points[:1], num_points, axis=0).astype(np.float32)
    sample = np.linspace(0.0, total, num_points)
    x = np.interp(sample, arc, points[:, 0])
    y = np.interp(sample, arc, points[:, 1])
    return np.stack([x, y], axis=1).astype(np.float32)


def _ordered_point_errors(
    pred_pts: np.ndarray,
    gt_pts: np.ndarray,
    num_points: int,
    fallback: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if len(pred_pts) == 0 or len(gt_pts) == 0:
        errors = np.full((num_points,), fallback, dtype=np.float32)
        empty = np.zeros((num_points, 2), dtype=np.float32)
        return errors, empty, empty
    pred_rs = _resample_points_np(pred_pts, num_points)
    gt_rs = _resample_points_np(gt_pts, num_points)
    direct = np.linalg.norm(pred_rs - gt_rs, axis=1)
    reverse = np.linalg.norm(pred_rs - gt_rs[::-1], axis=1)
    if float(reverse.mean()) < float(direct.mean()):
        return reverse.astype(np.float32), pred_rs, gt_rs[::-1].copy()
    return direct.astype(np.float32), pred_rs, gt_rs


def _linear_sum_assignment(cost: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    try:
        from scipy.optimize import linear_sum_assignment
        return linear_sum_assignment(cost)
    except Exception:
        rows: List[int] = []
        cols: List[int] = []
        used_rows = set()
        used_cols = set()
        flat_order = np.argsort(cost.reshape(-1))
        n_rows, n_cols = cost.shape
        for flat in flat_order:
            r = int(flat // n_cols)
            c = int(flat % n_cols)
            if r in used_rows or c in used_cols:
                continue
            used_rows.add(r)
            used_cols.add(c)
            rows.append(r)
            cols.append(c)
            if len(rows) >= min(n_rows, n_cols):
                break
        return np.asarray(rows, dtype=np.int64), np.asarray(cols, dtype=np.int64)


def _polyline_tolerance_metrics(pred_pts: np.ndarray, gt_pts: np.ndarray, tol: float, eval_points: int) -> Tuple[float, float, float]:
    """Point-set precision/recall/F1 after arc-length resampling."""
    if len(pred_pts) == 0 or len(gt_pts) == 0:
        return 0.0, 0.0, 0.0
    pred_rs = _resample_points_np(pred_pts, eval_points)
    gt_rs = _resample_points_np(gt_pts, eval_points)
    dist = np.linalg.norm(pred_rs[:, None, :] - gt_rs[None, :, :], axis=-1)
    precision = float((dist.min(axis=1) <= tol).mean()) if pred_rs.size else 0.0
    recall = float((dist.min(axis=0) <= tol).mean()) if gt_rs.size else 0.0
    f1 = 2.0 * precision * recall / max(precision + recall, 1e-8)
    return precision, recall, float(f1)


def _polyline_chamfer(pred_pts: np.ndarray, gt_pts: np.ndarray, fallback: float) -> float:
    if len(pred_pts) == 0 or len(gt_pts) == 0:
        return fallback
    pred_rs = _resample_points_np(pred_pts, 128)
    gt_rs = _resample_points_np(gt_pts, 128)
    dist = np.linalg.norm(pred_rs[:, None, :] - gt_rs[None, :, :], axis=-1)
    return float(0.5 * (dist.min(axis=1).mean() + dist.min(axis=0).mean()))


def compute_centerline_instance_metrics(
    pred_masks_list: List[Tensor],
    gt_masks_list: List[Tensor],
    pred_polylines_list: Optional[List[Optional[Tensor]]] = None,
    gt_polylines_list: Optional[List[np.ndarray]] = None,
    polylines_normalized: bool = True,
    eval_points: int = 128,
    tolerances: Tuple[float, ...] = (2.0, 3.0, 5.0, 8.0),
    success_f1: float = 0.50,
    success_recall: float = 0.60,
    success_precision: float = 0.30,
    strict_success_f1: float = 0.70,
    strict_success_recall: float = 0.70,
    strict_success_precision: float = 0.50,
) -> Dict[str, float]:
    """Per-curve centerline matching and success metrics.

    A GT curve is counted as successfully extracted at tolerance T when the
    matched predicted centerline has:
      F1 >= success_f1, recall >= success_recall, precision >= success_precision.
    This is more meaningful for thin curves than region IoU or COCO AP.
    """
    try:
        from curve_coordinates import mask_to_polyline
    except Exception:
        return {}

    maes: List[float] = []
    rmses: List[float] = []
    chamfers: List[float] = []
    endpoint_maes: List[float] = []
    endpoint_rmses: List[float] = []
    start_errors: List[float] = []
    end_errors: List[float] = []
    endpoint_acc: Dict[float, List[float]] = {tol: [] for tol in tolerances}
    point_acc: Dict[float, List[float]] = {tol: [] for tol in tolerances}
    inst_prec: Dict[float, List[float]] = {tol: [] for tol in tolerances}
    inst_rec: Dict[float, List[float]] = {tol: [] for tol in tolerances}
    inst_f1: Dict[float, List[float]] = {tol: [] for tol in tolerances}
    success_rates: Dict[float, List[float]] = {tol: [] for tol in tolerances}
    strict_success_rates: Dict[float, List[float]] = {tol: [] for tol in tolerances}

    for b_idx, (pred_masks, gt_masks) in enumerate(zip(pred_masks_list, gt_masks_list)):
        h, w = gt_masks.shape[-2:] if gt_masks.numel() else pred_masks.shape[-2:]
        fallback = float(np.hypot(h, w))
        pred_curve_pts: List[np.ndarray] = []
        gt_curve_pts: List[np.ndarray] = []

        for p_idx in range(int(pred_masks.shape[0])):
            direct_polyline = None
            if pred_polylines_list is not None and b_idx < len(pred_polylines_list):
                poly_b = pred_polylines_list[b_idx]
                if poly_b is not None and poly_b.shape[0] > p_idx:
                    direct_polyline = poly_b[p_idx].detach().cpu().numpy().astype(np.float32)
                    if polylines_normalized:
                        direct_polyline[:, 0] *= max(float(w - 1), 1.0)
                        direct_polyline[:, 1] *= max(float(h - 1), 1.0)
            pred_curve_pts.append(
                direct_polyline if direct_polyline is not None
                else mask_to_polyline(pred_masks[p_idx], simplify_epsilon=0.0, max_points=None)
            )

        if gt_polylines_list is not None and b_idx < len(gt_polylines_list):
            gt_poly_b = gt_polylines_list[b_idx]
            gt_curve_pts = [np.asarray(gt_poly_b[i], dtype=np.float32) for i in range(int(gt_poly_b.shape[0]))]
        else:
            gt_curve_pts = [
                mask_to_polyline(gt_masks[g_idx], simplify_epsilon=0.0, max_points=None)
                for g_idx in range(int(gt_masks.shape[0]))
            ]

        n_pred = len(pred_curve_pts)
        n_gt = len(gt_curve_pts)
        if n_gt == 0:
            for tol in tolerances:
                success_rates[tol].append(1.0 if n_pred == 0 else 0.0)
                strict_success_rates[tol].append(1.0 if n_pred == 0 else 0.0)
            continue
        if n_pred == 0:
            for _ in range(n_gt):
                maes.append(fallback)
                rmses.append(fallback)
                chamfers.append(fallback)
                endpoint_maes.append(fallback)
                endpoint_rmses.append(fallback)
                start_errors.append(fallback)
                end_errors.append(fallback)
                for tol in tolerances:
                    endpoint_acc[tol].append(0.0)
                    point_acc[tol].append(0.0)
                    inst_prec[tol].append(0.0)
                    inst_rec[tol].append(0.0)
                    inst_f1[tol].append(0.0)
            for tol in tolerances:
                success_rates[tol].append(0.0)
                strict_success_rates[tol].append(0.0)
            continue

        # Match by the practical 5px F1 first, then ordered MAE as tie-breaker.
        match_tol = 5.0 if 5.0 in tolerances else tolerances[-1]
        cost = np.zeros((n_pred, n_gt), dtype=np.float32)
        for p_idx, pred_pts in enumerate(pred_curve_pts):
            for g_idx, gt_pts in enumerate(gt_curve_pts):
                _, _, f1 = _polyline_tolerance_metrics(pred_pts, gt_pts, match_tol, eval_points)
                errors, _, _ = _ordered_point_errors(pred_pts, gt_pts, eval_points, fallback)
                cost[p_idx, g_idx] = float((1.0 - f1) + 1e-3 * errors.mean())

        row_idx, col_idx = _linear_sum_assignment(cost)
        matched_by_gt = {int(c): int(r) for r, c in zip(row_idx, col_idx)}
        success_count = {tol: 0 for tol in tolerances}
        strict_success_count = {tol: 0 for tol in tolerances}

        for g_idx in range(n_gt):
            p_idx = matched_by_gt.get(g_idx)
            if p_idx is None:
                errors = np.full((eval_points,), fallback, dtype=np.float32)
                mae = rmse = fallback
                chamfer = fallback
                endpoint_d = np.full((2,), fallback, dtype=np.float32)
                per_tol = {tol: (0.0, 0.0, 0.0) for tol in tolerances}
            else:
                pred_pts = pred_curve_pts[p_idx]
                gt_pts = gt_curve_pts[g_idx]
                errors, pred_aligned, gt_aligned = _ordered_point_errors(pred_pts, gt_pts, eval_points, fallback)
                mae = float(errors.mean())
                rmse = float(np.sqrt(np.mean(errors ** 2)))
                chamfer = _polyline_chamfer(pred_pts, gt_pts, fallback=fallback)
                if len(pred_pts) == 0 or len(gt_pts) == 0:
                    endpoint_d = np.full((2,), fallback, dtype=np.float32)
                else:
                    endpoint_d = np.linalg.norm(
                        pred_aligned[[0, -1]] - gt_aligned[[0, -1]],
                        axis=1,
                    ).astype(np.float32)
                per_tol = {tol: _polyline_tolerance_metrics(pred_pts, gt_pts, tol, eval_points) for tol in tolerances}

            maes.append(mae)
            rmses.append(rmse)
            chamfers.append(chamfer)
            endpoint_maes.append(float(endpoint_d.mean()))
            endpoint_rmses.append(float(np.sqrt(np.mean(endpoint_d ** 2))))
            start_errors.append(float(endpoint_d[0]))
            end_errors.append(float(endpoint_d[1]))
            for tol in tolerances:
                precision, recall, f1 = per_tol[tol]
                endpoint_acc[tol].append(float((endpoint_d <= tol).mean()))
                point_acc[tol].append(float((errors <= tol).mean()))
                inst_prec[tol].append(precision)
                inst_rec[tol].append(recall)
                inst_f1[tol].append(f1)
                if f1 >= success_f1 and recall >= success_recall and precision >= success_precision:
                    success_count[tol] += 1
                if (
                    f1 >= strict_success_f1
                    and recall >= strict_success_recall
                    and precision >= strict_success_precision
                ):
                    strict_success_count[tol] += 1

        for tol in tolerances:
            success_rates[tol].append(success_count[tol] / max(n_gt, 1))
            strict_success_rates[tol].append(strict_success_count[tol] / max(n_gt, 1))

    result: Dict[str, float] = {
        "centerline_mae_px": float(np.mean(maes)) if maes else 0.0,
        "centerline_rmse_px": float(np.mean(rmses)) if rmses else 0.0,
        "centerline_chamfer_px": float(np.mean(chamfers)) if chamfers else 0.0,
        "centerline_endpoint_mae_px": float(np.mean(endpoint_maes)) if endpoint_maes else 0.0,
        "centerline_endpoint_rmse_px": float(np.mean(endpoint_rmses)) if endpoint_rmses else 0.0,
        "centerline_start_mae_px": float(np.mean(start_errors)) if start_errors else 0.0,
        "centerline_end_mae_px": float(np.mean(end_errors)) if end_errors else 0.0,
    }
    for tol in tolerances:
        name = _threshold_name(tol)
        result[f"centerline_endpoint_acc_{name}px"] = float(np.mean(endpoint_acc[tol])) if endpoint_acc[tol] else 0.0
        result[f"centerline_point_acc_{name}px"] = float(np.mean(point_acc[tol])) if point_acc[tol] else 0.0
        result[f"centerline_success_rate_{name}px"] = float(np.mean(success_rates[tol])) if success_rates[tol] else 0.0
        result[f"centerline_strict_success_rate_{name}px"] = (
            float(np.mean(strict_success_rates[tol])) if strict_success_rates[tol] else 0.0
        )
    practical_tol = 5.0 if 5.0 in tolerances else tolerances[-1]
    practical_name = _threshold_name(practical_tol)
    result["centerline_success_rate"] = result.get(f"centerline_success_rate_{practical_name}px", 0.0)
    result["centerline_match_rate"] = result["centerline_success_rate"]
    result["centerline_instance_precision_5px"] = float(np.mean(inst_prec[practical_tol])) if inst_prec[practical_tol] else 0.0
    result["centerline_instance_recall_5px"] = float(np.mean(inst_rec[practical_tol])) if inst_rec[practical_tol] else 0.0
    result["centerline_instance_f1_5px"] = float(np.mean(inst_f1[practical_tol])) if inst_f1[practical_tol] else 0.0
    return result


# Backward-compatible alias used by older code paths, now centerline-first.
def compute_coordinate_metrics(*args, **kwargs) -> Dict[str, float]:
    return compute_centerline_instance_metrics(*args, **kwargs)


# ---------------------------------------------------------------------------
# Target and prediction extraction
# ---------------------------------------------------------------------------

def _instance_ids_to_mask_list(instance_ids: Tensor) -> List[Tensor]:
    results: List[Tensor] = []
    for ids in instance_ids:
        uids = torch.unique(ids)
        uids = uids[uids > 0]
        if uids.numel() > 0:
            masks = torch.stack([(ids == uid) for uid in uids], dim=0)
        else:
            h, w = ids.shape[-2:]
            masks = torch.zeros(0, h, w, dtype=torch.bool, device=ids.device)
        results.append(masks)
    return results


def _targets_to_gt_mask_list(targets: Dict[str, Tensor], device: torch.device) -> List[Tensor]:
    if "instance_masks" in targets:
        masks_b = targets["instance_masks"].to(device) > 0.5
        valid = targets.get("instance_valid")
        if valid is None:
            valid_b = masks_b.flatten(2).sum(dim=-1) > 0
        else:
            valid_b = valid.to(device) > 0.5
        return [masks_b[b, valid_b[b]] for b in range(masks_b.shape[0])]
    return _instance_ids_to_mask_list(targets["instance_ids"].to(device).long())


def _targets_to_gt_polyline_list(targets: Dict[str, Tensor]) -> Optional[List[np.ndarray]]:
    if "gt_polylines" not in targets:
        return None
    polylines = targets["gt_polylines"].detach().cpu().float()
    valid = targets.get("gt_polyline_valid")
    if valid is None:
        valid = targets.get("instance_valid")
    if valid is None:
        valid = polylines.abs().sum(dim=(2, 3)) > 0
    else:
        valid = valid.detach().cpu() > 0.5
    result: List[np.ndarray] = []
    for b in range(polylines.shape[0]):
        result.append(polylines[b, valid[b]].numpy().astype(np.float32))
    return result


def _postprocessed_instance_results(
    outputs: Dict[str, Tensor],
    score_thresh: float,
    mask_thresh: float,
    top_k: int = 10,
    quality_power: float = 0.60,
) -> List[Dict[str, Tensor]]:
    from curve_sota_query_seg import InferenceConfig, postprocess_curve_instances

    cfg = InferenceConfig(
        score_thresh=score_thresh,
        mask_thresh=mask_thresh,
        top_k=top_k,
        quality_power=quality_power,
    )
    return postprocess_curve_instances(outputs, cfg)


def _rasterize_pred_polylines(polylines: Tensor, height: int, width: int) -> Tensor:
    canvas = np.zeros((height, width), dtype=np.float32)
    if polylines.numel() == 0:
        return torch.zeros(1, height, width, dtype=torch.float32, device=polylines.device)
    pts_np = polylines.detach().float().cpu().numpy()
    for pts in pts_np:
        if pts.size == 0:
            continue
        pts = np.asarray(pts, dtype=np.float32).copy()
        pts[:, 0] = np.clip(pts[:, 0], 0.0, 1.0) * max(float(width - 1), 1.0)
        pts[:, 1] = np.clip(pts[:, 1], 0.0, 1.0) * max(float(height - 1), 1.0)
        pts_i = np.round(pts).astype(np.int32)
        if pts_i.shape[0] >= 2:
            cv2.polylines(canvas, [pts_i], False, 1.0, thickness=1, lineType=cv2.LINE_AA)
        elif pts_i.shape[0] == 1:
            x, y = int(pts_i[0, 0]), int(pts_i[0, 1])
            canvas[y, x] = 1.0
    return torch.from_numpy((canvas > 0.25).astype(np.float32)).to(polylines.device).unsqueeze(0)


def _merge_instance_centerlines(instance_results: List[Dict[str, Tensor]], height: int, width: int) -> Tensor:
    merged: List[Tensor] = []
    for result in instance_results:
        polylines = result.get("polylines", None)
        if polylines is not None and polylines.numel() > 0:
            merged.append(_rasterize_pred_polylines(polylines, height, width))
        else:
            masks = result["masks"]
            if masks.numel() == 0:
                merged.append(torch.zeros(1, height, width, dtype=torch.float32, device=masks.device))
            else:
                merged.append(masks.any(dim=0, keepdim=True).float())
    return torch.stack(merged, dim=0)


def _extract_curve_predictions(
    outputs: Dict[str, Tensor],
    score_thresh: float,
    mask_thresh: float,
    top_k: int = 10,
    quality_power: float = 0.60,
) -> Tuple[Tensor, Optional[List[Tensor]], Optional[List[Tensor]], Optional[List[Optional[Tensor]]]]:
    if "pred_logits" in outputs and "pred_masks" in outputs:
        instance_results = _postprocessed_instance_results(
            outputs, score_thresh, mask_thresh, top_k=top_k, quality_power=quality_power
        )
        height, width = outputs["pred_masks"].shape[-2:]
        curve_probs = _merge_instance_centerlines(instance_results, height, width)
        pred_masks_list = [result["masks"] for result in instance_results]
        pred_scores_list = [result["scores"] for result in instance_results]
        pred_polylines_list = [result.get("polylines", None) for result in instance_results]
        return curve_probs, pred_masks_list, pred_scores_list, pred_polylines_list

    if "composed_mask" in outputs:
        return _ensure_channel_first(outputs["composed_mask"]), None, None, None
    if "centerline_logits" in outputs:
        return _ensure_channel_first(torch.sigmoid(outputs["centerline_logits"])), None, None, None
    raise KeyError("No usable curve extraction output found in model outputs.")


def _prediction_debug_metrics(outputs: Dict[str, Tensor], score_thresh: float = 0.24, quality_power: float = 0.60) -> Dict[str, float]:
    """Minimal diagnostics for score calibration and over/under-prediction."""
    metrics: Dict[str, float] = {}
    if "pred_logits" in outputs:
        cls_scores = outputs["pred_logits"].softmax(-1)[..., 1]
        scores = cls_scores
        metrics["debug_cls_curve_max"] = float(cls_scores.max().detach().cpu())
        if "pred_quality" in outputs:
            quality = torch.sigmoid(outputs["pred_quality"])
            metrics["debug_quality_max"] = float(quality.max().detach().cpu())
            scores = scores * quality.pow(float(quality_power))
        metrics["debug_score_max"] = float(scores.max().detach().cpu())
        metrics["debug_queries_over_thresh"] = float((scores > score_thresh).float().sum(dim=1).mean().detach().cpu())
    if "pred_masks" in outputs:
        mask_probs = torch.sigmoid(outputs["pred_masks"])
        metrics["debug_mask_area_05"] = float((mask_probs > 0.5).float().mean().detach().cpu())
    if "pred_polylines" in outputs:
        polys = outputs["pred_polylines"].detach().float()
        metrics["debug_polyline_min"] = float(polys.min().cpu())
        metrics["debug_polyline_max"] = float(polys.max().cpu())
        metrics["debug_polyline_std"] = float(polys.std().cpu())
    if "pred_ref_points" in outputs:
        refs = outputs["pred_ref_points"].detach().float()
        metrics["debug_ref_min"] = float(refs.min().cpu())
        metrics["debug_ref_max"] = float(refs.max().cpu())
        metrics["debug_ref_std"] = float(refs.std().cpu())
    if "centerline_logits" in outputs:
        center_probs = torch.sigmoid(outputs["centerline_logits"])
        metrics["debug_center_area_05"] = float((center_probs > 0.5).float().mean().detach().cpu())
    return metrics


def compute_count_metrics(pred_masks_list: List[Tensor], gt_masks_list: List[Tensor]) -> Dict[str, float]:
    errors: List[float] = []
    pred_counts: List[float] = []
    gt_counts: List[float] = []
    for pred, gt in zip(pred_masks_list, gt_masks_list):
        n_pred = int(pred.shape[0])
        n_gt = int(gt.shape[0])
        pred_counts.append(float(n_pred))
        gt_counts.append(float(n_gt))
        errors.append(min(abs(n_pred - n_gt) / max(n_gt, 1), 1.0))
    return {
        "curve_count_error": float(np.mean(errors)) if errors else 0.0,
        "pred_curve_count": float(np.mean(pred_counts)) if pred_counts else 0.0,
        "gt_curve_count": float(np.mean(gt_counts)) if gt_counts else 0.0,
    }


def compute_digitization_metrics(
    pred_data_polylines: Optional[List[np.ndarray]] = None,
    gt_data_polylines: Optional[List[np.ndarray]] = None,
) -> Dict[str, float]:
    """Placeholder for final axis-calibrated data-coordinate evaluation."""
    return {}


# ---------------------------------------------------------------------------
# Unified evaluation
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate_batch(
    outputs: Dict[str, Tensor],
    targets: Dict[str, Tensor],
    device: torch.device,
    score_thresh: float = 0.24,
    mask_thresh: float = 0.65,
    top_k: int = 8,
    quality_power: float = 0.60,
    enable_digitization_metrics: bool = False,
) -> Dict[str, float]:
    """Compute the compact centerline-first validation set.

    Default log intentionally excludes PQ/COCO/mAP/crossing/raw coordinate
    tables.  During training, they either stay zero for a long time or depend
    strongly on thick-mask area.  The retained metrics answer the core question:
    did we extract the curve centerlines accurately, continuously, and with the
    right number of curve instances?
    """
    metrics: Dict[str, float] = {}
    metrics.update(_prediction_debug_metrics(outputs, score_thresh=score_thresh, quality_power=quality_power))

    curve_probs, pred_masks_list, pred_scores_list, pred_polylines_list = _extract_curve_predictions(
        outputs, score_thresh, mask_thresh, top_k=top_k, quality_power=quality_power
    )

    pred_counts: Optional[List[int]] = None
    gt_counts: Optional[List[int]] = None
    gt_masks_list: Optional[List[Tensor]] = None

    if pred_masks_list is not None and ("instance_masks" in targets or "instance_ids" in targets):
        gt_masks_list = _targets_to_gt_mask_list(targets, device)
        pred_counts = [int(m.shape[0]) for m in pred_masks_list]
        gt_counts = [int(m.shape[0]) for m in gt_masks_list]
        metrics.update(compute_count_metrics(pred_masks_list, gt_masks_list))

        # Per-instance centerline success is kept, but only the practical 5px
        # success/F1/precision/recall subset is emitted by aggregate_metrics.
        gt_polylines_list = _targets_to_gt_polyline_list(targets)
        inst_all = compute_centerline_instance_metrics(
            pred_masks_list,
            gt_masks_list,
            pred_polylines_list=pred_polylines_list,
            gt_polylines_list=gt_polylines_list,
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

        # Main merged-output centerline metrics and image-level success rates.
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

        # Auxiliary dense centerline head: only 3px P/R/F1 to keep logs compact.
        if "centerline_logits" in outputs:
            center_pred = _ensure_channel_first(torch.sigmoid(outputs["centerline_logits"]))
            head_metrics = compute_tolerant_centerline_metrics(
                center_pred,
                center_gt,
                thresholds=(3,),
                prefix="centerline_head",
            )
            for key in (
                "centerline_head_f1_3px",
                "centerline_head_precision_3px",
                "centerline_head_recall_3px",
            ):
                if key in head_metrics:
                    metrics[key] = head_metrics[key]

    if enable_digitization_metrics:
        metrics.update(compute_digitization_metrics())

    return metrics


def aggregate_metrics(metric_list: List[Dict[str, float]]) -> Dict[str, float]:
    """Average metrics across batches and keep a stable, compact order."""
    if not metric_list:
        return {}
    all_keys = set()
    for metrics in metric_list:
        all_keys.update(metrics.keys())

    ordered_keys = [key for key in CORE_METRIC_ORDER if key in all_keys]
    ordered_keys.extend(sorted(k for k in all_keys if k not in set(ordered_keys)))

    result: Dict[str, float] = {}
    for key in ordered_keys:
        vals = [metrics[key] for metrics in metric_list if key in metrics]
        result[key] = float(np.mean(vals)) if vals else 0.0
    return result

"""Utilities for converting curve instance masks into ordered coordinate traces.

The model predicts instance masks; the digitization target is a set of ordered
points per curve.  This module provides the deterministic tracing layer used by
inference and coordinate-level evaluation.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
from torch import Tensor


Point = Tuple[float, float]


def _to_numpy_mask(mask: Tensor | np.ndarray) -> np.ndarray:
    if torch.is_tensor(mask):
        arr = mask.detach().cpu().numpy()
    else:
        arr = np.asarray(mask)
    if arr.ndim == 3:
        arr = arr[0]
    return arr > 0.5


def skeletonize_mask(mask: Tensor | np.ndarray) -> np.ndarray:
    """Return a 1px skeleton for a binary curve mask."""
    binary = _to_numpy_mask(mask)
    if not binary.any():
        return np.zeros_like(binary, dtype=bool)
    try:
        from skimage.morphology import skeletonize

        return skeletonize(binary).astype(bool)
    except ImportError:
        from scipy import ndimage as ndi

        skel = np.zeros_like(binary, dtype=bool)
        elem = np.ones((3, 3), dtype=bool)
        temp = binary.copy()
        while temp.any():
            eroded = ndi.binary_erosion(temp, structure=elem, border_value=0)
            opened = ndi.binary_dilation(eroded, structure=elem)
            skel |= temp & ~opened
            temp = eroded
        return skel


def _fallback_greedy_order(coords_yx: np.ndarray) -> np.ndarray:
    """Nearest-neighbour path fallback when scipy sparse graph is unavailable."""
    if len(coords_yx) <= 2:
        return coords_yx
    unused = set(range(len(coords_yx)))
    start = int(np.argmin(coords_yx[:, 0] + coords_yx[:, 1]))
    order = [start]
    unused.remove(start)
    while unused:
        last = coords_yx[order[-1]]
        candidates = np.asarray(list(unused), dtype=np.int64)
        d2 = ((coords_yx[candidates] - last) ** 2).sum(axis=1)
        nxt = int(candidates[int(np.argmin(d2))])
        order.append(nxt)
        unused.remove(nxt)
    return coords_yx[np.asarray(order, dtype=np.int64)]


def order_skeleton_pixels(skeleton: np.ndarray) -> np.ndarray:
    """Order skeleton pixels along the longest graph path.

    Returns coordinates in ``(y, x)`` order.  For open curves this follows the
    longest endpoint-to-endpoint path; for loops or difficult branched skeletons
    it falls back to the farthest finite graph path.
    """
    coords = np.argwhere(skeleton > 0)
    n = len(coords)
    if n <= 2:
        return coords

    try:
        from scipy.sparse import csr_matrix
        from scipy.sparse.csgraph import dijkstra
    except ImportError:
        return _fallback_greedy_order(coords)

    h, w = skeleton.shape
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
        return coords

    graph = csr_matrix((data, (rows, cols)), shape=(n, n))
    endpoints = np.where(degrees == 1)[0]
    candidates = endpoints if len(endpoints) >= 2 else np.arange(n)
    if len(candidates) > 256:
        step = max(1, len(candidates) // 256)
        candidates = candidates[::step]

    dist, predecessors = dijkstra(
        graph, indices=candidates, return_predecessors=True, directed=False
    )
    finite = np.isfinite(dist)
    if not finite.any():
        return _fallback_greedy_order(coords)
    row, col = np.unravel_index(np.nanargmax(np.where(finite, dist, -1.0)), dist.shape)
    start = int(candidates[row])
    end = int(col)

    path = [end]
    cur = end
    pred_row = predecessors[row]
    while cur != start and cur >= 0:
        cur = int(pred_row[cur])
        if cur >= 0:
            path.append(cur)
        if len(path) > n + 1:
            break
    if path[-1] != start:
        return _fallback_greedy_order(coords)
    path.reverse()
    return coords[np.asarray(path, dtype=np.int64)]


def simplify_polyline(points_xy: np.ndarray, epsilon: float = 1.0) -> np.ndarray:
    if len(points_xy) < 3 or epsilon <= 0:
        return points_xy.astype(np.float32)
    contour = points_xy.astype(np.float32).reshape(-1, 1, 2)
    approx = cv2.approxPolyDP(contour, epsilon=epsilon, closed=False)
    return approx.reshape(-1, 2).astype(np.float32)


def resample_polyline(points_xy: np.ndarray, max_points: Optional[int] = None) -> np.ndarray:
    if max_points is None or max_points <= 0 or len(points_xy) <= max_points:
        return points_xy.astype(np.float32)
    if len(points_xy) < 2:
        return points_xy.astype(np.float32)
    seg = np.linalg.norm(points_xy[1:] - points_xy[:-1], axis=1)
    arc = np.concatenate([[0.0], np.cumsum(seg)])
    total = float(arc[-1])
    if total <= 1e-6:
        return points_xy[:1].astype(np.float32)
    sample = np.linspace(0.0, total, max_points)
    x = np.interp(sample, arc, points_xy[:, 0])
    y = np.interp(sample, arc, points_xy[:, 1])
    return np.stack([x, y], axis=1).astype(np.float32)


def mask_to_polyline(
    mask: Tensor | np.ndarray,
    simplify_epsilon: float = 1.0,
    max_points: Optional[int] = 256,
) -> np.ndarray:
    """Trace one instance mask into an ordered ``(x,y)`` polyline."""
    skel = skeletonize_mask(mask)
    ordered_yx = order_skeleton_pixels(skel)
    if len(ordered_yx) == 0:
        return np.zeros((0, 2), dtype=np.float32)
    points_xy = ordered_yx[:, [1, 0]].astype(np.float32)
    points_xy = simplify_polyline(points_xy, epsilon=simplify_epsilon)
    points_xy = resample_polyline(points_xy, max_points=max_points)
    return points_xy


def scale_points(
    points_xy: np.ndarray,
    source_hw: Tuple[int, int],
    target_hw: Tuple[int, int],
) -> np.ndarray:
    if len(points_xy) == 0:
        return points_xy.astype(np.float32)
    src_h, src_w = source_hw
    tgt_h, tgt_w = target_hw
    scaled = points_xy.astype(np.float32).copy()
    scaled[:, 0] *= float(tgt_w) / max(float(src_w), 1.0)
    scaled[:, 1] *= float(tgt_h) / max(float(src_h), 1.0)
    return scaled


def pixel_to_data_points(points_xy: np.ndarray, calibration: Optional[Dict]) -> Optional[np.ndarray]:
    """Map pixel points to plot data coordinates when calibration is supplied.

    Expected calibration:
      {
        "plot_bbox_px": [x0, y0, x1, y1],
        "x_range": [xmin, xmax],
        "y_range": [ymin, ymax],
        "x_log": false,
        "y_log": false
      }
    """
    if not calibration or len(points_xy) == 0:
        return None
    if "x_pixel_to_data" in calibration and "y_pixel_to_data" in calibration:
        ax, bx = map(float, calibration["x_pixel_to_data"])
        ay, by = map(float, calibration["y_pixel_to_data"])
        x_data = ax * points_xy[:, 0].astype(np.float32) + bx
        y_data = ay * points_xy[:, 1].astype(np.float32) + by
        if calibration.get("x_log", False):
            x_data = np.power(10.0, x_data)
        if calibration.get("y_log", False):
            y_data = np.power(10.0, y_data)
        return np.stack([x_data, y_data], axis=1).astype(np.float32)

    x0, y0, x1, y1 = map(float, calibration["plot_bbox_px"])
    xmin, xmax = map(float, calibration["x_range"])
    ymin, ymax = map(float, calibration["y_range"])
    px = np.clip((points_xy[:, 0] - x0) / max(x1 - x0, 1e-6), 0.0, 1.0)
    py = np.clip((points_xy[:, 1] - y0) / max(y1 - y0, 1e-6), 0.0, 1.0)

    if calibration.get("x_log", False):
        x_data = 10 ** (np.log10(xmin) + px * (np.log10(xmax) - np.log10(xmin)))
    else:
        x_data = xmin + px * (xmax - xmin)
    if calibration.get("y_log", False):
        y_data = 10 ** (np.log10(ymax) + py * (np.log10(ymin) - np.log10(ymax)))
    else:
        y_data = ymax + py * (ymin - ymax)
    return np.stack([x_data, y_data], axis=1).astype(np.float32)


def instance_results_to_records(
    instance_result: Dict[str, Tensor],
    source_hw: Optional[Tuple[int, int]] = None,
    output_hw: Optional[Tuple[int, int]] = None,
    calibration: Optional[Dict] = None,
    simplify_epsilon: float = 1.0,
    max_points: Optional[int] = 256,
) -> List[Dict]:
    """Convert one image's post-processed instance result into JSON records."""
    masks = instance_result.get("masks")
    scores = instance_result.get("scores")
    styles = instance_result.get("styles")
    polylines = instance_result.get("polylines")
    polyline_normalized = bool(instance_result.get("polyline_normalized", False))
    if masks is None or masks.numel() == 0:
        return []
    records: List[Dict] = []
    mask_hw = tuple(int(v) for v in masks.shape[-2:])
    source_hw = source_hw or mask_hw
    for idx, mask in enumerate(masks):
        if polylines is not None and len(polylines) > idx:
            pts_px = polylines[idx].detach().cpu().numpy().astype(np.float32)
            if polyline_normalized:
                pts_px[:, 0] *= max(float(mask_hw[1] - 1), 1.0)
                pts_px[:, 1] *= max(float(mask_hw[0] - 1), 1.0)
            pts_px = resample_polyline(pts_px, max_points=max_points)
        else:
            pts_px = mask_to_polyline(mask, simplify_epsilon=simplify_epsilon, max_points=max_points)
        if output_hw is not None:
            pts_px = scale_points(pts_px, source_hw=source_hw, target_hw=output_hw)
        pts_data = pixel_to_data_points(pts_px, calibration)
        record = {
            "curve_index": idx + 1,
            "score": float(scores[idx].detach().cpu()) if scores is not None and len(scores) > idx else None,
            "style": int(styles[idx].detach().cpu()) if styles is not None and len(styles) > idx else None,
            "points_px": pts_px.round(3).tolist(),
        }
        if pts_data is not None:
            record["points_data"] = pts_data.tolist()
        records.append(record)
    return records


def save_coordinate_json(
    path: str | Path,
    records: Sequence[Dict],
    image_path: Optional[str] = None,
    calibration: Optional[Dict] = None,
) -> None:
    payload = {
        "image": image_path,
        "calibration": calibration,
        "curves": list(records),
    }
    Path(path).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

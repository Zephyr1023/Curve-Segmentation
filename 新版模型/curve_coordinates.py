"""Minimal curve-coordinate utilities used by evaluate.py.

The main PolyStrokeGraph path passes direct pred_polylines, so this fallback is
only needed when a metric must convert a binary mask to an ordered polyline.
"""
from __future__ import annotations

import heapq
from typing import Optional, Tuple

import cv2
import numpy as np
import torch
from torch import Tensor


def _skeleton_longest_path(binary: np.ndarray) -> np.ndarray:
    """Return an ordered path through a thin binary component.

    Sorting skeleton pixels by x is fragile for peaks, shoulders, vertical
    regions, and local loops.  Treat the skeleton as an 8-neighbor graph and
    recover the longest geodesic path with a two-sweep Dijkstra pass.  This is
    a deterministic graph-tracing fallback for dense centerline extraction.
    """
    ys, xs = np.where(binary > 0)
    n = int(xs.size)
    if n < 2:
        return np.stack([xs.astype(np.float32), ys.astype(np.float32)], axis=1) if n else np.zeros((0, 2), dtype=np.float32)
    if n > 12000:
        pts = np.stack([xs.astype(np.float32), ys.astype(np.float32)], axis=1)
        order = np.lexsort((pts[:, 1], pts[:, 0]))
        return pts[order].astype(np.float32)

    h, w = binary.shape
    index = np.full((h, w), -1, dtype=np.int32)
    index[ys, xs] = np.arange(n, dtype=np.int32)
    coords = np.stack([xs.astype(np.float32), ys.astype(np.float32)], axis=1)
    neighbor_offsets: Tuple[Tuple[int, int, float], ...] = (
        (-1, -1, 1.41421356), (-1, 0, 1.0), (-1, 1, 1.41421356),
        (0, -1, 1.0),                    (0, 1, 1.0),
        (1, -1, 1.41421356),  (1, 0, 1.0),  (1, 1, 1.41421356),
    )

    degrees = np.zeros(n, dtype=np.int16)
    for i, (x, y) in enumerate(coords.astype(np.int32)):
        deg = 0
        for dy, dx, _weight in neighbor_offsets:
            yy, xx = y + dy, x + dx
            if 0 <= yy < h and 0 <= xx < w and index[yy, xx] >= 0:
                deg += 1
        degrees[i] = deg

    endpoints = np.where(degrees <= 1)[0]
    start = int(endpoints[0]) if endpoints.size else 0

    def dijkstra(src: int):
        dist = np.full(n, np.inf, dtype=np.float32)
        parent = np.full(n, -1, dtype=np.int32)
        dist[src] = 0.0
        heap = [(0.0, src)]
        while heap:
            dcur, u = heapq.heappop(heap)
            if dcur > float(dist[u]) + 1e-6:
                continue
            x, y = coords[u].astype(np.int32)
            for dy, dx, weight in neighbor_offsets:
                yy, xx = y + dy, x + dx
                if 0 <= yy < h and 0 <= xx < w:
                    v = int(index[yy, xx])
                    if v >= 0:
                        nd = dcur + weight
                        if nd < float(dist[v]):
                            dist[v] = nd
                            parent[v] = u
                            heapq.heappush(heap, (nd, v))
        finite = np.isfinite(dist)
        candidates = endpoints[np.isfinite(dist[endpoints])] if endpoints.size else np.where(finite)[0]
        if candidates.size == 0:
            candidates = np.where(finite)[0]
        far = int(candidates[np.argmax(dist[candidates])])
        return far, dist, parent

    a, _dist0, _parent0 = dijkstra(start)
    b, _dist1, parent = dijkstra(a)
    path = []
    cur = b
    seen = set()
    while cur >= 0 and cur not in seen:
        path.append(cur)
        seen.add(cur)
        if cur == a:
            break
        cur = int(parent[cur])
    if len(path) < 2:
        pts = coords
        order = np.lexsort((pts[:, 1], pts[:, 0]))
        return pts[order].astype(np.float32)
    path = path[::-1]
    return coords[np.asarray(path, dtype=np.int64)].astype(np.float32)


def mask_to_polyline(mask: Tensor, simplify_epsilon: float = 0.0, max_points: Optional[int] = None) -> np.ndarray:
    arr = mask.detach().float().cpu().numpy()
    if arr.ndim == 3:
        arr = arr[0]
    binary = (arr > 0.5).astype(np.uint8)
    if binary.sum() == 0:
        return np.zeros((0, 2), dtype=np.float32)
    # Prefer skeletonization when available.
    try:
        from skimage.morphology import skeletonize
        skel = skeletonize(binary > 0).astype(np.uint8)
    except Exception:
        skel = binary
    pts = _skeleton_longest_path(skel)
    if pts.shape[0] < 2:
        pts = _skeleton_longest_path(binary)
    if simplify_epsilon and pts.shape[0] >= 2:
        approx = cv2.approxPolyDP(pts.reshape(-1, 1, 2), float(simplify_epsilon), False)
        pts = approx.reshape(-1, 2).astype(np.float32)
    if max_points is not None and max_points > 0 and pts.shape[0] > max_points:
        idx = np.linspace(0, pts.shape[0] - 1, int(max_points)).round().astype(np.int64)
        pts = pts[idx]
    return pts.astype(np.float32)

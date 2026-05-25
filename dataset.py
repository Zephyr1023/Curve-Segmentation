"""
CurvePolylineDataset — 将 polyline JSON 标注转换为模型所需的全部训练目标张量。

支持的 JSON 格式（自动识别）：
  · LabelMe  (shape_type: "linestrip" / "line")
  · 自定义简单格式  {"curves": [{"points": [[x,y],...], "label": "curve"}]}

目录结构（任选其一）：
  images/  *.jpg / *.png
  labels/  *.json           （与图片同名）

  或者 图片与 JSON 放在同一目录，同名即可。

目标张量说明（与 CurveInstanceLoss / CurveSOTACriterion 完全对应）：
  curve_mask       (H, W) float32 [0,1]   — 所有曲线的扩张 mask（有宽度）
  centerline_mask  (H, W) float32 [0,1]   — 所有曲线的中心线（1px）
  instance_ids     (H, W) int64           — 每像素所属的实例编号，0=背景
  direction_vectors(4, H, W) float32      — 主切线(ch0-1) + 交叉次切线(ch2-3)
  crossing_mask    (H, W) float32 [0,1]   — 两条及以上曲线重叠的像素
  layering_target  (H, W) float32         — 上层曲线=1，下层=0，无标注=-1
  grid_mask        (H, W) float32 [0,1]   — 网格背景区域（若有标注）
"""

from __future__ import annotations

import json
import math
import os
import random
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from torch import Tensor
from torch.utils.data import Dataset


# ---------------------------------------------------------------------------
# 工具函数
# ---------------------------------------------------------------------------

def _find_pairs(root: str) -> List[Tuple[Path, Path]]:
    """
    在 root 目录（含子目录）中寻找 (image_path, json_path) 配对。
    图片扩展名: jpg, jpeg, png, bmp, tiff
    JSON 文件与图片同名（扩展名不同）。
    """
    root = Path(root)
    img_exts = {".jpg", ".jpeg", ".png", ".bmp", ".tiff"}
    pairs: List[Tuple[Path, Path]] = []
    for img_path in sorted(root.rglob("*")):
        if img_path.suffix.lower() not in img_exts:
            continue
        json_path = img_path.with_suffix(".json")
        if not json_path.exists():
            # 尝试 labels/ 子目录
            json_path = img_path.parent.parent / "labels" / img_path.with_suffix(".json").name
        if json_path.exists():
            pairs.append((img_path, json_path))
    return pairs


def _read_image_rgb(path: Path) -> Optional[np.ndarray]:
    """Read an image from paths that may contain non-ASCII characters on Windows."""
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
    except OSError:
        return None
    if data.size == 0:
        return None
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        return None
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


_ID_RE = re.compile(r"(?<![a-zA-Z])(\d+)(?![a-zA-Z])")


def _parse_numeric_id(*values) -> Optional[int]:
    """Extract a stable 1-based id from labels / metadata when present."""
    for value in values:
        if value is None:
            continue
        if isinstance(value, (int, np.integer)):
            return int(value)
        if isinstance(value, float) and float(value).is_integer():
            return int(value)
        text = str(value).strip()
        if not text:
            continue
        match = _ID_RE.search(text)
        if match:
            return int(match.group(1))
    return None


def _annotation_role(label: str, item: Optional[Dict] = None, strict_curve_labels: bool = False) -> str:
    """Classify an annotation as curve / legend / grid / ignored.

    The real labeling convention may use names such as ``curve_id_2`` and
    ``legend_id_2`` or store the id in LabelMe's ``group_id`` field.  By
    default, unknown line-like annotations are kept as curves for backward
    compatibility.  When ``strict_curve_labels`` is True, unknown line-like
    annotations are ignored unless they contain an explicit curve/series token;
    this is useful when axes/grid/text strokes were accidentally exported as
    generic lines.
    """
    item = item or {}
    role = str(item.get("role", item.get("type", item.get("category", "")))).lower()
    label_l = str(label).lower()
    text = f"{role} {label_l}"
    if any(tok in text for tok in ("legend_region", "legend box", "legend_bbox")):
        return "ignore"
    if any(tok in text for tok in ("legend", "legend_id", "label_legend")):
        return "legend"
    if any(tok in text for tok in (
        "grid", "gridline", "grid_line", "major_grid", "minor_grid",
        "axis", "axes", "x_axis", "y_axis", "tick", "tick_label",
        "scale_bar", "spine", "border", "frame", "baseline",
    )):
        return "grid"
    if any(tok in text for tok in (
        "ignore", "background", "note", "text", "title", "xlabel", "ylabel",
        "annotation", "caption", "label_text",
    )):
        return "ignore"
    if any(tok in text for tok in (
        "curve", "curve_id", "series", "data_series", "trace", "plot_curve",
        "plotline", "plot_line",
    )):
        return "curve"
    return "ignore" if strict_curve_labels else "curve"


def _curve_item(points, label: str, width: Optional[int], item: Optional[Dict] = None) -> Dict:
    item = item or {}
    cid = _parse_numeric_id(
        item.get("curve_id"),
        item.get("id"),
        item.get("group_id"),
        item.get("instance_id"),
        label,
    )
    return {"points": points, "label": label, "width": width, "id": cid, "shape_type": item.get("shape_type", "")}


def _legend_item(points, label: str, item: Optional[Dict] = None) -> Dict:
    item = item or {}
    lid = _parse_numeric_id(
        item.get("legend_id"),
        item.get("id"),
        item.get("group_id"),
        item.get("instance_id"),
        label,
    )
    return {"points": points, "label": label, "id": lid, "shape_type": item.get("shape_type", "")}


def _parse_annotation_json(json_path: Path, strict_curve_labels: bool = False) -> Dict[str, List[Dict]]:
    """
    解析标注 JSON，返回结构化标注：
      {"curves": [...], "legends": [...], "grids": [...]}

    自动兼容：
      · LabelMe (shapes 列表, shape_type in {"linestrip","line","polyline"})
      · 自定义  (curves 列表, 或 annotations 列表)
    """
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    curves: List[Dict] = []
    legends: List[Dict] = []
    grids: List[Dict] = []

    # ---- LabelMe 格式 ----
    if "shapes" in data:
        for shape in data["shapes"]:
            stype = shape.get("shape_type", "")
            pts = shape.get("points", [])
            if len(pts) < 2:
                continue
            label = shape.get("label", "curve")
            # 支持 label 中携带宽度信息，例如 "curve_w5" 表示宽度 5
            width = _parse_width_from_label(label)
            role = _annotation_role(label, shape, strict_curve_labels=strict_curve_labels)
            line_like = stype in ("linestrip", "line", "polyline", "lines")
            rect_like = stype == "rectangle"
            if not line_like and not rect_like:
                continue
            if role == "legend":
                legends.append(_legend_item(pts, label, shape))
            elif role == "grid" and line_like:
                grids.append(_curve_item(pts, label, width, shape))
            elif role == "curve" and line_like:
                curves.append(_curve_item(pts, label, width, shape))

    # ---- 自定义格式 ----
    if "curves" in data:
        for item in data["curves"]:
            pts = item.get("points", [])
            if len(pts) < 2:
                continue
            label = item.get("label", "curve")
            width = item.get("width", None) or _parse_width_from_label(label)
            curves.append(_curve_item(pts, label, width, item))

    if "legends" in data:
        for item in data["legends"]:
            pts = item.get("points", item.get("polyline", []))
            if len(pts) < 2:
                continue
            label = item.get("label", "legend")
            legends.append(_legend_item(pts, label, item))

    if "annotations" in data:
        for ann in data["annotations"]:
            pts = ann.get("points", ann.get("segmentation", []))
            # 展平成 [[x,y],...] 如果是 COCO 格式的扁平列表
            if pts and not isinstance(pts[0], (list, tuple)):
                pts = [[pts[i], pts[i + 1]] for i in range(0, len(pts) - 1, 2)]
            if len(pts) < 2:
                continue
            label = ann.get("label", ann.get("category", "curve"))
            width = ann.get("width", None) or _parse_width_from_label(str(label))
            role = _annotation_role(str(label), ann, strict_curve_labels=strict_curve_labels)
            if role == "legend":
                legends.append(_legend_item(pts, str(label), ann))
            elif role == "grid":
                grids.append(_curve_item(pts, str(label), width, ann))
            elif role == "curve":
                curves.append(_curve_item(pts, str(label), width, ann))

    # Stable ordering matters because legend_id and curve_id are one-to-one.
    def _sort_key(item: Dict) -> Tuple[int, str]:
        item_id = item.get("id")
        return (int(item_id) if item_id is not None else 10**9, str(item.get("label", "")))

    curves = sorted(curves, key=_sort_key)
    legends = sorted(legends, key=_sort_key)
    grids = sorted(grids, key=_sort_key)
    for idx, item in enumerate(curves, start=1):
        if item.get("id") is None:
            item["id"] = idx
    for idx, item in enumerate(legends, start=1):
        if item.get("id") is None:
            item["id"] = idx

    return {"curves": curves, "legends": legends, "grids": grids}


def _parse_json(json_path: Path, strict_curve_labels: bool = False) -> List[Dict]:
    """Backward-compatible curve-only parser."""
    return _parse_annotation_json(json_path, strict_curve_labels=strict_curve_labels)["curves"]

    return curves


def _parse_width_from_label(label: str) -> Optional[int]:
    """从 label 字符串提取宽度，例如 'curve_w5' → 5，否则返回 None。"""
    label = label.lower()
    for part in label.replace("-", "_").split("_"):
        if part.startswith("w") and part[1:].isdigit():
            return int(part[1:])
    return None


def _rasterize_polylines(
    curves: List[Dict],
    canvas_h: int,
    canvas_w: int,
    default_stroke_width: int = 3,
    scale_x: float = 1.0,
    scale_y: float = 1.0,
) -> Dict[str, np.ndarray]:
    """
    将 polyline 列表光栅化为所有训练目标 numpy 数组。

    返回 dict，key 与 Dataset.__getitem__ 返回的 targets 对应：
      curve_mask, centerline_mask, instance_ids,
      direction_vectors (4, H, W), crossing_mask,
      layering_target, grid_mask (全 -1，不含网格标注)
    """
    H, W = canvas_h, canvas_w
    curve_mask     = np.zeros((H, W), dtype=np.float32)
    centerline     = np.zeros((H, W), dtype=np.float32)
    endpoint_mask  = np.zeros((H, W), dtype=np.float32)
    instance_ids   = np.zeros((H, W), dtype=np.int64)
    overlap_count  = np.zeros((H, W), dtype=np.uint8)     # 计数重叠

    # 为精确计算交叉处次方向，先独立存储每条曲线的方向场
    per_curve_dir_x: List[np.ndarray] = []
    per_curve_dir_y: List[np.ndarray] = []
    per_curve_cl_mask: List[np.ndarray] = []
    per_curve_fat_mask: List[np.ndarray] = []
    curve_ids: List[int] = []

    for inst_id, curve in enumerate(curves, start=1):
        pts_raw = curve["points"]
        stroke_w = curve.get("width") or default_stroke_width
        curve_ids.append(int(curve.get("id", inst_id) or inst_id))

        # 坐标缩放（当图像被 resize 时同步变换点坐标）
        pts = np.array([[p[0] * scale_x, p[1] * scale_y] for p in pts_raw],
                       dtype=np.float32)
        pts_int = np.round(pts).astype(np.int32)

        # ---- 中心线 & 实例 ID ----
        inst_mask_cl = np.zeros((H, W), dtype=np.uint8)
        cv2.polylines(inst_mask_cl, [pts_int], False, 1, thickness=1)
        centerline = np.clip(centerline + inst_mask_cl.astype(np.float32), 0, 1)
        endpoint_radius = max(1, int(round(float(stroke_w) * 0.50)))
        for ep in (pts_int[0], pts_int[-1]):
            ex = int(np.clip(ep[0], 0, W - 1))
            ey = int(np.clip(ep[1], 0, H - 1))
            cv2.circle(endpoint_mask, (ex, ey), endpoint_radius, 1.0, thickness=-1)
        # instance_ids: 后绘制的实例覆盖前者（对于不重叠区域保留各自 ID）
        instance_ids[inst_mask_cl > 0] = inst_id

        # ---- 扩张 curve mask ----
        inst_mask_fat = np.zeros((H, W), dtype=np.uint8)
        cv2.polylines(inst_mask_fat, [pts_int], False, 1, thickness=stroke_w)
        curve_mask = np.clip(curve_mask + inst_mask_fat.astype(np.float32), 0, 1)
        # 宽 mask 的实例 ID（中心线已覆盖，宽 mask 补充空洞）
        instance_ids[(inst_mask_fat > 0) & (instance_ids == 0)] = inst_id
        overlap_count += inst_mask_fat
        per_curve_fat_mask.append((inst_mask_fat > 0).astype(np.float32))

        # ---- 每条曲线独立的方向向量 ----
        dx_i = np.zeros((H, W), dtype=np.float32)
        dy_i = np.zeros((H, W), dtype=np.float32)
        _fill_direction(pts_int, inst_mask_cl, dx_i, dy_i, H, W)
        _normalize_dir_field(dx_i, dy_i)
        per_curve_dir_x.append(dx_i)
        per_curve_dir_y.append(dy_i)
        per_curve_cl_mask.append(inst_mask_cl)

    # ---- 重叠像素（交叉 mask）----
    crossing_mask = (overlap_count >= 2).astype(np.float32)

    # ---- 构建主方向 & 次方向场 ----
    # 主方向：最后绘制的曲线方向（与 instance_ids 一致）
    # 次方向：交叉区域中，非主方向的另一条曲线的切线方向
    dir_x_pri = np.zeros((H, W), dtype=np.float32)
    dir_y_pri = np.zeros((H, W), dtype=np.float32)
    dir_x_sec = np.zeros((H, W), dtype=np.float32)
    dir_y_sec = np.zeros((H, W), dtype=np.float32)

    # 逐曲线叠加：后绘制的方向覆盖主方向，被覆盖的方向变为次方向
    for i in range(len(curves)):
        mask_i = per_curve_cl_mask[i] > 0
        # 在此曲线的中心线像素上：当前主方向降为次方向，新方向成为主方向
        has_existing = mask_i & ((dir_x_pri != 0) | (dir_y_pri != 0))
        dir_x_sec[has_existing] = dir_x_pri[has_existing]
        dir_y_sec[has_existing] = dir_y_pri[has_existing]
        # 写入新的主方向
        dir_x_pri[mask_i] = per_curve_dir_x[i][mask_i]
        dir_y_pri[mask_i] = per_curve_dir_y[i][mask_i]

    direction_vectors = np.stack([dir_x_pri, dir_y_pri, dir_x_sec, dir_y_sec], axis=0)

    # ---- 实例边界 mask ----
    # Boundary: pixels where adjacent instance IDs differ (both non-background)
    boundary_mask = np.zeros((H, W), dtype=np.float32)
    ids = instance_ids
    # horizontal neighbors
    h_diff = (ids[:, 1:] != ids[:, :-1]) & (ids[:, 1:] > 0) & (ids[:, :-1] > 0)
    # vertical neighbors
    v_diff = (ids[1:, :] != ids[:-1, :]) & (ids[1:, :] > 0) & (ids[:-1, :] > 0)
    boundary_mask[:, 1:]  += h_diff.astype(np.float32)
    boundary_mask[:, :-1] += h_diff.astype(np.float32)
    boundary_mask[1:, :]  += v_diff.astype(np.float32)
    boundary_mask[:-1, :] += v_diff.astype(np.float32)
    boundary_mask = (boundary_mask > 0).astype(np.float32)

    return {
        "curve_mask":       curve_mask,
        "centerline_mask":  centerline,
        "endpoint_mask":    np.clip(endpoint_mask, 0, 1).astype(np.float32),
        "instance_ids":     instance_ids,
        "instance_masks":   (
            np.stack(per_curve_fat_mask, axis=0).astype(np.float32)
            if per_curve_fat_mask else np.zeros((0, H, W), dtype=np.float32)
        ),
        "curve_ids":        np.asarray(curve_ids, dtype=np.int64),
        "direction_vectors": direction_vectors,
        "crossing_mask":    crossing_mask,
        "boundary_mask":    boundary_mask,
        "layering_target":  np.full((H, W), -1.0, dtype=np.float32),
        "grid_mask":        np.zeros((H, W), dtype=np.float32),
    }


def _fill_direction(
    pts: np.ndarray,
    mask: np.ndarray,
    dir_x: np.ndarray,
    dir_y: np.ndarray,
    H: int,
    W: int,
) -> None:
    """
    对 polyline 中每条线段，用中央差分计算切线方向并写入 dir_x/dir_y。
    """
    n = len(pts)
    for i in range(n):
        # 中央差分：使用前后点
        prev_p = pts[max(0, i - 1)]
        next_p = pts[min(n - 1, i + 1)]
        dx = float(next_p[0] - prev_p[0])
        dy = float(next_p[1] - prev_p[1])
        length = math.sqrt(dx * dx + dy * dy) + 1e-6
        dx_n, dy_n = dx / length, dy / length

        if i < n - 1:
            # 在当前线段上的所有像素填入切线方向
            seg_mask = np.zeros((H, W), dtype=np.uint8)
            p0 = (int(pts[i][0]),     int(pts[i][1]))
            p1 = (int(pts[i + 1][0]), int(pts[i + 1][1]))
            cv2.line(seg_mask, p0, p1, 1, thickness=1)
            seg_bool = (seg_mask > 0) & (mask > 0)
            dir_x[seg_bool] = dx_n
            dir_y[seg_bool] = dy_n


def _normalize_dir_field(dir_x: np.ndarray, dir_y: np.ndarray) -> None:
    """In-place 归一化方向场（避免 /0）。"""
    norms = np.sqrt(dir_x ** 2 + dir_y ** 2) + 1e-6
    nonzero = norms > 1e-5
    dir_x[nonzero] /= norms[nonzero]
    dir_y[nonzero] /= norms[nonzero]


def _rasterize_annotation_masks(
    annotations: List[Dict],
    canvas_h: int,
    canvas_w: int,
    stroke_width: int = 3,
) -> Tuple[np.ndarray, np.ndarray]:
    """Rasterize a list of polyline annotations into per-item masks and ids."""
    masks: List[np.ndarray] = []
    ids: List[int] = []
    for idx, ann in enumerate(annotations, start=1):
        pts_raw = ann.get("points", [])
        if len(pts_raw) < 2:
            continue
        pts = np.round(np.asarray(pts_raw, dtype=np.float32)).astype(np.int32)
        mask = np.zeros((canvas_h, canvas_w), dtype=np.uint8)
        if ann.get("shape_type") == "rectangle" and pts.shape[0] >= 2:
            x0, y0 = pts[0]
            x1, y1 = pts[1]
            x0, x1 = sorted((int(x0), int(x1)))
            y0, y1 = sorted((int(y0), int(y1)))
            x0, x1 = max(0, x0), min(canvas_w - 1, x1)
            y0, y1 = max(0, y0), min(canvas_h - 1, y1)
            cv2.rectangle(mask, (x0, y0), (x1, y1), 1, thickness=-1)
        else:
            cv2.polylines(mask, [pts], False, 1, thickness=stroke_width)
        if mask.any():
            masks.append(mask.astype(np.float32))
            ids.append(int(ann.get("id", idx) or idx))
    if not masks:
        return (
            np.zeros((0, canvas_h, canvas_w), dtype=np.float32),
            np.zeros((0,), dtype=np.int64),
        )
    return np.stack(masks, axis=0), np.asarray(ids, dtype=np.int64)


def _resize_mask_stack(mask_stack: np.ndarray, size_hw: Tuple[int, int]) -> np.ndarray:
    """Resize a (N,H,W) mask stack with nearest-neighbour interpolation."""
    H, W = size_hw
    if mask_stack.ndim != 3 or mask_stack.shape[0] == 0:
        return np.zeros((0, H, W), dtype=np.float32)
    return np.stack(
        [
            cv2.resize(mask_stack[i], (W, H), interpolation=cv2.INTER_NEAREST)
            for i in range(mask_stack.shape[0])
        ],
        axis=0,
    ).astype(np.float32)


def _soft_centerline_heatmap(
    centerline_mask: np.ndarray,
    sigma: float = 1.0,
    radius: float = 1.5,
) -> np.ndarray:
    """Convert a hard 1px centerline mask into a soft distance heatmap.

    This gives the dense centerline head a tolerant, publication-grade target:
    exact centerline pixels stay at 1.0, nearby pixels receive a Gaussian score,
    and pixels outside ``radius`` are zero.  Keep this target narrow because
    final digitization is evaluated on centerline coordinates, not filled areas.
    """
    hard = (np.asarray(centerline_mask) > 0.5).astype(np.uint8)
    if hard.sum() == 0:
        return np.zeros_like(centerline_mask, dtype=np.float32)
    inv = (1 - hard).astype(np.uint8)
    dist = cv2.distanceTransform(inv, cv2.DIST_L2, 3).astype(np.float32)
    heat = np.exp(-(dist ** 2) / (2.0 * float(sigma) ** 2)).astype(np.float32)
    heat[dist > float(radius)] = 0.0
    heat[hard > 0] = 1.0
    return heat.astype(np.float32)


def _resample_polyline_np(points: np.ndarray, num_points: int) -> np.ndarray:
    """Arc-length resample an ordered polyline to a fixed number of points."""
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


def _resampled_curve_polylines(
    curves: List[Dict],
    num_points: int,
    scale_x: float,
    scale_y: float,
) -> np.ndarray:
    """Return fixed-length GT polylines in resized pixel coordinates."""
    polylines: List[np.ndarray] = []
    for curve in curves:
        pts_raw = curve.get("points", [])
        if len(pts_raw) < 1:
            continue
        pts = np.asarray(
            [[float(p[0]) * scale_x, float(p[1]) * scale_y] for p in pts_raw],
            dtype=np.float32,
        )
        polylines.append(_resample_polyline_np(pts, num_points))

    if not polylines:
        return np.zeros((0, num_points, 2), dtype=np.float32)
    return np.stack(polylines, axis=0).astype(np.float32)


def _pad_polyline_targets(
    polylines: np.ndarray,
    max_instances: int,
    num_points: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Pad variable-count GT polylines for batching."""
    keep = min(int(polylines.shape[0]), int(max_instances))
    padded = np.zeros((max_instances, num_points, 2), dtype=np.float32)
    valid = np.zeros((max_instances,), dtype=np.float32)
    if keep > 0:
        padded[:keep] = polylines[:keep].astype(np.float32)
        valid[:keep] = 1.0
    return padded, valid


def _pad_instance_targets(
    instance_masks: np.ndarray,
    curve_ids: np.ndarray,
    max_instances: int,
    H: int,
    W: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pad variable-length instance masks to fixed tensors for batching."""
    keep = min(int(instance_masks.shape[0]), int(max_instances))
    padded_masks = np.zeros((max_instances, H, W), dtype=np.float32)
    valid = np.zeros((max_instances,), dtype=np.float32)
    padded_ids = np.full((max_instances,), -1, dtype=np.int64)
    if keep > 0:
        padded_masks[:keep] = instance_masks[:keep].astype(np.float32)
        valid[:keep] = 1.0
        padded_ids[:keep] = curve_ids[:keep].astype(np.int64)
    return padded_masks, valid, padded_ids


def _crop_legend_patches(
    image: np.ndarray,
    legend_masks: np.ndarray,
    legend_ids: Optional[np.ndarray] = None,
    patch_size: Tuple[int, int] = (20, 60),
    pad: int = 4,
) -> Tuple[Optional[Tensor], Optional[Tensor]]:
    """Crop legend-line patches from the transformed image.

    Returns patches (N,3,H,W) in [0,1] and their stable legend ids.
    """
    if legend_masks.ndim != 3 or legend_masks.shape[0] == 0:
        return None, None
    H, W = image.shape[:2]
    ph, pw = patch_size
    patches: List[np.ndarray] = []
    kept_ids: List[int] = []
    for idx, mask in enumerate(legend_masks):
        ys, xs = np.where(mask > 0.5)
        if xs.size == 0 or ys.size == 0:
            continue
        x0 = max(int(xs.min()) - pad, 0)
        x1 = min(int(xs.max()) + pad + 1, W)
        y0 = max(int(ys.min()) - pad, 0)
        y1 = min(int(ys.max()) + pad + 1, H)
        crop = image[y0:y1, x0:x1]
        if crop.size == 0:
            continue
        crop = cv2.resize(crop, (pw, ph), interpolation=cv2.INTER_LINEAR)
        patches.append(crop.astype(np.float32).transpose(2, 0, 1) / 255.0)
        if legend_ids is not None and idx < len(legend_ids):
            kept_ids.append(int(legend_ids[idx]))
        else:
            kept_ids.append(idx + 1)
    if not patches:
        return None, None
    patches_t = torch.from_numpy(np.stack(patches, axis=0)).float()
    ids_t = torch.tensor(kept_ids, dtype=torch.long)
    return patches_t, ids_t


# ---------------------------------------------------------------------------
# 数据增强（同时作用于图像和所有 mask）
# ---------------------------------------------------------------------------

class SyncTransform:
    """
    同步增强：图像与所有 mask 使用完全相同的几何变换。
    支持：水平翻转、随机缩放裁剪、颜色抖动（仅图像）。

    使用 albumentations（推荐）或降级到手动实现。
    """

    def __init__(
        self,
        img_size: Tuple[int, int],
        flip_prob: float = 0.5,
        scale_range: Tuple[float, float] = (0.8, 1.2),
        color_jitter: bool = True,
        use_albumentations: bool = True,
    ):
        self.img_size = img_size
        self.flip_prob = flip_prob
        self.scale_range = scale_range
        self.color_jitter = color_jitter

        self.albu = None
        if use_albumentations:
            try:
                import albumentations as A
                from albumentations.pytorch import ToTensorV2
                # 使用 ReplayCompose 以便对 instance_ids / direction / layering
                # 施加完全相同的几何变换（通过 replay 重放随机参数）
                # Keep full chart geometry intact. RandomResizedCrop is unstable
                # across Albumentations versions and can crop away axes/legends,
                # which creates noisy supervision for coordinate extraction.
                self.albu_geo = A.ReplayCompose([
                    A.HorizontalFlip(p=flip_prob),
                    A.Resize(
                        height=img_size[0], width=img_size[1],
                        interpolation=cv2.INTER_LINEAR,
                    ),
                ], additional_targets={
                    "curve_mask":       "mask",
                    "centerline_mask":  "mask",
                    "endpoint_mask":    "mask",
                    "crossing_mask":    "mask",
                    "legend_mask":      "mask",
                    "grid_mask":        "mask",
                    "instance_ids":     "mask",   # NEAREST interpolation for integer labels
                    "layering_target":  "mask",   # NEAREST interpolation for integer labels
                    "boundary_mask":    "mask",   # NEAREST interpolation
                })
                self.albu_color = A.Compose([
                    A.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.05, p=0.8),
                    A.GaussNoise(std_range=(0.01, 0.04), p=0.3),
                    A.GaussianBlur(blur_limit=3, p=0.2),
                ]) if color_jitter else None
                self.albu = True
            except ImportError:
                pass  # 退回到手动实现

    def __call__(
        self,
        image: np.ndarray,
        targets: Dict[str, np.ndarray],
        override_size: Optional[Tuple[int, int]] = None,
    ) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:

        H, W = override_size if override_size is not None else self.img_size

        if self.albu is not None:
            return self._albu_transform(image, targets, H, W)
        else:
            return self._manual_transform(image, targets, H, W)

    def _albu_transform(self, image, targets, H, W):
        import albumentations as A

        # 1) 对 image + 所有 mask 施加几何变换（albumentations 对 mask 类型
        #    自动使用 NEAREST 插值，对 image 类型使用 LINEAR）
        #    instance_ids 需要转为 uint8/uint16 让 albumentations 识别为整型
        ids_original = targets["instance_ids"]
        layer_original = targets["layering_target"]

        aug_input = {
            "image":           image,
            "curve_mask":      targets["curve_mask"],
            "centerline_mask": targets["centerline_mask"],
            "endpoint_mask":   targets["endpoint_mask"],
            "crossing_mask":   targets["crossing_mask"],
            "legend_mask":     targets.get("legend_mask", np.zeros_like(targets["centerline_mask"], dtype=np.float32)),
            "grid_mask":       targets["grid_mask"],
            "instance_ids":    ids_original.astype(np.int32),
            "layering_target": layer_original,
            "boundary_mask":   targets["boundary_mask"],
        }
        aug_out = self.albu_geo(**aug_input)
        replay_data = aug_out["replay"]

        image = aug_out["image"]
        targets = dict(targets)  # shallow copy
        targets["curve_mask"]      = aug_out["curve_mask"]
        targets["centerline_mask"] = aug_out["centerline_mask"]
        targets["endpoint_mask"]   = aug_out["endpoint_mask"]
        targets["crossing_mask"]   = aug_out["crossing_mask"]
        targets["legend_mask"]     = aug_out["legend_mask"]
        targets["grid_mask"]       = aug_out["grid_mask"]
        targets["instance_ids"]    = aug_out["instance_ids"].astype(np.int64)
        targets["layering_target"] = aug_out["layering_target"]
        targets["boundary_mask"]   = aug_out["boundary_mask"]

        # 2) 用 replay 对 direction_vectors 逐通道施加同样变换
        dir_v = targets["direction_vectors"]  # (4, H_orig, W_orig)
        dir_channels = []
        for c in range(4):
            ch_aug = A.ReplayCompose.replay(replay_data, image=dir_v[c])["image"]
            dir_channels.append(ch_aug)
        dir_transformed = np.stack(dir_channels, axis=0)

        # 检查 replay 中是否包含几何变换，若有则修正方向向量
        for t in replay_data.get("transforms", []):
            cls_name = t.get("__class_fullname__", "")
            if "HorizontalFlip" in cls_name and t.get("applied", False):
                dir_transformed[0] = -dir_transformed[0]  # 主方向 x
                dir_transformed[2] = -dir_transformed[2]  # 次方向 x
            if "VerticalFlip" in cls_name and t.get("applied", False):
                dir_transformed[1] = -dir_transformed[1]  # 主方向 y
                dir_transformed[3] = -dir_transformed[3]  # 次方向 y
            if "Rotate" in cls_name and t.get("applied", False):
                # albumentations Rotate: positive angle = CCW rotation in screen coords (y-down).
                # For a direction vector [dx, dy] in image space (y-down), applying CCW rotation θ:
                #   dx' =  dx·cos(θ) + dy·sin(θ)
                #   dy' = -dx·sin(θ) + dy·cos(θ)
                angle_deg = t.get("params", {}).get("angle", 0.0)
                theta = math.radians(angle_deg)
                cos_t, sin_t = math.cos(theta), math.sin(theta)
                dx0, dy0 = dir_transformed[0], dir_transformed[1]
                dir_transformed[0] =  cos_t * dx0 + sin_t * dy0
                dir_transformed[1] = -sin_t * dx0 + cos_t * dy0
                dx2, dy2 = dir_transformed[2], dir_transformed[3]
                dir_transformed[2] =  cos_t * dx2 + sin_t * dy2
                dir_transformed[3] = -sin_t * dx2 + cos_t * dy2
        targets["direction_vectors"] = dir_transformed

        for stack_key in ("instance_masks", "legend_masks"):
            if stack_key in targets:
                stack = targets[stack_key]
                if stack.ndim == 3 and stack.shape[0] > 0:
                    transformed = [
                        A.ReplayCompose.replay(replay_data, image=stack[i])["image"]
                        for i in range(stack.shape[0])
                    ]
                    targets[stack_key] = (
                        np.stack(transformed, axis=0).astype(np.float32) > 0.5
                    ).astype(np.float32)
                else:
                    targets[stack_key] = np.zeros(
                        (0, image.shape[0], image.shape[1]), dtype=np.float32
                    )

        # 3) Transform ordered JSON polyline targets.  The geometry pipeline is
        # intentionally restricted to resize + optional horizontal flip, because
        # curve coordinate recovery needs exact point supervision.
        if "gt_polylines" in targets:
            orig_h, orig_w = aug_input["image"].shape[:2]
            polys = targets["gt_polylines"].astype(np.float32).copy()
            if polys.ndim == 3 and polys.shape[0] > 0:
                polys[..., 0] *= float(W) / max(float(orig_w), 1.0)
                polys[..., 1] *= float(H) / max(float(orig_h), 1.0)
                flipped = any(
                    ("HorizontalFlip" in t.get("__class_fullname__", "") and t.get("applied", False))
                    for t in replay_data.get("transforms", [])
                )
                if flipped:
                    polys[..., 0] = float(W - 1) - polys[..., 0]
            targets["gt_polylines"] = polys

        # 4) 颜色增强（仅作用于 image）
        if self.albu_color is not None:
            image = self.albu_color(image=image)["image"]

        # 5) 多尺度 resize：若目标尺寸与 RandomResizedCrop 输出不同，额外 resize
        cur_h, cur_w = image.shape[:2]
        if (cur_h, cur_w) != (H, W):
            image = cv2.resize(image, (W, H), interpolation=cv2.INTER_LINEAR)
            for k in ("curve_mask", "centerline_mask"):
                targets[k] = cv2.resize(targets[k], (W, H), interpolation=cv2.INTER_LINEAR)
            for k in ("endpoint_mask", "crossing_mask", "legend_mask", "grid_mask", "boundary_mask"):
                targets[k] = cv2.resize(targets[k], (W, H), interpolation=cv2.INTER_NEAREST)
            targets["instance_ids"] = cv2.resize(
                targets["instance_ids"].astype(np.float32), (W, H),
                interpolation=cv2.INTER_NEAREST).astype(np.int64)
            targets["direction_vectors"] = np.stack([
                cv2.resize(targets["direction_vectors"][c], (W, H),
                           interpolation=cv2.INTER_LINEAR)
                for c in range(4)
            ], axis=0)
            for stack_key in ("instance_masks", "legend_masks"):
                if stack_key in targets:
                    targets[stack_key] = _resize_mask_stack(targets[stack_key], (H, W))
            targets["layering_target"] = cv2.resize(
                targets["layering_target"], (W, H), interpolation=cv2.INTER_NEAREST)

        return image, targets

    def _manual_transform(self, image, targets, H, W):
        """不依赖 albumentations 的简化增强。"""
        # Resize image
        image = cv2.resize(image, (W, H), interpolation=cv2.INTER_LINEAR)

        _nearest_keys = {"instance_ids", "layering_target", "centerline_mask", "crossing_mask", "legend_mask",
                         "boundary_mask", "grid_mask", "endpoint_mask"}
        resized = {}
        for k, v in targets.items():
            if k in {"curve_ids", "legend_ids", "gt_polylines"}:
                resized[k] = v
                continue
            if k == "instance_ids":
                resized[k] = cv2.resize(v.astype(np.float32), (W, H),
                                         interpolation=cv2.INTER_NEAREST).astype(np.int64)
            elif k == "direction_vectors":
                resized[k] = np.stack([
                    cv2.resize(v[c], (W, H), interpolation=cv2.INTER_LINEAR)
                    for c in range(4)
                ], axis=0)
            elif k in {"instance_masks", "legend_masks"}:
                resized[k] = _resize_mask_stack(v, (H, W))
            elif k in _nearest_keys:
                resized[k] = cv2.resize(v, (W, H), interpolation=cv2.INTER_NEAREST)
            else:
                resized[k] = cv2.resize(v, (W, H), interpolation=cv2.INTER_LINEAR)

        # Transform ordered JSON polylines with the same geometry.
        if "gt_polylines" in resized:
            orig_h, orig_w = targets["curve_mask"].shape[:2]
            polys = resized["gt_polylines"].astype(np.float32).copy()
            if polys.ndim == 3 and polys.shape[0] > 0:
                polys[..., 0] *= float(W) / max(float(orig_w), 1.0)
                polys[..., 1] *= float(H) / max(float(orig_h), 1.0)
            resized["gt_polylines"] = polys

        # 随机水平翻转
        do_flip = random.random() < self.flip_prob
        if do_flip:
            image = image[:, ::-1].copy()
            for k, v in resized.items():
                if k in {"curve_ids", "legend_ids"}:
                    continue
                if k == "gt_polylines":
                    polys = v.astype(np.float32).copy()
                    if polys.ndim == 3 and polys.shape[0] > 0:
                        polys[..., 0] = float(W - 1) - polys[..., 0]
                    resized[k] = polys
                elif k == "direction_vectors":
                    flipped = v[:, :, ::-1].copy()
                    flipped[0] = -flipped[0]   # x 分量反向
                    flipped[2] = -flipped[2]
                    resized[k] = flipped
                else:
                    resized[k] = v[:, ::-1].copy() if v.ndim == 2 else v[:, :, ::-1].copy()

        # 简单颜色抖动
        if self.color_jitter:
            image = _simple_color_jitter(image)

        return image, resized


def _simple_color_jitter(image: np.ndarray) -> np.ndarray:
    """简单亮度+对比度抖动，不依赖外部库。"""
    alpha = random.uniform(0.8, 1.2)   # 对比度
    beta  = random.uniform(-20, 20)    # 亮度
    return np.clip(image.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class CurvePolylineDataset(Dataset):
    """
    从 (image, json) 对构建训练/验证数据集。

    Args:
        data_dir:         根目录，包含图片和 JSON 文件
        img_size:         (H, W) 统一缩放尺寸，默认 (512, 512)
        stroke_width:     默认描边宽度（像素），label 中有 _wN 则覆盖
        augment:          是否开启数据增强（训练时 True，验证时 False）
        use_albumentations: 是否尝试使用 albumentations（推荐安装）
        max_instances:    单张图片最多保留的实例数量（按面积降序截取）
        multi_scale:      是否启用多尺度训练（训练时随机选择分辨率）
        scale_choices:    多尺度分辨率选项列表，如 [384, 448, 512, 576, 640]
    """

    def __init__(
        self,
        data_dir: str,
        img_size: Tuple[int, int] = (512, 512),
        stroke_width: int = 3,
        augment: bool = True,
        use_albumentations: bool = True,
        max_instances: int = 50,
        multi_scale: bool = False,
        scale_choices: Optional[List[int]] = None,
        legend_patch_size: Tuple[int, int] = (20, 60),
        eval_polyline_points: int = 256,
        strict_curve_labels: bool = False,
    ):
        self.img_size = img_size   # (H, W)
        self.stroke_width = stroke_width
        self.augment = augment
        self.max_instances = max_instances
        self.multi_scale = multi_scale and augment  # only during training
        self.scale_choices = scale_choices or [384, 448, 512, 576, 640]
        self._current_scale: Optional[int] = None  # set per-epoch for batch uniformity
        self.legend_patch_size = legend_patch_size
        self.eval_polyline_points = int(eval_polyline_points)
        self.strict_curve_labels = bool(strict_curve_labels)

        self.pairs = _find_pairs(data_dir)
        if not self.pairs:
            raise FileNotFoundError(
                f"在 {data_dir} 中未找到任何 (image, json) 配对。\n"
                "请确认图片与 JSON 同名，或检查 labels/ 子目录。"
            )

        self.transform = SyncTransform(
            img_size=img_size,
            use_albumentations=use_albumentations,
        ) if augment else None

        print(f"[Dataset] 找到 {len(self.pairs)} 对标注文件，img_size={img_size}, strict_curve_labels={self.strict_curve_labels}")

    def set_epoch_scale(self, epoch: int) -> None:
        """Set per-epoch random scale for multi-scale training.
        Call at the start of each epoch. All samples in the epoch use the same size
        so that batches can be collated without padding."""
        if self.multi_scale:
            rng = random.Random(epoch)
            self._current_scale = rng.choice(self.scale_choices)

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> Tuple[Tensor, Dict[str, Tensor]]:
        img_path, json_path = self.pairs[idx]

        # ---- 读取图像 ----
        image = _read_image_rgb(img_path)
        if image is None:
            raise IOError(f"无法读取图像: {img_path}")
        orig_h, orig_w = image.shape[:2]

        # ---- 读取标注 ----
        try:
            ann = _parse_annotation_json(json_path, strict_curve_labels=self.strict_curve_labels)
            curves = ann["curves"]
            legends = ann["legends"]
            grids = ann["grids"]
        except Exception as e:
            raise ValueError(f"解析 JSON 失败: {json_path}\n{e}")

        if not curves:
            # 无标注时返回全背景样本（损失可跳过）
            curves = []

        # 截断实例数量
        if len(curves) > self.max_instances:
            curves = curves[: self.max_instances]

        # ---- 多尺度训练：使用 per-epoch 随机分辨率 ----
        if self.multi_scale and self._current_scale is not None:
            target_h, target_w = self._current_scale, self._current_scale
        else:
            target_h, target_w = self.img_size

        # ---- 坐标缩放比例（先光栅化到原图尺寸，再统一 resize）----
        scale_x = 1.0  # 先用原尺寸光栅化
        scale_y = 1.0

        targets_np = _rasterize_polylines(
            curves, orig_h, orig_w, self.stroke_width, scale_x, scale_y
        )
        targets_np["legend_masks"], targets_np["legend_ids"] = _rasterize_annotation_masks(
            legends, orig_h, orig_w, stroke_width=max(1, self.stroke_width)
        )
        legend_stack = targets_np.get("legend_masks", np.zeros((0, orig_h, orig_w), dtype=np.float32))
        if legend_stack.ndim == 3 and legend_stack.shape[0] > 0:
            targets_np["legend_mask"] = np.clip(legend_stack.sum(axis=0), 0.0, 1.0).astype(np.float32)
        else:
            targets_np["legend_mask"] = np.zeros((orig_h, orig_w), dtype=np.float32)
        if grids:
            grid_masks, _ = _rasterize_annotation_masks(
                grids, orig_h, orig_w, stroke_width=max(1, self.stroke_width)
            )
            if grid_masks.shape[0] > 0:
                targets_np["grid_mask"] = np.clip(grid_masks.sum(axis=0), 0, 1).astype(np.float32)

        # Store ordered JSON polylines in original pixel coordinates.  They are
        # transformed by SyncTransform together with the image/masks below.
        targets_np["gt_polylines"] = _resampled_curve_polylines(
            curves,
            num_points=self.eval_polyline_points,
            scale_x=1.0,
            scale_y=1.0,
        )

        # ---- 数据增强 / Resize ----
        if self.transform is not None:
            ms_override = (target_h, target_w) if (target_h, target_w) != self.img_size else None
            image, targets_np = self.transform(image, targets_np, override_size=ms_override)
        else:
            # 验证集仅做 resize
            image = cv2.resize(image, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
            targets_np["curve_mask"] = cv2.resize(
                targets_np["curve_mask"], (target_w, target_h), interpolation=cv2.INTER_LINEAR)
            targets_np["centerline_mask"] = cv2.resize(
                targets_np["centerline_mask"], (target_w, target_h), interpolation=cv2.INTER_NEAREST)
            targets_np["endpoint_mask"] = cv2.resize(
                targets_np["endpoint_mask"], (target_w, target_h), interpolation=cv2.INTER_NEAREST)
            targets_np["crossing_mask"] = cv2.resize(
                targets_np["crossing_mask"], (target_w, target_h), interpolation=cv2.INTER_NEAREST)
            targets_np["legend_mask"] = cv2.resize(
                targets_np["legend_mask"], (target_w, target_h), interpolation=cv2.INTER_NEAREST)
            targets_np["boundary_mask"] = cv2.resize(
                targets_np["boundary_mask"], (target_w, target_h), interpolation=cv2.INTER_NEAREST)
            targets_np["grid_mask"] = cv2.resize(
                targets_np["grid_mask"], (target_w, target_h), interpolation=cv2.INTER_NEAREST)
            targets_np["instance_ids"] = cv2.resize(
                targets_np["instance_ids"].astype(np.float32),
                (target_w, target_h), interpolation=cv2.INTER_NEAREST).astype(np.int64)
            targets_np["direction_vectors"] = np.stack([
                cv2.resize(targets_np["direction_vectors"][c],
                           (target_w, target_h), interpolation=cv2.INTER_LINEAR)
                for c in range(4)
            ], axis=0)
            targets_np["instance_masks"] = _resize_mask_stack(
                targets_np["instance_masks"], (target_h, target_w)
            )
            targets_np["legend_masks"] = _resize_mask_stack(
                targets_np.get("legend_masks", np.zeros((0, orig_h, orig_w), dtype=np.float32)),
                (target_h, target_w),
            )
            targets_np["layering_target"] = cv2.resize(
                targets_np["layering_target"], (target_w, target_h),
                interpolation=cv2.INTER_NEAREST)
            if "gt_polylines" in targets_np:
                polys = targets_np["gt_polylines"].astype(np.float32).copy()
                if polys.ndim == 3 and polys.shape[0] > 0:
                    polys[..., 0] *= float(target_w) / max(float(orig_w), 1.0)
                    polys[..., 1] *= float(target_h) / max(float(orig_h), 1.0)
                targets_np["gt_polylines"] = polys

        legend_patches, legend_ids_t = _crop_legend_patches(
            image,
            targets_np.get("legend_masks", np.zeros((0, target_h, target_w), dtype=np.float32)),
            legend_ids=targets_np.get("legend_ids"),
            patch_size=self.legend_patch_size,
        )
        final_h, final_w = image.shape[:2]
        inst_masks_padded, inst_valid, curve_ids_padded = _pad_instance_targets(
            targets_np["instance_masks"],
            targets_np["curve_ids"],
            self.max_instances,
            final_h,
            final_w,
        )
        gt_polylines_np = targets_np.get(
            "gt_polylines",
            np.zeros((0, self.eval_polyline_points, 2), dtype=np.float32),
        ).astype(np.float32)
        # Keep exactly the same instance truncation order as instance_masks/curve_ids.
        if gt_polylines_np.shape[0] > self.max_instances:
            gt_polylines_np = gt_polylines_np[: self.max_instances]
        gt_polylines_padded, gt_polyline_valid = _pad_polyline_targets(
            gt_polylines_np,
            self.max_instances,
            self.eval_polyline_points,
        )
        centerline_soft_np = _soft_centerline_heatmap(targets_np["centerline_mask"], radius=1.5)
        endpoint_soft_np = _soft_centerline_heatmap(targets_np["endpoint_mask"], sigma=1.4, radius=4.0)
        legend_soft_np = _soft_centerline_heatmap(targets_np["legend_mask"], sigma=1.2, radius=3.0)

        # ---- 图像 → Tensor  (C, H, W)  float32  [0,1] ----
        image_t = torch.from_numpy(
            image.astype(np.float32).transpose(2, 0, 1) / 255.0
        )

        # ---- Targets → Tensor ----
        targets_t: Dict[str, Tensor] = {
            "curve_mask":       torch.from_numpy(targets_np["curve_mask"]).float(),
            "centerline_mask":  torch.from_numpy(targets_np["centerline_mask"]).float(),
            "centerline_soft_mask": torch.from_numpy(centerline_soft_np).float(),
            "endpoint_mask":    torch.from_numpy(targets_np["endpoint_mask"]).float(),
            "endpoint_soft_mask": torch.from_numpy(endpoint_soft_np).float(),
            "instance_ids":     torch.from_numpy(targets_np["instance_ids"]).long(),
            "instance_masks":   torch.from_numpy(inst_masks_padded).float(),
            "instance_valid":   torch.from_numpy(inst_valid).float(),
            "curve_ids":        torch.from_numpy(curve_ids_padded).long(),
            "gt_polylines":     torch.from_numpy(gt_polylines_padded).float(),
            "gt_polyline_valid": torch.from_numpy(gt_polyline_valid).float(),
            "direction_vectors": torch.from_numpy(targets_np["direction_vectors"]).float(),
            "crossing_mask":    torch.from_numpy(targets_np["crossing_mask"]).float(),
            "legend_mask":      torch.from_numpy(targets_np["legend_mask"]).float(),
            "legend_soft_mask": torch.from_numpy(legend_soft_np).float(),
            "boundary_mask":    torch.from_numpy(targets_np["boundary_mask"]).float(),
            "layering_target":  torch.from_numpy(targets_np["layering_target"]).float(),
            "grid_mask":        torch.from_numpy(targets_np["grid_mask"]).float(),
        }
        if legend_patches is not None:
            targets_t["legend_patches"] = legend_patches
            if legend_ids_t is not None:
                targets_t["legend_ids"] = legend_ids_t

        return image_t, targets_t


# ---------------------------------------------------------------------------
# 用于 CurveSOTACriterion 的 instance targets（query-based 模型使用）
# ---------------------------------------------------------------------------

def targets_to_instance_list(
    targets: Dict[str, Tensor],
    device: torch.device,
) -> List[Dict[str, Tensor]]:
    """
    将 batch targets dict 拆分成 CurveSOTACriterion 所需的
    List[{"masks": (N,H,W), "labels": (N,)}] 格式。

    在 Criterion.forward 中直接传入 targets dict 也可以，
    因为 _dict_to_instance_targets 会自动完成此转换。
    此函数供需要手动控制的场景使用。
    """
    if "instance_masks" in targets:
        masks_b = targets["instance_masks"].to(device).float()
        valid_b = targets.get("instance_valid")
        if valid_b is None:
            valid_b = masks_b.flatten(2).sum(dim=-1) > 0
        else:
            valid_b = valid_b.to(device) > 0.5
        out: List[Dict[str, Tensor]] = []
        for b in range(masks_b.shape[0]):
            keep = valid_b[b]
            masks = masks_b[b, keep]
            item = {
                "masks": masks,
                "labels": torch.ones(masks.shape[0], dtype=torch.long, device=device),
            }
            if "curve_ids" in targets:
                item["curve_ids"] = targets["curve_ids"].to(device).long()[b, keep]
            out.append(item)
        return out

    batch_size = targets["instance_ids"].shape[0]
    ids = targets["instance_ids"].to(device)
    out: List[Dict[str, Tensor]] = []
    for b in range(batch_size):
        uids = torch.unique(ids[b])
        uids = uids[uids > 0]
        if uids.numel() == 0:
            h, w = ids.shape[-2:]
            out.append({
                "masks":  torch.zeros(0, h, w, device=device),
                "labels": torch.zeros(0, dtype=torch.long, device=device),
            })
        else:
            masks = torch.stack([(ids[b] == uid).float() for uid in uids], dim=0)
            out.append({
                "masks":  masks,
                "labels": torch.ones(uids.numel(), dtype=torch.long, device=device),
                "curve_ids": uids.long(),
            })
    return out


def curve_collate_fn(batch):
    """Batch curve samples while keeping variable-length legend patches as a list."""
    images, targets = zip(*batch)
    images_t = torch.stack(list(images), dim=0)
    out: Dict[str, Tensor] = {}
    tensor_keys = sorted(
        {
            key
            for target in targets
            for key, value in target.items()
            if key not in {"legend_patches", "legend_ids"} and torch.is_tensor(value)
        }
    )
    for key in tensor_keys:
        values = [target[key] for target in targets]
        out[key] = torch.stack(values, dim=0)

    legend_patches = [
        target.get("legend_patches", None)
        for target in targets
    ]
    if any(p is not None and p.numel() > 0 for p in legend_patches):
        out["legend_patches"] = legend_patches  # type: ignore[assignment]
        out["legend_ids"] = [
            target.get("legend_ids", None)
            for target in targets
        ]  # type: ignore[assignment]
    return images_t, out


# ---------------------------------------------------------------------------
# DataLoader 工厂函数
# ---------------------------------------------------------------------------

def build_dataloaders(
    train_dir: str,
    val_dir: Optional[str] = None,
    img_size: Tuple[int, int] = (512, 512),
    batch_size: int = 4,
    num_workers: int = 4,
    stroke_width: int = 3,
    pin_memory: bool = True,
    multi_scale: bool = False,
    strict_curve_labels: bool = False,
    polyline_points: int = 128,
    train_augment: bool = True,
    train_drop_last: bool = True,
):
    """
    返回 (train_loader, val_loader)，val_loader 在无 val_dir 时为 None。
    """
    from torch.utils.data import DataLoader

    train_ds = CurvePolylineDataset(
        train_dir, img_size=img_size, stroke_width=stroke_width, augment=train_augment,
        multi_scale=multi_scale, strict_curve_labels=strict_curve_labels,
        eval_polyline_points=polyline_points,
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=train_drop_last,
        persistent_workers=(num_workers > 0),
        collate_fn=curve_collate_fn,
    )

    val_loader = None
    if val_dir and Path(val_dir).exists():
        val_ds = CurvePolylineDataset(
            val_dir, img_size=img_size, stroke_width=stroke_width, augment=False,
            strict_curve_labels=strict_curve_labels,
            eval_polyline_points=polyline_points,
        )
        val_loader = DataLoader(
            val_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=max(0, num_workers // 2),
            pin_memory=pin_memory,
            drop_last=False,
            collate_fn=curve_collate_fn,
        )

    return train_loader, val_loader


# ---------------------------------------------------------------------------
# 快速调试：可视化一个 batch
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys
    import matplotlib.pyplot as plt

    data_dir = sys.argv[1] if len(sys.argv) > 1 else "data/train"
    ds = CurvePolylineDataset(data_dir, img_size=(512, 512), stroke_width=3, augment=False)
    print(f"数据集大小: {len(ds)}")

    image, targets = ds[0]
    print("image shape:", tuple(image.shape))
    for k, v in targets.items():
        print(f"  {k}: {tuple(v.shape)}  dtype={v.dtype}  "
              f"min={v.float().min():.2f} max={v.float().max():.2f}")

    # 可视化
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    img_np = image.permute(1, 2, 0).numpy()
    axes[0, 0].imshow(img_np); axes[0, 0].set_title("image")
    axes[0, 1].imshow(targets["curve_mask"].numpy(), cmap="gray"); axes[0, 1].set_title("curve_mask")
    axes[0, 2].imshow(targets["centerline_mask"].numpy(), cmap="gray"); axes[0, 2].set_title("centerline")
    axes[0, 3].imshow(targets["instance_ids"].numpy(), cmap="tab20"); axes[0, 3].set_title("instance_ids")
    axes[1, 0].imshow(targets["crossing_mask"].numpy(), cmap="hot"); axes[1, 0].set_title("crossing")
    axes[1, 1].imshow(targets["boundary_mask"].numpy(), cmap="hot"); axes[1, 1].set_title("boundary")
    axes[1, 2].imshow(targets["direction_vectors"][0].numpy(), cmap="RdBu"); axes[1, 2].set_title("dir_x")
    axes[1, 3].imshow(targets["direction_vectors"][1].numpy(), cmap="RdBu"); axes[1, 3].set_title("dir_y")
    plt.tight_layout()
    plt.savefig("dataset_debug.png", dpi=150)
    print("可视化已保存到 dataset_debug.png")

"""Axis calibration from YOLO/OCR tick-value detections.

The curve model outputs pixel coordinates.  Chemical spectrum digitization also
needs a pixel-to-data transform.  This module converts tick detections from an
external detector/OCR pipeline into the calibration JSON consumed by
``predict.py`` and ``curve_coordinates.pixel_to_data_points``.

Accepted detection JSON shapes are intentionally broad:

[
  {"bbox": [x1, y1, x2, y2], "axis": "x", "value": 400.0},
  {"bbox": [x1, y1, x2, y2], "axis": "y", "text": "0.8"}
]

or

{"detections": [...], "plot_bbox_px": [x0, y0, x1, y1]}
"""

from __future__ import annotations

import argparse
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np


_NUM_RE = re.compile(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?")


@dataclass
class AxisTick:
    axis: Optional[str]
    value: float
    bbox: Tuple[float, float, float, float]
    score: Optional[float] = None
    label: str = ""

    @property
    def center(self) -> Tuple[float, float]:
        x0, y0, x1, y1 = self.bbox
        return (0.5 * (x0 + x1), 0.5 * (y0 + y1))


def _numeric_value(*values) -> Optional[float]:
    for value in values:
        if value is None:
            continue
        if isinstance(value, (int, float, np.integer, np.floating)) and math.isfinite(float(value)):
            return float(value)
        text = str(value).strip().replace(",", "")
        # Common OCR unicode minus variants.
        text = text.replace("−", "-").replace("–", "-")
        match = _NUM_RE.search(text)
        if match:
            try:
                return float(match.group(0))
            except ValueError:
                continue
    return None


def _bbox_from_detection(det: Dict) -> Optional[Tuple[float, float, float, float]]:
    if "points" in det and det["points"] is not None:
        pts = np.asarray(det["points"], dtype=np.float32)
        if pts.ndim == 2 and pts.shape[0] >= 1 and pts.shape[1] >= 2:
            x0, y0 = float(pts[:, 0].min()), float(pts[:, 1].min())
            x1, y1 = float(pts[:, 0].max()), float(pts[:, 1].max())
            return (x0, y0, x1, y1)
    for key in ("bbox", "box", "xyxy"):
        if key in det and det[key] is not None:
            vals = [float(v) for v in det[key]]
            if len(vals) >= 4:
                x0, y0, x1, y1 = vals[:4]
                if x1 < x0 or y1 < y0:
                    # Some exporters use xywh even when the field is named bbox.
                    x1, y1 = x0 + abs(x1), y0 + abs(y1)
                return (x0, y0, x1, y1)
    if "xywh" in det and det["xywh"] is not None:
        x, y, w, h = [float(v) for v in det["xywh"][:4]]
        return (x - w / 2, y - h / 2, x + w / 2, y + h / 2)
    keys = ("x1", "y1", "x2", "y2")
    if all(k in det for k in keys):
        return tuple(float(det[k]) for k in keys)  # type: ignore[return-value]
    keys = ("x", "y", "w", "h")
    if all(k in det for k in keys):
        x, y, w, h = (float(det[k]) for k in keys)
        return (x, y, x + w, y + h)
    return None


def _axis_from_detection(det: Dict, label: str) -> Optional[str]:
    axis = det.get("axis", det.get("direction", None))
    if axis is not None:
        axis_l = str(axis).lower()
        if axis_l.startswith("x"):
            return "x"
        if axis_l.startswith("y"):
            return "y"
    label_l = label.lower()
    label_norm = label_l.replace("-", "_").replace(" ", "_")
    if any(tok in label_norm for tok in ("x_tick", "xtick", "x_value", "xlabel", "tick_x", "x_mark", "x_text")):
        return "x"
    if any(tok in label_norm for tok in ("y_tick", "ytick", "y_value", "ylabel", "tick_y", "y_mark", "y_text")):
        return "y"
    return None


def _detections_from_payload(payload) -> List[Dict]:
    if isinstance(payload, list):
        return [d for d in payload if isinstance(d, dict)]
    if not isinstance(payload, dict):
        return []
    for key in ("detections", "predictions", "objects", "results", "items", "shapes"):
        if isinstance(payload.get(key), list):
            return [d for d in payload[key] if isinstance(d, dict)]
    return []


def _label_norm(label: str) -> str:
    return label.lower().replace("-", "_").replace(" ", "_")


def _is_mark_detection(det: Dict, label: str) -> bool:
    label_n = _label_norm(label)
    shape = str(det.get("shape_type", "")).lower()
    return shape == "point" or "x_mark" in label_n or "y_mark" in label_n


def _is_text_detection(label: str) -> bool:
    label_n = _label_norm(label)
    return "x_text" in label_n or "y_text" in label_n or "tick_text" in label_n


def _detection_value(det: Dict, label: str) -> Optional[float]:
    return _numeric_value(
        det.get("value"),
        det.get("text"),
        det.get("ocr"),
        det.get("number"),
        det.get("description"),
        det.get("transcription"),
        det.get("recognized_text"),
        label,
    )


def _pair_mark_text_ticks(mark_items: List[Dict], text_items: List[Dict]) -> List[AxisTick]:
    ticks: List[AxisTick] = []
    for axis in ("x", "y"):
        marks = [m for m in mark_items if m["axis"] == axis]
        texts = [t for t in text_items if t["axis"] == axis and t["value"] is not None]
        if not marks or not texts:
            continue
        used_marks = set()
        # Text boxes usually have the OCR value; pair each text to the closest
        # tick mark on the relevant axis and use the mark point as the pixel ref.
        for text in texts:
            tcx, tcy = text["center"]
            best_idx = None
            best_dist = float("inf")
            for idx, mark in enumerate(marks):
                if idx in used_marks:
                    continue
                mcx, mcy = mark["center"]
                if axis == "x":
                    dist = abs(mcx - tcx) + 0.05 * abs(mcy - tcy)
                else:
                    dist = abs(mcy - tcy) + 0.05 * abs(mcx - tcx)
                if dist < best_dist:
                    best_idx = idx
                    best_dist = dist
            if best_idx is None:
                continue
            used_marks.add(best_idx)
            mark = marks[best_idx]
            ticks.append(
                AxisTick(
                    axis=axis,
                    value=float(text["value"]),
                    bbox=mark["bbox"],
                    score=text.get("score"),
                    label=text["label"],
                )
            )
    return ticks


def parse_yolo_ticks(payload) -> Tuple[List[AxisTick], Optional[List[float]]]:
    detections = _detections_from_payload(payload)
    plot_bbox = None
    if isinstance(payload, dict) and "plot_bbox_px" in payload:
        plot_bbox = [float(v) for v in payload["plot_bbox_px"][:4]]

    ticks: List[AxisTick] = []
    mark_items: List[Dict] = []
    text_items: List[Dict] = []
    for det in detections:
        label = str(det.get("label", det.get("name", det.get("class", det.get("class_name", "")))))
        bbox = _bbox_from_detection(det)
        if bbox is None:
            continue
        label_l = label.lower()
        if "plot" in label_l and "bbox" in label_l:
            plot_bbox = [float(v) for v in bbox]
            continue
        axis = _axis_from_detection(det, label)
        cx, cy = 0.5 * (bbox[0] + bbox[2]), 0.5 * (bbox[1] + bbox[3])
        if _is_mark_detection(det, label):
            mark_items.append({
                "axis": axis,
                "bbox": bbox,
                "center": (cx, cy),
                "label": label,
                "score": float(det["score"]) if "score" in det else None,
            })
            continue
        value = _detection_value(det, label)
        if _is_text_detection(label):
            text_items.append({
                "axis": axis,
                "bbox": bbox,
                "center": (cx, cy),
                "label": label,
                "value": value,
                "score": float(det["score"]) if "score" in det else None,
            })
            continue
        if value is None:
            continue
        ticks.append(
            AxisTick(
                axis=axis,
                value=value,
                bbox=bbox,
                score=float(det["score"]) if "score" in det else None,
                label=label,
            )
        )
    paired_ticks = _pair_mark_text_ticks(mark_items, text_items)
    if paired_ticks:
        ticks.extend(paired_ticks)
    return ticks, plot_bbox


def _infer_missing_axes(ticks: List[AxisTick], plot_bbox: Optional[Sequence[float]]) -> None:
    if not ticks:
        return
    if all(t.axis in ("x", "y") for t in ticks):
        return
    centers = np.asarray([t.center for t in ticks], dtype=np.float32)
    if plot_bbox is not None:
        x0, y0, x1, y1 = [float(v) for v in plot_bbox]
        w, h = max(x1 - x0, 1.0), max(y1 - y0, 1.0)
        for tick in ticks:
            if tick.axis in ("x", "y"):
                continue
            cx, cy = tick.center
            if cy >= y1 - 0.12 * h:
                tick.axis = "x"
            elif cx <= x0 + 0.12 * w:
                tick.axis = "y"
        return

    min_x, max_x = float(centers[:, 0].min()), float(centers[:, 0].max())
    min_y, max_y = float(centers[:, 1].min()), float(centers[:, 1].max())
    width = max(max_x - min_x, 1.0)
    height = max(max_y - min_y, 1.0)
    for tick in ticks:
        if tick.axis in ("x", "y"):
            continue
        cx, cy = tick.center
        near_bottom = (max_y - cy) <= 0.12 * height
        near_left = (cx - min_x) <= 0.18 * width
        if near_bottom:
            tick.axis = "x"
        elif near_left:
            tick.axis = "y"


def _fit_axis(ticks: Sequence[AxisTick], axis: str, log_scale: bool = False) -> Tuple[float, float, List[List[float]]]:
    axis_ticks = [t for t in ticks if t.axis == axis]
    if len(axis_ticks) < 2:
        raise ValueError(f"Need at least two {axis}-axis tick detections with numeric values.")
    pixels = np.asarray([t.center[0] if axis == "x" else t.center[1] for t in axis_ticks], dtype=np.float64)
    values = np.asarray([t.value for t in axis_ticks], dtype=np.float64)
    fit_values = np.log10(values) if log_scale else values
    if log_scale and np.any(values <= 0):
        raise ValueError(f"{axis}_log=True requires all {axis}-axis tick values to be positive.")
    slope, intercept = np.polyfit(pixels, fit_values, deg=1)
    refs = [[float(p), float(v)] for p, v in zip(pixels.tolist(), values.tolist())]
    return float(slope), float(intercept), refs


def build_calibration_from_ticks(
    ticks: List[AxisTick],
    plot_bbox_px: Optional[Sequence[float]] = None,
    x_log: bool = False,
    y_log: bool = False,
) -> Dict:
    _infer_missing_axes(ticks, plot_bbox_px)
    x_slope, x_intercept, x_refs = _fit_axis(ticks, "x", log_scale=x_log)
    y_slope, y_intercept, y_refs = _fit_axis(ticks, "y", log_scale=y_log)

    x_values = [ref[1] for ref in x_refs]
    y_values = [ref[1] for ref in y_refs]
    calibration = {
        "mode": "affine_ticks",
        "x_pixel_to_data": [x_slope, x_intercept],
        "y_pixel_to_data": [y_slope, y_intercept],
        "x_range": [float(min(x_values)), float(max(x_values))],
        "y_range": [float(min(y_values)), float(max(y_values))],
        "x_tick_refs": x_refs,
        "y_tick_refs": y_refs,
        "x_log": bool(x_log),
        "y_log": bool(y_log),
    }
    if plot_bbox_px is not None:
        calibration["plot_bbox_px"] = [float(v) for v in plot_bbox_px[:4]]
    return calibration


def calibration_from_yolo_json(
    path: str | Path,
    x_log: bool = False,
    y_log: bool = False,
) -> Dict:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(payload, dict) and "calibration" in payload:
        return payload["calibration"]
    ticks, plot_bbox = parse_yolo_ticks(payload)
    return build_calibration_from_ticks(ticks, plot_bbox_px=plot_bbox, x_log=x_log, y_log=y_log)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build axis calibration from YOLO tick detections")
    parser.add_argument("--detections", required=True, help="YOLO/OCR detections JSON")
    parser.add_argument("--output", required=True, help="calibration JSON path")
    parser.add_argument("--x_log", action="store_true", help="fit x-axis in log10 space")
    parser.add_argument("--y_log", action="store_true", help="fit y-axis in log10 space")
    args = parser.parse_args()

    calibration = calibration_from_yolo_json(args.detections, x_log=args.x_log, y_log=args.y_log)
    Path(args.output).write_text(
        json.dumps(calibration, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"[AxisCalibration] saved calibration to {args.output}")


if __name__ == "__main__":
    main()

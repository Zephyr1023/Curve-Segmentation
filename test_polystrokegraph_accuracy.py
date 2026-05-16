"""Run PolyStrokeGraph v2 accuracy test and visualization on labeled charts.

Default paths match the current local project:
  data:    D:\\数据标注\\已标注\\全部数据
  weights: D:\\图表数字化\\曲线提取\\mamba3改进版\\第二次训练\\best.pth

Outputs:
  accuracy_vis/visualizations/*.png
  accuracy_vis/per_image_metrics.csv
  accuracy_vis/summary.json
  accuracy_vis/predictions.json
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch


PROJECT_ROOT = Path(__file__).resolve().parent
_MODEL_CANDIDATES = [
    p for p in PROJECT_ROOT.iterdir()
    if (
        p.is_dir()
        and not p.name.startswith(".")
        and p.name != "__pycache__"
        and (p / "polystrokegraph_net_v2.py").exists()
    )
]
_MODEL_CANDIDATES.sort(
    key=lambda p: (
        (p / "best_trajectory_score.pth").exists(),
        (p / "best_centerline_chamfer_px.pth").exists(),
        p.stat().st_mtime,
    ),
    reverse=True,
)
MODEL_ROOT = _MODEL_CANDIDATES[0] if _MODEL_CANDIDATES else PROJECT_ROOT
_SPLIT_CANDIDATES = [
    p for p in PROJECT_ROOT.iterdir()
    if p.is_dir() and p.name.endswith("_split") and (p / "val").exists()
]
DEFAULT_DATA_DIR = (_SPLIT_CANDIDATES[0] / "val") if _SPLIT_CANDIDATES else PROJECT_ROOT
DEFAULT_WEIGHTS = (
    MODEL_ROOT / "best_trajectory_score.pth"
    if (MODEL_ROOT / "best_trajectory_score.pth").exists()
    else MODEL_ROOT / "best_centerline_chamfer_px.pth"
)
for _path in (str(MODEL_ROOT), str(PROJECT_ROOT)):
    while _path in sys.path:
        sys.path.remove(_path)
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(MODEL_ROOT))

from dataset import _find_pairs, _parse_annotation_json, _read_image_rgb  # noqa: E402
from polystrokegraph_net_v2 import PolyStrokeGraphNetV2, PolyStrokeGraphV2Config  # noqa: E402
from evaluate_polystrokegraph import extract_dense_centerline_predictions, extract_polystroke_predictions  # noqa: E402


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
PALETTE_BGR = [
    (40, 90, 245),
    (40, 170, 60),
    (210, 90, 40),
    (160, 70, 190),
    (40, 190, 190),
    (210, 170, 30),
    (120, 120, 255),
    (80, 210, 140),
    (180, 120, 60),
    (190, 90, 140),
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate and visualize PolyStrokeGraph v2 predictions.")
    p.add_argument("--data_dir", default=str(DEFAULT_DATA_DIR))
    p.add_argument("--weights", default=str(DEFAULT_WEIGHTS))
    p.add_argument("--output_dir", default=str(MODEL_ROOT / "accuracy_vis"))
    p.add_argument("--img_size", type=int, default=512)
    p.add_argument("--score_thresh", type=float, default=0.04)
    p.add_argument("--extract_mode", choices=["dense", "query"], default="query")
    p.add_argument("--centerline_thresh", type=float, default=0.35)
    p.add_argument("--min_component_pixels", type=int, default=12)
    p.add_argument("--top_k", type=int, default=5)
    p.add_argument("--quality_power", type=float, default=0.0)
    p.add_argument("--nms_thresh", type=float, default=0.03)
    p.add_argument("--centerline_score_power", type=float, default=0.0)
    p.add_argument("--overlap_nms", action="store_true", default=False)
    p.add_argument("--dynamic_top_k", action="store_true", default=False)
    p.add_argument("--dynamic_top_k_margin", type=int, default=0)
    p.add_argument("--max_images", type=int, default=0, help="0 means all labeled pairs.")
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    p.add_argument("--ema", action="store_true", default=True, help="Prefer EMA weights when present.")
    p.add_argument("--no_ema", dest="ema", action="store_false")
    p.add_argument("--save_predictions", action="store_true", default=True)
    p.add_argument("--no_save_predictions", dest="save_predictions", action="store_false")
    return p.parse_args()


def imwrite_unicode(path: Path, image_bgr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(path.suffix or ".png", image_bgr)
    if not ok:
        raise IOError(f"Failed to encode image: {path}")
    buf.tofile(str(path))


def safe_stem(path: Path) -> str:
    return path.stem.replace(" ", "_")


def resample_polyline(points: np.ndarray, num_points: int = 128) -> np.ndarray:
    pts = np.asarray(points, dtype=np.float32)
    if pts.ndim != 2 or pts.shape[0] == 0:
        return np.zeros((num_points, 2), dtype=np.float32)
    if pts.shape[0] == 1:
        return np.repeat(pts, num_points, axis=0).astype(np.float32)
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    dist = np.concatenate([[0.0], np.cumsum(seg)])
    total = float(dist[-1])
    if total <= 1e-6:
        return np.repeat(pts[:1], num_points, axis=0).astype(np.float32)
    query = np.linspace(0.0, total, num_points, dtype=np.float32)
    x = np.interp(query, dist, pts[:, 0])
    y = np.interp(query, dist, pts[:, 1])
    return np.stack([x, y], axis=1).astype(np.float32)


def ordered_errors(pred_pts: np.ndarray, gt_pts: np.ndarray, num_points: int = 128) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    pred_rs = resample_polyline(pred_pts, num_points)
    gt_rs = resample_polyline(gt_pts, num_points)
    direct = np.linalg.norm(pred_rs - gt_rs, axis=1)
    reverse = np.linalg.norm(pred_rs - gt_rs[::-1], axis=1)
    if float(reverse.mean()) < float(direct.mean()):
        return reverse.astype(np.float32), pred_rs, gt_rs[::-1].copy()
    return direct.astype(np.float32), pred_rs, gt_rs


def tolerance_f1(pred_pts: np.ndarray, gt_pts: np.ndarray, tol: float, num_points: int = 128) -> Tuple[float, float, float]:
    pred_rs = resample_polyline(pred_pts, num_points)
    gt_rs = resample_polyline(gt_pts, num_points)
    if pred_rs.size == 0 or gt_rs.size == 0:
        return 0.0, 0.0, 0.0
    dist = np.linalg.norm(pred_rs[:, None, :] - gt_rs[None, :, :], axis=-1)
    precision = float((dist.min(axis=1) <= tol).mean())
    recall = float((dist.min(axis=0) <= tol).mean())
    f1 = 2.0 * precision * recall / max(precision + recall, 1e-8)
    return precision, recall, f1


def chamfer_px(pred_pts: np.ndarray, gt_pts: np.ndarray, num_points: int = 128) -> float:
    pred_rs = resample_polyline(pred_pts, num_points)
    gt_rs = resample_polyline(gt_pts, num_points)
    if pred_rs.size == 0 or gt_rs.size == 0:
        return float("inf")
    dist = np.linalg.norm(pred_rs[:, None, :] - gt_rs[None, :, :], axis=-1)
    return float(0.5 * (dist.min(axis=1).mean() + dist.min(axis=0).mean()))


def linear_assignment(cost: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    if cost.size == 0:
        return np.zeros((0,), dtype=np.int64), np.zeros((0,), dtype=np.int64)
    try:
        from scipy.optimize import linear_sum_assignment

        r, c = linear_sum_assignment(cost)
        return r.astype(np.int64), c.astype(np.int64)
    except Exception:
        rows: List[int] = []
        cols: List[int] = []
        used_r, used_c = set(), set()
        for flat in np.argsort(cost, axis=None):
            r, c = np.unravel_index(int(flat), cost.shape)
            if r in used_r or c in used_c:
                continue
            rows.append(r)
            cols.append(c)
            used_r.add(r)
            used_c.add(c)
            if len(rows) >= min(cost.shape):
                break
        return np.asarray(rows, dtype=np.int64), np.asarray(cols, dtype=np.int64)


def normalize_state_dict(state: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    out: Dict[str, torch.Tensor] = {}
    for k, v in state.items():
        if k.startswith("module."):
            k = k[len("module.") :]
        if k.startswith("model."):
            k = k[len("model.") :]
        out[k] = v
    return out


def infer_config_from_state(state: Dict[str, torch.Tensor], img_size: int) -> PolyStrokeGraphV2Config:
    q_weight = state.get("decoder.query_base.weight")
    point_pos = state.get("decoder.point_pos")
    if q_weight is None or point_pos is None:
        raise KeyError(
            "Checkpoint does not look like PolyStrokeGraph v2. "
            "Missing decoder.query_base.weight or decoder.point_pos."
        )
    layer_ids = []
    for key in state:
        if key.startswith("decoder.layers."):
            parts = key.split(".")
            if len(parts) > 2 and parts[2].isdigit():
                layer_ids.append(int(parts[2]))
    max_junctions = 32
    if "decoder.junction_head.junction_queries" in state:
        max_junctions = int(state["decoder.junction_head.junction_queries"].shape[0])
    return PolyStrokeGraphV2Config(
        num_queries=int(q_weight.shape[0]),
        decoder_dim=int(q_weight.shape[1]),
        num_points=int(point_pos.shape[0]),
        decoder_layers=(max(layer_ids) + 1) if layer_ids else 4,
        max_junctions=max_junctions,
        render_size=min(128, int(img_size)),
    )


def load_model(weights_path: Path, device: torch.device, img_size: int, prefer_ema: bool = True) -> PolyStrokeGraphNetV2:
    try:
        ckpt = torch.load(weights_path, map_location="cpu")
    except Exception as e:
        raise RuntimeError(
            f"Failed to load checkpoint: {weights_path}\n"
            f"{type(e).__name__}: {e}\n"
            "If this file was just copied from the cluster, wait until the copy finishes "
            "or copy best.pth again."
        ) from e
    if not isinstance(ckpt, dict):
        state = ckpt
    elif prefer_ema and isinstance(ckpt.get("ema"), dict):
        state = ckpt["ema"]
    elif isinstance(ckpt.get("model"), dict):
        state = ckpt["model"]
    else:
        state = ckpt
    state = normalize_state_dict(state)
    cfg = infer_config_from_state(state, img_size=img_size)
    model = PolyStrokeGraphNetV2(cfg)
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing:
        print(f"[Load] missing keys: {len(missing)} (first 8: {missing[:8]})")
    if unexpected:
        print(f"[Load] unexpected keys: {len(unexpected)} (first 8: {unexpected[:8]})")
    model.to(device).eval()
    print(
        "[Load] model ok:",
        {
            "queries": cfg.num_queries,
            "points": cfg.num_points,
            "dim": cfg.decoder_dim,
            "layers": cfg.decoder_layers,
            "max_junctions": cfg.max_junctions,
        },
    )
    return model


def preprocess_image(image_rgb: np.ndarray, img_size: int, device: torch.device) -> torch.Tensor:
    resized = cv2.resize(image_rgb, (img_size, img_size), interpolation=cv2.INTER_LINEAR)
    tensor = torch.from_numpy(resized.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)
    return tensor.to(device)


def gt_polylines_from_json(json_path: Path) -> List[np.ndarray]:
    ann = _parse_annotation_json(json_path, strict_curve_labels=False)
    curves = ann["curves"]
    out: List[np.ndarray] = []
    for item in curves:
        pts = np.asarray(item["points"], dtype=np.float32)
        if pts.ndim == 2 and pts.shape[0] >= 2:
            out.append(pts)
    return out


@torch.no_grad()
def predict_polylines(
    model: PolyStrokeGraphNetV2,
    image_rgb: np.ndarray,
    img_size: int,
    device: torch.device,
    score_thresh: float,
    top_k: int,
    quality_power: float,
    nms_thresh: float,
    centerline_score_power: float,
    overlap_nms: bool,
    dynamic_top_k: bool,
    dynamic_top_k_margin: int,
    extract_mode: str,
    centerline_thresh: float,
    min_component_pixels: int,
) -> Tuple[List[np.ndarray], List[float], Dict[str, object]]:
    h, w = image_rgb.shape[:2]
    tensor = preprocess_image(image_rgb, img_size, device)
    outputs = model(tensor)
    if extract_mode == "dense":
        _merged, _masks, scores_list, poly_list = extract_dense_centerline_predictions(
            outputs,
            centerline_thresh=centerline_thresh,
            top_k=top_k,
            min_component_pixels=min_component_pixels,
            polyline_points=int(outputs["pred_polylines"].shape[2]) if "pred_polylines" in outputs else 128,
            thickness=2,
        )
    else:
        _merged, _masks, scores_list, poly_list = extract_polystroke_predictions(
            outputs,
            score_thresh=score_thresh,
            top_k=top_k,
            quality_power=quality_power,
            nms_thresh=nms_thresh,
            centerline_score_power=centerline_score_power,
            overlap_nms=overlap_nms,
            dynamic_top_k=dynamic_top_k,
            dynamic_top_k_margin=dynamic_top_k_margin,
            thickness=2,
        )
    pred_norm = poly_list[0].detach().cpu().float().numpy()
    scores = scores_list[0].detach().cpu().float().numpy().tolist()
    pred_px: List[np.ndarray] = []
    for poly in pred_norm:
        pts = poly.astype(np.float32).copy()
        pts[:, 0] *= max(float(w - 1), 1.0)
        pts[:, 1] *= max(float(h - 1), 1.0)
        pred_px.append(pts)
    debug = {
        "score_max": float(max(scores) if scores else 0.0),
        "pred_count": float(len(pred_px)),
        "polyline_std": float(np.std(pred_norm)) if pred_norm.size else 0.0,
        "extract_mode": extract_mode,
        "nms_thresh": float(nms_thresh),
    }
    return pred_px, [float(s) for s in scores], debug


def evaluate_one(preds: Sequence[np.ndarray], gts: Sequence[np.ndarray]) -> Dict[str, float]:
    n_pred, n_gt = len(preds), len(gts)
    result: Dict[str, float] = {
        "pred_curve_count": float(n_pred),
        "gt_curve_count": float(n_gt),
        "curve_count_abs_error": float(abs(n_pred - n_gt)),
    }
    if n_gt == 0:
        result.update({k: 0.0 for k in metric_names() if k not in result})
        return result
    if n_pred == 0:
        fallback = 9999.0
        result.update(
            {
                "mae_px": fallback,
                "rmse_px": fallback,
                "chamfer_px": fallback,
                "point_acc_2px": 0.0,
                "point_acc_3px": 0.0,
                "point_acc_5px": 0.0,
                "point_acc_8px": 0.0,
                "instance_f1_5px": 0.0,
                "success_rate_5px": 0.0,
            }
        )
        return result

    cost = np.zeros((n_pred, n_gt), dtype=np.float32)
    f1_5 = np.zeros_like(cost)
    for i, pred in enumerate(preds):
        for j, gt in enumerate(gts):
            _p, _r, f1 = tolerance_f1(pred, gt, 5.0)
            err, _pr, _gt = ordered_errors(pred, gt)
            cost[i, j] = float((1.0 - f1) + 1e-3 * err.mean())
            f1_5[i, j] = f1
    rows, cols = linear_assignment(cost)

    maes: List[float] = []
    rmses: List[float] = []
    chamfers: List[float] = []
    point_acc = {2.0: [], 3.0: [], 5.0: [], 8.0: []}
    inst_f1_5: List[float] = []
    success = 0

    matched_gt = set(int(c) for c in cols.tolist())
    for gt_idx, gt in enumerate(gts):
        if gt_idx in matched_gt:
            pred_idx = int(rows[np.where(cols == gt_idx)[0][0]])
            pred = preds[pred_idx]
            err, _pred_rs, _gt_rs = ordered_errors(pred, gt)
            prec5, rec5, f15 = tolerance_f1(pred, gt, 5.0)
            inst_f1_5.append(f15)
            if f15 >= 0.50 and rec5 >= 0.50 and prec5 >= 0.30:
                success += 1
            maes.append(float(err.mean()))
            rmses.append(float(np.sqrt(np.mean(err**2))))
            chamfers.append(chamfer_px(pred, gt))
            for tol in point_acc:
                point_acc[tol].append(float((err <= tol).mean()))
        else:
            maes.append(9999.0)
            rmses.append(9999.0)
            chamfers.append(9999.0)
            inst_f1_5.append(0.0)
            for tol in point_acc:
                point_acc[tol].append(0.0)

    result.update(
        {
            "mae_px": float(np.mean(maes)),
            "rmse_px": float(np.mean(rmses)),
            "chamfer_px": float(np.mean(chamfers)),
            "point_acc_2px": float(np.mean(point_acc[2.0])),
            "point_acc_3px": float(np.mean(point_acc[3.0])),
            "point_acc_5px": float(np.mean(point_acc[5.0])),
            "point_acc_8px": float(np.mean(point_acc[8.0])),
            "instance_f1_5px": float(np.mean(inst_f1_5)),
            "success_rate_5px": float(success / max(n_gt, 1)),
        }
    )
    return result


def metric_names() -> List[str]:
    return [
        "pred_curve_count",
        "gt_curve_count",
        "curve_count_abs_error",
        "mae_px",
        "rmse_px",
        "chamfer_px",
        "point_acc_2px",
        "point_acc_3px",
        "point_acc_5px",
        "point_acc_8px",
        "instance_f1_5px",
        "success_rate_5px",
        "score_max",
        "polyline_std",
    ]


def draw_polylines(canvas: np.ndarray, polylines: Sequence[np.ndarray], label_prefix: str, thickness: int) -> None:
    for idx, pts in enumerate(polylines):
        if pts.shape[0] < 1:
            continue
        color = PALETTE_BGR[idx % len(PALETTE_BGR)]
        pts_i = np.rint(pts).astype(np.int32)
        if pts_i.shape[0] >= 2:
            cv2.polylines(canvas, [pts_i], False, color, thickness=thickness, lineType=cv2.LINE_AA)
        x, y = int(pts_i[0, 0]), int(pts_i[0, 1])
        cv2.circle(canvas, (x, y), max(2, thickness + 1), color, -1, lineType=cv2.LINE_AA)
        cv2.putText(canvas, f"{label_prefix}{idx+1}", (x + 4, y - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)


def make_visualization(
    image_rgb: np.ndarray,
    gt_polys: Sequence[np.ndarray],
    pred_polys: Sequence[np.ndarray],
    scores: Sequence[float],
    metrics: Dict[str, float],
    out_path: Path,
) -> None:
    image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    gt_panel = image_bgr.copy()
    pred_panel = image_bgr.copy()
    overlay = image_bgr.copy()

    draw_polylines(gt_panel, gt_polys, "G", thickness=2)
    draw_polylines(pred_panel, pred_polys, "P", thickness=2)
    draw_polylines(overlay, gt_polys, "G", thickness=2)
    draw_polylines(overlay, pred_polys, "P", thickness=1)

    for idx, (pts, score) in enumerate(zip(pred_polys, scores)):
        if pts.shape[0] == 0:
            continue
        x, y = np.rint(pts[min(len(pts) - 1, len(pts) // 2)]).astype(np.int32)
        cv2.putText(pred_panel, f"{score:.2f}", (int(x) + 4, int(y) + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (20, 20, 20), 2, cv2.LINE_AA)
        cv2.putText(pred_panel, f"{score:.2f}", (int(x) + 4, int(y) + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)

    title_h = 46
    panels = [gt_panel, pred_panel, overlay]
    titled: List[np.ndarray] = []
    titles = [
        f"GT curves: {len(gt_polys)}",
        f"Pred curves: {len(pred_polys)}",
        f"Overlay | MAE {metrics.get('mae_px', 0):.1f}px | Acc5 {metrics.get('point_acc_5px', 0):.3f}",
    ]
    for panel, title in zip(panels, titles):
        bar = np.full((title_h, panel.shape[1], 3), 245, dtype=np.uint8)
        cv2.putText(bar, title, (10, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (20, 20, 20), 2, cv2.LINE_AA)
        titled.append(np.vstack([bar, panel]))
    combined = np.hstack(titled)
    imwrite_unicode(out_path, combined)


def summarize(rows: Sequence[Dict[str, float]]) -> Dict[str, float]:
    if not rows:
        return {}
    summary: Dict[str, float] = {"num_images": float(len(rows))}
    for key in metric_names():
        vals = [float(r[key]) for r in rows if key in r and math.isfinite(float(r[key]))]
        if vals:
            summary[f"mean_{key}"] = float(np.mean(vals))
            summary[f"median_{key}"] = float(np.median(vals))
    return summary


def main() -> None:
    args = parse_args()
    data_dir = Path(args.data_dir)
    weights = Path(args.weights)
    out_dir = Path(args.output_dir)
    vis_dir = out_dir / "visualizations"
    out_dir.mkdir(parents=True, exist_ok=True)
    vis_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else ("cuda" if args.device == "cuda" else "cpu"))
    print(f"[Config] data_dir={data_dir}")
    print(f"[Config] weights={weights}")
    print(f"[Config] output_dir={out_dir}")
    print(f"[Config] device={device}")

    pairs = _find_pairs(data_dir)
    if args.max_images and args.max_images > 0:
        pairs = pairs[: args.max_images]
    if not pairs:
        raise FileNotFoundError(f"No image/json pairs found under {data_dir}")
    print(f"[Data] found {len(pairs)} labeled image/json pairs")

    model = load_model(weights, device=device, img_size=args.img_size, prefer_ema=args.ema)

    rows: List[Dict[str, float]] = []
    predictions: Dict[str, object] = {}
    t0 = time.time()
    for idx, (img_path, json_path) in enumerate(pairs, start=1):
        image = _read_image_rgb(img_path)
        if image is None:
            print(f"[Skip] failed to read image: {img_path}")
            continue
        gt = gt_polylines_from_json(json_path)
        pred, scores, debug = predict_polylines(
            model,
            image,
            img_size=args.img_size,
            device=device,
            score_thresh=args.score_thresh,
            top_k=args.top_k,
            quality_power=args.quality_power,
            nms_thresh=args.nms_thresh,
            centerline_score_power=args.centerline_score_power,
            overlap_nms=args.overlap_nms,
            dynamic_top_k=args.dynamic_top_k,
            dynamic_top_k_margin=args.dynamic_top_k_margin,
            extract_mode=args.extract_mode,
            centerline_thresh=args.centerline_thresh,
            min_component_pixels=args.min_component_pixels,
        )
        metrics = evaluate_one(pred, gt)
        metrics["score_max"] = debug["score_max"]
        metrics["polyline_std"] = debug["polyline_std"]
        row: Dict[str, float] = {"index": float(idx), **metrics}
        row["image"] = str(img_path)  # type: ignore[assignment]
        row["json"] = str(json_path)  # type: ignore[assignment]
        rows.append(row)

        vis_path = vis_dir / f"{idx:04d}_{safe_stem(img_path)}.png"
        make_visualization(image, gt, pred, scores, metrics, vis_path)
        if args.save_predictions:
            predictions[str(img_path)] = {
                "json": str(json_path),
                "scores": scores,
                "pred_polylines_xy": [p.astype(float).round(3).tolist() for p in pred],
                "gt_polylines_xy": [g.astype(float).round(3).tolist() for g in gt],
                "metrics": {k: float(v) for k, v in metrics.items()},
                "visualization": str(vis_path),
            }

        if idx % 20 == 0 or idx == len(pairs):
            summary_now = summarize(rows)
            print(
                f"[{idx}/{len(pairs)}] "
                f"mean_mae={summary_now.get('mean_mae_px', 0):.2f}px "
                f"mean_acc5={summary_now.get('mean_point_acc_5px', 0):.4f} "
                f"mean_success5={summary_now.get('mean_success_rate_5px', 0):.4f}"
            )

    csv_path = out_dir / "per_image_metrics.csv"
    fieldnames = ["image", "json", "index", *metric_names()]
    with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

    summary = summarize(rows)
    summary.update(
        {
            "data_dir": str(data_dir),
            "weights": str(weights),
            "score_thresh": float(args.score_thresh),
            "extract_mode": args.extract_mode,
            "centerline_thresh": float(args.centerline_thresh),
            "min_component_pixels": int(args.min_component_pixels),
            "top_k": int(args.top_k),
            "quality_power": float(args.quality_power),
            "nms_thresh": float(args.nms_thresh),
            "centerline_score_power": float(args.centerline_score_power),
            "overlap_nms": bool(args.overlap_nms),
            "dynamic_top_k": bool(args.dynamic_top_k),
            "dynamic_top_k_margin": int(args.dynamic_top_k_margin),
            "elapsed_sec": float(time.time() - t0),
        }
    )
    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    if args.save_predictions:
        pred_path = out_dir / "predictions.json"
        pred_path.write_text(json.dumps(predictions, ensure_ascii=False), encoding="utf-8")

    print("[Done]")
    print(f"  visualizations: {vis_dir}")
    print(f"  per-image CSV:  {csv_path}")
    print(f"  summary JSON:   {summary_path}")
    for key in ("mean_mae_px", "mean_chamfer_px", "mean_point_acc_5px", "mean_success_rate_5px", "mean_pred_curve_count", "mean_gt_curve_count"):
        if key in summary:
            print(f"  {key}: {summary[key]:.6f}")


if __name__ == "__main__":
    main()

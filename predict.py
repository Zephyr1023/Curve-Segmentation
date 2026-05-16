"""Inference entry point that exports per-curve coordinate traces.

Example:
  python predict.py --image test.png --checkpoint checkpoints/best.pth --output test_curves.json

Optional data-coordinate calibration:
  python predict.py --image test.png --checkpoint checkpoints/best.pth \
      --calibration calibration.json --output test_curves.json

Or build calibration directly from YOLO/OCR tick detections:
  python predict.py --image test.png --checkpoint checkpoints/best.pth \
      --axis_detections yolo_ticks.json --output test_curves.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from curve_coordinates import instance_results_to_records, save_coordinate_json
from curve_sota_query_seg import InferenceConfig, postprocess_curve_instances
from train import build_model_and_criterion, load_model_state_compatible


def _read_image_bgr(path: str | Path) -> np.ndarray:
    data = np.fromfile(str(path), dtype=np.uint8)
    if data.size == 0:
        raise FileNotFoundError(path)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(path)
    return image


def _dummy_args(args: argparse.Namespace) -> argparse.Namespace:
    return argparse.Namespace(
        model=args.model,
        preset=args.preset,
        encoder_dims=None,
        decoder_dim=None,
        embed_dim=None,
        num_queries=args.num_queries,
        polyline_points=args.polyline_points,
        no_polyline_head=args.no_polyline_head,
        polyline_loss_weight=0.35,
        label_schema="curve_legend",
        grad_checkpoint=False,
        legend_queries=args.legend_queries,
        no_bato=False,
        no_query_align=False,
        no_position_relation=False,
        no_cape=False,
        no_pcc=False,
        no_snake_offset=False,
        no_stem_skip=False,
        grid_suppression=None,
        style_head=False,
        layering_head=False,
        efd_head=False,
        num_styles=5,
        style_loss_weight=0.5,
        layering_loss_weight=0.3,
        efd_loss_weight=0.05,
    )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Export curve instance coordinates")
    p.add_argument("--image", required=True, help="input chart/spectrum image")
    p.add_argument("--checkpoint", required=True, help="trained checkpoint")
    p.add_argument("--output", default=None, help="output JSON path")
    p.add_argument("--overlay", default=None, help="optional coordinate overlay image")
    p.add_argument("--model", choices=["sota", "base"], default="sota")
    p.add_argument("--preset", choices=["chart", "legacy"], default="chart")
    p.add_argument("--img_size", type=int, default=512)
    p.add_argument("--num_queries", type=int, default=None)
    p.add_argument("--polyline_points", type=int, default=128)
    p.add_argument("--no_polyline_head", action="store_true", default=False)
    p.add_argument("--legend_queries", action="store_true", default=None)
    p.add_argument("--score_thresh", type=float, default=0.35)
    p.add_argument("--mask_thresh", type=float, default=0.5)
    p.add_argument("--top_k", type=int, default=24)
    p.add_argument("--max_points", type=int, default=256)
    p.add_argument("--simplify_epsilon", type=float, default=1.0)
    p.add_argument("--calibration", default=None, help="JSON with plot_bbox_px/x_range/y_range")
    p.add_argument("--axis_detections", default=None, help="YOLO/OCR tick detection JSON used to build calibration")
    p.add_argument("--axis_yolo_weights", default=None, help="optional YOLO axis detector .pt used only at inference")
    p.add_argument("--axis_output", default=None, help="optional path for YOLO axis detection JSON")
    p.add_argument("--calibration_output", default=None, help="optional path to save fitted calibration JSON")
    p.add_argument("--axis_overlay", default=None, help="optional overlay image for YOLO axis detections")
    p.add_argument("--axis_conf", type=float, default=0.5, help="YOLO post-filter confidence")
    p.add_argument("--axis_pre_conf", type=float, default=0.1, help="YOLO predict conf before strict filtering")
    p.add_argument("--axis_imgsz", type=int, default=1024, help="YOLO inference size")
    p.add_argument("--axis_ocr", choices=["none", "auto", "paddleocr", "tesseract", "easyocr"], default="none")
    p.add_argument("--axis_ocr_lang", default="eng")
    p.add_argument("--axis_require_keypoint_for_text", action="store_true")
    p.add_argument("--x_log", action="store_true", help="fit x-axis detections in log10 space")
    p.add_argument("--y_log", action="store_true", help="fit y-axis detections in log10 space")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model, _ = build_model_and_criterion(_dummy_args(args))
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    state = ckpt.get("ema", ckpt.get("model", ckpt))
    load_model_state_compatible(model, state, label="Predict")
    model = model.to(device).eval()

    image_bgr = _read_image_bgr(args.image)
    orig_h, orig_w = image_bgr.shape[:2]
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(image_rgb, (args.img_size, args.img_size), interpolation=cv2.INTER_LINEAR)
    image_t = torch.from_numpy(resized.astype(np.float32).transpose(2, 0, 1) / 255.0)
    image_t = image_t.unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(image_t)

    if args.model == "sota" and "pred_masks" in outputs:
        infer_cfg = InferenceConfig(
            score_thresh=args.score_thresh,
            mask_thresh=args.mask_thresh,
            top_k=args.top_k,
        )
        result = postprocess_curve_instances(outputs, infer_cfg)[0]
    else:
        mask = torch.sigmoid(outputs["composed_mask"][0, 0]) > args.mask_thresh
        result = {
            "masks": mask.unsqueeze(0),
            "scores": torch.ones(1, device=mask.device),
            "styles": torch.zeros(1, dtype=torch.long, device=mask.device),
        }

    out_path = args.output or str(Path(args.image).with_suffix("")) + "_curves.json"
    axis_detections_path = args.axis_detections
    if args.axis_yolo_weights:
        from ultralytics import YOLO
        from yolo_axis_detector import detect_axis_for_image, draw_axis_overlay, save_axis_payload

        axis_model = YOLO(str(args.axis_yolo_weights))
        axis_payload = detect_axis_for_image(
            axis_model,
            args.image,
            imgsz=args.axis_imgsz,
            conf=args.axis_conf,
            pre_conf=args.axis_pre_conf,
            ocr_engine=args.axis_ocr,
            ocr_lang=args.axis_ocr_lang,
            require_keypoint_for_text=args.axis_require_keypoint_for_text,
        )
        default_axis_output = str(Path(out_path).with_suffix("")) + "_axis_yolo.json"
        axis_detections_path = args.axis_output or default_axis_output
        save_axis_payload(axis_payload, axis_detections_path)
        print(f"[Predict] saved YOLO axis detections to {axis_detections_path}")
        if args.axis_overlay:
            draw_axis_overlay(args.image, axis_payload, args.axis_overlay)
            print(f"[Predict] saved YOLO axis overlay to {args.axis_overlay}")

    calibration = None
    if args.calibration:
        calibration = json.loads(Path(args.calibration).read_text(encoding="utf-8"))
    elif axis_detections_path:
        from axis_calibration import calibration_from_yolo_json

        try:
            calibration = calibration_from_yolo_json(
                axis_detections_path,
                x_log=args.x_log,
                y_log=args.y_log,
            )
        except ValueError as exc:
            if args.axis_yolo_weights and args.axis_ocr == "none":
                print(
                    "[Predict] YOLO axis detections were saved, but calibration was skipped "
                    f"because numeric tick text is unavailable: {exc}"
                )
            else:
                raise
    if calibration is not None and args.calibration_output:
        Path(args.calibration_output).write_text(
            json.dumps(calibration, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"[Predict] saved axis calibration to {args.calibration_output}")

    records = instance_results_to_records(
        result,
        source_hw=(args.img_size, args.img_size),
        output_hw=(orig_h, orig_w),
        calibration=calibration,
        simplify_epsilon=args.simplify_epsilon,
        max_points=args.max_points,
    )

    save_coordinate_json(out_path, records, image_path=args.image, calibration=calibration)
    print(f"[Predict] saved {len(records)} curve traces to {out_path}")

    if args.overlay:
        overlay = image_bgr.copy()
        for record in records:
            pts = np.asarray(record["points_px"], dtype=np.int32)
            if len(pts) >= 2:
                cv2.polylines(overlay, [pts.reshape(-1, 1, 2)], False, (0, 255, 0), 2)
        cv2.imwrite(args.overlay, overlay)
        print(f"[Predict] saved overlay to {args.overlay}")


if __name__ == "__main__":
    main()

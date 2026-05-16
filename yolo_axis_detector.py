"""YOLO axis tick/text exporter for post-training digitization validation.

This module is deliberately inference-only.  It is not imported by the training
loop, so the Mamba3 curve model remains supervised only by curve/legend labels.

The exported JSON matches ``axis_calibration.py``:
  - ``x mark`` / ``y mark``: point shapes at tick locations
  - ``x text`` / ``y text``: rectangle shapes around numeric tick labels

If OCR is enabled, recognized numeric text is stored in ``text`` and
``description``.  Without OCR, the JSON is still useful for visual QA, but axis
calibration needs numeric values to be added before fitting.
"""

from __future__ import annotations

import argparse
import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np


IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
_NUMERIC_TEXT_RE = re.compile(r"[-+]?(?:\d+(?:[.,]\d*)?|[.,]\d+)(?:\s*[eE]\s*[-+]?\d+)?")


def read_image_bgr(path: str | Path) -> np.ndarray:
    """Read image paths with non-ASCII characters on Windows."""
    path = Path(path)
    data = np.fromfile(str(path), dtype=np.uint8)
    if data.size == 0:
        raise FileNotFoundError(path)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(path)
    return image


def write_image(path: str | Path, image: np.ndarray) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(path.suffix or ".png", image)
    if not ok:
        raise IOError(f"Failed to encode image: {path}")
    encoded.tofile(str(path))


def _norm_label(label: str) -> str:
    return label.lower().replace("-", "_").replace(" ", "_")


def _valid_keypoint(kpt: Optional[Tuple[float, float]], width: int, height: int) -> bool:
    if kpt is None:
        return False
    x, y = kpt
    return 0 <= x < width and 0 <= y < height and not (abs(x) < 1e-3 and abs(y) < 1e-3)


def _infer_axis_from_position(point_xy: Tuple[float, float], width: int, height: int) -> str:
    x, y = point_xy
    distances = {
        "L": x,
        "R": width - x,
        "T": y,
        "B": height - y,
    }
    edge = min(distances, key=distances.get)
    return "x" if edge in {"T", "B"} else "y"


def _infer_axis(label: str, bbox: Sequence[float], kpt: Optional[Tuple[float, float]], width: int, height: int) -> str:
    label_n = _norm_label(label)
    if "x_mark" in label_n or "x_text" in label_n or label_n.startswith("x"):
        return "x"
    if "y_mark" in label_n or "y_text" in label_n or label_n.startswith("y"):
        return "y"
    point = kpt if _valid_keypoint(kpt, width, height) else (0.5 * (bbox[0] + bbox[2]), 0.5 * (bbox[1] + bbox[3]))
    return _infer_axis_from_position(point, width, height)


def _infer_kind(label: str, has_keypoint: bool) -> str:
    label_n = _norm_label(label)
    if "mark" in label_n or "tick" in label_n and "text" not in label_n:
        return "mark"
    if "text" in label_n or "label" in label_n or "number" in label_n:
        return "text"
    # The user's earlier YOLO pose script emits one text box plus one keypoint.
    return "text" if has_keypoint else "unknown"


def _crop_bbox(image: np.ndarray, bbox: Sequence[float], pad: int = 2) -> np.ndarray:
    h, w = image.shape[:2]
    x0, y0, x1, y1 = [int(round(v)) for v in bbox[:4]]
    x0, y0 = max(0, x0 - pad), max(0, y0 - pad)
    x1, y1 = min(w, x1 + pad), min(h, y1 + pad)
    return image[y0:y1, x0:x1]


def _preprocess_ocr_crop(crop_bgr: np.ndarray) -> np.ndarray:
    if crop_bgr.size == 0:
        return crop_bgr
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, None, fx=3.0, fy=3.0, interpolation=cv2.INTER_CUBIC)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return binary


@lru_cache(maxsize=4)
def _easyocr_reader(lang: str):
    import easyocr

    langs = [item.strip() for item in lang.split(",") if item.strip()] or ["en"]
    return easyocr.Reader(langs, gpu=False)


@lru_cache(maxsize=4)
def _paddleocr_reader(lang: str):
    from paddleocr import PaddleOCR

    lang_norm = str(lang or "en").lower()
    if lang_norm in {"eng", "english"}:
        lang_norm = "en"
    try:
        return PaddleOCR(use_angle_cls=True, lang=lang_norm, show_log=False)
    except TypeError:
        # PaddleOCR 3.x renamed parts of the pipeline API; keep this lazy so
        # training never depends on the installed OCR version.
        return PaddleOCR(
            lang=lang_norm,
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=True,
        )


def _clean_numeric_text(text: Optional[str]) -> Optional[str]:
    if text is None:
        return None
    normalized = str(text).strip()
    if not normalized:
        return None
    normalized = (
        normalized.replace("−", "-")
        .replace("–", "-")
        .replace("—", "-")
        .replace("，", ".")
        .replace(",", ".")
        .replace("O", "0")
        .replace("o", "0")
    )
    match = _NUMERIC_TEXT_RE.search(normalized)
    if not match:
        return normalized
    return match.group(0).replace(" ", "")


def _collect_paddle_texts(obj: Any) -> List[str]:
    texts: List[str] = []
    if obj is None:
        return texts
    if isinstance(obj, str):
        return [obj]
    if isinstance(obj, dict):
        for key in ("rec_texts", "texts", "text", "transcription", "label"):
            value = obj.get(key)
            if isinstance(value, str):
                texts.append(value)
            elif isinstance(value, (list, tuple)):
                texts.extend(str(v) for v in value if isinstance(v, str))
        for value in obj.values():
            if isinstance(value, (dict, list, tuple)):
                texts.extend(_collect_paddle_texts(value))
        return texts
    if isinstance(obj, tuple) and obj and isinstance(obj[0], str):
        return [obj[0]]
    if isinstance(obj, (list, tuple)):
        for item in obj:
            texts.extend(_collect_paddle_texts(item))
        return texts
    # PaddleOCR 3.x result objects usually expose json/dict-like payloads.
    json_attr = getattr(obj, "json", None)
    if isinstance(json_attr, dict):
        texts.extend(_collect_paddle_texts(json_attr))
    elif callable(json_attr):
        try:
            texts.extend(_collect_paddle_texts(json_attr()))
        except Exception:
            pass
    return texts


def _paddleocr_text(crop_bgr: np.ndarray, lang: str) -> Optional[str]:
    reader = _paddleocr_reader(lang)
    crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    result = None
    if hasattr(reader, "ocr"):
        try:
            result = reader.ocr(crop_rgb, cls=True)
        except TypeError:
            result = reader.ocr(crop_rgb)
    elif hasattr(reader, "predict"):
        result = reader.predict(crop_rgb)
    texts = [_clean_numeric_text(text) for text in _collect_paddle_texts(result)]
    texts = [text for text in texts if text]
    if not texts:
        return None
    numeric = [text for text in texts if _NUMERIC_TEXT_RE.search(text)]
    return (numeric or texts)[0]


def ocr_numeric_text(crop_bgr: np.ndarray, engine: str = "none", lang: str = "eng") -> Optional[str]:
    engine = (engine or "none").lower()
    if engine == "none":
        return None
    if crop_bgr.size == 0:
        return None
    if engine == "auto":
        for candidate in ("paddleocr", "tesseract", "easyocr"):
            try:
                text = ocr_numeric_text(crop_bgr, engine=candidate, lang=lang)
            except Exception:
                text = None
            if text:
                return text
        return None
    processed = _preprocess_ocr_crop(crop_bgr)
    if engine == "tesseract":
        import pytesseract

        config = "--psm 7 -c tessedit_char_whitelist=0123456789.,+-eE"
        text = pytesseract.image_to_string(processed, lang=lang, config=config)
        return _clean_numeric_text(text)
    if engine == "easyocr":
        reader = _easyocr_reader(lang)
        result = reader.readtext(processed, detail=0, paragraph=False)
        return _clean_numeric_text(" ".join(str(item) for item in result))
    if engine == "paddleocr":
        return _paddleocr_text(crop_bgr, lang=lang)
    raise ValueError(f"Unsupported OCR engine: {engine}")


def _shape_point(label: str, point: Tuple[float, float], score: float, raw_label: str) -> Dict:
    return {
        "label": label,
        "points": [[float(point[0]), float(point[1])]],
        "group_id": None,
        "description": "",
        "shape_type": "point",
        "flags": {},
        "score": float(score),
        "raw_label": raw_label,
    }


def _shape_rectangle(label: str, bbox: Sequence[float], score: float, raw_label: str, text: Optional[str]) -> Dict:
    x0, y0, x1, y1 = [float(v) for v in bbox[:4]]
    shape = {
        "label": label,
        "points": [[x0, y0], [x1, y1]],
        "group_id": None,
        "description": text or "",
        "shape_type": "rectangle",
        "flags": {},
        "score": float(score),
        "raw_label": raw_label,
    }
    if text:
        shape["text"] = text
        shape["ocr"] = text
    return shape


def _iter_images(source: str | Path) -> List[Path]:
    source = Path(source)
    if source.is_file():
        return [source]
    return sorted(p for p in source.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)


def detect_axis_for_image(
    model,
    image_path: str | Path,
    imgsz: int = 1024,
    conf: float = 0.5,
    pre_conf: float = 0.1,
    ocr_engine: str = "none",
    ocr_lang: str = "eng",
    require_keypoint_for_text: bool = False,
) -> Dict:
    image_path = Path(image_path)
    image_bgr = read_image_bgr(image_path)
    height, width = image_bgr.shape[:2]
    results = model.predict(str(image_path), imgsz=imgsz, conf=pre_conf, verbose=False)
    result = results[0]
    names = getattr(model, "names", {})
    boxes = result.boxes
    shapes: List[Dict] = []
    detections: List[Dict] = []

    if boxes is None or len(boxes) == 0:
        return {
            "version": "yolo_axis_detector",
            "imagePath": str(image_path),
            "imageHeight": height,
            "imageWidth": width,
            "shapes": shapes,
            "detections": detections,
        }

    keypoints_xy = None
    if getattr(result, "keypoints", None) is not None and result.keypoints is not None:
        keypoints_xy = result.keypoints.xy

    for idx, box in enumerate(boxes):
        score = float(box.conf[0].item())
        if score < conf:
            continue
        cls_id = int(box.cls[0].item())
        raw_label = str(names.get(cls_id, cls_id)) if isinstance(names, dict) else str(names[cls_id])
        bbox = box.xyxy[0].detach().cpu().numpy().astype(float).tolist()
        kpt: Optional[Tuple[float, float]] = None
        if keypoints_xy is not None and len(keypoints_xy) > idx and keypoints_xy[idx].numel() > 0:
            xy = keypoints_xy[idx][0].detach().cpu().numpy().astype(float)
            kpt = (float(xy[0]), float(xy[1]))
        has_kpt = _valid_keypoint(kpt, width, height)
        kind = _infer_kind(raw_label, has_kpt)
        axis = _infer_axis(raw_label, bbox, kpt, width, height)

        if kind == "unknown":
            detections.append({
                "label": raw_label,
                "bbox": bbox,
                "score": score,
                "axis": axis,
                "kind": kind,
                "keypoint": list(kpt) if kpt else None,
                "kept": False,
            })
            continue
        if kind == "text" and require_keypoint_for_text and not has_kpt:
            continue

        text = None
        if kind == "text":
            text = ocr_numeric_text(_crop_bbox(image_bgr, bbox), engine=ocr_engine, lang=ocr_lang)
            shapes.append(_shape_rectangle(f"{axis} text", bbox, score, raw_label, text))
            if has_kpt and kpt is not None:
                shapes.append(_shape_point(f"{axis} mark", kpt, score, raw_label))
        elif kind == "mark":
            point = kpt if has_kpt and kpt is not None else (0.5 * (bbox[0] + bbox[2]), 0.5 * (bbox[1] + bbox[3]))
            shapes.append(_shape_point(f"{axis} mark", point, score, raw_label))

        detections.append({
            "label": f"{axis} {kind}",
            "raw_label": raw_label,
            "bbox": bbox,
            "score": score,
            "axis": axis,
            "kind": kind,
            "keypoint": list(kpt) if kpt else None,
            "text": text,
            "kept": True,
        })

    return {
        "version": "yolo_axis_detector",
        "imagePath": str(image_path),
        "imageHeight": height,
        "imageWidth": width,
        "shapes": shapes,
        "detections": detections,
    }


def save_axis_payload(payload: Dict, output_path: str | Path) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def draw_axis_overlay(image_path: str | Path, payload: Dict, output_path: str | Path) -> None:
    image = read_image_bgr(image_path)
    for shape in payload.get("shapes", []):
        label = str(shape.get("label", ""))
        points = shape.get("points", [])
        if shape.get("shape_type") == "point" and points:
            x, y = [int(round(v)) for v in points[0][:2]]
            color = (0, 0, 255) if label.startswith("x") else (255, 0, 0)
            cv2.circle(image, (x, y), 4, color, -1)
        elif shape.get("shape_type") == "rectangle" and len(points) >= 2:
            x0, y0 = [int(round(v)) for v in points[0][:2]]
            x1, y1 = [int(round(v)) for v in points[1][:2]]
            color = (0, 180, 0) if label.startswith("x") else (180, 80, 0)
            cv2.rectangle(image, (x0, y0), (x1, y1), color, 1)
            text = shape.get("text") or shape.get("description") or label
            cv2.putText(image, str(text), (x0, max(12, y0 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
    write_image(output_path, image)


def run_detector(
    weights: str | Path,
    source: str | Path,
    output_dir: str | Path,
    imgsz: int = 1024,
    conf: float = 0.5,
    pre_conf: float = 0.1,
    ocr_engine: str = "none",
    ocr_lang: str = "eng",
    require_keypoint_for_text: bool = False,
    save_overlay: bool = False,
) -> List[Path]:
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise ImportError("ultralytics is required for YOLO axis inference. Install it outside the training graph.") from exc

    output_dir = Path(output_dir)
    json_dir = output_dir / "axis_detections"
    overlay_dir = output_dir / "axis_overlays"
    model = YOLO(str(weights))
    outputs: List[Path] = []
    for image_path in _iter_images(source):
        payload = detect_axis_for_image(
            model,
            image_path,
            imgsz=imgsz,
            conf=conf,
            pre_conf=pre_conf,
            ocr_engine=ocr_engine,
            ocr_lang=ocr_lang,
            require_keypoint_for_text=require_keypoint_for_text,
        )
        out_json = json_dir / f"{image_path.stem}_axis_yolo.json"
        save_axis_payload(payload, out_json)
        outputs.append(out_json)
        if save_overlay:
            draw_axis_overlay(image_path, payload, overlay_dir / f"{image_path.stem}_axis_overlay.png")
    return outputs


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Export axis mark/text detections from a trained YOLO model.")
    p.add_argument("--weights", required=True, help="YOLO .pt weights")
    p.add_argument("--source", required=True, help="image file or directory")
    p.add_argument("--output_dir", required=True, help="output directory")
    p.add_argument("--imgsz", type=int, default=1024)
    p.add_argument("--conf", type=float, default=0.5)
    p.add_argument("--pre_conf", type=float, default=0.1)
    p.add_argument("--ocr", choices=["none", "auto", "paddleocr", "tesseract", "easyocr"], default="none")
    p.add_argument("--ocr_lang", default="eng")
    p.add_argument("--require_keypoint_for_text", action="store_true")
    p.add_argument("--save_overlay", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    outputs = run_detector(
        weights=args.weights,
        source=args.source,
        output_dir=args.output_dir,
        imgsz=args.imgsz,
        conf=args.conf,
        pre_conf=args.pre_conf,
        ocr_engine=args.ocr,
        ocr_lang=args.ocr_lang,
        require_keypoint_for_text=args.require_keypoint_for_text,
        save_overlay=args.save_overlay,
    )
    print(f"[YOLOAxis] saved {len(outputs)} detection JSON files to {Path(args.output_dir) / 'axis_detections'}")


if __name__ == "__main__":
    main()

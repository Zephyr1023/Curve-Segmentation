"""Visual check for image/JSON alignment after resize and target rasterization.

Usage:
  python check_resize_alignment.py --data_dir <DATA_ROOT>/val --out_dir alignment_debug --num_samples 12

The script loads CurvePolylineDataset with augment=False, so the saved overlays show
exactly what the validation pipeline feeds to the model after resizing.
Red   = centerline_mask
Green = curve_mask region
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch

from dataset import CurvePolylineDataset


def _to_uint8_image(image_t: torch.Tensor) -> np.ndarray:
    img = image_t.detach().cpu().numpy().transpose(1, 2, 0)
    img = np.clip(img * 255.0, 0, 255).astype(np.uint8)
    return img


def save_overlay(image_t: torch.Tensor, targets: dict, out_path: Path) -> None:
    img = _to_uint8_image(image_t)
    center = targets["centerline_mask"].detach().cpu().numpy() > 0.5
    curve = targets["curve_mask"].detach().cpu().numpy() > 0.5

    overlay = img.copy()
    # curve region in green, centerline in red
    overlay[curve] = (0.55 * overlay[curve] + 0.45 * np.array([0, 255, 0])).astype(np.uint8)
    overlay[center] = np.array([255, 0, 0], dtype=np.uint8)

    canvas = np.concatenate([img, overlay], axis=1)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True, help="Dataset split folder, e.g. DATA_ROOT/val")
    ap.add_argument("--out_dir", default="alignment_debug")
    ap.add_argument("--num_samples", type=int, default=12)
    ap.add_argument("--img_size", type=int, default=512)
    ap.add_argument("--stroke_width", type=int, default=2)
    ap.add_argument("--strict_curve_labels", action="store_true")
    args = ap.parse_args()

    ds = CurvePolylineDataset(
        args.data_dir,
        img_size=(args.img_size, args.img_size),
        stroke_width=args.stroke_width,
        augment=False,
        strict_curve_labels=args.strict_curve_labels,
    )
    out_dir = Path(args.out_dir)
    n = min(args.num_samples, len(ds))
    print(f"Loaded {len(ds)} samples from {args.data_dir}; writing {n} overlays to {out_dir}")
    for i in range(n):
        image_t, targets = ds[i]
        save_overlay(image_t, targets, out_dir / f"sample_{i:04d}.png")
    print("Done. Left half = resized image; right half = overlay, red=centerline, green=curve mask.")


if __name__ == "__main__":
    main()

"""Stratified train/val/test split for LabelMe curve extraction datasets."""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Tuple


IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


@dataclass(frozen=True)
class Sample:
    stem: str
    image: str
    label: str
    has_legend: bool
    curve_count: int
    legend_count: int


def _is_curve_label(label: str) -> bool:
    text = str(label).lower()
    return "curve" in text and "legend" not in text


def _is_legend_label(label: str) -> bool:
    return "legend_id" in str(label).lower() or str(label).lower().startswith("legend")


def _inspect_label(json_path: Path) -> Tuple[bool, int, int]:
    with json_path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    curve_count = 0
    legend_count = 0
    for shape in data.get("shapes", []):
        label = str(shape.get("label", ""))
        stype = str(shape.get("shape_type", ""))
        if _is_curve_label(label) and stype in {"linestrip", "line", "polyline", "lines"}:
            curve_count += 1
        elif _is_legend_label(label) and stype == "rectangle":
            legend_count += 1
    return legend_count > 0, curve_count, legend_count


def _find_label_for_image(image_path: Path) -> Path | None:
    same_dir = image_path.with_suffix(".json")
    if same_dir.exists():
        return same_dir
    sibling_labels = image_path.parent.parent / "labels" / same_dir.name
    if sibling_labels.exists():
        return sibling_labels
    return None


def find_samples(src: Path) -> List[Sample]:
    samples: List[Sample] = []
    for image_path in sorted(p for p in src.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES):
        json_path = _find_label_for_image(image_path)
        if json_path is None:
            continue
        has_legend, curve_count, legend_count = _inspect_label(json_path)
        samples.append(
            Sample(
                stem=image_path.stem,
                image=str(image_path),
                label=str(json_path),
                has_legend=has_legend,
                curve_count=curve_count,
                legend_count=legend_count,
            )
        )
    return samples


def _split_group(
    group: List[Sample],
    rng: random.Random,
    train_ratio: float,
    val_ratio: float,
) -> Dict[str, List[Sample]]:
    group = list(group)
    rng.shuffle(group)
    n = len(group)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)
    return {
        "train": group[:n_train],
        "val": group[n_train : n_train + n_val],
        "test": group[n_train + n_val :],
    }


def stratified_split(
    samples: Iterable[Sample],
    seed: int,
    train_ratio: float,
    val_ratio: float,
) -> Dict[str, List[Sample]]:
    rng = random.Random(seed)
    with_legend = [s for s in samples if s.has_legend]
    without_legend = [s for s in samples if not s.has_legend]
    split = {"train": [], "val": [], "test": []}
    for group in (with_legend, without_legend):
        part = _split_group(group, rng, train_ratio, val_ratio)
        for name in split:
            split[name].extend(part[name])
    for values in split.values():
        values.sort(key=lambda s: s.stem)
    return split


def _place_file(src: Path, dst: Path, use_link: bool) -> str:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    if use_link:
        try:
            os.link(src, dst)
            return "hardlink"
        except OSError:
            pass
    shutil.copy2(src, dst)
    return "copy"


def write_split(split: Dict[str, List[Sample]], out: Path, use_link: bool) -> Dict[str, Dict[str, int]]:
    stats: Dict[str, Dict[str, int]] = {}
    for split_name, samples in split.items():
        method_counts = {"hardlink": 0, "copy": 0}
        for sample in samples:
            image = Path(sample.image)
            label = Path(sample.label)
            method = _place_file(image, out / split_name / "images" / image.name, use_link=use_link)
            method_counts[method] += 1
            method = _place_file(label, out / split_name / "labels" / label.name, use_link=use_link)
            method_counts[method] += 1
        stats[split_name] = method_counts
    return stats


def summarize(split: Dict[str, List[Sample]]) -> Dict[str, Dict[str, float]]:
    summary: Dict[str, Dict[str, float]] = {}
    for name, samples in split.items():
        total = len(samples)
        with_legend = sum(1 for s in samples if s.has_legend)
        curve_total = sum(s.curve_count for s in samples)
        legend_total = sum(s.legend_count for s in samples)
        summary[name] = {
            "samples": total,
            "with_legend": with_legend,
            "without_legend": total - with_legend,
            "legend_ratio": round(with_legend / total, 4) if total else 0.0,
            "curve_total": curve_total,
            "legend_total": legend_total,
        }
    return summary


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--src", required=True, type=Path, help="Source directory with images/json labels.")
    p.add_argument("--out", required=True, type=Path, help="Output split directory.")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--train-ratio", type=float, default=0.8)
    p.add_argument("--val-ratio", type=float, default=0.1)
    p.add_argument("--link", action="store_true", help="Use hardlinks when possible, copy otherwise.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if not args.src.exists():
        raise FileNotFoundError(args.src)
    if args.train_ratio <= 0 or args.val_ratio <= 0 or args.train_ratio + args.val_ratio >= 1:
        raise ValueError("Ratios must satisfy train > 0, val > 0, train + val < 1.")
    samples = find_samples(args.src)
    if not samples:
        raise RuntimeError(f"No paired image/json samples found under {args.src}")
    split = stratified_split(samples, args.seed, args.train_ratio, args.val_ratio)
    io_stats = write_split(split, args.out, use_link=args.link)
    summary = summarize(split)
    manifest = {
        "source": str(args.src),
        "output": str(args.out),
        "seed": args.seed,
        "train_ratio": args.train_ratio,
        "val_ratio": args.val_ratio,
        "test_ratio": round(1.0 - args.train_ratio - args.val_ratio, 6),
        "summary": summary,
        "io_stats": io_stats,
        "splits": {
            name: [asdict(sample) for sample in samples]
            for name, samples in split.items()
        },
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "split_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (args.out / "split_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps({"summary": summary, "io_stats": io_stats}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

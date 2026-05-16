import json
import os
import sys

import cv2
import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dataset import CurvePolylineDataset, curve_collate_fn, targets_to_instance_list


def _write_sample(root):
    img = np.zeros((80, 100, 3), dtype=np.uint8)
    img[:] = 255
    cv2.line(img, (10, 40), (90, 40), (255, 0, 0), 3)
    cv2.line(img, (50, 10), (50, 70), (0, 0, 255), 3)
    cv2.line(img, (70, 10), (92, 10), (255, 0, 0), 2)
    path = root / "sample.png"
    cv2.imwrite(str(path), img)
    label = {
        "shapes": [
            {"label": "curve_id_1", "shape_type": "linestrip", "points": [[10, 40], [90, 40]]},
            {"label": "curve_id_2", "shape_type": "linestrip", "points": [[50, 10], [50, 70]]},
            {"label": "legend_id_1", "shape_type": "linestrip", "points": [[70, 10], [92, 10]]},
        ]
    }
    (root / "sample.json").write_text(json.dumps(label), encoding="utf-8")


def test_dataset_separates_legend_and_keeps_overlap_instances(tmp_path):
    _write_sample(tmp_path)
    ds = CurvePolylineDataset(
        str(tmp_path),
        img_size=(80, 100),
        augment=False,
        max_instances=4,
    )
    image, targets = ds[0]
    assert image.shape == (3, 80, 100)
    assert targets["instance_valid"].sum().item() == pytest.approx(2.0)
    assert targets["instance_masks"].shape == (4, 80, 100)
    assert "legend_patches" in targets
    assert targets["legend_patches"].shape[0] == 1
    assert targets["legend_ids"].tolist() == [1]

    # The crossing pixel belongs to both independent instance masks, even
    # though the legacy single-channel instance_ids can store only one id.
    assert targets["instance_masks"][0, 40, 50] > 0.5
    assert targets["instance_masks"][1, 40, 50] > 0.5
    assert targets["curve_ids"][:2].tolist() == [1, 2]

    inst_targets = targets_to_instance_list(
        {k: v.unsqueeze(0) for k, v in targets.items() if k not in {"legend_patches", "legend_ids"}},
        torch.device("cpu"),
    )
    assert inst_targets[0]["masks"].shape[0] == 2
    assert inst_targets[0]["curve_ids"].tolist() == [1, 2]


def test_curve_collate_keeps_variable_legend_patches(tmp_path):
    _write_sample(tmp_path)
    ds = CurvePolylineDataset(str(tmp_path), img_size=(80, 100), augment=False, max_instances=4)
    batch = curve_collate_fn([ds[0], ds[0]])
    images, targets = batch
    assert images.shape == (2, 3, 80, 100)
    assert isinstance(targets["legend_patches"], list)
    assert len(targets["legend_patches"]) == 2
    assert isinstance(targets["legend_ids"], list)
    assert targets["legend_ids"][0].tolist() == [1]


def test_labelme_rectangle_legend_is_cropped_and_region_ignored(tmp_path):
    img = np.full((80, 100, 3), 255, dtype=np.uint8)
    cv2.line(img, (10, 40), (90, 40), (255, 0, 0), 3)
    cv2.rectangle(img, (70, 8), (92, 15), (255, 0, 0), -1)
    cv2.imwrite(str(tmp_path / "sample.png"), img)
    label = {
        "shapes": [
            {"label": "curve_id_1", "shape_type": "linestrip", "points": [[10, 40], [90, 40]]},
            {"label": "legend_id_1", "shape_type": "rectangle", "points": [[70, 8], [92, 15]], "group_id": 1},
            {"label": "legend_region", "shape_type": "rectangle", "points": [[66, 4], [96, 20]]},
        ]
    }
    (tmp_path / "sample.json").write_text(json.dumps(label), encoding="utf-8")

    ds = CurvePolylineDataset(str(tmp_path), img_size=(80, 100), augment=False, max_instances=4)
    _, targets = ds[0]

    assert targets["instance_valid"].sum().item() == pytest.approx(1.0)
    assert "legend_patches" in targets
    assert targets["legend_patches"].shape[0] == 1
    assert targets["legend_ids"].tolist() == [1]


def test_group_id_only_curve_and_rectangle_legend_ids_match_real_labels(tmp_path):
    img = np.full((80, 100, 3), 255, dtype=np.uint8)
    cv2.line(img, (10, 35), (90, 35), (0, 0, 255), 3)
    cv2.line(img, (10, 55), (90, 55), (255, 0, 0), 3)
    cv2.rectangle(img, (70, 6), (92, 14), (0, 0, 255), -1)
    cv2.rectangle(img, (70, 18), (92, 26), (255, 0, 0), -1)
    cv2.imwrite(str(tmp_path / "real_label_style.png"), img)
    label = {
        "shapes": [
            {"label": "curve_id", "shape_type": "linestrip", "points": [[10, 35], [90, 35]], "group_id": 3},
            {"label": "curve_id", "shape_type": "linestrip", "points": [[10, 55], [90, 55]], "group_id": 7},
            {"label": "legend_id", "shape_type": "rectangle", "points": [[70, 18], [92, 26]], "group_id": 7},
            {"label": "legend_id", "shape_type": "rectangle", "points": [[70, 6], [92, 14]], "group_id": 3},
        ]
    }
    (tmp_path / "real_label_style.json").write_text(json.dumps(label), encoding="utf-8")

    ds = CurvePolylineDataset(str(tmp_path), img_size=(80, 100), augment=False, max_instances=4)
    _, targets = ds[0]

    assert targets["curve_ids"][:2].tolist() == [3, 7]
    assert targets["legend_ids"].tolist() == [3, 7]
    assert targets["legend_patches"].shape[0] == 2

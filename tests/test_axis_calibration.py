import json
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from axis_calibration import calibration_from_yolo_json
from curve_coordinates import pixel_to_data_points


def test_yolo_tick_detections_build_affine_calibration(tmp_path):
    payload = {
        "detections": [
            {"label": "x_tick", "bbox": [10, 90, 20, 100], "value": 100},
            {"label": "x_tick", "bbox": [110, 90, 120, 100], "value": 200},
            {"label": "y_tick", "bbox": [0, 80, 8, 88], "value": 0},
            {"label": "y_tick", "bbox": [0, 20, 8, 28], "value": 1},
        ]
    }
    path = tmp_path / "ticks.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    calibration = calibration_from_yolo_json(path)

    pts = np.array([[15, 84], [115, 24]], dtype=np.float32)
    data = pixel_to_data_points(pts, calibration)
    assert data is not None
    assert data[0, 0] == pytest.approx(100.0, abs=1e-3)
    assert data[1, 0] == pytest.approx(200.0, abs=1e-3)
    assert data[0, 1] == pytest.approx(0.0, abs=1e-3)
    assert data[1, 1] == pytest.approx(1.0, abs=1e-3)


def test_yolo_tick_parser_can_infer_axes_from_layout(tmp_path):
    payload = [
        {"label": "100", "bbox": [10, 90, 20, 100]},
        {"label": "200", "bbox": [110, 90, 120, 100]},
        {"label": "0.0", "bbox": [0, 80, 8, 88]},
        {"label": "1.0", "bbox": [0, 20, 8, 28]},
    ]
    path = tmp_path / "layout_ticks.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    calibration = calibration_from_yolo_json(path)
    assert "x_pixel_to_data" in calibration
    assert "y_pixel_to_data" in calibration


def test_labelme_mark_text_shapes_pair_to_tick_values(tmp_path):
    payload = {
        "shapes": [
            {"label": "x mark", "shape_type": "point", "points": [[10, 90]]},
            {"label": "x text", "shape_type": "rectangle", "points": [[0, 94], [20, 108]], "text": "100"},
            {"label": "x mark", "shape_type": "point", "points": [[110, 90]]},
            {"label": "x text", "shape_type": "rectangle", "points": [[100, 94], [124, 108]], "description": "200"},
            {"label": "y mark", "shape_type": "point", "points": [[12, 80]]},
            {"label": "y text", "shape_type": "rectangle", "points": [[0, 74], [10, 88]], "text": "0"},
            {"label": "y mark", "shape_type": "point", "points": [[12, 20]]},
            {"label": "y text", "shape_type": "rectangle", "points": [[0, 14], [10, 28]], "text": "1"},
        ]
    }
    path = tmp_path / "mark_text.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    calibration = calibration_from_yolo_json(path)

    pts = np.array([[10, 80], [110, 20]], dtype=np.float32)
    data = pixel_to_data_points(pts, calibration)
    assert data is not None
    assert data[0, 0] == pytest.approx(100.0, abs=1e-3)
    assert data[1, 0] == pytest.approx(200.0, abs=1e-3)
    assert data[0, 1] == pytest.approx(0.0, abs=1e-3)
    assert data[1, 1] == pytest.approx(1.0, abs=1e-3)

    # The fitted pixel refs should be the mark points, not text-box centres.
    assert calibration["x_tick_refs"][0][0] == pytest.approx(10.0, abs=1e-3)
    assert calibration["y_tick_refs"][0][0] == pytest.approx(80.0, abs=1e-3)

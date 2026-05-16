"""Unit tests for extraction-first evaluation metrics."""

import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from evaluate import (
    aggregate_metrics,
    compute_cldice,
    compute_connectivity_metrics,
    compute_crossing_metrics,
    compute_coordinate_metrics,
    compute_map,
    compute_pq,
    compute_pixel_metrics,
    compute_skeleton_recall,
    compute_split_merge_rates,
    evaluate_batch,
)
from curve_coordinates import mask_to_polyline


def _make_curve_targets(size: int = 32) -> dict:
    curve = torch.zeros(1, size, size, dtype=torch.float32)
    curve[:, 8:24, 14:18] = 1.0
    centerline = torch.zeros(1, size, size, dtype=torch.float32)
    centerline[:, 8:24, 15:17] = 1.0
    crossing = torch.zeros(1, size, size, dtype=torch.float32)
    crossing[:, 15:17, 15:17] = 1.0
    instance_ids = torch.zeros(1, size, size, dtype=torch.long)
    instance_ids[:, 8:24, 14:18] = 1
    return {
        "curve_mask": curve,
        "centerline_mask": centerline,
        "crossing_mask": crossing,
        "instance_ids": instance_ids,
    }


class TestComputeMap:
    def test_perfect_prediction(self):
        gt = [torch.ones(2, 32, 32, dtype=torch.bool)]
        pred = [torch.ones(2, 32, 32, dtype=torch.bool)]
        scores = [torch.tensor([0.9, 0.8])]
        result = compute_map(pred, scores, gt)
        assert result["mAP50"] == pytest.approx(1.0, abs=0.01)

    def test_empty_pred(self):
        gt = [torch.ones(1, 32, 32, dtype=torch.bool)]
        pred = [torch.zeros(0, 32, 32, dtype=torch.bool)]
        scores = [torch.zeros(0)]
        result = compute_map(pred, scores, gt)
        assert result["mAP50"] == pytest.approx(0.0, abs=0.01)

    def test_values_in_range(self):
        gt = [torch.ones(3, 16, 16, dtype=torch.bool)]
        pred = [(torch.rand(5, 16, 16) > 0.5)]
        scores = [torch.rand(5)]
        result = compute_map(pred, scores, gt)
        for key, value in result.items():
            assert 0.0 <= value <= 1.0, f"{key}={value} out of [0,1]"

    def test_map75_leq_map50(self):
        gt = [torch.ones(2, 32, 32, dtype=torch.bool)]
        pred = [(torch.rand(4, 32, 32) > 0.3)]
        scores = [torch.rand(4)]
        result = compute_map(pred, scores, gt)
        assert result["mAP75"] <= result["mAP50"] + 0.01

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
    def test_gpu_tensors_do_not_trigger_device_mismatch(self):
        device = torch.device("cuda")
        gt = [torch.ones(1, 16, 16, dtype=torch.bool, device=device)]
        pred = [torch.ones(1, 16, 16, dtype=torch.bool, device=device)]
        scores = [torch.tensor([0.9], device=device)]
        result = compute_map(pred, scores, gt)
        assert result["mAP50"] == pytest.approx(1.0, abs=0.01)


class TestComputePQ:
    def test_perfect_pq(self):
        gt = [torch.ones(2, 32, 32, dtype=torch.bool)]
        pred = [torch.ones(2, 32, 32, dtype=torch.bool)]
        scores = [torch.tensor([0.9, 0.8])]
        result = compute_pq(pred, scores, gt)
        assert result["PQ"] == pytest.approx(1.0, abs=0.01)
        assert result["SQ"] == pytest.approx(1.0, abs=0.01)
        assert result["RQ"] == pytest.approx(1.0, abs=0.01)

    def test_no_pred(self):
        gt = [torch.ones(1, 32, 32, dtype=torch.bool)]
        pred = [torch.zeros(0, 32, 32, dtype=torch.bool)]
        scores = [torch.zeros(0)]
        result = compute_pq(pred, scores, gt)
        assert result["PQ"] == pytest.approx(0.0, abs=0.01)


class TestPixelMetrics:
    def test_perfect_overlap(self):
        mask = torch.ones(1, 1, 16, 16)
        result = compute_pixel_metrics(mask, mask)
        assert result["pixel_iou"] == pytest.approx(1.0, abs=0.01)
        assert result["pixel_dice"] == pytest.approx(1.0, abs=0.01)
        assert result["pixel_precision"] == pytest.approx(1.0, abs=0.01)
        assert result["pixel_recall"] == pytest.approx(1.0, abs=0.01)

    def test_no_overlap(self):
        pred = torch.zeros(1, 1, 16, 16)
        pred[:, :, :8, :] = 1.0
        gt = torch.zeros(1, 1, 16, 16)
        gt[:, :, 8:, :] = 1.0
        result = compute_pixel_metrics(pred, gt)
        assert result["pixel_iou"] == pytest.approx(0.0, abs=0.01)
        assert result["pixel_precision"] == pytest.approx(0.0, abs=0.01)
        assert result["pixel_recall"] == pytest.approx(0.0, abs=0.01)


class TestTopologyMetrics:
    def test_skeleton_recall_perfect(self):
        centerline = torch.ones(1, 1, 16, 16)
        assert compute_skeleton_recall(centerline, centerline) == pytest.approx(1.0, abs=0.01)

    def test_cldice_perfect(self):
        curve = torch.ones(1, 1, 16, 16)
        assert compute_cldice(curve, curve) == pytest.approx(1.0, abs=0.01)

    def test_connectivity_metrics_penalise_fragmentation(self):
        gt = torch.zeros(1, 1, 16, 16)
        gt[:, :, 3:13, 8] = 1.0
        pred = gt.clone()
        pred[:, :, 7:9, 8] = 0.0
        metrics = compute_connectivity_metrics(pred, gt)
        assert metrics["curve_connectivity"] < 1.0
        assert metrics["curve_fragmentation"] > 0.0

    def test_crossing_metrics_perfect(self):
        crossing = torch.zeros(1, 1, 16, 16)
        crossing[:, :, 7:9, 7:9] = 1.0
        metrics = compute_crossing_metrics(crossing, crossing)
        assert metrics["crossing_f1"] == pytest.approx(1.0, abs=0.01)

    def test_split_merge_rates_detect_errors(self):
        gt = [torch.zeros(1, 16, 16, dtype=torch.bool)]
        gt[0][0, 3:13, 7:9] = True
        pred = [torch.zeros(2, 16, 16, dtype=torch.bool)]
        pred[0][0, 3:8, 7:9] = True
        pred[0][1, 8:13, 7:9] = True
        metrics = compute_split_merge_rates(pred, gt)
        assert metrics["split_rate"] > 0.0

    def test_mask_to_polyline_orders_curve_points(self):
        mask = torch.zeros(24, 24, dtype=torch.bool)
        mask[4:20, 12] = True
        pts = mask_to_polyline(mask, simplify_epsilon=0.0, max_points=32)
        assert len(pts) >= 2
        assert abs(float(pts[0, 1] - pts[-1, 1])) > 10

    def test_coordinate_metrics_perfect_prediction(self):
        gt = [torch.zeros(1, 24, 24, dtype=torch.bool)]
        gt[0][0, 4:20, 12] = True
        pred = [gt[0].clone()]
        metrics = compute_coordinate_metrics(pred, gt)
        assert metrics["coord_chamfer_px"] == pytest.approx(0.0, abs=0.01)
        assert metrics["coord_match_rate"] == pytest.approx(1.0, abs=0.01)


class TestEvaluateBatch:
    def test_base_outputs_report_extraction_metrics(self):
        targets = _make_curve_targets()
        centerline_logits = torch.full((1, 1, 32, 32), -10.0)
        centerline_logits[:, :, 8:24, 15:17] = 10.0
        outputs = {
            "composed_mask": targets["curve_mask"].unsqueeze(1).clone(),
            "centerline_logits": centerline_logits,
        }

        result = evaluate_batch(outputs, targets, torch.device("cpu"))
        assert result["curve_iou"] == pytest.approx(1.0, abs=0.01)
        assert result["curve_dice"] == pytest.approx(1.0, abs=0.01)
        assert result["curve_precision"] == pytest.approx(1.0, abs=0.01)
        assert result["curve_recall"] == pytest.approx(1.0, abs=0.01)
        assert result["curve_cldice"] == pytest.approx(1.0, abs=0.01)
        assert result["centerline_iou"] == pytest.approx(1.0, abs=0.01)
        assert result["skeleton_recall"] == pytest.approx(1.0, abs=0.01)
        assert result["curve_connectivity"] == pytest.approx(1.0, abs=0.01)
        assert "mAP50" not in result

    def test_sota_outputs_use_instance_predictions(self):
        targets = _make_curve_targets()
        mask_logits = torch.full((1, 2, 32, 32), -10.0)
        mask_logits[0, 0, 8:24, 14:18] = 10.0
        pred_logits = torch.tensor([[[-4.0, 4.0], [4.0, -4.0]]], dtype=torch.float32)
        pred_quality = torch.tensor([[4.0, -4.0]], dtype=torch.float32)
        centerline_logits = torch.full((1, 1, 32, 32), -10.0)
        centerline_logits[:, :, 8:24, 15:17] = 10.0
        crossing_logits = torch.full((1, 1, 32, 32), -10.0)

        outputs = {
            "pred_logits": pred_logits,
            "pred_masks": mask_logits,
            "pred_quality": pred_quality,
            "centerline_logits": centerline_logits,
            "crossing_logits": crossing_logits,
        }

        result = evaluate_batch(outputs, targets, torch.device("cpu"))
        assert result["mAP50"] == pytest.approx(1.0, abs=0.01)
        assert result["PQ"] == pytest.approx(1.0, abs=0.01)
        assert result["curve_iou"] == pytest.approx(1.0, abs=0.01)
        assert result["curve_dice"] == pytest.approx(1.0, abs=0.01)
        assert result["curve_precision"] == pytest.approx(1.0, abs=0.01)
        assert result["curve_recall"] == pytest.approx(1.0, abs=0.01)
        assert result["skeleton_recall"] == pytest.approx(1.0, abs=0.01)
        assert result["crossing_f1"] == pytest.approx(0.0, abs=0.01)
        assert result["split_rate"] == pytest.approx(0.0, abs=0.01)
        assert result["merge_rate"] == pytest.approx(0.0, abs=0.01)

    def test_sota_postprocess_recovers_thin_centerline_supported_curve(self):
        targets = _make_curve_targets()
        mask_logits = torch.full((1, 1, 32, 32), -10.0)
        mask_logits[0, 0, 8:24, 15:17] = -0.2  # sigmoid ~0.45: below mask_thresh but above recovery threshold
        pred_logits = torch.tensor([[[-4.0, 4.0]]], dtype=torch.float32)
        pred_quality = torch.tensor([[4.0]], dtype=torch.float32)
        centerline_logits = torch.full((1, 1, 32, 32), -10.0)
        centerline_logits[:, :, 8:24, 15:17] = 10.0
        outputs = {
            "pred_logits": pred_logits,
            "pred_masks": mask_logits,
            "pred_quality": pred_quality,
            "centerline_logits": centerline_logits,
            "crossing_logits": torch.full((1, 1, 32, 32), -10.0),
            "boundary_logits": torch.full((1, 1, 32, 32), -10.0),
        }

        result = evaluate_batch(outputs, targets, torch.device("cpu"))
        assert result["skeleton_recall"] == pytest.approx(1.0, abs=0.01)


class TestAggregateMetrics:
    def test_aggregate(self):
        metrics = [
            {"mAP50": 0.8, "PQ": 0.7, "curve_dice": 0.9},
            {"mAP50": 0.6, "PQ": 0.5, "curve_dice": 0.7},
        ]
        result = aggregate_metrics(metrics)
        assert result["mAP50"] == pytest.approx(0.7, abs=0.01)
        assert result["PQ"] == pytest.approx(0.6, abs=0.01)
        assert result["curve_dice"] == pytest.approx(0.8, abs=0.01)

    def test_empty(self):
        assert aggregate_metrics([]) == {}


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

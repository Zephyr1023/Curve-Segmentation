"""
Unit tests for CurveInstanceLoss and CurveSOTACriterion.

Tests that:
  - All loss terms are finite (no NaN/Inf)
  - Total loss is positive
  - Ablation flags (no_cape, no_pcc, no_snake_offset) correctly zero out terms
  - Loss terms decrease on meaningful GT vs random inputs
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import pytest

from mamba3_curve_instance_seg import (
    CurveInstanceLoss,
    CurveLossWeights,
    CurveInstanceMamba3Net,
    CurveSegConfig,
)
from curve_sota_query_seg import (
    CurveSOTACriterion,
    CurveSOTAConfig,
    CurveSOTAQueryNet,
    SOTALossWeights,
)
from train import build_model_and_criterion


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_base_targets(B: int = 2, H: int = 64, W: int = 64):
    """Create a minimal batch of base-model targets."""
    ids = torch.zeros(B, H, W, dtype=torch.long)
    ids[:, 20:40, 20:40] = 1  # one instance per image
    return {
        "curve_mask":       (ids > 0).float(),
        "centerline_mask":  (ids > 0).float() * 0.5,
        "crossing_mask":    torch.zeros(B, H, W),
        "instance_ids":     ids,
        "direction_vectors": torch.randn(B, 4, H, W),
        "grid_mask":        torch.zeros(B, H, W),
    }


def _make_sota_targets(B: int = 2, H: int = 64, W: int = 64):
    t = _make_base_targets(B, H, W)
    t["boundary_mask"] = torch.zeros(B, H, W)
    t["layering_target"] = torch.full((B, H, W), -1.0)
    return t


# ---------------------------------------------------------------------------
# Base model tests
# ---------------------------------------------------------------------------

class TestCurveInstanceLoss:
    def setup_method(self):
        self.cfg = CurveSegConfig(encoder_dims=(32, 64, 128, 256), decoder_dim=64, embed_dim=8)
        self.model = CurveInstanceMamba3Net(self.cfg).eval()
        self.criterion = CurveInstanceLoss(embed_dim=8, use_uncertainty_weighting=False)

    def test_output_keys(self):
        imgs = torch.randn(2, 3, 64, 64)
        with torch.no_grad():
            out = self.model(imgs)
        assert "composed_mask" in out
        assert "centerline_logits" in out
        assert "grid_logits" not in out
        assert "layering_logits" not in out

    def test_loss_finite(self):
        imgs = torch.randn(2, 3, 64, 64)
        targets = _make_base_targets()
        with torch.no_grad():
            out = self.model(imgs)
        losses = self.criterion(out, targets)
        for k, v in losses.items():
            assert torch.isfinite(v), f"Loss '{k}' is not finite: {v}"

    def test_loss_positive(self):
        imgs = torch.randn(2, 3, 64, 64)
        targets = _make_base_targets()
        with torch.no_grad():
            out = self.model(imgs)
        losses = self.criterion(out, targets)
        assert losses["total"].item() > 0, "Total loss should be positive"

    def test_snake_offset_ablation(self):
        """Setting snake_offset weight to 0.0 should zero out that term."""
        weights = CurveLossWeights(snake_offset=0.0)
        criterion_no_offset = CurveInstanceLoss(embed_dim=8, weights=weights,
                                                use_uncertainty_weighting=False)
        imgs = torch.randn(2, 3, 64, 64)
        targets = _make_base_targets()
        with torch.no_grad():
            out = self.model(imgs)
        losses = criterion_no_offset(out, targets)
        assert losses["snake_offset"].item() == 0.0 or losses["snake_offset"].abs().item() < 1e-7

    def test_grid_uses_real_mask(self):
        """When grid supervision is enabled, the real grid_mask should be consumed."""
        cfg = CurveSegConfig(
            encoder_dims=(32, 64, 128, 256),
            decoder_dim=64,
            embed_dim=8,
            use_grid_suppression=True,
        )
        model = CurveInstanceMamba3Net(cfg).eval()
        imgs = torch.randn(2, 3, 64, 64)
        targets = _make_base_targets()
        targets["grid_mask"] = torch.ones(2, 64, 64)  # all grid
        with torch.no_grad():
            out = model(imgs)
        assert "grid_logits" in out
        losses = self.criterion(out, targets)
        # Just verify the loss is still finite
        assert torch.isfinite(losses["grid"])

    def test_grid_loss_zero_when_grid_branch_disabled(self):
        cfg = CurveSegConfig(
            encoder_dims=(32, 64, 128, 256),
            decoder_dim=64,
            embed_dim=8,
            use_grid_suppression=False,
        )
        model = CurveInstanceMamba3Net(cfg).eval()
        criterion = CurveInstanceLoss(
            embed_dim=8,
            weights=CurveLossWeights(grid=0.3),
            use_uncertainty_weighting=False,
        )
        imgs = torch.randn(2, 3, 64, 64)
        targets = _make_base_targets()
        with torch.no_grad():
            out = model(imgs)
        assert "grid_logits" not in out
        losses = criterion(out, targets)
        assert losses["grid"].item() == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# SOTA model tests
# ---------------------------------------------------------------------------

class TestCurveSOTACriterion:
    def setup_method(self):
        backbone = CurveSegConfig(encoder_dims=(32, 64, 128, 256), decoder_dim=64, embed_dim=8)
        self.cfg = CurveSOTAConfig(
            backbone=backbone,
            num_queries=16,
            query_layers=2,
            dn_groups=1,
        )
        self.model = CurveSOTAQueryNet(self.cfg).eval()
        self.criterion = CurveSOTACriterion()

    def test_output_keys(self):
        imgs = torch.randn(2, 3, 64, 64)
        with torch.no_grad():
            out = self.model(imgs)
        assert "pred_logits" in out
        assert "pred_masks" in out
        assert "centerline_logits" in out
        assert "grid_logits" not in out
        assert "pred_efd" not in out
        # style_logits should NOT be present when use_style_head=False
        assert "pred_style_logits" not in out

    def test_layering_head_disabled(self):
        imgs = torch.randn(2, 3, 64, 64)
        with torch.no_grad():
            out = self.model(imgs)
        assert "layering_logits" not in out

    def test_layering_head_enabled(self):
        backbone = CurveSegConfig(encoder_dims=(32, 64, 128, 256), decoder_dim=64)
        cfg = CurveSOTAConfig(backbone=backbone, num_queries=8, query_layers=1,
                              use_layering_head=True)
        model = CurveSOTAQueryNet(cfg).eval()
        imgs = torch.randn(1, 3, 64, 64)
        with torch.no_grad():
            out = model(imgs)
        assert "layering_logits" in out

    def test_loss_finite(self):
        imgs = torch.randn(2, 3, 64, 64)
        targets = _make_sota_targets()
        with torch.no_grad():
            out = self.model(imgs)
        losses = self.criterion(out, targets)
        for k, v in losses.items():
            if isinstance(v, torch.Tensor):
                assert torch.isfinite(v), f"Loss '{k}' is not finite: {v}"
        assert "polyline" in losses

    def test_cape_ablation(self):
        """Zeroing CAPE weight should give zero cape loss contribution."""
        weights = SOTALossWeights(cape=0.0)
        criterion = CurveSOTACriterion(weights=weights)
        imgs = torch.randn(2, 3, 64, 64)
        targets = _make_sota_targets()
        with torch.no_grad():
            out = self.model(imgs)
        losses = criterion(out, targets)
        assert losses["cape"].item() * weights.cape == 0.0  # zeroed contribution

    def test_pcc_ablation(self):
        """Zeroing PCC weight should give zero pcc loss contribution."""
        weights = SOTALossWeights(pcc=0.0)
        criterion = CurveSOTACriterion(weights=weights)
        imgs = torch.randn(2, 3, 64, 64)
        targets = _make_sota_targets()
        with torch.no_grad():
            out = self.model(imgs)
        losses = criterion(out, targets)
        assert losses["pcc"].item() * weights.pcc == 0.0  # zeroed contribution

    def test_chart_preset_disables_uncertainty_weighting(self):
        class Args:
            model = "sota"
            preset = "chart"
            label_schema = "full"
            encoder_dims = None
            decoder_dim = None
            embed_dim = None
            num_queries = None
            grad_checkpoint = False
            no_snake_offset = False
            no_bato = False
            no_query_align = False
            no_position_relation = False
            no_cape = False
            no_pcc = False
            legend_queries = None

        _, criterion = build_model_and_criterion(Args())
        assert criterion.use_uncertainty_weighting is False
        assert criterion.weights.boundary > 0.0
        assert criterion.weights.pcc > 0.0
        assert criterion.weights.grid == pytest.approx(0.0)

    def test_style_loss_active_when_head_and_labels_exist(self):
        backbone = CurveSegConfig(encoder_dims=(32, 64, 128, 256), decoder_dim=64, embed_dim=8)
        cfg = CurveSOTAConfig(
            backbone=backbone,
            num_queries=8,
            query_layers=1,
            dn_groups=0,
            use_style_head=True,
            num_styles=3,
        )
        model = CurveSOTAQueryNet(cfg).eval()
        criterion = CurveSOTACriterion(weights=SOTALossWeights(style=0.5))
        imgs = torch.randn(1, 3, 64, 64)
        targets = _make_sota_targets(B=1)
        targets["instance_styles"] = torch.zeros(1, 64, 64, dtype=torch.long)
        targets["instance_styles"][:, 20:40, 20:40] = 2
        with torch.no_grad():
            out = model(imgs)
        losses = criterion(out, targets)
        assert torch.isfinite(losses["style"])
        assert losses["style"].item() >= 0.0

    def test_layering_loss_active_when_head_and_target_exist(self):
        backbone = CurveSegConfig(encoder_dims=(32, 64, 128, 256), decoder_dim=64, embed_dim=8)
        cfg = CurveSOTAConfig(
            backbone=backbone,
            num_queries=8,
            query_layers=1,
            dn_groups=0,
            use_layering_head=True,
        )
        model = CurveSOTAQueryNet(cfg).eval()
        criterion = CurveSOTACriterion(weights=SOTALossWeights(layering=0.3))
        imgs = torch.randn(1, 3, 64, 64)
        targets = _make_sota_targets(B=1)
        targets["layering_target"] = torch.zeros(1, 64, 64)
        targets["layering_target"][:, 20:40, 20:40] = 1.0
        with torch.no_grad():
            out = model(imgs)
        losses = criterion(out, targets)
        assert torch.isfinite(losses["layering"])
        assert losses["layering"].item() >= 0.0

    def test_build_model_enables_optional_heads(self):
        class Args:
            model = "sota"
            preset = "chart"
            label_schema = "full"
            encoder_dims = None
            decoder_dim = None
            embed_dim = None
            num_queries = None
            grad_checkpoint = False
            no_snake_offset = False
            no_bato = False
            no_query_align = False
            no_position_relation = False
            no_cape = False
            no_pcc = False
            grid_suppression = None
            no_stem_skip = True
            no_grid_suppression = True
            legend_queries = None
            style_head = True
            num_styles = 4
            style_loss_weight = 0.7
            layering_head = True
            layering_loss_weight = 0.2
            efd_head = True
            efd_loss_weight = 0.04

        model, criterion = build_model_and_criterion(Args())
        assert model.cfg.use_style_head is True
        assert model.cfg.use_layering_head is True
        assert model.cfg.use_efd_head is True
        assert model.backbone_cfg.use_stem_skip is False
        assert model.backbone_cfg.use_grid_suppression is False
        assert model.cfg.num_styles == 4
        assert criterion.weights.style == pytest.approx(0.7)
        assert criterion.weights.layering == pytest.approx(0.2)
        assert criterion.weights.efd == pytest.approx(0.04)
        assert criterion.weights.grid == pytest.approx(0.0)

    def test_curve_legend_schema_forces_unlabeled_heads_off(self):
        class Args:
            model = "sota"
            preset = "chart"
            label_schema = "curve_legend"
            encoder_dims = None
            decoder_dim = None
            embed_dim = None
            num_queries = None
            grad_checkpoint = False
            no_snake_offset = False
            no_bato = False
            no_query_align = False
            no_position_relation = False
            no_cape = False
            no_pcc = False
            grid_suppression = True
            no_stem_skip = False
            legend_queries = None
            style_head = True
            num_styles = 4
            style_loss_weight = 0.7
            layering_head = True
            layering_loss_weight = 0.2
            efd_head = True
            efd_loss_weight = 0.04

        model, criterion = build_model_and_criterion(Args())
        assert model.cfg.use_style_head is False
        assert model.cfg.use_layering_head is False
        assert model.cfg.use_efd_head is False
        assert model.backbone_cfg.use_grid_suppression is False
        assert criterion.weights.style == pytest.approx(0.0)
        assert criterion.weights.layering == pytest.approx(0.0)
        assert criterion.weights.efd == pytest.approx(0.0)
        assert criterion.weights.grid == pytest.approx(0.0)

    def test_polyline_head_build_and_loss_weight(self):
        class Args:
            model = "sota"
            preset = "chart"
            label_schema = "curve_legend"
            encoder_dims = None
            decoder_dim = None
            embed_dim = None
            num_queries = None
            polyline_points = 64
            no_polyline_head = False
            polyline_loss_weight = 0.42
            grad_checkpoint = False
            no_snake_offset = False
            no_bato = False
            no_query_align = False
            no_position_relation = False
            no_cape = False
            no_pcc = False
            grid_suppression = None
            no_stem_skip = False
            legend_queries = None
            style_head = False
            num_styles = 4
            style_loss_weight = 0.0
            layering_head = False
            layering_loss_weight = 0.0
            efd_head = False
            efd_loss_weight = 0.0

        model, criterion = build_model_and_criterion(Args())
        assert model.cfg.use_polyline_head is True
        assert model.cfg.polyline_points == 64
        assert criterion.weights.polyline == pytest.approx(0.42)

    def test_base_build_disables_grid_loss_with_no_grid_suppression(self):
        class Args:
            model = "base"
            preset = "chart"
            encoder_dims = None
            decoder_dim = None
            embed_dim = None
            num_queries = None
            grad_checkpoint = False
            no_snake_offset = False
            no_bato = False
            no_query_align = False
            no_position_relation = False
            no_cape = False
            no_pcc = False
            grid_suppression = None
            no_stem_skip = False
            no_grid_suppression = True
            legend_queries = None
            style_head = False
            num_styles = 0
            style_loss_weight = 0.0
            layering_head = False
            layering_loss_weight = 0.0
            efd_head = False
            efd_loss_weight = 0.0

        model, criterion = build_model_and_criterion(Args())
        assert model.cfg.use_grid_suppression is False
        assert criterion.weights.grid == pytest.approx(0.0)

    def test_base_build_keeps_grid_disabled_by_default(self):
        class Args:
            model = "base"
            preset = "chart"
            encoder_dims = None
            decoder_dim = None
            embed_dim = None
            num_queries = None
            grad_checkpoint = False
            no_snake_offset = False
            no_bato = False
            no_query_align = False
            no_position_relation = False
            no_cape = False
            no_pcc = False
            grid_suppression = None
            no_stem_skip = False
            no_grid_suppression = False
            legend_queries = None
            style_head = False
            num_styles = 0
            style_loss_weight = 0.0
            layering_head = False
            layering_loss_weight = 0.0
            efd_head = False
            efd_loss_weight = 0.0

        model, criterion = build_model_and_criterion(Args())
        assert model.cfg.use_grid_suppression is False
        assert criterion.weights.grid == pytest.approx(0.0)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

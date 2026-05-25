"""
PolyStrokeGraph-Net v2: trajectory-first curve extraction.

Key upgrades over the v1 code:
  1) Stroke-preserving local encoder is kept, while universal/EUPE-style context
     is optional and only acts as a global context adapter.
  2) Curve decoder uses multi-scale curve-deformable sampling along tangent and
     normal directions instead of a single grid_sample point.
  3) Visibility is modeled as a 1D stroke-state sequence, separating continuous
     geometry from visible strokes for dashed, broken, and occluded curves.
  4) Junction head predicts crossing points, pair relations, and curve
     membership at junctions, matching the trajectory extraction objective.
  5) Losses are trajectory-first: geometry and ordered coordinates dominate;
     rendered masks and dense centerline heads are auxiliary consistency terms.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn

try:
    from scipy.optimize import linear_sum_assignment as _scipy_lsa
except Exception:  # pragma: no cover
    _scipy_lsa = None

from polystrokegraph_targets_v2 import enrich_targets_for_polystrokegraph_v2
from polystrokegraph_targets import monotonic_mode_labels, polyline_tangents


# ---------------------------------------------------------------------------
# Configs
# ---------------------------------------------------------------------------


@dataclass
class PolyStrokeGraphV2Config:
    in_channels: int = 3
    use_hsv_features: bool = True
    use_gradient_features: bool = True
    encoder_dims: Tuple[int, int, int, int] = (48, 96, 160, 256)
    decoder_dim: int = 128

    # Optional universal context.  Default is disabled to keep the code runnable
    # without external pretrained weights.  Set context_encoder="hf" and provide
    # context_model_name when you have EUPE / universal encoder weights locally.
    context_encoder: str = "none"  # "none" | "hf"
    context_model_name: str = ""
    context_freeze: bool = True
    context_dim: int = 768

    num_queries: int = 32
    num_points: int = 128
    decoder_layers: int = 4
    decoder_heads: int = 4
    point_ff_mult: int = 4
    sample_offsets: Tuple[Tuple[float, float], ...] = (
        (0.0, 0.0),
        (0.018, 0.0),
        (-0.018, 0.0),
        (0.0, 0.018),
        (0.0, -0.018),
    )  # (tangent_offset, normal_offset) in normalized image coords

    num_styles: int = 5
    num_relation_classes: int = 4  # 0 none, 1 cross, 2 overlap/reserved, 3 near-parallel/reserved
    num_stroke_states: int = 4     # 0 visible, 1 gap, 2 occluded, 3 uncertain/ignore
    max_junctions: int = 32

    render_size: int = 128
    render_sigma_px: float = 1.6
    render_query_chunk: int = 4
    render_segment_chunk: int = 24
    output_full_masks: bool = True
    mask_logit_bias: float = -2.0
    dropout: float = 0.05

    # Centerline-guided conditional queries.  The previous query initializer
    # had to discover curve instances from scratch, which made the decoder
    # unstable on small chart datasets.  These priors follow the spirit of
    # conditional / deformable DETR variants: dense centerline evidence proposes
    # where queries should look, while query-specific vertical bands keep the
    # proposals diverse across stacked spectra.
    centerline_query_bias: float = 2.5
    query_band_prior_weight: float = 0.75
    query_band_sigma: float = 0.18
    detach_centerline_query: bool = True
    xy_refine_scale: float = 0.10
    point_fourier_scale: float = 0.50
    instance_sep_margin: float = 0.018
    centerline_snap_strength: float = 0.0
    centerline_snap_radius: float = 0.018
    centerline_snap_grid: int = 7
    centerline_snap_iters: int = 1
    centerline_snap_detach: bool = True
    centerline_snap_min_prob: float = 0.02
    centerline_graph_refine_iters: int = 0
    centerline_graph_refine_radius: float = 0.020
    centerline_graph_refine_grid: int = 7
    centerline_graph_refine_step: float = 0.020
    centerline_graph_refine_strength: float = 1.0
    centerline_graph_refine_detach: bool = True
    centerline_chamfer_refine_iters: int = 0
    centerline_chamfer_refine_radius: float = 0.030
    centerline_chamfer_refine_grid: int = 9
    centerline_chamfer_refine_step: float = 0.012
    centerline_chamfer_refine_strength: float = 1.0
    centerline_chamfer_refine_endpoint_boost: float = 0.75
    centerline_chamfer_refine_detach: bool = True
    endpoint_refine_iters: int = 0
    endpoint_refine_radius: float = 0.028
    endpoint_refine_grid: int = 7
    endpoint_refine_step: float = 0.010
    endpoint_refine_strength: float = 1.0
    endpoint_refine_spread: float = 0.080
    endpoint_refine_detach: bool = True
    enable_query_ownership: bool = False
    use_pdc_edge_adapter: bool = False
    pdc_edge_aux_only: bool = False
    pdc_edge_gate_init: float = -4.0
    deformable_traj_refine_layers: int = 0
    deformable_traj_refine_points: int = 4
    deformable_traj_refine_radius: float = 0.035
    deformable_traj_refine_step: float = 0.008
    deformable_traj_refine_strength: float = 1.0
    deformable_traj_refine_gate_init: float = -5.0
    deformable_traj_refine_min_gate: float = 0.0
    deformable_traj_refine_delta_init_std: float = 0.0
    ordered_traj_refine_layers: int = 0
    ordered_traj_refine_step: float = 0.018
    ordered_traj_refine_strength: float = 1.0
    ordered_traj_refine_gate_init: float = -2.0
    ordered_traj_refine_min_gate: float = 0.05
    ordered_traj_refine_delta_init_std: float = 0.0005
    ordered_traj_refine_endpoint_boost: float = 1.5
    ordered_traj_refine_local_window: int = 0
    dense_only: bool = False


@dataclass
class PolyStrokeLossWeightsV2:
    # Set matching / existence.
    cls: float = 1.0
    no_object: float = 0.35
    quality: float = 0.30
    count: float = 0.0
    score_rank: float = 0.0
    instance_sep: float = 0.0
    centerline_pull: float = 0.0
    query_coverage: float = 0.0
    endpoint_coverage: float = 0.0
    ownership: float = 0.0
    ownership_skeleton: float = 0.0
    mode: float = 0.20

    # Primary trajectory losses.
    geom: float = 10.0
    endpoint: float = 3.0
    endpoint_band: float = 0.0
    chamfer: float = 0.60
    tangent: float = 0.25
    uncertainty: float = 0.03
    smooth: float = 0.02

    # Visibility and vector-to-pixel consistency.
    visible: float = 1.20
    stroke_state: float = 0.25
    render_geo: float = 0.80
    render_visible: float = 0.25
    dense_centerline: float = 0.15
    dense_endpoint: float = 0.0
    line_edge: float = 0.0
    dense_curve: float = 0.0
    direction: float = 0.0
    dense_crossing: float = 0.05
    dense_legend: float = 0.0
    legend_suppress: float = 0.0

    # Junction / identity.  Kept lower than geometry to avoid destabilizing
    # early coordinate learning.
    junction_pair: float = 0.70
    junction_point: float = 0.45
    junction_membership: float = 0.35

    # Optional style label for synthetic data; zero unless provided.
    style: float = 0.0

    @classmethod
    def geometry_stage(cls) -> "PolyStrokeLossWeightsV2":
        w = cls()
        # Second-stage trajectory training.  This stage is intended to start
        # from a centerline checkpoint: keep dense centerline supervision as an
        # anchor, but make ordered polyline coordinates the dominant objective.
        w.cls = 1.20
        # Count and quality are calibration losses.  When they dominate early,
        # the model suppresses valid curves instead of improving geometry.
        w.no_object = 0.55
        w.quality = 0.25
        w.count = 0.60
        w.score_rank = 0.05
        w.instance_sep = 0.08
        w.centerline_pull = 0.35
        w.query_coverage = 0.20
        w.endpoint_coverage = 0.15
        w.geom = 15.0
        w.endpoint = 4.0
        w.chamfer = 1.00
        w.tangent = 0.10
        w.uncertainty = 0.0
        w.smooth = 0.01
        w.mode = 0.0
        w.visible = 0.0
        w.stroke_state = 0.0
        w.render_geo = 0.35
        w.render_visible = 0.0
        w.dense_centerline = 1.00
        w.dense_endpoint = 0.25
        w.dense_curve = 0.0
        w.direction = 0.15
        w.dense_crossing = 0.0
        w.junction_pair = 0.0
        w.junction_point = 0.0
        w.junction_membership = 0.0
        w.style = 0.0
        return w

    @classmethod
    def query_refine_stage(cls) -> "PolyStrokeLossWeightsV2":
        w = cls()
        # Low-disturbance query refinement.  The quick overfit run showed that
        # the decoder improves trajectory metrics in the first few epochs, then
        # drifts as render/count/ranking losses keep changing selected queries.
        # Keep existence losses only as weak stabilizers and let ordered
        # coordinates/endpoints dominate the stage.
        w.cls = 0.45
        w.no_object = 0.18
        w.quality = 0.02
        w.count = 0.05
        w.score_rank = 0.04
        w.instance_sep = 0.02
        w.centerline_pull = 0.80
        w.query_coverage = 0.35
        w.endpoint_coverage = 0.25
        w.mode = 0.0
        w.geom = 36.0
        w.endpoint = 12.0
        w.chamfer = 3.0
        w.tangent = 0.08
        w.uncertainty = 0.0
        w.smooth = 0.006
        w.visible = 0.0
        w.stroke_state = 0.0
        w.render_geo = 0.08
        w.render_visible = 0.0
        w.dense_centerline = 0.0
        w.dense_endpoint = 0.0
        w.dense_curve = 0.0
        w.direction = 0.0
        w.dense_crossing = 0.0
        w.junction_pair = 0.0
        w.junction_point = 0.0
        w.junction_membership = 0.0
        w.style = 0.0
        return w

    @classmethod
    def centerline_stage(cls) -> "PolyStrokeLossWeightsV2":
        w = cls()
        # Diagnostic stage: isolate the dense centerline target.  If this stage
        # cannot memorize a tiny split, the issue is data/target alignment or
        # centerline supervision rather than query matching.
        w.cls = 0.0
        w.quality = 0.0
        w.count = 0.0
        w.score_rank = 0.0
        w.instance_sep = 0.0
        w.centerline_pull = 0.0
        w.query_coverage = 0.0
        w.endpoint_coverage = 0.0
        w.mode = 0.0
        w.geom = 0.0
        w.endpoint = 0.0
        w.chamfer = 0.0
        w.tangent = 0.0
        w.uncertainty = 0.0
        w.smooth = 0.0
        w.visible = 0.0
        w.stroke_state = 0.0
        w.render_geo = 0.0
        w.render_visible = 0.0
        w.dense_centerline = 3.00
        w.dense_endpoint = 1.50
        w.dense_curve = 0.0
        w.direction = 0.25
        w.dense_crossing = 0.0
        w.junction_pair = 0.0
        w.junction_point = 0.0
        w.junction_membership = 0.0
        w.style = 0.0
        return w

    @classmethod
    def calibration_stage(cls) -> "PolyStrokeLossWeightsV2":
        w = cls()
        # Short, low-disturbance calibration after geometry is learned.  The
        # previous stronger setting improved count but suppressed good queries
        # after a few epochs, so keep count/ranking as light regularizers.
        w.cls = 1.00
        w.no_object = 0.80
        w.quality = 0.20
        w.count = 0.80
        w.score_rank = 0.25
        w.centerline_pull = 0.0
        w.query_coverage = 0.0
        w.endpoint_coverage = 0.0
        w.mode = 0.0
        w.instance_sep = 0.0
        w.geom = 0.0
        w.endpoint = 0.0
        w.chamfer = 0.0
        w.tangent = 0.0
        w.uncertainty = 0.0
        w.smooth = 0.0
        w.visible = 0.0
        w.stroke_state = 0.0
        w.render_geo = 0.0
        w.render_visible = 0.0
        w.dense_centerline = 0.0
        w.dense_endpoint = 0.0
        w.dense_curve = 0.0
        w.direction = 0.0
        w.dense_crossing = 0.0
        w.junction_pair = 0.0
        w.junction_point = 0.0
        w.junction_membership = 0.0
        w.style = 0.0
        return w

    @classmethod
    def visible_stage(cls) -> "PolyStrokeLossWeightsV2":
        w = cls()
        w.mode = 0.0
        w.junction_pair = 0.0
        w.junction_point = 0.0
        w.junction_membership = 0.0
        w.style = 0.0
        return w

    @classmethod
    def full_stage(cls) -> "PolyStrokeLossWeightsV2":
        return cls()


# ---------------------------------------------------------------------------
# Feature helpers
# ---------------------------------------------------------------------------


def _group_count(channels: int, max_groups: int = 8) -> int:
    groups = min(max_groups, channels)
    while channels % groups != 0 and groups > 1:
        groups -= 1
    return max(groups, 1)


class ConvGNAct(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3, stride: int = 1, padding: int = 1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size, stride=stride, padding=padding, bias=False),
            nn.GroupNorm(_group_count(out_ch), out_ch),
            nn.GELU(),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.block(x)


class ResidualConvBlock(nn.Module):
    def __init__(self, channels: int, dropout: float = 0.0):
        super().__init__()
        self.dw = nn.Conv2d(channels, channels, 5, padding=2, groups=channels, bias=False)
        self.pw1 = nn.Conv2d(channels, channels * 2, 1, bias=False)
        self.gn = nn.GroupNorm(_group_count(channels * 2), channels * 2)
        self.pw2 = nn.Conv2d(channels * 2, channels, 1, bias=False)
        self.drop = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()
        nn.init.zeros_(self.pw2.weight)

    def forward(self, x: Tensor) -> Tensor:
        y = self.dw(x)
        y = self.pw2(self.drop(F.gelu(self.gn(self.pw1(y)))))
        return x + y


def _rgb_to_hsv(rgb: Tensor, eps: float = 1e-6) -> Tensor:
    rgb = rgb.clamp(0.0, 1.0)
    r, g, b = rgb[:, 0:1], rgb[:, 1:2], rgb[:, 2:3]
    maxc, _ = rgb.max(dim=1, keepdim=True)
    minc, _ = rgb.min(dim=1, keepdim=True)
    delta = maxc - minc
    h = torch.zeros_like(maxc)
    is_r = (maxc == r) & (delta > eps)
    is_g = (maxc == g) & (delta > eps)
    is_b = (maxc == b) & (delta > eps)
    h = torch.where(is_r, ((g - b) / (delta + eps)) % 6.0, h)
    h = torch.where(is_g, ((b - r) / (delta + eps)) + 2.0, h)
    h = torch.where(is_b, ((r - g) / (delta + eps)) + 4.0, h)
    h = h / 6.0
    s = torch.where(maxc > eps, delta / (maxc + eps), torch.zeros_like(maxc))
    v = maxc
    return torch.cat([h, s, v], dim=1)


def _scharr_features(images: Tensor) -> Tensor:
    r, g, b = images[:, 0:1], images[:, 1:2], images[:, 2:3]
    gray = 0.2989 * r + 0.5870 * g + 0.1140 * b
    kx = torch.tensor([[-3.0, 0.0, 3.0], [-10.0, 0.0, 10.0], [-3.0, 0.0, 3.0]], dtype=images.dtype, device=images.device).view(1, 1, 3, 3)
    ky = torch.tensor([[-3.0, -10.0, -3.0], [0.0, 0.0, 0.0], [3.0, 10.0, 3.0]], dtype=images.dtype, device=images.device).view(1, 1, 3, 3)
    gx = F.conv2d(gray, kx, padding=1)
    gy = F.conv2d(gray, ky, padding=1)
    gm = torch.sqrt(gx.pow(2) + gy.pow(2) + 1e-6)
    return torch.cat([gx, gy, gm], dim=1)


class PixelDifferenceConv2d(nn.Conv2d):
    """Central-difference convolution inspired by PiDiNet/PDC.

    It learns normal 3x3 filters, then subtracts a weighted center response so
    the layer is sensitive to local pixel differences rather than raw color
    alone.  This is a compact fit for chart curves: it gives the encoder a
    trainable thin-line/edge prior without adding a separate heavy edge model.
    """

    def __init__(self, *args, theta: float = 0.7, **kwargs):
        super().__init__(*args, **kwargs)
        self.theta = float(theta)

    def forward(self, x: Tensor) -> Tensor:
        out = F.conv2d(
            x,
            self.weight,
            self.bias,
            self.stride,
            self.padding,
            self.dilation,
            self.groups,
        )
        if float(self.theta) == 0.0 or self.weight.shape[-2:] != (3, 3):
            return out
        kernel_sum = self.weight.sum(dim=(2, 3), keepdim=True)
        center = F.conv2d(
            x,
            kernel_sum,
            None,
            self.stride,
            0,
            self.dilation,
            self.groups,
        )
        return out - float(self.theta) * center


class PDCConvGNAct(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1, theta: float = 0.7):
        super().__init__()
        self.block = nn.Sequential(
            PixelDifferenceConv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False, theta=theta),
            nn.GroupNorm(_group_count(out_ch), out_ch),
            nn.GELU(),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.block(x)


class PDCResidualBlock(nn.Module):
    def __init__(self, channels: int, dropout: float = 0.0):
        super().__init__()
        self.pdc = PixelDifferenceConv2d(channels, channels, 3, padding=1, groups=channels, bias=False, theta=0.7)
        self.pw1 = nn.Conv2d(channels, channels * 2, 1, bias=False)
        self.gn = nn.GroupNorm(_group_count(channels * 2), channels * 2)
        self.pw2 = nn.Conv2d(channels * 2, channels, 1, bias=False)
        self.drop = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()
        nn.init.zeros_(self.pw2.weight)

    def forward(self, x: Tensor) -> Tensor:
        y = self.pdc(x)
        y = self.pw2(self.drop(F.gelu(self.gn(self.pw1(y)))))
        return x + y


class LineEdgeFeatureAdapter(nn.Module):
    """PiDiNet-lite branch for learnable line/edge evidence."""

    def __init__(self, out_channels: int, dropout: float = 0.0):
        super().__init__()
        in_ch = 9  # RGB + HSV + Scharr gx/gy/magnitude
        hidden = max(24, out_channels // 2)
        self.stem = PDCConvGNAct(in_ch, hidden, stride=2, theta=0.7)
        self.blocks = nn.Sequential(
            PDCResidualBlock(hidden, dropout),
            PDCResidualBlock(hidden, dropout),
        )
        self.proj = nn.Sequential(
            ConvGNAct(hidden, out_channels, 1, 1, 0),
            ResidualConvBlock(out_channels, dropout),
        )
        self.edge_logits = nn.Conv2d(hidden, 1, 1)
        nn.init.constant_(self.edge_logits.bias, -4.0)

    def forward(self, images: Tensor, return_feature: bool = True) -> Tuple[Optional[Tensor], Tensor]:
        x = torch.cat([images, _rgb_to_hsv(images), _scharr_features(images)], dim=1)
        h = self.blocks(self.stem(x))
        feat = self.proj(h) if bool(return_feature) else None
        return feat, self.edge_logits(h)


class OptionalHFContextAdapter(nn.Module):
    """Optional universal/EUPE-style context adapter.

    This module is deliberately optional.  If transformers or weights are not
    available, it becomes an identity-noop so the main stroke stream still runs.
    """

    def __init__(self, cfg: PolyStrokeGraphV2Config):
        super().__init__()
        self.available = False
        self.model = None
        self.proj = nn.Conv2d(cfg.context_dim, cfg.decoder_dim, 1, bias=False)
        self.cfg = cfg
        if cfg.context_encoder.lower() != "hf" or not cfg.context_model_name:
            return
        try:  # pragma: no cover - depends on optional local weights
            from transformers import AutoModel
            self.model = AutoModel.from_pretrained(cfg.context_model_name, trust_remote_code=True)
            if cfg.context_freeze:
                self.model.eval()
                for p in self.model.parameters():
                    p.requires_grad_(False)
            self.available = True
        except Exception:
            self.available = False
            self.model = None

    def forward(self, images: Tensor, target_hw: Tuple[int, int]) -> Optional[Tensor]:
        if not self.available or self.model is None:
            return None
        x = F.interpolate(images, size=(224, 224), mode="bilinear", align_corners=False)
        with torch.set_grad_enabled(self.training and not self.cfg.context_freeze):
            out = self.model(pixel_values=x)  # type: ignore[misc]
        tokens = getattr(out, "last_hidden_state", None)
        if tokens is None and isinstance(out, (tuple, list)):
            tokens = out[0]
        if tokens is None or tokens.dim() != 3:
            return None
        # Drop class token when remaining tokens form a square grid.
        n = tokens.shape[1]
        side = int(math.sqrt(n))
        if side * side != n and n > 1:
            tokens = tokens[:, 1:]
            n = tokens.shape[1]
            side = int(math.sqrt(n))
        if side * side != n:
            return None
        feat = tokens.transpose(1, 2).reshape(tokens.shape[0], tokens.shape[2], side, side)
        feat = self.proj(feat)
        return F.interpolate(feat, size=target_hw, mode="bilinear", align_corners=False)


class StrokeContextEncoderV2(nn.Module):
    """High-resolution stroke stream plus optional universal context adapter."""

    def __init__(self, cfg: PolyStrokeGraphV2Config):
        super().__init__()
        self.cfg = cfg
        extra = (3 if cfg.use_hsv_features else 0) + (3 if cfg.use_gradient_features else 0)
        c1, c2, c3, c4 = cfg.encoder_dims
        d = cfg.decoder_dim

        self.stem_half = ConvGNAct(cfg.in_channels + extra, c1, 3, 2, 1)       # H/2
        self.line_edge_adapter = LineEdgeFeatureAdapter(c1, cfg.dropout) if bool(cfg.use_pdc_edge_adapter) else None
        self.line_edge_gate = nn.Parameter(torch.tensor(float(cfg.pdc_edge_gate_init)))
        self.stroke_refine = nn.Sequential(ResidualConvBlock(c1, cfg.dropout), ResidualConvBlock(c1, cfg.dropout))
        self.down1 = ConvGNAct(c1, c2, 3, 2, 1)                                # H/4
        self.block1 = nn.Sequential(ResidualConvBlock(c2, cfg.dropout), ResidualConvBlock(c2, cfg.dropout))
        self.down2 = ConvGNAct(c2, c3, 3, 2, 1)                                # H/8
        self.block2 = nn.Sequential(ResidualConvBlock(c3, cfg.dropout), ResidualConvBlock(c3, cfg.dropout))
        self.down3 = ConvGNAct(c3, c4, 3, 2, 1)                                # H/16
        self.block3 = nn.Sequential(ResidualConvBlock(c4, cfg.dropout), ResidualConvBlock(c4, cfg.dropout))

        self.lat2 = nn.Conv2d(c1, d, 1, bias=False)
        self.lat4 = nn.Conv2d(c2, d, 1, bias=False)
        self.lat8 = nn.Conv2d(c3, d, 1, bias=False)
        self.lat16 = nn.Conv2d(c4, d, 1, bias=False)
        self.context_adapter = OptionalHFContextAdapter(cfg)
        self.context_gate = nn.Sequential(nn.Conv2d(d, d, 1), nn.Sigmoid())
        self.fuse = nn.Sequential(
            ConvGNAct(d * 4, d, 1, 1, 0),
            ResidualConvBlock(d, cfg.dropout),
            ResidualConvBlock(d, cfg.dropout),
        )

    def _augment_input(self, images: Tensor) -> Tensor:
        feats = [images]
        if self.cfg.use_hsv_features:
            feats.append(_rgb_to_hsv(images))
        if self.cfg.use_gradient_features:
            feats.append(_scharr_features(images))
        return torch.cat(feats, dim=1)

    def forward(self, images: Tensor) -> Tuple[Tensor, List[Tensor], Optional[Tensor]]:
        x = self._augment_input(images)
        edge_logits_h2: Optional[Tensor] = None
        f2_raw = self.stem_half(x)
        if self.line_edge_adapter is not None:
            aux_only = bool(getattr(self.cfg, "pdc_edge_aux_only", False))
            edge_feat, edge_logits_h2 = self.line_edge_adapter(images, return_feature=not aux_only)
            if (not aux_only) and edge_feat is not None:
                f2_raw = f2_raw + torch.sigmoid(self.line_edge_gate).to(dtype=f2_raw.dtype) * edge_feat
        f2_raw = self.stroke_refine(f2_raw)
        f4_raw = self.block1(self.down1(f2_raw))
        f8_raw = self.block2(self.down2(f4_raw))
        f16_raw = self.block3(self.down3(f8_raw))

        p2 = self.lat2(f2_raw)
        p4 = self.lat4(f4_raw)
        p8 = self.lat8(f8_raw)
        p16 = self.lat16(f16_raw)
        target_hw = p4.shape[-2:]
        p2_d = F.interpolate(p2, size=target_hw, mode="bilinear", align_corners=False)
        p8_d = F.interpolate(p8, size=target_hw, mode="bilinear", align_corners=False)
        p16_d = F.interpolate(p16, size=target_hw, mode="bilinear", align_corners=False)
        fused = self.fuse(torch.cat([p2_d, p4, p8_d, p16_d], dim=1))

        ext = self.context_adapter(images, target_hw)
        if ext is not None:
            fused = fused + self.context_gate(ext) * ext

        # Return all scales in decoder_dim channels.  The first scale is H/4
        # fused features used by query init; the remaining scales are sampled
        # by the curve-deformable decoder.
        pyramid = [
            p2,
            fused,
            p8,
            p16,
        ]
        return fused, pyramid, edge_logits_h2


# ---------------------------------------------------------------------------
# Differentiable polyline renderer
# ---------------------------------------------------------------------------


class SoftPolylineRasterizer(nn.Module):
    """Chunked differentiable soft rasterizer for normalized polylines."""

    def __init__(self, sigma_px: float = 1.6, query_chunk: int = 4, segment_chunk: int = 24):
        super().__init__()
        self.sigma_px = float(sigma_px)
        self.query_chunk = int(query_chunk)
        self.segment_chunk = int(segment_chunk)
        self._grid_cache: Dict[Tuple[int, int, torch.device, torch.dtype], Tensor] = {}

    def _grid(self, h: int, w: int, device: torch.device, dtype: torch.dtype) -> Tensor:
        key = (h, w, device, dtype)
        if key not in self._grid_cache:
            ys = torch.linspace(0.0, 1.0, h, device=device, dtype=dtype)
            xs = torch.linspace(0.0, 1.0, w, device=device, dtype=dtype)
            yy, xx = torch.meshgrid(ys, xs, indexing="ij")
            self._grid_cache[key] = torch.stack([xx.reshape(-1), yy.reshape(-1)], dim=-1)
        return self._grid_cache[key]

    def forward(self, polylines: Tensor, visibility: Optional[Tensor], out_hw: Tuple[int, int]) -> Tensor:
        b, q, k, _ = polylines.shape
        h, w = int(out_hw[0]), int(out_hw[1])
        if k < 2:
            return polylines.new_zeros((b, q, h, w))
        grid = self._grid(h, w, polylines.device, polylines.dtype)
        hw = grid.shape[0]
        sigma = self.sigma_px / max(float(max(h, w) - 1), 1.0)
        sigma2 = 2.0 * sigma * sigma
        outputs: List[Tensor] = []
        for qs in range(0, q, self.query_chunk):
            qe = min(qs + self.query_chunk, q)
            pts = polylines[:, qs:qe].clamp(0.0, 1.0)
            p0_all = pts[:, :, :-1, :]
            p1_all = pts[:, :, 1:, :]
            seg_vis_all = None
            if visibility is not None:
                vis = visibility[:, qs:qe].clamp(0.0, 1.0)
                seg_vis_all = 0.5 * (vis[:, :, :-1] + vis[:, :, 1:])
            qc = qe - qs
            mask = polylines.new_zeros((b, qc, hw))
            for ss in range(0, k - 1, self.segment_chunk):
                se = min(ss + self.segment_chunk, k - 1)
                p0 = p0_all[:, :, ss:se, :]
                p1 = p1_all[:, :, ss:se, :]
                v = p1 - p0
                vv = (v.square().sum(dim=-1, keepdim=True)).clamp_min(1e-8)
                g = grid.view(1, 1, 1, hw, 2)
                wvec = g - p0.unsqueeze(3)
                t = (wvec * v.unsqueeze(3)).sum(dim=-1, keepdim=True) / vv.unsqueeze(3)
                t = t.clamp(0.0, 1.0)
                proj = p0.unsqueeze(3) + t * v.unsqueeze(3)
                dist2 = (g - proj).square().sum(dim=-1)
                soft = torch.exp(-dist2 / sigma2)
                if seg_vis_all is not None:
                    soft = soft * seg_vis_all[:, :, ss:se].unsqueeze(-1)
                mask = torch.maximum(mask, soft.amax(dim=2))
            outputs.append(mask.view(b, qc, h, w))
        return torch.cat(outputs, dim=1).clamp(0.0, 1.0)


def _safe_logit(prob: Tensor, eps: float = 1e-4) -> Tensor:
    p = prob.clamp(eps, 1.0 - eps)
    return torch.log(p / (1.0 - p))


# ---------------------------------------------------------------------------
# Curve-deformable decoder
# ---------------------------------------------------------------------------


class MultiScaleCurveDeformableSampler(nn.Module):
    """Sample features around each point along curve tangent and normal."""

    def __init__(self, d_model: int, num_scales: int, offsets: Sequence[Tuple[float, float]]):
        super().__init__()
        self.offsets = tuple((float(a), float(b)) for a, b in offsets)
        self.proj = nn.Sequential(
            nn.Linear(d_model * num_scales * len(self.offsets), d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )

    def forward(self, features: Sequence[Tensor], coords: Tensor, tangent: Tensor) -> Tensor:
        b, q, k, _ = coords.shape
        tangent = F.normalize(tangent, dim=-1, eps=1e-6)
        normal = torch.stack([-tangent[..., 1], tangent[..., 0]], dim=-1)
        sampled_all: List[Tensor] = []
        for feat in features:
            for t_off, n_off in self.offsets:
                pos = (coords + float(t_off) * tangent + float(n_off) * normal).clamp(0.0, 1.0)
                grid = pos.mul(2.0).sub(1.0).view(b, q * k, 1, 2)
                s = F.grid_sample(feat, grid, mode="bilinear", padding_mode="border", align_corners=True)
                sampled_all.append(s.squeeze(-1).transpose(1, 2).view(b, q, k, -1))
        return self.proj(torch.cat(sampled_all, dim=-1))


class PointSequenceMixer(nn.Module):
    """Fast 1D mixer for ordered point tokens.

    A depthwise Conv1d keeps local trajectory continuity without the CPU/GPU
    overhead and instability of full self-attention over every point in early
    training.
    """

    def __init__(self, d_model: int, ff_mult: int, dropout: float):
        super().__init__()
        hidden = ff_mult * d_model
        self.norm = nn.LayerNorm(d_model)
        self.dw = nn.Conv1d(d_model, d_model, 7, padding=3, groups=d_model, bias=False)
        self.pw = nn.Sequential(
            nn.Conv1d(d_model, hidden, 1),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(hidden, d_model, 1),
        )
        nn.init.zeros_(self.pw[-1].weight)
        nn.init.zeros_(self.pw[-1].bias)

    def forward(self, x: Tensor) -> Tensor:
        # x: (B,Q,K,D)
        b, q, k, d = x.shape
        y = self.norm(x).reshape(b * q, k, d).transpose(1, 2)
        y = self.pw(F.gelu(self.dw(y))).transpose(1, 2).reshape(b, q, k, d)
        return x + y


class CurveSetMixer(nn.Module):
    """Lightweight inter-curve mixer for curve identity tokens."""

    def __init__(self, d_model: int, ff_mult: int, dropout: float):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.context = nn.Sequential(
            nn.Linear(d_model * 2, ff_mult * d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ff_mult * d_model, d_model),
        )
        nn.init.zeros_(self.context[-1].weight)
        nn.init.zeros_(self.context[-1].bias)

    def forward(self, curve_tokens: Tensor, pooled_points: Tensor) -> Tensor:
        global_ctx = curve_tokens.mean(dim=1, keepdim=True).expand_as(curve_tokens)
        y = self.context(torch.cat([self.norm(curve_tokens + pooled_points), global_ctx], dim=-1))
        return curve_tokens + y


class CurvePointDecoderLayerV2(nn.Module):
    def __init__(self, d_model: int, nhead: int, ff_mult: int, dropout: float, num_scales: int, offsets: Sequence[Tuple[float, float]]):
        super().__init__()
        self.sampler = MultiScaleCurveDeformableSampler(d_model, num_scales=num_scales, offsets=offsets)
        self.coord_proj = nn.Sequential(nn.Linear(2, d_model), nn.GELU(), nn.Linear(d_model, d_model))
        self.point_mixer = PointSequenceMixer(d_model, ff_mult=ff_mult, dropout=dropout)
        self.curve_mixer = CurveSetMixer(d_model, ff_mult=ff_mult, dropout=dropout)
        self.delta_head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, d_model // 2), nn.GELU(), nn.Linear(d_model // 2, 2))

    def forward(self, point_tokens: Tensor, curve_tokens: Tensor, coords: Tensor, features: Sequence[Tensor], step_scale: float) -> Tuple[Tensor, Tensor, Tensor]:
        tangent = polyline_tangents(coords)
        sampled = self.sampler(features, coords, tangent)
        point_tokens = point_tokens + sampled + self.coord_proj(coords)
        point_tokens = self.point_mixer(point_tokens)
        pooled = point_tokens.mean(dim=2)
        curve_tokens = self.curve_mixer(curve_tokens, pooled)
        point_tokens = point_tokens + curve_tokens.unsqueeze(2)
        delta = torch.tanh(self.delta_head(point_tokens)) * float(step_scale)
        coords = (coords + delta).clamp(0.0, 1.0)
        return point_tokens, curve_tokens, coords


class CenterlineGraphRefiner(nn.Module):
    """DeformCL-inspired local graph refiner for ordered curve points.

    The dense centerline head already sees the thin stroke well.  This module
    lets each query polyline use that evidence through local centerline windows
    and 1D message passing over neighboring points, instead of a fixed
    hand-crafted snap step.
    """

    def __init__(self, cfg: PolyStrokeGraphV2Config):
        super().__init__()
        self.cfg = cfg
        d = cfg.decoder_dim
        self.sampler = MultiScaleCurveDeformableSampler(
            d,
            num_scales=4,
            offsets=cfg.sample_offsets,
        )
        self.coord_proj = nn.Sequential(nn.Linear(2, d), nn.GELU(), nn.Linear(d, d))
        self.center_proj = nn.Sequential(nn.Linear(7, d), nn.GELU(), nn.Linear(d, d))
        self.mixer = PointSequenceMixer(d, ff_mult=cfg.point_ff_mult, dropout=cfg.dropout)
        self.delta_head = nn.Sequential(
            nn.LayerNorm(d),
            nn.Linear(d, d // 2),
            nn.GELU(),
            nn.Linear(d // 2, 2),
        )
        self.gate_head = nn.Sequential(
            nn.LayerNorm(d),
            nn.Linear(d, d // 2),
            nn.GELU(),
            nn.Linear(d // 2, 1),
        )
        nn.init.zeros_(self.delta_head[-1].weight)
        nn.init.zeros_(self.delta_head[-1].bias)
        nn.init.zeros_(self.gate_head[-1].weight)
        nn.init.constant_(self.gate_head[-1].bias, -5.0)

    @staticmethod
    def _sample_maps(maps: Tensor, coords: Tensor) -> Tensor:
        b, q, k, _ = coords.shape
        grid = coords.mul(2.0).sub(1.0).view(b, q * k, 1, 2)
        sampled = F.grid_sample(
            maps,
            grid,
            mode="bilinear",
            padding_mode="border",
            align_corners=True,
        )
        return sampled.squeeze(-1).transpose(1, 2).view(b, q, k, maps.shape[1])

    def _centerline_features(self, coords: Tensor, centerline_logits: Optional[Tensor]) -> Tensor:
        b, q, k, _ = coords.shape
        if centerline_logits is None:
            return coords.new_zeros((b, q, k, 7))

        center = torch.sigmoid(centerline_logits.float())
        if bool(self.cfg.centerline_graph_refine_detach):
            center = center.detach()
        center = center.to(dtype=coords.dtype)
        gx = F.pad(center[..., :, 2:] - center[..., :, :-2], (1, 1, 0, 0)) * 0.5
        gy = F.pad(center[..., 2:, :] - center[..., :-2, :], (0, 0, 1, 1)) * 0.5
        point_info = self._sample_maps(torch.cat([center, gx, gy], dim=1), coords)

        radius = float(self.cfg.centerline_graph_refine_radius)
        grid_size = int(self.cfg.centerline_graph_refine_grid)
        if grid_size % 2 == 0:
            grid_size += 1
        if radius <= 0.0 or grid_size <= 1:
            local_delta = coords.new_zeros((b, q, k, 2))
            local_max = point_info[..., 0:1]
            local_mean = point_info[..., 0:1]
            return torch.cat([point_info, local_delta, local_max, local_mean], dim=-1)

        offsets_1d = torch.linspace(-radius, radius, grid_size, device=coords.device, dtype=coords.dtype)
        oy, ox = torch.meshgrid(offsets_1d, offsets_1d, indexing="ij")
        offsets = torch.stack([ox.reshape(-1), oy.reshape(-1)], dim=-1).view(1, 1, 1, grid_size * grid_size, 2)
        candidates = (coords.unsqueeze(3) + offsets).clamp(0.0, 1.0)
        n = candidates.shape[3]
        sample_grid = candidates.mul(2.0).sub(1.0).reshape(b, q * k, n, 2)
        vals = F.grid_sample(
            center,
            sample_grid,
            mode="bilinear",
            padding_mode="border",
            align_corners=True,
        ).reshape(b, q, k, n)
        weights = vals.clamp_min(1e-6)
        local_center = (candidates * weights.unsqueeze(-1)).sum(dim=3) / weights.sum(dim=3, keepdim=True).clamp_min(1e-6)
        local_delta = (local_center - coords).clamp(-radius, radius)
        local_max = vals.max(dim=3).values.unsqueeze(-1)
        local_mean = vals.mean(dim=3, keepdim=True)
        return torch.cat([point_info, local_delta, local_max, local_mean], dim=-1)

    def forward(
        self,
        polylines: Tensor,
        point_tokens: Tensor,
        curve_tokens: Tensor,
        features: Sequence[Tensor],
        centerline_logits: Optional[Tensor],
    ) -> Tensor:
        iters = int(self.cfg.centerline_graph_refine_iters)
        if iters <= 0 or float(self.cfg.centerline_graph_refine_strength) <= 0.0:
            return polylines

        pts = polylines.clamp(0.0, 1.0)
        tokens = point_tokens
        step_scale = float(self.cfg.centerline_graph_refine_step)
        strength = float(self.cfg.centerline_graph_refine_strength)
        for _ in range(iters):
            tangent = polyline_tangents(pts)
            sampled = self.sampler(features, pts, tangent)
            center_info = self._centerline_features(pts, centerline_logits).to(dtype=pts.dtype)
            tokens = tokens + sampled + self.coord_proj(pts) + self.center_proj(center_info)
            tokens = self.mixer(tokens + curve_tokens.unsqueeze(2))
            learned_delta = torch.tanh(self.delta_head(tokens)) * step_scale
            local_delta = center_info[..., 3:5]
            local_gate = torch.sigmoid(self.gate_head(tokens)) * center_info[..., 5:6].clamp(0.0, 1.0)
            pts = (pts + strength * (learned_delta + local_gate * local_delta)).clamp(0.0, 1.0)
        return pts


class ChamferDetailRefiner(nn.Module):
    """Fine local refinement aimed at reducing Chamfer distance.

    The graph refiner moves points using a square centerline window.  This
    second no-op-initialized stage adds anisotropic probes along the current
    tangent and normal directions, which gives endpoints and high-curvature
    segments a sharper local signal without changing query identity.
    """

    def __init__(self, cfg: PolyStrokeGraphV2Config):
        super().__init__()
        self.cfg = cfg
        d = cfg.decoder_dim
        self.sampler = MultiScaleCurveDeformableSampler(d, num_scales=4, offsets=cfg.sample_offsets)
        self.coord_proj = nn.Sequential(nn.Linear(2, d), nn.GELU(), nn.Linear(d, d))
        self.detail_proj = nn.Sequential(nn.Linear(15, d), nn.GELU(), nn.Linear(d, d))
        self.mixer = PointSequenceMixer(d, ff_mult=cfg.point_ff_mult, dropout=cfg.dropout)
        self.delta_head = nn.Sequential(
            nn.LayerNorm(d),
            nn.Linear(d, d // 2),
            nn.GELU(),
            nn.Linear(d // 2, 2),
        )
        self.gate_head = nn.Sequential(
            nn.LayerNorm(d),
            nn.Linear(d, d // 2),
            nn.GELU(),
            nn.Linear(d // 2, 1),
        )
        nn.init.zeros_(self.delta_head[-1].weight)
        nn.init.zeros_(self.delta_head[-1].bias)
        nn.init.zeros_(self.gate_head[-1].weight)
        nn.init.constant_(self.gate_head[-1].bias, -6.0)

    @staticmethod
    def _sample_center(center: Tensor, coords: Tensor) -> Tensor:
        b, q, k, _ = coords.shape
        grid = coords.mul(2.0).sub(1.0).view(b, q * k, 1, 2)
        vals = F.grid_sample(center, grid, mode="bilinear", padding_mode="border", align_corners=True)
        return vals.view(b, q, k, 1)

    @staticmethod
    def _line_features(center: Tensor, coords: Tensor, direction: Tensor, radius: float, grid_size: int) -> Tuple[Tensor, Tensor, Tensor]:
        b, q, k, _ = coords.shape
        offsets = torch.linspace(-float(radius), float(radius), int(grid_size), device=coords.device, dtype=coords.dtype)
        cand = (coords.unsqueeze(3) + offsets.view(1, 1, 1, -1, 1) * direction.unsqueeze(3)).clamp(0.0, 1.0)
        n = cand.shape[3]
        sample_grid = cand.mul(2.0).sub(1.0).reshape(b, q * k, n, 2)
        vals = F.grid_sample(center, sample_grid, mode="bilinear", padding_mode="border", align_corners=True).reshape(b, q, k, n)
        weights = vals.clamp_min(1e-6)
        local = (cand * weights.unsqueeze(-1)).sum(dim=3) / weights.sum(dim=3, keepdim=True).clamp_min(1e-6)
        return local - coords, vals.max(dim=3).values.unsqueeze(-1), vals.mean(dim=3, keepdim=True)

    def _detail_features(self, coords: Tensor, tangent: Tensor, centerline_logits: Optional[Tensor]) -> Tuple[Tensor, Tensor]:
        b, q, k, _ = coords.shape
        if centerline_logits is None:
            z = coords.new_zeros((b, q, k, 15))
            return z, coords.new_zeros((b, q, k, 2))

        center = torch.sigmoid(centerline_logits.float())
        if bool(self.cfg.centerline_chamfer_refine_detach):
            center = center.detach()
        center = center.to(dtype=coords.dtype)
        gx = F.pad(center[..., :, 2:] - center[..., :, :-2], (1, 1, 0, 0)) * 0.5
        gy = F.pad(center[..., 2:, :] - center[..., :-2, :], (0, 0, 1, 1)) * 0.5
        point_info = CenterlineGraphRefiner._sample_maps(torch.cat([center, gx, gy], dim=1), coords)

        radius = float(self.cfg.centerline_chamfer_refine_radius)
        grid_size = int(self.cfg.centerline_chamfer_refine_grid)
        if grid_size % 2 == 0:
            grid_size += 1
        if radius <= 0.0 or grid_size <= 1:
            z2 = coords.new_zeros((b, q, k, 2))
            z1 = coords.new_zeros((b, q, k, 1))
            detail = torch.cat([point_info, z2, z1, z1, z2, z1, z1, z2, z1, z1], dim=-1)
            return detail, z2

        offsets_1d = torch.linspace(-radius, radius, grid_size, device=coords.device, dtype=coords.dtype)
        oy, ox = torch.meshgrid(offsets_1d, offsets_1d, indexing="ij")
        offsets = torch.stack([ox.reshape(-1), oy.reshape(-1)], dim=-1).view(1, 1, 1, grid_size * grid_size, 2)
        candidates = (coords.unsqueeze(3) + offsets).clamp(0.0, 1.0)
        n = candidates.shape[3]
        sample_grid = candidates.mul(2.0).sub(1.0).reshape(b, q * k, n, 2)
        vals = F.grid_sample(center, sample_grid, mode="bilinear", padding_mode="border", align_corners=True).reshape(b, q, k, n)
        weights = vals.clamp_min(1e-6)
        local_center = (candidates * weights.unsqueeze(-1)).sum(dim=3) / weights.sum(dim=3, keepdim=True).clamp_min(1e-6)
        square_delta = (local_center - coords).clamp(-radius, radius)
        square_max = vals.max(dim=3).values.unsqueeze(-1)
        square_mean = vals.mean(dim=3, keepdim=True)

        tangent = F.normalize(tangent, dim=-1, eps=1e-6)
        normal = torch.stack([-tangent[..., 1], tangent[..., 0]], dim=-1)
        normal_delta, normal_max, normal_mean = self._line_features(center, coords, normal, radius, grid_size)
        tangent_delta, tangent_max, tangent_mean = self._line_features(center, coords, tangent, radius, grid_size)
        detail = torch.cat([
            point_info,
            square_delta, square_max, square_mean,
            normal_delta.clamp(-radius, radius), normal_max, normal_mean,
            tangent_delta.clamp(-radius, radius), tangent_max, tangent_mean,
        ], dim=-1)
        center_delta = (0.55 * square_delta + 0.30 * normal_delta + 0.15 * tangent_delta).clamp(-radius, radius)
        return detail, center_delta

    def forward(
        self,
        polylines: Tensor,
        point_tokens: Tensor,
        curve_tokens: Tensor,
        features: Sequence[Tensor],
        centerline_logits: Optional[Tensor],
    ) -> Tensor:
        iters = int(self.cfg.centerline_chamfer_refine_iters)
        if iters <= 0 or float(self.cfg.centerline_chamfer_refine_strength) <= 0.0:
            return polylines
        pts = polylines.clamp(0.0, 1.0)
        tokens = point_tokens
        step_scale = float(self.cfg.centerline_chamfer_refine_step)
        strength = float(self.cfg.centerline_chamfer_refine_strength)
        k = pts.shape[2]
        t = torch.linspace(0.0, 1.0, k, device=pts.device, dtype=pts.dtype).view(1, 1, k, 1)
        endpoint_boost = 1.0 + float(self.cfg.centerline_chamfer_refine_endpoint_boost) * torch.exp(-torch.minimum(t, 1.0 - t) / 0.08)
        for _ in range(iters):
            tangent = polyline_tangents(pts)
            sampled = self.sampler(features, pts, tangent)
            detail, center_delta = self._detail_features(pts, tangent, centerline_logits)
            tokens = tokens + sampled + self.coord_proj(pts) + self.detail_proj(detail.to(dtype=pts.dtype))
            tokens = self.mixer(tokens + curve_tokens.unsqueeze(2))
            learned_delta = torch.tanh(self.delta_head(tokens)) * step_scale
            gate = torch.sigmoid(self.gate_head(tokens))
            delta = endpoint_boost * (learned_delta + gate * center_delta)
            pts = (pts + strength * delta).clamp(0.0, 1.0)
        return pts


class EndpointRefiner(nn.Module):
    """Endpoint-aware local correction for ordered curve trajectories.

    Chamfer can improve the middle of a curve while leaving the first and last
    control points biased.  This head predicts start/end offsets directly and
    diffuses them only into a short endpoint band, so the model can fix true
    digitization endpoints without bending the whole trajectory.
    """

    def __init__(self, cfg: PolyStrokeGraphV2Config):
        super().__init__()
        self.cfg = cfg
        d = cfg.decoder_dim
        self.sampler = MultiScaleCurveDeformableSampler(d, num_scales=4, offsets=cfg.sample_offsets)
        self.coord_proj = nn.Sequential(nn.Linear(2, d), nn.GELU(), nn.Linear(d, d))
        self.center_proj = nn.Sequential(nn.Linear(4, d), nn.GELU(), nn.Linear(d, d))
        self.mix = nn.Sequential(
            nn.LayerNorm(d),
            nn.Linear(d, d),
            nn.GELU(),
            nn.Linear(d, d),
        )
        self.delta_head = nn.Sequential(
            nn.LayerNorm(d),
            nn.Linear(d, d // 2),
            nn.GELU(),
            nn.Linear(d // 2, 2),
        )
        self.gate_head = nn.Sequential(
            nn.LayerNorm(d),
            nn.Linear(d, d // 2),
            nn.GELU(),
            nn.Linear(d // 2, 1),
        )
        nn.init.zeros_(self.mix[-1].weight)
        nn.init.zeros_(self.mix[-1].bias)
        nn.init.zeros_(self.delta_head[-1].weight)
        nn.init.zeros_(self.delta_head[-1].bias)
        nn.init.zeros_(self.gate_head[-1].weight)
        nn.init.constant_(self.gate_head[-1].bias, -8.0)

    @staticmethod
    def _endpoint_indices(k: int, device: torch.device) -> Tensor:
        return torch.tensor([0, max(k - 1, 0)], dtype=torch.long, device=device)

    def _centerline_endpoint_features(self, coords: Tensor, centerline_logits: Optional[Tensor]) -> Tuple[Tensor, Tensor]:
        b, q, e, _ = coords.shape
        if centerline_logits is None:
            return coords.new_zeros((b, q, e, 4)), coords.new_zeros((b, q, e, 2))

        center = torch.sigmoid(centerline_logits.float())
        if bool(self.cfg.endpoint_refine_detach):
            center = center.detach()
        center = center.to(dtype=coords.dtype)
        point_prob = CenterlineGraphRefiner._sample_maps(center, coords)

        radius = float(self.cfg.endpoint_refine_radius)
        grid_size = int(self.cfg.endpoint_refine_grid)
        if grid_size % 2 == 0:
            grid_size += 1
        if radius <= 0.0 or grid_size <= 1:
            z2 = coords.new_zeros((b, q, e, 2))
            return torch.cat([point_prob, z2, point_prob], dim=-1), z2

        offsets_1d = torch.linspace(-radius, radius, grid_size, device=coords.device, dtype=coords.dtype)
        oy, ox = torch.meshgrid(offsets_1d, offsets_1d, indexing="ij")
        offsets = torch.stack([ox.reshape(-1), oy.reshape(-1)], dim=-1).view(1, 1, 1, grid_size * grid_size, 2)
        candidates = (coords.unsqueeze(3) + offsets).clamp(0.0, 1.0)
        n = candidates.shape[3]
        sample_grid = candidates.mul(2.0).sub(1.0).reshape(b, q * e, n, 2)
        vals = F.grid_sample(center, sample_grid, mode="bilinear", padding_mode="border", align_corners=True).reshape(b, q, e, n)
        weights = vals.clamp_min(1e-6)
        local_center = (candidates * weights.unsqueeze(-1)).sum(dim=3) / weights.sum(dim=3, keepdim=True).clamp_min(1e-6)
        center_delta = (local_center - coords).clamp(-radius, radius)
        local_max = vals.max(dim=3).values.unsqueeze(-1)
        return torch.cat([point_prob, center_delta, local_max], dim=-1), center_delta

    def forward(
        self,
        polylines: Tensor,
        point_tokens: Tensor,
        curve_tokens: Tensor,
        features: Sequence[Tensor],
        centerline_logits: Optional[Tensor],
    ) -> Tensor:
        iters = int(self.cfg.endpoint_refine_iters)
        if iters <= 0 or float(self.cfg.endpoint_refine_strength) <= 0.0:
            return polylines
        pts = polylines.clamp(0.0, 1.0)
        k = pts.shape[2]
        ep_idx = self._endpoint_indices(k, pts.device)
        ep_tokens = point_tokens.index_select(2, ep_idx)
        step_scale = float(self.cfg.endpoint_refine_step)
        strength = float(self.cfg.endpoint_refine_strength)
        spread = max(float(self.cfg.endpoint_refine_spread), 1e-4)
        t = torch.linspace(0.0, 1.0, k, device=pts.device, dtype=pts.dtype).view(1, 1, k, 1)
        start_w = torch.exp(-t / spread)
        end_w = torch.exp(-(1.0 - t) / spread)

        for _ in range(iters):
            tangent = polyline_tangents(pts).index_select(2, ep_idx)
            endpoints = pts.index_select(2, ep_idx)
            sampled = self.sampler(features, endpoints, tangent)
            center_feat, center_delta = self._centerline_endpoint_features(endpoints, centerline_logits)
            tokens = (
                ep_tokens
                + curve_tokens.unsqueeze(2)
                + sampled
                + self.coord_proj(endpoints)
                + self.center_proj(center_feat.to(dtype=pts.dtype))
            )
            tokens = tokens + self.mix(tokens)
            learned_delta = torch.tanh(self.delta_head(tokens)) * step_scale
            gate = torch.sigmoid(self.gate_head(tokens))
            ep_delta = strength * (learned_delta + gate * center_delta)
            move = start_w * ep_delta[:, :, 0:1, :] + end_w * ep_delta[:, :, 1:2, :]
            pts = (pts + move).clamp(0.0, 1.0)
        return pts


class LearnedDeformablePointSampler(nn.Module):
    """Deformable-DETR style learned local sampler for trajectory points."""

    def __init__(self, d_model: int, num_scales: int, num_points: int, radius: float):
        super().__init__()
        self.num_scales = int(num_scales)
        self.num_points = max(1, int(num_points))
        self.radius = float(radius)
        n = self.num_scales * self.num_points
        self.offset_head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, n * 2))
        self.weight_head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, n))
        self.out_proj = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, d_model))
        nn.init.zeros_(self.offset_head[-1].weight)
        nn.init.zeros_(self.offset_head[-1].bias)
        nn.init.zeros_(self.weight_head[-1].weight)
        nn.init.zeros_(self.weight_head[-1].bias)
        nn.init.zeros_(self.out_proj[-1].weight)
        nn.init.zeros_(self.out_proj[-1].bias)

    def forward(self, features: Sequence[Tensor], coords: Tensor, point_tokens: Tensor) -> Tensor:
        b, q, k, d = point_tokens.shape
        feats = list(features)[: self.num_scales]
        if len(feats) < self.num_scales:
            feats = feats + [features[-1]] * (self.num_scales - len(feats))
        n = self.num_scales * self.num_points
        offsets = torch.tanh(self.offset_head(point_tokens)).view(b, q, k, self.num_scales, self.num_points, 2)
        offsets = offsets * float(self.radius)
        weights = self.weight_head(point_tokens).view(b, q, k, n).softmax(dim=-1)

        sampled_scales: List[Tensor] = []
        for si, feat in enumerate(feats):
            pos = (coords.unsqueeze(3) + offsets[:, :, :, si]).clamp(0.0, 1.0)
            grid = pos.mul(2.0).sub(1.0).reshape(b, q * k * self.num_points, 1, 2)
            vals = F.grid_sample(feat, grid, mode="bilinear", padding_mode="border", align_corners=True)
            vals = vals.squeeze(-1).transpose(1, 2).reshape(b, q, k, self.num_points, d)
            sampled_scales.append(vals)
        sampled = torch.stack(sampled_scales, dim=3).reshape(b, q, k, n, d)
        fused = (sampled * weights.unsqueeze(-1)).sum(dim=3)
        return self.out_proj(fused)


class DeformableTrajectoryRefinerLayer(nn.Module):
    def __init__(self, cfg: PolyStrokeGraphV2Config):
        super().__init__()
        d = cfg.decoder_dim
        self.sampler = LearnedDeformablePointSampler(
            d,
            num_scales=4,
            num_points=int(cfg.deformable_traj_refine_points),
            radius=float(cfg.deformable_traj_refine_radius),
        )
        self.coord_proj = nn.Sequential(nn.Linear(2, d), nn.GELU(), nn.Linear(d, d))
        self.map_proj = nn.Sequential(nn.Linear(4, d), nn.GELU(), nn.Linear(d, d))
        self.start_token = nn.Parameter(torch.randn(d) * 0.02)
        self.end_token = nn.Parameter(torch.randn(d) * 0.02)
        self.norm_attn = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, cfg.decoder_heads, dropout=cfg.dropout, batch_first=True)
        self.norm_ffn = nn.LayerNorm(d)
        self.ffn = nn.Sequential(
            nn.Linear(d, cfg.point_ff_mult * d),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.point_ff_mult * d, d),
        )
        self.delta_head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d // 2), nn.GELU(), nn.Linear(d // 2, 2))
        self.gate_head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d // 2), nn.GELU(), nn.Linear(d // 2, 1))
        nn.init.zeros_(self.ffn[-1].weight)
        nn.init.zeros_(self.ffn[-1].bias)
        delta_init_std = max(0.0, float(getattr(cfg, "deformable_traj_refine_delta_init_std", 0.0)))
        if delta_init_std > 0.0:
            nn.init.normal_(self.delta_head[-1].weight, mean=0.0, std=delta_init_std)
        else:
            nn.init.zeros_(self.delta_head[-1].weight)
        nn.init.zeros_(self.delta_head[-1].bias)
        nn.init.zeros_(self.gate_head[-1].weight)
        nn.init.constant_(self.gate_head[-1].bias, float(getattr(cfg, "deformable_traj_refine_gate_init", -5.0)))

    @staticmethod
    def _point_map_features(coords: Tensor, centerline_logits: Optional[Tensor], edge_logits: Optional[Tensor]) -> Tensor:
        b, q, k, _ = coords.shape
        maps: List[Tensor] = []
        if centerline_logits is not None:
            center = torch.sigmoid(centerline_logits.float()).to(dtype=coords.dtype)
            gx = F.pad(center[..., :, 2:] - center[..., :, :-2], (1, 1, 0, 0)) * 0.5
            gy = F.pad(center[..., 2:, :] - center[..., :-2, :], (0, 0, 1, 1)) * 0.5
            maps.extend([center, gx, gy])
        if edge_logits is not None:
            edge = torch.sigmoid(edge_logits.float()).to(dtype=coords.dtype)
            if centerline_logits is not None and edge.shape[-2:] != centerline_logits.shape[-2:]:
                edge = F.interpolate(edge, size=centerline_logits.shape[-2:], mode="bilinear", align_corners=False)
            maps.append(edge)
        if not maps:
            return coords.new_zeros((b, q, k, 4))
        while len(maps) < 4:
            maps.append(torch.zeros_like(maps[0]))
        sampled = CenterlineGraphRefiner._sample_maps(torch.cat(maps[:4], dim=1), coords)
        return sampled.to(dtype=coords.dtype)

    def forward(
        self,
        polylines: Tensor,
        point_tokens: Tensor,
        curve_tokens: Tensor,
        features: Sequence[Tensor],
        centerline_logits: Optional[Tensor],
        edge_logits: Optional[Tensor],
        step_scale: float,
        strength: float,
    ) -> Tuple[Tensor, Tensor, Tensor]:
        pts = polylines.clamp(0.0, 1.0)
        sampled = self.sampler(features, pts, point_tokens)
        map_info = self._point_map_features(pts, centerline_logits, edge_logits)
        tokens = point_tokens + curve_tokens.unsqueeze(2) + sampled + self.coord_proj(pts) + self.map_proj(map_info)
        b, q, k, d = tokens.shape
        start = tokens[:, :, 0:1] + self.start_token.view(1, 1, 1, d)
        end = tokens[:, :, -1:] + self.end_token.view(1, 1, 1, d)
        seq = torch.cat([start, tokens, end], dim=2).reshape(b * q, k + 2, d)
        attn_in = self.norm_attn(seq)
        attn_out, _ = self.attn(attn_in, attn_in, attn_in, need_weights=False)
        seq = seq + attn_out
        seq = seq + self.ffn(self.norm_ffn(seq))
        point_out = seq[:, 1:-1].reshape(b, q, k, d)
        evidence = (map_info[..., 0:1] + 0.50 * map_info[..., 3:4]).clamp(0.0, 1.0)
        raw_gate = torch.sigmoid(self.gate_head(point_out))
        min_gate = float(getattr(self.sampler, "_min_gate", 0.0))
        if min_gate > 0.0:
            raw_gate = min_gate + (1.0 - min_gate) * raw_gate
        gate = raw_gate * (0.35 + 0.65 * evidence)
        delta = torch.tanh(self.delta_head(point_out)) * float(step_scale)
        move = float(strength) * gate * delta
        pts = (pts + move).clamp(0.0, 1.0)
        return pts, point_out, move


class DeformableTrajectoryRefiner(nn.Module):
    """Ordered polyline refiner with learned deformable image sampling."""

    def __init__(self, cfg: PolyStrokeGraphV2Config):
        super().__init__()
        self.cfg = cfg
        self.layers = nn.ModuleList([
            DeformableTrajectoryRefinerLayer(cfg)
            for _ in range(max(0, int(cfg.deformable_traj_refine_layers)))
        ])
        for layer in self.layers:
            layer.sampler._min_gate = max(0.0, min(1.0, float(getattr(cfg, "deformable_traj_refine_min_gate", 0.0))))

    def forward(
        self,
        polylines: Tensor,
        point_tokens: Tensor,
        curve_tokens: Tensor,
        features: Sequence[Tensor],
        centerline_logits: Optional[Tensor],
        edge_logits: Optional[Tensor],
        return_debug: bool = False,
    ) -> Tensor | Tuple[Tensor, Dict[str, Tensor]]:
        if len(self.layers) == 0 or float(self.cfg.deformable_traj_refine_strength) <= 0.0:
            if return_debug:
                zero = polylines.new_zeros(())
                return polylines, {
                    "debug_deformable_delta_mean": zero,
                    "debug_deformable_delta_max": zero,
                    "debug_deformable_delta_px_mean": zero,
                    "debug_deformable_delta_px_max": zero,
                }
            return polylines
        pts = polylines.clamp(0.0, 1.0)
        tokens = point_tokens
        start_pts = pts
        moves: List[Tensor] = []
        for layer in self.layers:
            pts, tokens, move = layer(
                pts,
                tokens,
                curve_tokens,
                features,
                centerline_logits,
                edge_logits,
                step_scale=float(self.cfg.deformable_traj_refine_step),
                strength=float(self.cfg.deformable_traj_refine_strength),
            )
            moves.append(move)
        if return_debug:
            total_delta = (pts - start_pts).detach()
            norm = total_delta.norm(dim=-1)
            max_hw = float(self.cfg.render_size) if int(self.cfg.render_size) > 0 else 512.0
            debug = {
                "debug_deformable_delta_mean": total_delta.abs().mean(),
                "debug_deformable_delta_max": total_delta.abs().amax(),
                "debug_deformable_delta_px_mean": norm.mean() * max_hw,
                "debug_deformable_delta_px_max": norm.amax() * max_hw,
            }
            if moves:
                last = moves[-1].detach().norm(dim=-1)
                debug["debug_deformable_last_step_px_mean"] = last.mean() * max_hw
                debug["debug_deformable_last_step_px_max"] = last.amax() * max_hw
            return pts, debug
        return pts


class OrderedTrajectoryTransformerLayer(nn.Module):
    """Sequence-aware point refiner for ordered curve coordinates.

    Deformable sampling tells a point where nearby image evidence is, but v22
    showed that per-point residuals barely moved the centerline.  This layer
    explicitly models the polyline as an ordered sequence with start/end tokens,
    so endpoint localization and whole-trajectory consistency can be optimized
    inside the network rather than only during evaluation-time tracing.
    """

    def __init__(self, cfg: PolyStrokeGraphV2Config):
        super().__init__()
        d = cfg.decoder_dim
        self.cfg = cfg
        self.coord_proj = nn.Sequential(nn.Linear(2, d), nn.GELU(), nn.Linear(d, d))
        self.map_proj = nn.Sequential(nn.Linear(4, d), nn.GELU(), nn.Linear(d, d))
        self.order_proj = nn.Sequential(nn.Linear(10, d), nn.GELU(), nn.Linear(d, d))
        self.start_token = nn.Parameter(torch.randn(d) * 0.02)
        self.end_token = nn.Parameter(torch.randn(d) * 0.02)
        self.norm_attn = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, cfg.decoder_heads, dropout=cfg.dropout, batch_first=True)
        self.norm_ffn = nn.LayerNorm(d)
        self.ffn = nn.Sequential(
            nn.Linear(d, cfg.point_ff_mult * d),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.point_ff_mult * d, d),
        )
        self.delta_head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d // 2), nn.GELU(), nn.Linear(d // 2, 2))
        self.gate_head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d // 2), nn.GELU(), nn.Linear(d // 2, 1))
        nn.init.zeros_(self.ffn[-1].weight)
        nn.init.zeros_(self.ffn[-1].bias)
        delta_init_std = max(0.0, float(getattr(cfg, "ordered_traj_refine_delta_init_std", 0.0005)))
        if delta_init_std > 0.0:
            nn.init.normal_(self.delta_head[-1].weight, mean=0.0, std=delta_init_std)
        else:
            nn.init.zeros_(self.delta_head[-1].weight)
        nn.init.zeros_(self.delta_head[-1].bias)
        nn.init.zeros_(self.gate_head[-1].weight)
        nn.init.constant_(self.gate_head[-1].bias, float(getattr(cfg, "ordered_traj_refine_gate_init", -2.0)))

    @staticmethod
    def _order_features(t: Tensor) -> Tensor:
        centered = t - 0.5
        start_w = torch.exp(-((t / 0.08) ** 2))
        end_w = torch.exp(-(((1.0 - t) / 0.08) ** 2))
        return torch.cat([
            t,
            1.0 - t,
            centered,
            centered.abs(),
            torch.sin(math.pi * t),
            torch.cos(math.pi * t),
            torch.sin(2.0 * math.pi * t),
            torch.cos(2.0 * math.pi * t),
            start_w,
            end_w,
        ], dim=-1)

    @staticmethod
    def _endpoint_weight(k: int, device: torch.device, dtype: torch.dtype) -> Tensor:
        t = torch.linspace(0.0, 1.0, k, device=device, dtype=dtype).view(1, 1, k, 1)
        w = torch.exp(-((t / 0.08) ** 2)) + torch.exp(-(((1.0 - t) / 0.08) ** 2))
        return w.clamp(0.0, 1.0)

    @staticmethod
    def _local_attention_mask(n: int, window: int, device: torch.device) -> Optional[Tensor]:
        if int(window) <= 0:
            return None
        idx = torch.arange(n, device=device)
        mask = (idx[:, None] - idx[None, :]).abs() > int(window)
        mask[0, :] = False
        mask[-1, :] = False
        mask[:, 0] = False
        mask[:, -1] = False
        return mask

    def forward(
        self,
        polylines: Tensor,
        point_tokens: Tensor,
        curve_tokens: Tensor,
        centerline_logits: Optional[Tensor],
        edge_logits: Optional[Tensor],
        step_scale: float,
        strength: float,
        min_gate: float,
        endpoint_boost: float,
    ) -> Tuple[Tensor, Tensor, Tensor]:
        pts = polylines.clamp(0.0, 1.0)
        map_info = DeformableTrajectoryRefinerLayer._point_map_features(pts, centerline_logits, edge_logits)
        b, q, k, d = point_tokens.shape
        t = torch.linspace(0.0, 1.0, k, device=pts.device, dtype=pts.dtype).view(1, 1, k, 1)
        order = self.order_proj(self._order_features(t))
        tokens = point_tokens + curve_tokens.unsqueeze(2) + self.coord_proj(pts) + self.map_proj(map_info) + order
        start = tokens[:, :, 0:1] + self.start_token.view(1, 1, 1, d)
        end = tokens[:, :, -1:] + self.end_token.view(1, 1, 1, d)
        seq = torch.cat([start, tokens, end], dim=2).reshape(b * q, k + 2, d)
        attn_in = self.norm_attn(seq)
        mask = self._local_attention_mask(k + 2, int(getattr(self.cfg, "ordered_traj_refine_local_window", 0)), pts.device)
        attn_out, _ = self.attn(attn_in, attn_in, attn_in, attn_mask=mask, need_weights=False)
        seq = seq + attn_out
        seq = seq + self.ffn(self.norm_ffn(seq))
        point_out = seq[:, 1:-1].reshape(b, q, k, d)

        evidence = (map_info[..., 0:1] + 0.50 * map_info[..., 3:4]).clamp(0.0, 1.0)
        gate = torch.sigmoid(self.gate_head(point_out))
        if float(min_gate) > 0.0:
            gate = float(min_gate) + (1.0 - float(min_gate)) * gate
        gate = gate * (0.30 + 0.70 * evidence)
        endpoint_scale = 1.0 + float(endpoint_boost) * self._endpoint_weight(k, pts.device, pts.dtype)
        delta = torch.tanh(self.delta_head(point_out)) * float(step_scale)
        move = float(strength) * gate * endpoint_scale * delta
        pts = (pts + move).clamp(0.0, 1.0)
        return pts, point_out, move


class OrderedTrajectoryTransformerRefiner(nn.Module):
    """Learned ordered-point Transformer residual refiner."""

    def __init__(self, cfg: PolyStrokeGraphV2Config):
        super().__init__()
        self.cfg = cfg
        self.layers = nn.ModuleList([
            OrderedTrajectoryTransformerLayer(cfg)
            for _ in range(max(0, int(cfg.ordered_traj_refine_layers)))
        ])

    def forward(
        self,
        polylines: Tensor,
        point_tokens: Tensor,
        curve_tokens: Tensor,
        centerline_logits: Optional[Tensor],
        edge_logits: Optional[Tensor],
        return_debug: bool = False,
    ) -> Tensor | Tuple[Tensor, Dict[str, Tensor]]:
        if len(self.layers) == 0 or float(self.cfg.ordered_traj_refine_strength) <= 0.0:
            if return_debug:
                zero = polylines.new_zeros(())
                return polylines, {
                    "debug_ordered_delta_px_mean": zero,
                    "debug_ordered_delta_px_max": zero,
                    "debug_ordered_endpoint_delta_px_mean": zero,
                }
            return polylines

        pts = polylines.clamp(0.0, 1.0)
        tokens = point_tokens
        start_pts = pts
        moves: List[Tensor] = []
        min_gate = max(0.0, min(1.0, float(getattr(self.cfg, "ordered_traj_refine_min_gate", 0.05))))
        endpoint_boost = max(0.0, float(getattr(self.cfg, "ordered_traj_refine_endpoint_boost", 1.5)))
        for layer in self.layers:
            pts, tokens, move = layer(
                pts,
                tokens,
                curve_tokens,
                centerline_logits,
                edge_logits,
                step_scale=float(self.cfg.ordered_traj_refine_step),
                strength=float(self.cfg.ordered_traj_refine_strength),
                min_gate=min_gate,
                endpoint_boost=endpoint_boost,
            )
            moves.append(move)

        if return_debug:
            total_delta = (pts - start_pts).detach()
            norm = total_delta.norm(dim=-1)
            max_hw = float(self.cfg.render_size) if int(self.cfg.render_size) > 0 else 512.0
            endpoint_norm = torch.stack([norm[..., 0], norm[..., -1]], dim=-1)
            debug = {
                "debug_ordered_delta_mean": total_delta.abs().mean(),
                "debug_ordered_delta_max": total_delta.abs().amax(),
                "debug_ordered_delta_px_mean": norm.mean() * max_hw,
                "debug_ordered_delta_px_max": norm.amax() * max_hw,
                "debug_ordered_endpoint_delta_px_mean": endpoint_norm.mean() * max_hw,
            }
            if moves:
                last = moves[-1].detach().norm(dim=-1)
                debug["debug_ordered_last_step_px_mean"] = last.mean() * max_hw
                debug["debug_ordered_last_step_px_max"] = last.amax() * max_hw
            return pts, debug
        return pts


class QueryOwnershipHead(nn.Module):
    """Predict which dense centerline evidence belongs to each curve query."""

    def __init__(self, d_model: int, dropout: float = 0.0):
        super().__init__()
        self.image_proj = nn.Sequential(
            ConvGNAct(d_model, d_model, 3, 1, 1),
            ResidualConvBlock(d_model, dropout),
        )
        self.center_proj = nn.Sequential(ConvGNAct(1, d_model, 3, 1, 1), ResidualConvBlock(d_model, dropout))
        self.query_proj = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, d_model))
        self.bias = nn.Linear(d_model, 1)

    def forward(self, fused: Tensor, query_feats: Tensor, centerline_logits: Optional[Tensor]) -> Tensor:
        feat = self.image_proj(fused)
        if centerline_logits is not None:
            guide = F.interpolate(centerline_logits.float(), size=fused.shape[-2:], mode="bilinear", align_corners=False)
            feat = feat + self.center_proj(guide.to(dtype=fused.dtype))
        query = self.query_proj(query_feats)
        logits = torch.einsum("bqd,bdhw->bqhw", query, feat) / math.sqrt(max(query.shape[-1], 1))
        logits = logits + self.bias(query).view(query.shape[0], query.shape[1], 1, 1)
        return logits


class StrokeStateHead(nn.Module):
    """1D stroke-state decoder over ordered point tokens."""

    def __init__(self, d_model: int, num_states: int, dropout: float):
        super().__init__()
        hidden = max(d_model // 2, 32)
        self.conv = nn.Sequential(
            nn.Conv1d(d_model, d_model, 5, padding=2, groups=d_model, bias=False),
            nn.GroupNorm(_group_count(d_model), d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(d_model, hidden, 1),
            nn.GELU(),
        )
        self.visibility = nn.Conv1d(hidden, 1, 1)
        self.state = nn.Conv1d(hidden, num_states, 1)

    def forward(self, point_tokens: Tensor) -> Tuple[Tensor, Tensor]:
        b, q, k, d = point_tokens.shape
        x = point_tokens.reshape(b * q, k, d).transpose(1, 2)
        h = self.conv(x)
        vis = self.visibility(h).squeeze(1).view(b, q, k)
        state = self.state(h).transpose(1, 2).view(b, q, k, -1)
        return vis, state


class JunctionHeadV2(nn.Module):
    def __init__(self, cfg: PolyStrokeGraphV2Config):
        super().__init__()
        d = cfg.decoder_dim
        self.cfg = cfg
        self.pair_head = nn.Sequential(
            nn.LayerNorm(d * 4),
            nn.Linear(d * 4, d),
            nn.GELU(),
            nn.Linear(d, cfg.num_relation_classes),
        )
        self.junction_queries = nn.Parameter(torch.randn(cfg.max_junctions, d) * 0.02)
        self.mem_proj = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, d))
        self.curve_proj = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, d))
        self.score = nn.Linear(d, 1)
        self.point = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d // 2), nn.GELU(), nn.Linear(d // 2, 2), nn.Sigmoid())
        self.curve_membership = nn.Sequential(nn.LayerNorm(d * 2), nn.Linear(d * 2, d // 2), nn.GELU(), nn.Linear(d // 2, 1))

    def _pair_logits(self, curve_tokens: Tensor) -> Tensor:
        b, q, d = curve_tokens.shape
        qi = curve_tokens.unsqueeze(2).expand(b, q, q, d)
        qj = curve_tokens.unsqueeze(1).expand(b, q, q, d)
        feats = torch.cat([qi, qj, (qi - qj).abs(), qi * qj], dim=-1)
        return self.pair_head(feats)

    def forward(self, curve_tokens: Tensor, memory_feat: Tensor) -> Dict[str, Tensor]:
        b, q, d = curve_tokens.shape
        mem_ctx = memory_feat.mean(dim=(2, 3))
        curve_ctx = curve_tokens.mean(dim=1)
        global_ctx = self.mem_proj(mem_ctx) + self.curve_proj(curve_ctx)
        jfeat = self.junction_queries.unsqueeze(0).expand(b, -1, -1) + global_ctx.unsqueeze(1)
        m = jfeat.shape[1]
        ji = jfeat.unsqueeze(2).expand(b, m, q, d)
        cq = curve_tokens.unsqueeze(1).expand(b, m, q, d)
        memb_logits = self.curve_membership(torch.cat([ji, cq], dim=-1)).squeeze(-1)
        pass_logits = memb_logits.unsqueeze(-1) + memb_logits.unsqueeze(-2)
        return {
            "junction_pair_logits": self._pair_logits(curve_tokens),
            "junction_scores": self.score(jfeat).squeeze(-1),
            "junction_points": self.point(jfeat),
            "junction_curve_logits": memb_logits,
            "junction_passthrough_logits": pass_logits,
        }


class CurvePointDecoderV2(nn.Module):
    def __init__(self, cfg: PolyStrokeGraphV2Config):
        super().__init__()
        self.cfg = cfg
        d, q, k = cfg.decoder_dim, cfg.num_queries, cfg.num_points
        self.query_base = nn.Embedding(q, d)
        self.point_pos = nn.Parameter(torch.randn(k, d) * 0.02)
        self.query_init_scorer = nn.Sequential(ConvGNAct(d, d, 3, 1, 1), nn.Conv2d(d, q, 1))
        self.content_proj = nn.Linear(d, d)
        self.anchor_proj = nn.Sequential(nn.Linear(2, d), nn.GELU(), nn.Linear(d, d))
        self.point_fourier_proj = nn.Sequential(nn.Linear(8, d), nn.GELU(), nn.Linear(d, d))
        self.span_head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d // 2), nn.GELU(), nn.Linear(d // 2, 2))
        self.init_offset_head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d // 2), nn.GELU(), nn.Linear(d // 2, 2))
        self.layers = nn.ModuleList([
            CurvePointDecoderLayerV2(d, cfg.decoder_heads, cfg.point_ff_mult, cfg.dropout, num_scales=4, offsets=cfg.sample_offsets)
            for _ in range(cfg.decoder_layers)
        ])
        self.graph_refiner = CenterlineGraphRefiner(cfg)
        self.chamfer_refiner = ChamferDetailRefiner(cfg)
        self.deformable_traj_refiner = DeformableTrajectoryRefiner(cfg)
        self.ordered_traj_refiner = OrderedTrajectoryTransformerRefiner(cfg)
        self.endpoint_refiner = EndpointRefiner(cfg)

        self.class_head = nn.Linear(d, 2)
        nn.init.zeros_(self.class_head.bias)
        with torch.no_grad():
            self.class_head.bias[0].fill_(0.6)
            self.class_head.bias[1].fill_(-0.6)
        self.quality_head = nn.Linear(d, 1)
        self.count_head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d // 2), nn.GELU(), nn.Linear(d // 2, q + 1))
        self.mode_head = nn.Linear(d, 2)
        self.y_head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d // 2), nn.GELU(), nn.Linear(d // 2, 1))
        self.xy_refine_head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d // 2), nn.GELU(), nn.Linear(d // 2, 2))
        self.stroke_head = StrokeStateHead(d, cfg.num_stroke_states, cfg.dropout)
        self.width_head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d // 2), nn.GELU(), nn.Linear(d // 2, 1))
        self.tangent_head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d // 2), nn.GELU(), nn.Linear(d // 2, 2))
        self.uncertainty_head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d // 2), nn.GELU(), nn.Linear(d // 2, 1))
        self.style_embed = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, d))
        self.style_logits = nn.Linear(d, cfg.num_styles)
        self.junction_head = JunctionHeadV2(cfg)
        nn.init.zeros_(self.init_offset_head[-1].weight)
        nn.init.zeros_(self.init_offset_head[-1].bias)
        nn.init.zeros_(self.xy_refine_head[-1].weight)
        nn.init.zeros_(self.xy_refine_head[-1].bias)
        nn.init.zeros_(self.point_fourier_proj[-1].weight)
        nn.init.zeros_(self.point_fourier_proj[-1].bias)
        nn.init.zeros_(self.count_head[-1].weight)
        nn.init.zeros_(self.count_head[-1].bias)
        with torch.no_grad():
            self.count_head[-1].bias[min(5, q)].fill_(0.5)

    @staticmethod
    def _normalized_xy_grid(h: int, w: int, device: torch.device, dtype: torch.dtype) -> Tensor:
        ys = torch.linspace(0.0, 1.0, h, device=device, dtype=dtype)
        xs = torch.linspace(0.0, 1.0, w, device=device, dtype=dtype)
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")
        return torch.stack([xx.reshape(-1), yy.reshape(-1)], dim=-1)

    @staticmethod
    def _point_fourier(t: Tensor) -> Tensor:
        """Small ordered-coordinate encoding for point tokens.

        It plays the same practical role as conditional DETR sine encodings,
        but along the 1D curve parameter rather than image patches.  This gives
        the decoder an explicit sense of start, middle, end, and local
        direction without assuming a polar coordinate system.
        """
        angle1 = 2.0 * math.pi * t
        angle2 = 4.0 * math.pi * t
        centered = t - 0.5
        return torch.cat([
            t,
            centered,
            centered.abs(),
            centered.sign(),
            torch.sin(angle1),
            torch.cos(angle1),
            torch.sin(angle2),
            torch.cos(angle2),
        ], dim=-1)

    @staticmethod
    def _snap_to_centerline(
        polylines: Tensor,
        centerline_logits: Tensor,
        strength: float,
        radius: float,
        grid_size: int,
        iters: int,
        detach_centerline: bool,
        min_prob: float,
    ) -> Tensor:
        """Locally attract query points to the dense centerline probability map.

        Query regression has been the weak link in the small-set probes: the
        dense centerline head can identify true strokes, while the ordered query
        points often drift into smooth but wrong trajectories.  This module adds
        a light, differentiable local mean-shift step around each predicted
        point.  It keeps query identity and ordering, but lets the high-resolution
        centerline map provide sub-curve geometry.
        """
        if centerline_logits is None or float(strength) <= 0.0 or int(iters) <= 0:
            return polylines
        g = max(1, int(grid_size))
        if g <= 1 or float(radius) <= 0.0:
            return polylines
        if g % 2 == 0:
            g += 1

        center = torch.sigmoid(centerline_logits.float())
        if detach_centerline:
            center = center.detach()
        center = center.to(dtype=polylines.dtype)
        pts = polylines.clamp(0.0, 1.0)
        offsets_1d = torch.linspace(-float(radius), float(radius), g, device=pts.device, dtype=pts.dtype)
        oy, ox = torch.meshgrid(offsets_1d, offsets_1d, indexing="ij")
        offsets = torch.stack([ox.reshape(-1), oy.reshape(-1)], dim=-1).view(1, 1, 1, g * g, 2)

        for _ in range(int(iters)):
            candidates = (pts.unsqueeze(3) + offsets).clamp(0.0, 1.0)
            bsz, q, k, n, _ = candidates.shape
            sample_grid = candidates.mul(2.0).sub(1.0).reshape(bsz, q * k, n, 2)
            vals = F.grid_sample(
                center,
                sample_grid,
                mode="bilinear",
                padding_mode="border",
                align_corners=True,
            ).reshape(bsz, q, k, n)
            weights = vals.clamp_min(1e-6)
            snapped = (candidates * weights.unsqueeze(-1)).sum(dim=3) / weights.sum(dim=3, keepdim=True).clamp_min(1e-6)
            gate = ((vals.max(dim=3).values - float(min_prob)) / max(1.0 - float(min_prob), 1e-6)).clamp(0.0, 1.0)
            pts = (pts + float(strength) * gate.unsqueeze(-1) * (snapped - pts)).clamp(0.0, 1.0)
        return pts

    def _init_queries(self, feat: Tensor, centerline_logits: Optional[Tensor] = None) -> Tuple[Tensor, Tensor]:
        b, d, h, w = feat.shape
        q = self.cfg.num_queries
        init_logits = self.query_init_scorer(feat)
        if centerline_logits is not None and float(self.cfg.centerline_query_bias) != 0.0:
            guide = F.interpolate(centerline_logits.float(), size=(h, w), mode="bilinear", align_corners=False)
            if self.cfg.detach_centerline_query:
                guide = guide.detach()
            guide_prob = torch.sigmoid(guide).clamp(1e-4, 1.0 - 1e-4).to(dtype=feat.dtype)
            init_logits = init_logits + float(self.cfg.centerline_query_bias) * torch.logit(guide_prob)
        if q > 1 and float(self.cfg.query_band_prior_weight) != 0.0:
            yy = torch.linspace(0.0, 1.0, h, device=feat.device, dtype=feat.dtype).view(1, 1, h, 1)
            centers = torch.linspace(0.08, 0.92, q, device=feat.device, dtype=feat.dtype).view(1, q, 1, 1)
            sigma = max(float(self.cfg.query_band_sigma), 1e-3)
            band_prior = -((yy - centers) ** 2) / (2.0 * sigma * sigma)
            init_logits = init_logits + float(self.cfg.query_band_prior_weight) * band_prior
        attn = init_logits.flatten(2).softmax(dim=-1)
        feat_flat = feat.flatten(2)
        content = torch.einsum("bqn,bdn->bqd", attn, feat_flat)
        grid = self._normalized_xy_grid(h, w, feat.device, feat.dtype)
        anchors = torch.einsum("bqn,nc->bqc", attn, grid).clamp(0.0, 1.0)
        curve = self.query_base.weight.unsqueeze(0).expand(b, q, d) + self.content_proj(content) + self.anchor_proj(anchors)
        return curve, anchors

    def forward(
        self,
        fused: Tensor,
        pyramid: Sequence[Tensor],
        centerline_logits: Optional[Tensor] = None,
        edge_logits: Optional[Tensor] = None,
    ) -> Dict[str, Tensor]:
        b, d, _h, _w = fused.shape
        q, k = self.cfg.num_queries, self.cfg.num_points
        curve, anchors = self._init_queries(fused, centerline_logits=centerline_logits)
        t = torch.linspace(0.0, 1.0, k, device=fused.device, dtype=fused.dtype).view(1, 1, k, 1)
        point_fourier = self.point_fourier_proj(self._point_fourier(t))
        point = curve.unsqueeze(2) + self.point_pos.view(1, 1, k, d)
        point = point + float(self.cfg.point_fourier_scale) * point_fourier
        span = 0.12 + 0.88 * torch.sigmoid(self.span_head(curve)).unsqueeze(2)
        base_x_offset = (t - 0.5) * span[..., 0:1]
        base_offsets = torch.cat([base_x_offset, torch.zeros_like(base_x_offset)], dim=-1)
        init_offsets = 0.25 * torch.tanh(self.init_offset_head(point))
        coords = (anchors.unsqueeze(2) + base_offsets + init_offsets).clamp(0.0, 1.0)
        init_poly = coords

        for li, layer in enumerate(self.layers):
            step_scale = 0.14 / math.sqrt(li + 1.0)
            point, curve, coords = layer(point, curve, coords, pyramid, step_scale)

        y_delta = self.y_head(point).squeeze(-1)
        y_logits = torch.logit(coords[..., 1].clamp(1e-4, 1.0 - 1e-4)) + y_delta
        y_pred = torch.sigmoid(y_logits)
        mono = torch.cat([init_poly[..., 0:1], y_pred.unsqueeze(-1)], dim=-1)
        free = coords
        mode_logits = self.mode_head(curve)
        mode_prob = mode_logits.softmax(dim=-1)
        base_poly = torch.cat([free[..., 0:1], y_pred.unsqueeze(-1)], dim=-1)
        xy_residual = float(self.cfg.xy_refine_scale) * torch.tanh(self.xy_refine_head(point))
        pred_poly = base_poly + xy_residual
        pred_poly = pred_poly.clamp(0.0, 1.0)
        raw_poly = pred_poly
        deformable_debug: Dict[str, Tensor] = {}
        ordered_debug: Dict[str, Tensor] = {}
        if int(self.cfg.centerline_graph_refine_iters) > 0:
            pred_poly = self.graph_refiner(
                pred_poly,
                point,
                curve,
                pyramid,
                centerline_logits=centerline_logits,
            )
        if int(self.cfg.centerline_chamfer_refine_iters) > 0:
            pred_poly = self.chamfer_refiner(
                pred_poly,
                point,
                curve,
                pyramid,
                centerline_logits=centerline_logits,
            )
        if int(self.cfg.deformable_traj_refine_layers) > 0:
            pred_poly, deformable_debug = self.deformable_traj_refiner(
                pred_poly,
                point,
                curve,
                pyramid,
                centerline_logits=centerline_logits,
                edge_logits=edge_logits,
                return_debug=True,
            )
        if int(self.cfg.ordered_traj_refine_layers) > 0:
            pred_poly, ordered_debug = self.ordered_traj_refiner(
                pred_poly,
                point,
                curve,
                centerline_logits=centerline_logits,
                edge_logits=edge_logits,
                return_debug=True,
            )
        if int(self.cfg.endpoint_refine_iters) > 0:
            pred_poly = self.endpoint_refiner(
                pred_poly,
                point,
                curve,
                pyramid,
                centerline_logits=centerline_logits,
            )
        if centerline_logits is not None and float(self.cfg.centerline_snap_strength) > 0.0:
            pred_poly = self._snap_to_centerline(
                pred_poly,
                centerline_logits,
                strength=float(self.cfg.centerline_snap_strength),
                radius=float(self.cfg.centerline_snap_radius),
                grid_size=int(self.cfg.centerline_snap_grid),
                iters=int(self.cfg.centerline_snap_iters),
                detach_centerline=bool(self.cfg.centerline_snap_detach),
                min_prob=float(self.cfg.centerline_snap_min_prob),
            )
        tangent = F.normalize(self.tangent_head(point), dim=-1, eps=1e-6)
        vis_logits, state_logits = self.stroke_head(point)

        out = {
            "pred_logits": self.class_head(curve),
            "pred_quality": self.quality_head(curve).squeeze(-1),
            "pred_count_logits": self.count_head(curve.mean(dim=1)),
            "pred_polylines": pred_poly,
            "pred_polylines_raw": raw_poly,
            "pred_polylines_base": base_poly.clamp(0.0, 1.0),
            "pred_polylines_mono": mono.clamp(0.0, 1.0),
            "pred_polylines_free": free.clamp(0.0, 1.0),
            "mode_logits": mode_logits,
            "pred_visibility_logits": vis_logits,
            "pred_stroke_state_logits": state_logits,
            "pred_width": F.softplus(self.width_head(point).squeeze(-1)) + 1e-3,
            "pred_tangent": tangent,
            "pred_uncertainty": F.softplus(self.uncertainty_head(point).squeeze(-1)) + 1e-4,
            "style_embedding": F.normalize(self.style_embed(curve), dim=-1, eps=1e-6),
            "pred_style_logits": self.style_logits(curve),
            "pred_ref_points": anchors,
            "query_feats": curve,
        }
        out.update(deformable_debug)
        out.update(ordered_debug)
        out.update(self.junction_head(curve, fused))
        return out


class CenterlineRefineHead(nn.Module):
    """H/2 detail-aware head for very thin chart centerlines.

    The curve extraction task is unusually sensitive to 1-3 pixel shifts.  A
    single head on the H/4 fused feature map learns semantics, but it can lose
    the local stroke edges needed by publication figures.  This head fuses the
    semantic H/4 map with the encoder's H/2 stroke stream before the final
    logits are upsampled to image resolution.
    """

    def __init__(self, d_model: int, dropout: float = 0.0):
        super().__init__()
        self.low = nn.Sequential(
            ConvGNAct(d_model, d_model, 3, 1, 1),
            ResidualConvBlock(d_model, dropout),
        )
        self.high = nn.Sequential(
            ConvGNAct(d_model, d_model, 3, 1, 1),
            ResidualConvBlock(d_model, dropout),
        )
        self.fuse = nn.Sequential(
            ConvGNAct(d_model * 2, d_model, 3, 1, 1),
            ResidualConvBlock(d_model, dropout),
            nn.Conv2d(d_model, 1, 1),
        )

    def forward(self, fused_h4: Tensor, detail_h2: Tensor, out_hw: Tuple[int, int]) -> Tensor:
        low = F.interpolate(self.low(fused_h4), size=detail_h2.shape[-2:], mode="bilinear", align_corners=False)
        high = self.high(detail_h2)
        logits_h2 = self.fuse(torch.cat([low, high], dim=1))
        return F.interpolate(logits_h2, size=out_hw, mode="bilinear", align_corners=False)


# ---------------------------------------------------------------------------
# Full model
# ---------------------------------------------------------------------------


class PolyStrokeGraphNetV2(nn.Module):
    def __init__(self, cfg: PolyStrokeGraphV2Config = PolyStrokeGraphV2Config()):
        super().__init__()
        self.cfg = cfg
        self.encoder = StrokeContextEncoderV2(cfg)
        self.decoder = CurvePointDecoderV2(cfg)
        d = cfg.decoder_dim
        self.centerline_head = CenterlineRefineHead(d, cfg.dropout)
        self.endpoint_head = nn.Sequential(ConvGNAct(d, d, 3, 1, 1), nn.Conv2d(d, 1, 1))
        self.curve_head = nn.Sequential(ConvGNAct(d, d, 3, 1, 1), nn.Conv2d(d, 1, 1))
        self.direction_head = nn.Sequential(ConvGNAct(d, d, 3, 1, 1), nn.Conv2d(d, 2, 1))
        self.crossing_head = nn.Sequential(ConvGNAct(d, d, 3, 1, 1), nn.Conv2d(d, 1, 1))
        self.legend_head = nn.Sequential(ConvGNAct(d, d, 3, 1, 1), nn.Conv2d(d, 1, 1))
        self.boundary_head = nn.Sequential(ConvGNAct(d, d, 3, 1, 1), nn.Conv2d(d, 1, 1))
        self.query_ownership_head = QueryOwnershipHead(d, cfg.dropout) if cfg.enable_query_ownership else None
        self.rasterizer = SoftPolylineRasterizer(cfg.render_sigma_px, cfg.render_query_chunk, cfg.render_segment_chunk)

    def forward(self, images: Tensor) -> Dict[str, Tensor]:
        out_hw = images.shape[-2:]
        fused, pyramid, edge_logits_h2 = self.encoder(images)
        centerline_logits = self.centerline_head(fused, pyramid[0], out_hw)
        edge_logits = F.interpolate(edge_logits_h2, size=out_hw, mode="bilinear", align_corners=False) if edge_logits_h2 is not None else None
        if bool(getattr(self.cfg, "dense_only", False)):
            b = int(images.shape[0])
            q = int(self.cfg.num_queries)
            k = int(self.cfg.num_points)
            out = {
                # Keep a lightweight compatibility tensor so the existing
                # criterion/evaluator can infer polyline_points without running
                # the query decoder, trajectory refiners, or soft rasterizer.
                "pred_polylines": centerline_logits.new_zeros((b, q, k, 2)),
            }
        else:
            out = self.decoder(fused, pyramid, centerline_logits=centerline_logits, edge_logits=edge_logits)
            render_hw = (min(self.cfg.render_size, out_hw[0]), min(self.cfg.render_size, out_hw[1]))
            vis_prob = torch.sigmoid(out["pred_visibility_logits"])
            geo_low = self.rasterizer(out["pred_polylines"], None, render_hw)
            vis_low = self.rasterizer(out["pred_polylines"], vis_prob, render_hw)
            out["rendered_geo_low"] = geo_low
            out["rendered_visible_low"] = vis_low
            geo_logits_low = _safe_logit(geo_low) + float(self.cfg.mask_logit_bias)
            out["pred_masks"] = F.interpolate(geo_logits_low, size=out_hw, mode="bilinear", align_corners=False) if self.cfg.output_full_masks else geo_logits_low
        out["centerline_logits"] = centerline_logits
        out["endpoint_logits"] = F.interpolate(self.endpoint_head(fused), size=out_hw, mode="bilinear", align_corners=False)
        out["curve_logits"] = F.interpolate(self.curve_head(fused), size=out_hw, mode="bilinear", align_corners=False)
        out["direction_logits"] = F.interpolate(self.direction_head(fused), size=out_hw, mode="bilinear", align_corners=False)
        out["crossing_logits"] = F.interpolate(self.crossing_head(fused), size=out_hw, mode="bilinear", align_corners=False)
        out["legend_logits"] = F.interpolate(self.legend_head(fused), size=out_hw, mode="bilinear", align_corners=False)
        out["boundary_logits"] = F.interpolate(self.boundary_head(fused), size=out_hw, mode="bilinear", align_corners=False)
        if edge_logits is not None:
            out["edge_logits"] = edge_logits
        if self.query_ownership_head is not None and not bool(getattr(self.cfg, "dense_only", False)):
            out["query_ownership_logits"] = self.query_ownership_head(
                fused,
                out["query_feats"],
                centerline_logits=centerline_logits,
            )
        return out


# Backwards-friendly alias for scripts that expect PolyStrokeGraphNet.
PolyStrokeGraphNet = PolyStrokeGraphNetV2
PolyStrokeGraphConfig = PolyStrokeGraphV2Config


# ---------------------------------------------------------------------------
# Matching and criterion
# ---------------------------------------------------------------------------


def _linear_sum_assignment_torch(cost: Tensor) -> Tuple[Tensor, Tensor]:
    if cost.numel() == 0:
        z = torch.empty(0, dtype=torch.long, device=cost.device)
        return z, z
    if _scipy_lsa is not None:
        rows, cols = _scipy_lsa(cost.detach().float().cpu().numpy())
        return torch.as_tensor(rows, dtype=torch.long, device=cost.device), torch.as_tensor(cols, dtype=torch.long, device=cost.device)
    rows: List[int] = []
    cols: List[int] = []
    used_r, used_c = set(), set()
    flat = torch.argsort(cost.flatten())
    n_r, n_c = cost.shape
    for idx in flat.tolist():
        r = idx // n_c
        c = idx % n_c
        if r in used_r or c in used_c:
            continue
        rows.append(r); cols.append(c)
        used_r.add(r); used_c.add(c)
        if len(rows) >= min(n_r, n_c):
            break
    return torch.tensor(rows, dtype=torch.long, device=cost.device), torch.tensor(cols, dtype=torch.long, device=cost.device)


def _pairwise_polyline_cost(pred: Tensor, target: Tensor) -> Tensor:
    direct = (pred[:, None] - target[None]).abs().mean(dim=(-1, -2))
    rev = (pred[:, None] - target.flip(1)[None]).abs().mean(dim=(-1, -2))
    return torch.minimum(direct, rev)


def _pairwise_endpoint_cost(pred: Tensor, target: Tensor) -> Tensor:
    direct = (pred[:, None, [0, -1]] - target[None, :, [0, -1]]).abs().mean(dim=(-1, -2))
    rev_t = target.flip(1)
    rev = (pred[:, None, [0, -1]] - rev_t[None, :, [0, -1]]).abs().mean(dim=(-1, -2))
    return torch.minimum(direct, rev)


def _polyline_chamfer_loss(pred: Tensor, target: Tensor, max_points: int = 192) -> Tensor:
    if pred.numel() == 0:
        return pred.sum() * 0.0
    if pred.shape[1] > max_points:
        idx = torch.linspace(0, pred.shape[1] - 1, max_points, device=pred.device).round().long()
        pred = pred[:, idx]
        target = target[:, idx]
    dist = torch.cdist(pred.float(), target.float(), p=2)
    return 0.5 * (dist.min(dim=1).values.mean() + dist.min(dim=2).values.mean())


def _endpoint_band_loss(pred: Tensor, target: Tensor, beta: float = 0.02, spread: float = 0.080) -> Tensor:
    if pred.numel() == 0:
        return pred.sum() * 0.0
    k = int(pred.shape[1])
    t = torch.linspace(0.0, 1.0, k, device=pred.device, dtype=pred.dtype).view(1, k)
    weights = torch.exp(-torch.minimum(t, 1.0 - t) / max(float(spread), 1e-4))
    weights = weights / weights.mean().clamp_min(1e-6)
    loss = F.smooth_l1_loss(pred, target, beta=beta, reduction="none").mean(dim=-1)
    return (loss * weights).mean()


def _dice_loss_prob(prob: Tensor, target: Tensor, eps: float = 1e-6) -> Tensor:
    prob = prob.flatten(1)
    target = target.flatten(1)
    inter = (prob * target).sum(dim=1)
    denom = prob.sum(dim=1) + target.sum(dim=1)
    return (1.0 - (2.0 * inter + eps) / (denom + eps)).mean()


def _dice_loss_logits(logits: Tensor, target: Tensor) -> Tensor:
    return _dice_loss_prob(torch.sigmoid(logits), target.float())


def _resample_polyline_target(target: Tensor, num_points: int) -> Tensor:
    if target.shape[-2] == num_points:
        return target
    if target.numel() == 0:
        return target.new_zeros((*target.shape[:-2], num_points, 2))
    flat = target.reshape(-1, target.shape[-2], 2).transpose(1, 2)
    rs = F.interpolate(flat, size=num_points, mode="linear", align_corners=True).transpose(1, 2)
    return rs.reshape(*target.shape[:-2], num_points, 2)


def _resample_sequence_target(target: Tensor, num_points: int, mode: str = "linear") -> Tensor:
    if target.shape[-1] == num_points:
        return target
    flat = target.reshape(-1, 1, target.shape[-1]).float()
    if mode == "nearest":
        rs = F.interpolate(flat, size=num_points, mode="nearest")
    else:
        rs = F.interpolate(flat, size=num_points, mode="linear", align_corners=True)
    return rs.reshape(*target.shape[:-1], num_points)


class PolyStrokeGraphCriterionV2(nn.Module):
    def __init__(
        self,
        cfg: PolyStrokeGraphV2Config,
        weights: PolyStrokeLossWeightsV2 = PolyStrokeLossWeightsV2(),
        estimate_visibility: bool = True,
    ):
        super().__init__()
        self.cfg = cfg
        self.weights = weights
        self.estimate_visibility = bool(estimate_visibility)
        self.rasterizer = SoftPolylineRasterizer(cfg.render_sigma_px, cfg.render_query_chunk, cfg.render_segment_chunk)

    def _prepare_targets(self, outputs: Dict[str, Tensor], targets: Dict[str, Tensor]) -> Dict[str, Tensor]:
        if "gt_polylines_norm" in targets and "gt_pair_rel" in targets and "gt_junction_curve" in targets:
            return targets
        b = outputs["pred_polylines"].shape[0]
        h = targets["centerline_mask"].shape[-2] if "centerline_mask" in targets else outputs["pred_masks"].shape[-2]
        w = targets["centerline_mask"].shape[-1] if "centerline_mask" in targets else outputs["pred_masks"].shape[-1]
        dummy_images = outputs["pred_polylines"].new_zeros((b, 3, h, w))
        return enrich_targets_for_polystrokegraph_v2(dummy_images, targets, self.cfg.max_junctions, estimate_visibility=False)

    def _match(self, outputs: Dict[str, Tensor], targets: Dict[str, Tensor]) -> List[Tuple[Tensor, Tensor]]:
        pred = outputs["pred_polylines"]
        logits = outputs["pred_logits"]
        gt_all = _resample_polyline_target(targets["gt_polylines_norm"], pred.shape[2])
        valid = targets.get("gt_polyline_valid", targets.get("instance_valid"))
        if valid is None:
            valid = (gt_all.abs().sum(dim=(2, 3)) > 0).float()
        valid = valid.to(pred.device) > 0.5
        cls_prob = logits.softmax(dim=-1)[..., 1]
        results: List[Tuple[Tensor, Tensor]] = []
        for b in range(pred.shape[0]):
            keep = valid[b]
            gt = gt_all[b, keep]
            if gt.numel() == 0:
                z = torch.empty(0, dtype=torch.long, device=pred.device)
                results.append((z, z))
                continue
            geom = _pairwise_polyline_cost(pred[b], gt)
            endpoint = _pairwise_endpoint_cost(pred[b], gt)
            cls_cost = -cls_prob[b].clamp_min(1e-6).log().unsqueeze(1).expand_as(geom)
            # Geometry dominates because final task is trajectory extraction.
            cost = 7.0 * geom + 2.0 * endpoint + 0.3 * cls_cost
            src, tgt_local = _linear_sum_assignment_torch(cost)
            tgt_global = torch.where(keep)[0][tgt_local]
            results.append((src, tgt_global))
        return results

    def _classification_loss(self, outputs: Dict[str, Tensor], indices: List[Tuple[Tensor, Tensor]]) -> Tensor:
        logits = outputs["pred_logits"]
        labels = torch.zeros(logits.shape[:2], dtype=torch.long, device=logits.device)
        for b, (src, _tgt) in enumerate(indices):
            if src.numel() > 0:
                labels[b, src] = 1
        weight = logits.new_tensor([self.weights.no_object, 1.0])
        return F.cross_entropy(logits.reshape(-1, 2), labels.reshape(-1), weight=weight)

    def _quality_loss(self, outputs: Dict[str, Tensor], targets: Dict[str, Tensor], indices: List[Tuple[Tensor, Tensor]], zero: Tensor) -> Tensor:
        """Train pred_quality as a ranking score for extracted trajectories.

        Every query gets a soft target from its nearest GT trajectory.  Earlier
        versions assigned 0 to unmatched queries, but v24 showed that useful
        oracle queries often were not the Hungarian positives; training quality
        only on matched queries taught the selector to ignore those candidates.
        """
        if "pred_quality" not in outputs:
            return zero
        qlog = outputs["pred_quality"]
        qtar, _cost, _ep = self._query_quality_targets(outputs, targets, zero)
        if qtar.numel() == 0:
            return zero
        return F.binary_cross_entropy_with_logits(qlog, qtar.detach())

    def _query_quality_targets(self, outputs: Dict[str, Tensor], targets: Dict[str, Tensor], zero: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        pred = outputs["pred_polylines"]
        gt_all = targets["gt_polylines_norm"]
        valid = targets.get("gt_polyline_valid", targets.get("instance_valid"))
        if valid is None:
            valid = (gt_all.abs().sum(dim=(2, 3)) > 0).float()
        valid = valid.to(pred.device) > 0.5
        qtar = torch.zeros(pred.shape[:2], dtype=pred.dtype, device=pred.device)
        best_cost = torch.full_like(qtar, 1.0)
        best_endpoint = torch.full_like(qtar, 1.0)
        for b in range(pred.shape[0]):
            gt = gt_all[b, valid[b]]
            if gt.numel() == 0:
                continue
            geom = _pairwise_polyline_cost(pred[b], gt)
            endpoint = _pairwise_endpoint_cost(pred[b], gt)
            cost = 0.65 * geom + 0.35 * endpoint
            best_cost_b, _best_idx = cost.min(dim=1)
            best_endpoint_b = endpoint.min(dim=1).values
            best_cost[b] = best_cost_b.to(dtype=best_cost.dtype)
            best_endpoint[b] = best_endpoint_b.to(dtype=best_endpoint.dtype)
            # Endpoint error is the dominant failure mode, so fold it into the
            # target.  The floor keeps near-miss candidates rankable instead of
            # collapsing all quality labels to zero.
            target = torch.exp(-9.0 * best_cost_b - 3.0 * best_endpoint_b).clamp(0.0, 1.0)
            qtar[b] = torch.where(target > 0.03, target, torch.zeros_like(target)).to(dtype=qtar.dtype)
        return qtar, best_cost, best_endpoint

    def _score_rank_loss(self, outputs: Dict[str, Tensor], targets: Dict[str, Tensor], indices: List[Tuple[Tensor, Tensor]], zero: Tensor) -> Tensor:
        """Pairwise ranking loss for true curve queries versus hard negatives.

        Train the same score used at inference to rank geometry-good queries
        above geometry-bad ones.  Positives are selected from the soft quality
        targets over all queries, not only the Hungarian matches.
        """
        logits = outputs["pred_logits"]
        score = logits[..., 1] - logits[..., 0]
        if "pred_quality" in outputs:
            score = score + outputs["pred_quality"]
        qtar, _cost, _ep = self._query_quality_targets(outputs, targets, zero)
        losses: List[Tensor] = []
        if qtar is not None:
            qtar = qtar.detach()
        for b in range(score.shape[0]):
            if qtar is None:
                continue
            target = qtar[b]
            if int(target.numel()) < 2:
                continue
            pos_k = max(1, min(6, int((target > 0.08).sum().item())))
            pos_idx = torch.topk(target, k=pos_k).indices
            neg_mask = torch.ones_like(target, dtype=torch.bool)
            neg_mask[pos_idx] = False
            neg_idx_all = torch.where(neg_mask)[0]
            if neg_idx_all.numel() == 0:
                continue
            neg_scores = score[b, neg_idx_all]
            hard_k = min(int(neg_idx_all.numel()), max(4, pos_k * 3))
            hard_local = torch.topk(neg_scores, k=hard_k).indices
            neg_idx = neg_idx_all[hard_local]
            pos_score = score[b, pos_idx]
            neg_score = score[b, neg_idx]
            gap = (target[pos_idx][:, None] - target[neg_idx][None, :]).clamp_min(0.05)
            margin = 0.40 + 1.50 * gap
            losses.append((F.softplus(margin - (pos_score[:, None] - neg_score[None, :])) * gap).mean())
        if not losses:
            return zero
        return torch.stack(losses).mean()

    def _query_coverage_losses(self, outputs: Dict[str, Tensor], targets: Dict[str, Tensor], zero: Tensor) -> Tuple[Tensor, Tensor]:
        pred = outputs["pred_polylines"]
        gt_all = targets["gt_polylines_norm"]
        valid = targets.get("gt_polyline_valid", targets.get("instance_valid"))
        if valid is None:
            valid = (gt_all.abs().sum(dim=(2, 3)) > 0).float()
        valid = valid.to(pred.device) > 0.5
        cov_losses: List[Tensor] = []
        ep_losses: List[Tensor] = []
        tau = 0.035
        for b in range(pred.shape[0]):
            gt = gt_all[b, valid[b]]
            if gt.numel() == 0:
                continue
            p = pred[b]
            direct_geom = (p[:, None] - gt[None]).abs().mean(dim=(-1, -2))
            rev_gt = gt.flip(1)
            rev_geom = (p[:, None] - rev_gt[None]).abs().mean(dim=(-1, -2))
            geom = torch.minimum(direct_geom, rev_geom)
            direct_ep = (p[:, None, [0, -1]] - gt[None, :, [0, -1]]).abs().mean(dim=(-1, -2))
            rev_ep = (p[:, None, [0, -1]] - rev_gt[None, :, [0, -1]]).abs().mean(dim=(-1, -2))
            endpoint = torch.minimum(direct_ep, rev_ep)
            soft_geom = (-float(tau) * torch.logsumexp(-geom / float(tau), dim=0)).clamp_min(0.0)
            soft_ep = (-float(tau) * torch.logsumexp(-endpoint / float(tau), dim=0)).clamp_min(0.0)
            cov_losses.append(soft_geom.mean())
            ep_losses.append(soft_ep.mean())
        if not cov_losses:
            return zero, zero
        return torch.stack(cov_losses).mean(), torch.stack(ep_losses).mean()

    def _count_loss(self, outputs: Dict[str, Tensor], targets: Dict[str, Tensor], zero: Tensor) -> Tensor:
        """Calibrate the number of active curve queries.

        The quick-overfit probe showed good rough geometry but nearly every
        query remained above threshold.  This loss uses only existing curve
        annotations: the sum of curve probabilities should match the number of
        valid GT polylines in each image.
        """
        if "pred_logits" not in outputs:
            return zero
        valid = targets.get("gt_polyline_valid", targets.get("instance_valid"))
        if valid is None:
            valid = (targets["gt_polylines_norm"].abs().sum(dim=(2, 3)) > 0).float()
        gt_count = valid.to(outputs["pred_logits"].device).float().sum(dim=1)
        curve_prob = outputs["pred_logits"].softmax(dim=-1)[..., 1]
        pred_count = curve_prob.sum(dim=1)
        loss = F.smooth_l1_loss(pred_count, gt_count, beta=1.0)
        if "pred_count_logits" in outputs:
            count_logits = outputs["pred_count_logits"]
            max_count = count_logits.shape[-1] - 1
            gt_cls = gt_count.round().long().clamp(0, max_count)
            count_classes = torch.arange(
                count_logits.shape[-1],
                device=count_logits.device,
                dtype=count_logits.dtype,
            )
            count_prob = count_logits.softmax(dim=-1)
            expected_count = (count_prob * count_classes.view(1, -1)).sum(dim=-1)
            loss = loss + F.cross_entropy(count_logits.float(), gt_cls)
            loss = loss + 0.50 * F.smooth_l1_loss(expected_count, gt_count.to(expected_count.dtype), beta=1.0)
        return loss

    def _instance_separation_loss(
        self,
        outputs: Dict[str, Tensor],
        indices: List[Tuple[Tensor, Tensor]],
        zero: Tensor,
    ) -> Tensor:
        """Discourage multiple matched queries from collapsing onto one trace."""
        pred = outputs["pred_polylines"]
        penalties: List[Tensor] = []
        margin = float(getattr(self.cfg, "instance_sep_margin", 0.018))
        for b, (src, _tgt) in enumerate(indices):
            if src.numel() < 2:
                continue
            p = pred[b, src]
            dist = _pairwise_polyline_cost(p, p)
            eye = torch.eye(dist.shape[0], dtype=torch.bool, device=dist.device)
            sep = dist[~eye]
            if sep.numel() > 0:
                penalties.append(F.relu(margin - sep).mean())
        if not penalties:
            return zero
        return torch.stack(penalties).mean()

    def _centerline_pull_loss(
        self,
        outputs: Dict[str, Tensor],
        indices: List[Tuple[Tensor, Tensor]],
        zero: Tensor,
    ) -> Tensor:
        """Encourage matched query points to lie on dense centerline evidence.

        This loss is intentionally label-free beyond the existing polyline
        matching: it samples the frozen/high-confidence centerline map at the
        query coordinates.  The gradient flows to the coordinates through
        ``grid_sample``, making it a geometry prior rather than another mask
        segmentation target.
        """
        if "centerline_logits" not in outputs:
            return zero
        poly_src = outputs.get("pred_polylines_raw", outputs["pred_polylines"])
        pred_poly, _tgt, _meta = self._collect_matched(poly_src, indices, None)
        if pred_poly.numel() == 0:
            return zero
        center_prob = torch.sigmoid(outputs["centerline_logits"].float()).detach()
        center_prob = center_prob.to(dtype=pred_poly.dtype)
        # grid_sample expects B-local grids.  Matched curves may come from
        # different batch items, so sample each image separately.
        losses: List[Tensor] = []
        for b, (src, _tgt_idx) in enumerate(indices):
            if src.numel() == 0:
                continue
            poly = poly_src[b, src].clamp(0.0, 1.0)
            grid = poly.mul(2.0).sub(1.0).view(1, src.numel(), poly.shape[1], 2)
            prob = F.grid_sample(
                center_prob[b : b + 1],
                grid,
                mode="bilinear",
                padding_mode="border",
                align_corners=True,
            ).view(src.numel(), poly.shape[1])
            losses.append(-torch.log(prob.clamp_min(1e-4)).mean())
        if not losses:
            return zero
        return torch.stack(losses).mean()

    def _ownership_losses(
        self,
        outputs: Dict[str, Tensor],
        targets: Dict[str, Tensor],
        indices: List[Tuple[Tensor, Tensor]],
        zero: Tensor,
    ) -> Tuple[Tensor, Tensor]:
        if "query_ownership_logits" not in outputs or "instance_masks" not in targets:
            return zero, zero
        logits = outputs["query_ownership_logits"].float()
        inst = targets["instance_masks"].float()
        if inst.dim() != 4 or inst.shape[0] != logits.shape[0]:
            return zero, zero
        bsz, num_inst = inst.shape[:2]
        h, w = logits.shape[-2:]
        inst_low = F.interpolate(
            inst.reshape(bsz * num_inst, 1, inst.shape[-2], inst.shape[-1]),
            size=(h, w),
            mode="bilinear",
            align_corners=False,
        ).reshape(bsz, num_inst, h, w).clamp(0.0, 1.0)
        inst_low = (inst_low > 0.05).float()

        target_q = torch.zeros_like(logits)
        for b, (src, tgt) in enumerate(indices):
            if src.numel() == 0:
                continue
            keep = tgt < num_inst
            if bool(keep.any()):
                target_q[b, src[keep]] = inst_low[b, tgt[keep]]

        pos = target_q.sum()
        if float(pos.detach().cpu()) <= 0.0:
            return F.binary_cross_entropy_with_logits(logits, target_q), zero
        neg = target_q.numel() - pos
        pos_weight = (neg / pos.clamp_min(1.0)).clamp(1.0, 80.0).detach()
        bce = F.binary_cross_entropy_with_logits(logits, target_q, pos_weight=pos_weight)

        prob = torch.sigmoid(logits)
        flat_target = target_q.flatten(2)
        flat_prob = prob.flatten(2)
        active = flat_target.sum(dim=-1) > 0.0
        if bool(active.any()):
            p = flat_prob[active]
            t = flat_target[active]
            inter = (p * t).sum(dim=-1)
            dice = 1.0 - (2.0 * inter + 1.0) / (p.sum(dim=-1) + t.sum(dim=-1) + 1.0)
            ownership = bce + dice.mean()
            skeleton_recall = -(torch.log(p.clamp_min(1e-4)) * t).sum() / t.sum().clamp_min(1.0)
        else:
            ownership = bce
            skeleton_recall = zero
        return ownership, skeleton_recall

    def _collect_matched(self, tensor: Tensor, indices: List[Tuple[Tensor, Tensor]], target_tensor: Optional[Tensor] = None) -> Tuple[Tensor, Optional[Tensor], List[Tuple[int, Tensor, Tensor]]]:
        preds: List[Tensor] = []
        tgts: List[Tensor] = []
        meta: List[Tuple[int, Tensor, Tensor]] = []
        for b, (src, tgt) in enumerate(indices):
            if src.numel() == 0:
                continue
            preds.append(tensor[b, src])
            if target_tensor is not None:
                tgts.append(target_tensor[b, tgt])
            meta.append((b, src, tgt))
        if preds:
            pred_cat = torch.cat(preds, dim=0)
            tgt_cat = torch.cat(tgts, dim=0) if target_tensor is not None else None
            return pred_cat, tgt_cat, meta
        empty = tensor.new_zeros((0, *tensor.shape[2:]))
        return empty, None, meta

    def forward(self, outputs: Dict[str, Tensor], targets: Dict[str, Tensor]) -> Dict[str, Tensor]:
        targets = self._prepare_targets(outputs, targets)
        device = outputs["pred_polylines"].device
        targets = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in targets.items()}
        num_points = outputs["pred_polylines"].shape[2]
        targets["gt_polylines_norm"] = _resample_polyline_target(targets["gt_polylines_norm"].float(), num_points)
        targets["gt_tangents"] = polyline_tangents(targets["gt_polylines_norm"])
        if "gt_visibility" in targets:
            targets["gt_visibility"] = _resample_sequence_target(targets["gt_visibility"].float(), num_points, mode="linear")
        else:
            targets["gt_visibility"] = torch.ones(targets["gt_polylines_norm"].shape[:3], device=device)
        if "gt_visibility_conf" in targets:
            targets["gt_visibility_conf"] = _resample_sequence_target(targets["gt_visibility_conf"].float(), num_points, mode="linear")
        else:
            targets["gt_visibility_conf"] = torch.ones_like(targets["gt_visibility"])
        state_key = "gt_stroke_state" if "gt_stroke_state" in targets else "gt_visibility_state"
        if state_key in targets:
            targets["gt_visibility_state"] = _resample_sequence_target(
                targets[state_key].float(), num_points, mode="nearest"
            ).long().clamp(0, self.cfg.num_stroke_states - 1)
        else:
            targets["gt_visibility_state"] = torch.where(targets["gt_visibility"] > 0.5, torch.zeros_like(targets["gt_visibility"], dtype=torch.long), torch.ones_like(targets["gt_visibility"], dtype=torch.long))
        valid_for_mode = targets.get("gt_polyline_valid", targets.get("instance_valid", torch.ones(targets["gt_polylines_norm"].shape[:2], device=device))).float()
        targets["gt_mode_labels"] = monotonic_mode_labels(targets["gt_polylines_norm"], valid_for_mode)

        query_loss_active = any(
            float(getattr(self.weights, name, 0.0)) != 0.0
            for name in (
                "cls", "quality", "geom", "endpoint", "endpoint_band", "chamfer", "tangent", "uncertainty",
                "visible", "stroke_state", "render_geo", "render_visible", "smooth", "mode",
                "score_rank", "instance_sep", "centerline_pull", "query_coverage", "endpoint_coverage",
                "ownership", "ownership_skeleton",
                "junction_pair", "junction_membership", "style",
            )
        )
        if query_loss_active:
            indices = self._match(outputs, targets)
        else:
            empty = torch.empty(0, dtype=torch.long, device=device)
            indices = [(empty, empty) for _ in range(outputs["pred_polylines"].shape[0])]
        losses: Dict[str, Tensor] = {}
        zero = outputs["pred_polylines"].sum() * 0.0
        losses["cls"] = (
            self._classification_loss(outputs, indices)
            if float(self.weights.cls) != 0.0 else zero
        )
        losses["quality"] = (
            self._quality_loss(outputs, targets, indices, zero)
            if float(self.weights.quality) != 0.0 else zero
        )
        losses["count"] = (
            self._count_loss(outputs, targets, zero)
            if float(self.weights.count) != 0.0 else zero
        )
        losses["score_rank"] = (
            self._score_rank_loss(outputs, targets, indices, zero)
            if float(getattr(self.weights, "score_rank", 0.0)) != 0.0 else zero
        )
        losses["instance_sep"] = (
            self._instance_separation_loss(outputs, indices, zero)
            if float(getattr(self.weights, "instance_sep", 0.0)) != 0.0 else zero
        )
        losses["centerline_pull"] = (
            self._centerline_pull_loss(outputs, indices, zero)
            if float(getattr(self.weights, "centerline_pull", 0.0)) != 0.0 else zero
        )
        if (
            float(getattr(self.weights, "query_coverage", 0.0)) != 0.0
            or float(getattr(self.weights, "endpoint_coverage", 0.0)) != 0.0
        ):
            losses["query_coverage"], losses["endpoint_coverage"] = self._query_coverage_losses(outputs, targets, zero)
        else:
            losses["query_coverage"] = zero
            losses["endpoint_coverage"] = zero
        if (
            float(getattr(self.weights, "ownership", 0.0)) != 0.0
            or float(getattr(self.weights, "ownership_skeleton", 0.0)) != 0.0
        ):
            losses["ownership"], losses["ownership_skeleton"] = self._ownership_losses(outputs, targets, indices, zero)
        else:
            losses["ownership"] = zero
            losses["ownership_skeleton"] = zero

        pred_poly, tgt_poly, _meta = self._collect_matched(outputs["pred_polylines"], indices, targets["gt_polylines_norm"])
        if pred_poly.numel() == 0 or tgt_poly is None:
            for key in (
                "geom", "endpoint", "endpoint_band", "chamfer", "tangent", "uncertainty", "visible", "stroke_state",
                "render_geo", "render_visible", "smooth", "mode",
            ):
                losses[key] = zero
        else:
            direct = (pred_poly - tgt_poly).abs().mean(dim=(1, 2))
            rev_tgt = tgt_poly.flip(1)
            rev = (pred_poly - rev_tgt).abs().mean(dim=(1, 2))
            use_rev = rev < direct
            tgt_best = torch.where(use_rev.view(-1, 1, 1), rev_tgt, tgt_poly)
            losses["geom"] = (
                F.smooth_l1_loss(pred_poly, tgt_best, beta=0.02)
                if float(self.weights.geom) != 0.0 else zero
            )
            losses["endpoint"] = (
                F.smooth_l1_loss(pred_poly[:, [0, -1]], tgt_best[:, [0, -1]], beta=0.02)
                if float(self.weights.endpoint) != 0.0 else zero
            )
            losses["endpoint_band"] = (
                _endpoint_band_loss(pred_poly, tgt_best, beta=0.02, spread=float(self.cfg.endpoint_refine_spread))
                if float(getattr(self.weights, "endpoint_band", 0.0)) != 0.0 else zero
            )
            losses["chamfer"] = (
                _polyline_chamfer_loss(pred_poly, tgt_best, max_points=min(192, int(pred_poly.shape[1])))
                if float(self.weights.chamfer) != 0.0 else zero
            )

            if float(self.weights.tangent) == 0.0:
                losses["tangent"] = zero
            else:
                pred_tan, tgt_tan, _ = self._collect_matched(outputs["pred_tangent"], indices, targets["gt_tangents"])
                if tgt_tan is not None and pred_tan.numel() > 0:
                    tgt_tan_best = torch.where(use_rev.view(-1, 1, 1), -tgt_tan.flip(1), tgt_tan)
                    losses["tangent"] = (1.0 - (pred_tan * tgt_tan_best).sum(dim=-1).abs()).mean()
                else:
                    losses["tangent"] = zero

            if float(self.weights.uncertainty) == 0.0:
                losses["uncertainty"] = zero
            else:
                pred_unc, _, _ = self._collect_matched(outputs["pred_uncertainty"], indices, None)
                if pred_unc.numel() > 0:
                    point_err = (pred_poly - tgt_best).abs().mean(dim=-1).detach()
                    losses["uncertainty"] = (point_err / pred_unc.clamp_min(1e-4) + pred_unc.clamp_min(1e-4).log()).mean()
                else:
                    losses["uncertainty"] = zero

            if float(self.weights.visible) == 0.0:
                losses["visible"] = zero
            else:
                pred_vis, tgt_vis, _ = self._collect_matched(outputs["pred_visibility_logits"], indices, targets["gt_visibility"])
                _pred_vis2, tgt_conf, _ = self._collect_matched(outputs["pred_visibility_logits"], indices, targets["gt_visibility_conf"])
                if tgt_vis is not None and tgt_conf is not None and pred_vis.numel() > 0:
                    bce = F.binary_cross_entropy_with_logits(pred_vis, tgt_vis.float(), reduction="none")
                    losses["visible"] = (bce * tgt_conf.float()).sum() / tgt_conf.float().sum().clamp_min(1.0)
                else:
                    losses["visible"] = zero

            if float(self.weights.stroke_state) == 0.0:
                losses["stroke_state"] = zero
            else:
                pred_state, tgt_state, _ = self._collect_matched(outputs["pred_stroke_state_logits"], indices, targets["gt_visibility_state"])
                if tgt_state is not None and pred_state.numel() > 0:
                    tgt_state = tgt_state.reshape(-1).long().clamp(0, pred_state.shape[-1] - 1)
                    losses["stroke_state"] = F.cross_entropy(pred_state.reshape(-1, pred_state.shape[-1]), tgt_state)
                else:
                    losses["stroke_state"] = zero

            if float(self.weights.mode) == 0.0:
                losses["mode"] = zero
            else:
                pred_mode, tgt_mode, _ = self._collect_matched(outputs["mode_logits"], indices, targets["gt_mode_labels"])
                if tgt_mode is not None and pred_mode.numel() > 0:
                    tgt_mode = tgt_mode.long().clamp(0, pred_mode.shape[-1] - 1)
                    losses["mode"] = F.cross_entropy(pred_mode, tgt_mode)
                else:
                    losses["mode"] = zero

            # Render consistency is vector-to-vector: render GT trajectories and
            # visible sequences rather than supervising the main output as a mask
            # segmentation task.  This keeps the final objective on trajectory.
            render_hw = outputs["rendered_geo_low"].shape[-2:]
            gt_geo_all = self.rasterizer(targets["gt_polylines_norm"], None, render_hw)
            gt_vis_all = self.rasterizer(targets["gt_polylines_norm"], targets["gt_visibility"], render_hw)
            pred_geo, tgt_geo, _ = self._collect_matched(outputs["rendered_geo_low"], indices, gt_geo_all)
            pred_vis_mask, tgt_vis_mask, _ = self._collect_matched(outputs["rendered_visible_low"], indices, gt_vis_all)
            if float(self.weights.render_geo) == 0.0 and float(self.weights.render_visible) == 0.0:
                losses["render_geo"] = zero
                losses["render_visible"] = zero
            elif tgt_geo is not None and pred_geo.numel() > 0:
                # BCELoss on probabilities is explicitly blocked by CUDA AMP.
                # Keep the differentiable raster loss, but evaluate it in fp32.
                with torch.amp.autocast(pred_geo.device.type, enabled=False):
                    pred_geo_f = pred_geo.float().clamp(1e-4, 1.0 - 1e-4)
                    tgt_geo_f = tgt_geo.float()
                    pred_vis_f = pred_vis_mask.float().clamp(1e-4, 1.0 - 1e-4)
                    tgt_vis_f = tgt_vis_mask.float()
                    losses["render_geo"] = F.binary_cross_entropy(pred_geo_f, tgt_geo_f) + _dice_loss_prob(pred_geo_f, tgt_geo_f)
                    losses["render_visible"] = F.binary_cross_entropy(pred_vis_f, tgt_vis_f) + 0.5 * _dice_loss_prob(pred_vis_f, tgt_vis_f)
            else:
                losses["render_geo"] = zero
                losses["render_visible"] = zero

            if float(self.weights.smooth) != 0.0 and pred_poly.shape[1] >= 3:
                curv = pred_poly[:, 2:] - 2.0 * pred_poly[:, 1:-1] + pred_poly[:, :-2]
                # Very low weight: enough to suppress unstable zigzags, not enough
                # to erase real experimental curve variations.
                losses["smooth"] = curv.abs().mean()
            else:
                losses["smooth"] = zero

        losses["dense_centerline"] = (
            self._dense_centerline_loss(outputs, targets, zero)
            if float(self.weights.dense_centerline) != 0.0 else zero
        )
        losses["dense_endpoint"] = (
            self._dense_endpoint_loss(outputs, targets, zero)
            if float(getattr(self.weights, "dense_endpoint", 0.0)) != 0.0 else zero
        )
        losses["line_edge"] = (
            self._line_edge_loss(outputs, targets, zero)
            if float(getattr(self.weights, "line_edge", 0.0)) != 0.0 else zero
        )
        losses["dense_curve"] = (
            self._dense_curve_loss(outputs, targets, zero)
            if float(self.weights.dense_curve) != 0.0 else zero
        )
        losses["direction"] = (
            self._direction_loss(outputs, targets, zero)
            if float(self.weights.direction) != 0.0 else zero
        )
        losses["dense_crossing"] = (
            self._dense_crossing_loss(outputs, targets, zero)
            if float(self.weights.dense_crossing) != 0.0 else zero
        )
        losses["dense_legend"] = (
            self._dense_legend_loss(outputs, targets, zero)
            if float(getattr(self.weights, "dense_legend", 0.0)) != 0.0 else zero
        )
        losses["legend_suppress"] = (
            self._legend_suppress_loss(outputs, targets, zero)
            if float(getattr(self.weights, "legend_suppress", 0.0)) != 0.0 else zero
        )
        losses["junction_pair"] = (
            self._junction_pair_loss(outputs, targets, indices, zero)
            if float(self.weights.junction_pair) != 0.0 else zero
        )
        losses["junction_point"] = (
            self._junction_point_loss(outputs, targets, zero)
            if float(self.weights.junction_point) != 0.0 else zero
        )
        losses["junction_membership"] = (
            self._junction_membership_loss(outputs, targets, indices, zero)
            if float(self.weights.junction_membership) != 0.0 else zero
        )

        if "gt_style_labels" in targets and self.weights.style > 0:
            pred_style, tgt_style, _ = self._collect_matched(outputs["pred_style_logits"], indices, targets["gt_style_labels"])
            losses["style"] = F.cross_entropy(pred_style, tgt_style.long()) if tgt_style is not None and pred_style.numel() > 0 else zero
        else:
            losses["style"] = zero

        weighted = {
            "cls": self.weights.cls,
            "quality": self.weights.quality,
            "count": self.weights.count,
            "score_rank": getattr(self.weights, "score_rank", 0.0),
            "instance_sep": getattr(self.weights, "instance_sep", 0.0),
            "centerline_pull": getattr(self.weights, "centerline_pull", 0.0),
            "query_coverage": getattr(self.weights, "query_coverage", 0.0),
            "endpoint_coverage": getattr(self.weights, "endpoint_coverage", 0.0),
            "ownership": getattr(self.weights, "ownership", 0.0),
            "ownership_skeleton": getattr(self.weights, "ownership_skeleton", 0.0),
            "mode": self.weights.mode,
            "geom": self.weights.geom,
            "endpoint": self.weights.endpoint,
            "endpoint_band": getattr(self.weights, "endpoint_band", 0.0),
            "chamfer": self.weights.chamfer,
            "tangent": self.weights.tangent,
            "uncertainty": self.weights.uncertainty,
            "visible": self.weights.visible,
            "stroke_state": self.weights.stroke_state,
            "render_geo": self.weights.render_geo,
            "render_visible": self.weights.render_visible,
            "dense_centerline": self.weights.dense_centerline,
            "dense_endpoint": getattr(self.weights, "dense_endpoint", 0.0),
            "line_edge": getattr(self.weights, "line_edge", 0.0),
            "dense_curve": self.weights.dense_curve,
            "direction": self.weights.direction,
            "dense_crossing": self.weights.dense_crossing,
            "dense_legend": getattr(self.weights, "dense_legend", 0.0),
            "legend_suppress": getattr(self.weights, "legend_suppress", 0.0),
            "junction_pair": self.weights.junction_pair,
            "junction_point": self.weights.junction_point,
            "junction_membership": self.weights.junction_membership,
            "smooth": self.weights.smooth,
            "style": self.weights.style,
        }
        total = zero
        for k, w in weighted.items():
            if float(w) != 0.0:
                total = total + float(w) * losses.get(k, zero)
        losses["total"] = total
        return losses

    def _dense_centerline_loss(self, outputs: Dict[str, Tensor], targets: Dict[str, Tensor], zero: Tensor) -> Tensor:
        if "centerline_logits" not in outputs or "centerline_mask" not in targets:
            return zero
        logits = outputs["centerline_logits"].float()
        hard = targets["centerline_mask"].float()
        soft = targets.get("centerline_soft_mask", hard).float()
        if hard.dim() == 3:
            hard = hard.unsqueeze(1)
        if soft.dim() == 3:
            soft = soft.unsqueeze(1)
        if hard.shape[-2:] != logits.shape[-2:]:
            hard = F.interpolate(hard, size=logits.shape[-2:], mode="nearest")
        if soft.shape[-2:] != logits.shape[-2:]:
            soft = F.interpolate(soft, size=logits.shape[-2:], mode="bilinear", align_corners=False)
        hard = (hard > 0.5).float()
        soft = soft.clamp(0.0, 1.0)

        # Thin centerlines occupy far below 1% of chart pixels.  Plain BCE is
        # dominated by background and drives the head toward empty masks.  Use a
        # per-image positive weight, but apply it through the soft heatmap so
        # near-center pixels are also useful supervision after resizing.
        dims = (1, 2, 3)
        pos = hard.sum(dim=dims, keepdim=True)
        total = hard[0:1].numel()
        pos_weight = ((float(total) - pos) / pos.clamp_min(1.0)).clamp(1.0, 30.0)
        pixel_weight = 1.0 + (pos_weight - 1.0) * soft
        bce = F.binary_cross_entropy_with_logits(logits, soft, reduction="none")
        bce = (bce * pixel_weight).sum() / pixel_weight.sum().clamp_min(1.0)

        prob = torch.sigmoid(logits)
        eps = 1e-6
        intersection = (prob * soft).sum(dim=dims)
        dice = 1.0 - (2.0 * intersection + eps) / (prob.sum(dim=dims) + soft.sum(dim=dims) + eps)

        fp = (prob * (1.0 - soft)).sum(dim=dims)
        fn = ((1.0 - prob) * soft).sum(dim=dims)
        tversky = 1.0 - (intersection + eps) / (intersection + 0.35 * fp + 0.65 * fn + eps)
        return bce + dice.mean() + 0.5 * tversky.mean()

    def _line_edge_loss(self, outputs: Dict[str, Tensor], targets: Dict[str, Tensor], zero: Tensor) -> Tensor:
        if "edge_logits" not in outputs:
            return zero
        proxy = dict(outputs)
        proxy["centerline_logits"] = outputs["edge_logits"]
        return self._dense_centerline_loss(proxy, targets, zero)

    def _endpoint_targets_from_polylines(
        self,
        targets: Dict[str, Tensor],
        logits: Tensor,
    ) -> Tuple[Tensor, Tensor]:
        bsz, _c, height, width = logits.shape
        hard = logits.new_zeros((bsz, 1, height, width))
        soft = logits.new_zeros((bsz, 1, height, width))
        polys = targets.get("gt_polylines_norm")
        if polys is None or polys.dim() != 4 or polys.shape[-1] < 2:
            return hard, soft
        polys = polys.detach().float().clamp(0.0, 1.0)
        valid = targets.get("gt_polyline_valid", targets.get("instance_valid"))
        if valid is None:
            valid = polys.abs().sum(dim=(2, 3)) > 0
        valid = valid.detach().to(device=logits.device).bool()

        hard_radius = max(1, int(round(min(height, width) * 0.0025)))
        soft_radius = max(3, int(round(min(height, width) * 0.0080)))
        sigma = max(1.2, float(soft_radius) * 0.42)
        for b in range(min(bsz, polys.shape[0])):
            for n in range(polys.shape[1]):
                if n >= valid.shape[1] or not bool(valid[b, n]):
                    continue
                for point_idx in (0, -1):
                    p = polys[b, n, point_idx]
                    x = int(torch.round(p[0] * float(max(width - 1, 1))).item())
                    y = int(torch.round(p[1] * float(max(height - 1, 1))).item())
                    x = max(0, min(width - 1, x))
                    y = max(0, min(height - 1, y))
                    y0, y1 = max(0, y - soft_radius), min(height, y + soft_radius + 1)
                    x0, x1 = max(0, x - soft_radius), min(width, x + soft_radius + 1)
                    yy = torch.arange(y0, y1, device=logits.device, dtype=logits.dtype).view(-1, 1)
                    xx = torch.arange(x0, x1, device=logits.device, dtype=logits.dtype).view(1, -1)
                    dist2 = (yy - float(y)).pow(2) + (xx - float(x)).pow(2)
                    hard_patch = (dist2 <= float(hard_radius * hard_radius)).to(dtype=logits.dtype)
                    soft_patch = torch.exp(-dist2 / (2.0 * sigma * sigma))
                    soft_patch = torch.where(
                        dist2 <= float(soft_radius * soft_radius),
                        soft_patch,
                        torch.zeros_like(soft_patch),
                    )
                    hard[b, 0, y0:y1, x0:x1] = torch.maximum(hard[b, 0, y0:y1, x0:x1], hard_patch)
                    soft[b, 0, y0:y1, x0:x1] = torch.maximum(soft[b, 0, y0:y1, x0:x1], soft_patch)
        return hard, soft

    def _dense_endpoint_loss(self, outputs: Dict[str, Tensor], targets: Dict[str, Tensor], zero: Tensor) -> Tensor:
        if "endpoint_logits" not in outputs:
            return zero
        logits = outputs["endpoint_logits"].float()
        if "endpoint_mask" in targets:
            hard = targets["endpoint_mask"].float()
            soft = targets.get("endpoint_soft_mask", hard).float()
        else:
            hard, soft = self._endpoint_targets_from_polylines(targets, logits)
        if hard.dim() == 3:
            hard = hard.unsqueeze(1)
        if soft.dim() == 3:
            soft = soft.unsqueeze(1)
        if hard.shape[-2:] != logits.shape[-2:]:
            hard = F.interpolate(hard, size=logits.shape[-2:], mode="nearest")
        if soft.shape[-2:] != logits.shape[-2:]:
            soft = F.interpolate(soft, size=logits.shape[-2:], mode="bilinear", align_corners=False)
        hard = (hard > 0.5).float()
        soft = soft.clamp(0.0, 1.0)
        if float(hard.sum().detach().cpu()) <= 0.0 and "gt_polylines_norm" in targets:
            hard, soft = self._endpoint_targets_from_polylines(targets, logits)
            hard = (hard > 0.5).float()
            soft = soft.clamp(0.0, 1.0)
        if float(hard.sum().detach().cpu()) <= 0.0:
            return zero

        dims = (1, 2, 3)
        pos = hard.sum(dim=dims, keepdim=True)
        total = hard[0:1].numel()
        pos_weight = ((float(total) - pos) / pos.clamp_min(1.0)).clamp(1.0, 80.0)
        pixel_weight = 1.0 + (pos_weight - 1.0) * soft
        bce = F.binary_cross_entropy_with_logits(logits, soft, reduction="none")
        bce = (bce * pixel_weight).sum() / pixel_weight.sum().clamp_min(1.0)

        prob = torch.sigmoid(logits)
        eps = 1e-6
        intersection = (prob * soft).sum(dim=dims)
        dice = 1.0 - (2.0 * intersection + eps) / (prob.sum(dim=dims) + soft.sum(dim=dims) + eps)
        fp = (prob * (1.0 - soft)).sum(dim=dims)
        fn = ((1.0 - prob) * soft).sum(dim=dims)
        tversky = 1.0 - (intersection + eps) / (intersection + 0.25 * fp + 0.75 * fn + eps)
        return bce + dice.mean() + 0.75 * tversky.mean()

    def _dense_curve_loss(self, outputs: Dict[str, Tensor], targets: Dict[str, Tensor], zero: Tensor) -> Tensor:
        if "curve_logits" not in outputs:
            return zero
        if "curve_mask" in targets:
            gt = targets["curve_mask"].float()
        elif "centerline_mask" in targets:
            gt = targets["centerline_mask"].float()
        else:
            return zero
        logits = outputs["curve_logits"]
        if gt.dim() == 3:
            gt = gt.unsqueeze(1)
        if gt.shape[-2:] != logits.shape[-2:]:
            gt = F.interpolate(gt, size=logits.shape[-2:], mode="nearest")
        return F.binary_cross_entropy_with_logits(logits, gt) + _dice_loss_logits(logits, gt)

    def _direction_loss(self, outputs: Dict[str, Tensor], targets: Dict[str, Tensor], zero: Tensor) -> Tensor:
        if "direction_logits" not in outputs or "direction_vectors" not in targets:
            return zero
        pred = outputs["direction_logits"].float()
        gt = targets["direction_vectors"].float()
        if gt.dim() != 4 or gt.shape[1] < 2:
            return zero
        gt = gt[:, :2]
        if gt.shape[-2:] != pred.shape[-2:]:
            gt = F.interpolate(gt, size=pred.shape[-2:], mode="bilinear", align_corners=False)

        if "centerline_mask" in targets:
            valid = targets["centerline_mask"].float()
        elif "curve_mask" in targets:
            valid = targets["curve_mask"].float()
        else:
            valid = gt.norm(dim=1)
        if valid.dim() == 3:
            valid = valid.unsqueeze(1)
        if valid.shape[-2:] != pred.shape[-2:]:
            valid = F.interpolate(valid, size=pred.shape[-2:], mode="nearest")
        valid = (valid > 0.5).float() * (gt.norm(dim=1, keepdim=True) > 1e-4).float()
        denom = valid.sum().clamp_min(1.0)
        pred_n = F.normalize(pred, dim=1, eps=1e-6)
        gt_n = F.normalize(gt, dim=1, eps=1e-6)
        # Curve direction has no fixed arrow, so direct and reversed tangents are equivalent.
        err = 1.0 - (pred_n * gt_n).sum(dim=1, keepdim=True).abs()
        return (err * valid).sum() / denom

    def _dense_crossing_loss(self, outputs: Dict[str, Tensor], targets: Dict[str, Tensor], zero: Tensor) -> Tensor:
        if "crossing_logits" not in outputs or "crossing_mask" not in targets:
            return zero
        logits = outputs["crossing_logits"]
        gt = targets["crossing_mask"].float()
        if gt.dim() == 3:
            gt = gt.unsqueeze(1)
        if gt.shape[-2:] != logits.shape[-2:]:
            gt = F.interpolate(gt, size=logits.shape[-2:], mode="nearest")
        # Crossing pixels are sparse, so use a modest positive weighting.
        pos = gt.sum().clamp_min(1.0)
        neg = (1.0 - gt).sum().clamp_min(1.0)
        pos_weight = (neg / pos).clamp(1.0, 20.0).detach()
        return F.binary_cross_entropy_with_logits(logits, gt, pos_weight=pos_weight)

    def _dense_legend_loss(self, outputs: Dict[str, Tensor], targets: Dict[str, Tensor], zero: Tensor) -> Tensor:
        if "legend_logits" not in outputs or "legend_mask" not in targets:
            return zero
        logits = outputs["legend_logits"].float()
        hard = targets["legend_mask"].float()
        soft = targets.get("legend_soft_mask", hard).float()
        if hard.dim() == 3:
            hard = hard.unsqueeze(1)
        if soft.dim() == 3:
            soft = soft.unsqueeze(1)
        if hard.shape[-2:] != logits.shape[-2:]:
            hard = F.interpolate(hard, size=logits.shape[-2:], mode="nearest")
        if soft.shape[-2:] != logits.shape[-2:]:
            soft = F.interpolate(soft, size=logits.shape[-2:], mode="bilinear", align_corners=False)
        hard = (hard > 0.5).float()
        soft = soft.clamp(0.0, 1.0)
        pos = hard.sum()
        if float(pos.detach().cpu()) <= 0.0:
            return 0.25 * F.binary_cross_entropy_with_logits(logits, torch.zeros_like(logits))
        neg = (1.0 - hard).sum().clamp_min(1.0)
        pos_weight = (neg / pos.clamp_min(1.0)).clamp(1.0, 40.0).detach()
        pixel_weight = 1.0 + (pos_weight - 1.0) * soft
        bce = F.binary_cross_entropy_with_logits(logits, soft, reduction="none")
        bce = (bce * pixel_weight).mean()
        prob = torch.sigmoid(logits)
        inter = (prob * soft).flatten(1).sum(dim=1)
        denom = prob.flatten(1).sum(dim=1) + soft.flatten(1).sum(dim=1)
        dice = 1.0 - (2.0 * inter + 1.0) / (denom + 1.0)
        return bce + dice.mean()

    def _legend_suppress_loss(self, outputs: Dict[str, Tensor], targets: Dict[str, Tensor], zero: Tensor) -> Tensor:
        if "legend_soft_mask" in targets:
            legend = targets["legend_soft_mask"].float()
        elif "legend_mask" in targets:
            legend = targets["legend_mask"].float()
        else:
            return zero
        if legend.dim() == 3:
            legend = legend.unsqueeze(1)
        terms: List[Tensor] = []
        for key in ("centerline_logits", "endpoint_logits", "crossing_logits"):
            if key not in outputs:
                continue
            logits = outputs[key].float()
            weight = legend
            if weight.shape[-2:] != logits.shape[-2:]:
                weight = F.interpolate(weight, size=logits.shape[-2:], mode="bilinear", align_corners=False)
            weight = weight.clamp(0.0, 1.0)
            denom = weight.sum().clamp_min(1.0)
            if float(denom.detach().cpu()) <= 1.0:
                continue
            target = torch.zeros_like(logits)
            bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
            terms.append((bce * weight).sum() / denom)
        return torch.stack(terms).mean() if terms else zero

    def _junction_pair_loss(self, outputs: Dict[str, Tensor], targets: Dict[str, Tensor], indices: List[Tuple[Tensor, Tensor]], zero: Tensor) -> Tensor:
        if "gt_pair_rel" not in targets or "junction_pair_logits" not in outputs:
            return zero
        terms: List[Tensor] = []
        pair_logits = outputs["junction_pair_logits"]
        num_classes = int(pair_logits.shape[-1])
        gt_rel = targets["gt_pair_rel"].long().clamp(0, num_classes - 1)
        base_weight = [0.25, 1.0, 1.0, 0.5]
        if num_classes > len(base_weight):
            base_weight.extend([1.0] * (num_classes - len(base_weight)))
        class_weight = pair_logits.new_tensor(base_weight[:num_classes])
        for b, (src, tgt) in enumerate(indices):
            m = int(src.numel())
            if m < 2:
                continue
            pred_pairs = pair_logits[b, src[:, None], src[None, :]].reshape(-1, num_classes)
            tgt_pairs = gt_rel[b, tgt[:, None], tgt[None, :]].reshape(-1)
            diag = torch.eye(m, dtype=torch.bool, device=src.device).reshape(-1)
            if (~diag).any():
                terms.append(F.cross_entropy(pred_pairs[~diag], tgt_pairs[~diag], weight=class_weight))
        return torch.stack(terms).mean() if terms else zero

    def _junction_point_loss(self, outputs: Dict[str, Tensor], targets: Dict[str, Tensor], zero: Tensor) -> Tensor:
        if "gt_junction_points" not in targets or "junction_points" not in outputs:
            return zero
        pred_pts = outputs["junction_points"]
        pred_scores = outputs["junction_scores"]
        gt_pts = targets["gt_junction_points"].float()
        gt_valid = targets.get("gt_junction_valid", (gt_pts.abs().sum(dim=-1) > 0).float()).float()
        losses: List[Tensor] = []
        score_losses: List[Tensor] = []
        for b in range(pred_pts.shape[0]):
            keep = gt_valid[b] > 0.5
            labels = torch.zeros_like(pred_scores[b])
            if not bool(keep.any()):
                score_losses.append(F.binary_cross_entropy_with_logits(pred_scores[b], labels))
                continue
            gt = gt_pts[b, keep]
            cost = torch.cdist(pred_pts[b].float(), gt.float(), p=1)
            src, tgt = _linear_sum_assignment_torch(cost)
            if src.numel() > 0:
                labels[src] = 1.0
                losses.append(F.smooth_l1_loss(pred_pts[b, src], gt[tgt], beta=0.02))
            score_losses.append(F.binary_cross_entropy_with_logits(pred_scores[b], labels))
        point = torch.stack(losses).mean() if losses else zero
        score = torch.stack(score_losses).mean() if score_losses else zero
        return point + 0.5 * score

    def _junction_membership_loss(self, outputs: Dict[str, Tensor], targets: Dict[str, Tensor], indices: List[Tuple[Tensor, Tensor]], zero: Tensor) -> Tensor:
        if "junction_curve_logits" not in outputs or "gt_junction_curve" not in targets:
            return zero
        pred_pts = outputs["junction_points"]
        pred_curve_logits = outputs["junction_curve_logits"]
        gt_pts = targets["gt_junction_points"].float()
        gt_valid = targets.get("gt_junction_valid", (gt_pts.abs().sum(dim=-1) > 0).float()).float()
        gt_membership = targets["gt_junction_curve"].float()
        terms: List[Tensor] = []
        for b, (src_curve, tgt_curve) in enumerate(indices):
            keep = gt_valid[b] > 0.5
            if not bool(keep.any()):
                continue
            if src_curve.numel() == 0:
                continue
            gt = gt_pts[b, keep]
            memb = gt_membership[b, keep]  # (M_gt, N_gt)
            cost = torch.cdist(pred_pts[b].float(), gt.float(), p=1)
            src_j, tgt_j = _linear_sum_assignment_torch(cost)
            if src_j.numel() == 0:
                continue
            labels = torch.zeros((src_j.numel(), pred_curve_logits.shape[-1]), dtype=pred_curve_logits.dtype, device=pred_curve_logits.device)
            # Map GT curve ids to matched predicted query ids.
            for n, local_gt_idx in enumerate(tgt_j.tolist()):
                gt_curve_member = memb[local_gt_idx, tgt_curve]
                labels[n, src_curve] = gt_curve_member.to(dtype=labels.dtype)
            logits = pred_curve_logits[b, src_j]
            terms.append(F.binary_cross_entropy_with_logits(logits, labels))
        return torch.stack(terms).mean() if terms else zero


# Backwards-friendly aliases.
PolyStrokeGraphCriterion = PolyStrokeGraphCriterionV2
PolyStrokeLossWeights = PolyStrokeLossWeightsV2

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
    mode: float = 0.20

    # Primary trajectory losses.
    geom: float = 10.0
    endpoint: float = 3.0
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
    dense_curve: float = 0.0
    direction: float = 0.0
    dense_crossing: float = 0.05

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
        w.dense_curve = 0.0
        w.direction = 0.0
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
        w.dense_curve = 0.0
        w.direction = 0.0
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

    def forward(self, images: Tensor) -> Tuple[Tensor, List[Tensor]]:
        x = self._augment_input(images)
        f2_raw = self.stroke_refine(self.stem_half(x))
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
        return fused, pyramid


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

    def forward(self, fused: Tensor, pyramid: Sequence[Tensor], centerline_logits: Optional[Tensor] = None) -> Dict[str, Tensor]:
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
        if centerline_logits is not None and float(self.cfg.centerline_snap_strength) > 0.0:
            pred_poly = self._snap_to_centerline(
                raw_poly,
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
        self.curve_head = nn.Sequential(ConvGNAct(d, d, 3, 1, 1), nn.Conv2d(d, 1, 1))
        self.direction_head = nn.Sequential(ConvGNAct(d, d, 3, 1, 1), nn.Conv2d(d, 2, 1))
        self.crossing_head = nn.Sequential(ConvGNAct(d, d, 3, 1, 1), nn.Conv2d(d, 1, 1))
        self.boundary_head = nn.Sequential(ConvGNAct(d, d, 3, 1, 1), nn.Conv2d(d, 1, 1))
        self.rasterizer = SoftPolylineRasterizer(cfg.render_sigma_px, cfg.render_query_chunk, cfg.render_segment_chunk)

    def forward(self, images: Tensor) -> Dict[str, Tensor]:
        out_hw = images.shape[-2:]
        fused, pyramid = self.encoder(images)
        centerline_logits = self.centerline_head(fused, pyramid[0], out_hw)
        out = self.decoder(fused, pyramid, centerline_logits=centerline_logits)
        render_hw = (min(self.cfg.render_size, out_hw[0]), min(self.cfg.render_size, out_hw[1]))
        vis_prob = torch.sigmoid(out["pred_visibility_logits"])
        geo_low = self.rasterizer(out["pred_polylines"], None, render_hw)
        vis_low = self.rasterizer(out["pred_polylines"], vis_prob, render_hw)
        out["rendered_geo_low"] = geo_low
        out["rendered_visible_low"] = vis_low
        geo_logits_low = _safe_logit(geo_low) + float(self.cfg.mask_logit_bias)
        out["pred_masks"] = F.interpolate(geo_logits_low, size=out_hw, mode="bilinear", align_corners=False) if self.cfg.output_full_masks else geo_logits_low
        out["centerline_logits"] = centerline_logits
        out["curve_logits"] = F.interpolate(self.curve_head(fused), size=out_hw, mode="bilinear", align_corners=False)
        out["direction_logits"] = F.interpolate(self.direction_head(fused), size=out_hw, mode="bilinear", align_corners=False)
        out["crossing_logits"] = F.interpolate(self.crossing_head(fused), size=out_hw, mode="bilinear", align_corners=False)
        out["boundary_logits"] = F.interpolate(self.boundary_head(fused), size=out_hw, mode="bilinear", align_corners=False)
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


def _polyline_chamfer_loss(pred: Tensor, target: Tensor, max_points: int = 64) -> Tensor:
    if pred.numel() == 0:
        return pred.sum() * 0.0
    if pred.shape[1] > max_points:
        idx = torch.linspace(0, pred.shape[1] - 1, max_points, device=pred.device).round().long()
        pred = pred[:, idx]
        target = target[:, idx]
    dist = torch.cdist(pred.float(), target.float(), p=2)
    return 0.5 * (dist.min(dim=1).values.mean() + dist.min(dim=2).values.mean())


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

        Matched queries get a soft target based on normalized polyline error;
        unmatched queries get 0.  This makes inference score = cls * quality
        meaningful for duplicate suppression and count sanity.
        """
        if "pred_quality" not in outputs:
            return zero
        qlog = outputs["pred_quality"]
        qtar = torch.zeros_like(qlog)
        pred = outputs["pred_polylines"]
        gt = targets["gt_polylines_norm"]
        for b, (src, tgt) in enumerate(indices):
            if src.numel() == 0:
                continue
            p = pred[b, src]
            g = gt[b, tgt]
            direct = (p - g).abs().mean(dim=(1, 2))
            rev = (p - g.flip(1)).abs().mean(dim=(1, 2))
            err = torch.minimum(direct, rev).detach()
            # Use a gentle target.  With exp(-25*err), almost every early
            # positive query receives a near-zero quality label, so inference
            # suppresses curves before geometry has a chance to improve.
            qtar[b, src] = torch.exp(-8.0 * err).clamp(0.05, 1.0).to(dtype=qtar.dtype)
        return F.binary_cross_entropy_with_logits(qlog, qtar)

    def _score_rank_loss(self, outputs: Dict[str, Tensor], indices: List[Tuple[Tensor, Tensor]], zero: Tensor) -> Tensor:
        """Pairwise ranking loss for true curve queries versus hard negatives.

        Fixed thresholds were the weak point in the local diagnosis: useful
        trajectories were often present but not ranked cleanly.  This loss
        trains the same score used at inference (class logit plus quality logit)
        to put matched queries above unmatched queries.
        """
        logits = outputs["pred_logits"]
        score = logits[..., 1] - logits[..., 0]
        if "pred_quality" in outputs:
            score = score + outputs["pred_quality"]
        losses: List[Tensor] = []
        for b, (src, _tgt) in enumerate(indices):
            if src.numel() == 0 or src.numel() >= score.shape[1]:
                continue
            pos = score[b, src]
            neg_mask = torch.ones(score.shape[1], dtype=torch.bool, device=score.device)
            neg_mask[src] = False
            neg = score[b, neg_mask]
            if neg.numel() == 0:
                continue
            hard_k = min(int(neg.numel()), max(4, int(src.numel()) * 3))
            hard_neg = torch.topk(neg, k=hard_k).values
            margin = 1.0
            losses.append(F.softplus(margin - (pos[:, None] - hard_neg[None, :])).mean())
        if not losses:
            return zero
        return torch.stack(losses).mean()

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
                "cls", "quality", "geom", "endpoint", "chamfer", "tangent", "uncertainty",
                "visible", "stroke_state", "render_geo", "render_visible", "smooth", "mode",
                "score_rank", "instance_sep", "centerline_pull", "junction_pair", "junction_membership", "style",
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
            self._score_rank_loss(outputs, indices, zero)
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

        pred_poly, tgt_poly, _meta = self._collect_matched(outputs["pred_polylines"], indices, targets["gt_polylines_norm"])
        if pred_poly.numel() == 0 or tgt_poly is None:
            for key in (
                "geom", "endpoint", "chamfer", "tangent", "uncertainty", "visible", "stroke_state",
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
            losses["chamfer"] = (
                _polyline_chamfer_loss(pred_poly, tgt_best)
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
            "mode": self.weights.mode,
            "geom": self.weights.geom,
            "endpoint": self.weights.endpoint,
            "chamfer": self.weights.chamfer,
            "tangent": self.weights.tangent,
            "uncertainty": self.weights.uncertainty,
            "visible": self.weights.visible,
            "stroke_state": self.weights.stroke_state,
            "render_geo": self.weights.render_geo,
            "render_visible": self.weights.render_visible,
            "dense_centerline": self.weights.dense_centerline,
            "dense_curve": self.weights.dense_curve,
            "direction": self.weights.direction,
            "dense_crossing": self.weights.dense_crossing,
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

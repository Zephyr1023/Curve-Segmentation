"""
Query-Based Instance Decoder & Training Objectives (Sec 3.2 & 3.3).

Builds on the Mamba-3 Spatial Encoder (Sec 3.1) with:
  - Mask2Former-style query decoder with BATO (DI-MaskDINO) and position
    relation encoding (Relation-DETR)
  - Hungarian + one-to-many matching with denoising queries
  - Legend-guided query initialisation, attention bias, contrastive loss, gate
  - 16-term training objective in 5 clear groups (+ 2 optional disabled by default):
      Group A — Instance Query Losses (7): cls, mask, dice, quality, aux, dn_mask, otm
      Group B — Pixel Topology Losses (5): centerline, crossing, boundary, direction, grid
      Group C — Connectivity & Contrastive (2): cape, pcc
      Group D — Snake Offset (1): snake_offset alignment
      Group E — Legend Contrastive (1): legend_contrastive (active when legend_patches passed)
      Optional: topograph (ICLR 2025), efd (ICML 2025)
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from einops import rearrange
from torch import Tensor, nn

import math

from mamba3_curve_instance_seg import (
    CurveMambaEncoder,
    CurveSegConfig,
    FPNDecoder,
    GridSuppressionBranch,
    PredictionHead,
    _ensure_channel_first_mask,
    cape_connectivity_loss,
    dice_loss_from_logits,
    direction_cosine_loss,
    sigmoid_focal_loss,
    snake_offset_alignment_loss,
    topograph_loss,
)
from legend_encoder import (
    LegendPatchEncoder,
    LegendQueryGate,
    compute_legend_guidance_biases,
    legend_contrastive_loss,
)


class BATOModule(nn.Module):
    """
    Balance-Aware Token Optimization from DI-MaskDINO (NeurIPS 2024).

    The first decoder layer in query-based segmentation suffers from
    "detection-mask imbalance": the classification branch underfits early,
    creating a quality ceiling for all later layers. BATO fixes this by
    reweighting encoder memory tokens based on query-predicted relevance,
    boosting curve-specific regions in the cross-attention key/value space.

    Applied to the first decoder layer (highest impact); all subsequent
    layers also benefit because their input queries are now better calibrated.
    """

    def __init__(self, d_model: int):
        super().__init__()
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.m_proj = nn.Linear(d_model, d_model, bias=False)
        self.gate = nn.Sequential(
            nn.Linear(d_model, d_model // 4),
            nn.GELU(),
            nn.Linear(d_model // 4, 1),
            nn.Sigmoid(),
        )

    def forward(self, queries: Tensor, memory: Tensor) -> Tensor:
        """
        queries: (B, Q, D)  — current decoder query features
        memory:  (B, N, D)  — encoder memory tokens (K/V source)
        Returns: (B, N, D)  — balance-enhanced memory tokens
        """
        # Compress all queries into a single "what are we looking for?" vector
        q_mean = self.q_proj(queries.mean(dim=1, keepdim=True))   # (B, 1, D)
        m_proj = self.m_proj(memory)                               # (B, N, D)

        # Per-memory-token relevance score (dot product with mean query)
        affinity = torch.einsum("bqd,bnd->bn", q_mean, m_proj).unsqueeze(-1)  # (B, N, 1)

        # Learned gate controls how strongly each token is enhanced
        gate_val = self.gate(memory)                               # (B, N, 1)

        # Additive residual enhancement of relevant memory tokens
        return memory + torch.sigmoid(affinity) * gate_val * memory


def query_pcc_loss(
    query_feats: Tensor,
    indices: List[Tuple[Tensor, Tensor]],
    temperature: float = 0.1,
    eps: float = 1e-6,
) -> Tensor:
    """
    Query-level Prototypical Contrastive loss, inspired by CAVIS PCC (ICCV 2025).

    Groups decoder query feature vectors by their one-to-many (OTM) GT
    assignment, then applies SupCon:
      • Queries matched to the SAME GT instance → positives (pull together)
      • Queries matched to DIFFERENT GT instances → negatives (push apart)

    This directly prevents query confusion for visually similar (overlapping
    or crossing) curve instances, which pixel-level SupCon cannot address.

    query_feats: (B, Q, D)  — final decoder query feature vectors
    indices:     List[(src_idx, tgt_idx)] per batch item (OTM indices)
    temperature: contrastive temperature (lower = sharper separation)
    """
    total = query_feats.new_tensor(0.0)
    valid_batches = 0

    for b, (src_idx, tgt_idx) in enumerate(indices):
        if src_idx.numel() < 2:
            continue

        # Float32 for numerical stability (AMP safety)
        matched = F.normalize(query_feats[b, src_idx].float(), dim=-1)  # (M, D)
        labels = tgt_idx  # (M,) — GT index per matched query

        n = matched.shape[0]
        eye = torch.eye(n, dtype=torch.bool, device=matched.device)

        sim = torch.matmul(matched, matched.t()) / temperature            # (M, M)
        sim = sim - sim.detach().max(dim=1, keepdim=True).values          # stability

        exp_sim = torch.exp(sim)
        denom = exp_sim.masked_fill(eye, 0.0).sum(dim=1, keepdim=True).clamp_min(eps)
        log_prob = sim - torch.log(denom)                                 # (M, M)

        pos_mask = (labels.unsqueeze(0) == labels.unsqueeze(1)) & ~eye   # (M, M)
        n_pos = pos_mask.float().sum(dim=1)
        valid = n_pos > 0
        if not valid.any():
            continue

        loss_b = -(log_prob * pos_mask.float()).sum(dim=1) / n_pos.clamp_min(1.0)
        total = total + loss_b[valid].mean()
        valid_batches += 1

    if valid_batches == 0:
        return query_feats.sum() * 0.0
    return total / valid_batches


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
    kx = torch.tensor(
        [[-3.0, 0.0, 3.0], [-10.0, 0.0, 10.0], [-3.0, 0.0, 3.0]],
        dtype=images.dtype,
        device=images.device,
    ).view(1, 1, 3, 3)
    ky = torch.tensor(
        [[-3.0, -10.0, -3.0], [0.0, 0.0, 0.0], [3.0, 10.0, 3.0]],
        dtype=images.dtype,
        device=images.device,
    ).view(1, 1, 3, 3)
    gx = F.conv2d(gray, kx, padding=1)
    gy = F.conv2d(gray, ky, padding=1)
    gm = torch.sqrt(gx.pow(2) + gy.pow(2) + 1e-6)
    return torch.cat([gx, gy, gm], dim=1)


class QueryPositionRelation(nn.Module):
    """Position relation encoding between queries (Relation-DETR, ECCV 2024 Oral).

    Encodes pairwise spatial relationships between query reference points
    as self-attention bias, enabling queries to reason about inter-instance
    spatial arrangements (parallel curves, crossings, spatial ordering).
    """

    def __init__(self, d_model: int, nhead: int, num_pos_feats: int = 64):
        super().__init__()
        self.nhead = nhead
        self.rel_enc = nn.Sequential(
            nn.Linear(4, num_pos_feats),
            nn.GELU(),
            nn.Linear(num_pos_feats, nhead),
        )

    def forward(self, ref_points: Tensor) -> Tensor:
        """
        ref_points: (B, Q, 2) normalized reference points in [0, 1]
        Returns: (B*nhead, Q, Q) attention bias for self-attention
        """
        # Pairwise relative positions
        dx = ref_points[:, :, 0:1] - ref_points[:, :, 0:1].transpose(1, 2)
        dy = ref_points[:, :, 1:2] - ref_points[:, :, 1:2].transpose(1, 2)
        dist = (dx ** 2 + dy ** 2 + 1e-8).sqrt()
        angle = torch.atan2(dy, dx) / math.pi  # normalize to [-1, 1]

        # (B, Q, Q, 4)
        rel_feats = torch.stack([dx.squeeze(-1), dy.squeeze(-1),
                                  dist.squeeze(-1).log(), angle.squeeze(-1)], dim=-1)

        # (B, Q, Q, nhead) -> (B, nhead, Q, Q) -> (B*nhead, Q, Q)
        bias = self.rel_enc(rel_feats).permute(0, 3, 1, 2)
        b, nh, q, _ = bias.shape
        return bias.reshape(b * nh, q, q)


class QueryDecoderLayer(nn.Module):
    def __init__(
        self,
        d_model: int,
        nhead: int,
        ff_mult: int = 4,
        dropout: float = 0.1,
        align_topk: int = 96,
        use_query_align: bool = True,
        cross_attn_topk: int = 0,
    ):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.cross_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.align_topk = align_topk if use_query_align else 0
        if self.align_topk > 0:
            self.align_proj_q = nn.Linear(d_model, d_model, bias=False)
            self.align_proj_m = nn.Linear(d_model, d_model, bias=False)
            self.align_gate = nn.Sequential(
                nn.Linear(2 * d_model, d_model),
                nn.GELU(),
                nn.Linear(d_model, d_model),
                nn.Sigmoid(),
            )
        # Optional sparse cross-attention: reduce KV length by keeping only
        # globally most relevant memory tokens for current query set.
        self.cross_attn_topk = max(0, int(cross_attn_topk))
        if self.cross_attn_topk > 0:
            self.cross_proj_q = nn.Linear(d_model, d_model, bias=False)
            self.cross_proj_m = nn.Linear(d_model, d_model, bias=False)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, ff_mult * d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ff_mult * d_model, d_model),
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def _query_memory_align(self, q: Tensor, memory: Tensor) -> Tensor:
        qn = F.normalize(self.align_proj_q(q), dim=-1, eps=1e-6)
        mn = F.normalize(self.align_proj_m(memory), dim=-1, eps=1e-6)
        sim = torch.einsum("bqd,bkd->bqk", qn, mn)
        topk = min(self.align_topk, memory.shape[1])
        if topk < memory.shape[1]:
            vals, idx = torch.topk(sim, k=topk, dim=-1)
            batch_idx = torch.arange(memory.shape[0], device=memory.device)[:, None, None]
            selected = memory[batch_idx, idx]  # (B,Q,topk,D)
            weights = vals.softmax(dim=-1)
            aligned = torch.einsum("bqk,bqkd->bqd", weights, selected)
        else:
            weights = sim.softmax(dim=-1)
            aligned = torch.einsum("bqk,bkd->bqd", weights, memory)
        return aligned

    def _sparsify_cross_memory(
        self,
        q: Tensor,
        memory: Tensor,
        cross_attn_bias: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Optional[Tensor]]:
        # Keep full memory when sparse mode is disabled or already short.
        if self.cross_attn_topk <= 0 or memory.shape[1] <= self.cross_attn_topk:
            return memory, cross_attn_bias

        qn = F.normalize(self.cross_proj_q(q), dim=-1, eps=1e-6)       # (B,Q,D)
        mn = F.normalize(self.cross_proj_m(memory), dim=-1, eps=1e-6)  # (B,K,D)
        sim = torch.einsum("bqd,bkd->bqk", qn, mn)                     # (B,Q,K)
        # Global token saliency from all queries
        importance = sim.max(dim=1).values                              # (B,K)
        k_keep = min(self.cross_attn_topk, memory.shape[1])
        idx = torch.topk(importance, k=k_keep, dim=-1).indices          # (B,k_keep)

        gather_idx = idx.unsqueeze(-1).expand(-1, -1, memory.shape[-1])
        memory_sel = torch.gather(memory, dim=1, index=gather_idx)

        bias_sel: Optional[Tensor] = None
        if cross_attn_bias is not None:
            # cross_attn_bias: (B, Q, K) -> gather K dimension by selected idx
            bias_idx = idx.unsqueeze(1).expand(-1, q.shape[1], -1)
            bias_sel = torch.gather(cross_attn_bias, dim=2, index=bias_idx)
        return memory_sel, bias_sel

    def forward(self, q: Tensor, q_pos: Tensor, memory: Tensor,
                attn_bias: Optional[Tensor] = None,
                cross_attn_bias: Optional[Tensor] = None) -> Tensor:
        if self.align_topk > 0:
            aligned = self._query_memory_align(q, memory)
            q = q + self.align_gate(torch.cat([q, aligned], dim=-1)) * aligned
        q2, _ = self.self_attn(q + q_pos, q + q_pos, q, attn_mask=attn_bias)
        q = self.norm1(q + self.drop(q2))

        memory_cross, cross_bias = self._sparsify_cross_memory(q, memory, cross_attn_bias)

        # LCAB: expand colour-similarity bias to (B*nhead, Q, HW) and inject
        # into cross-attention logits so every layer stays colour-guided.
        if cross_bias is not None:
            B, Q_tot, HW = cross_bias.shape
            nhead = self.cross_attn.num_heads
            bias_exp = (cross_bias
                        .unsqueeze(1)
                        .expand(-1, nhead, -1, -1)
                        .reshape(B * nhead, Q_tot, HW)
                        .to(q.dtype))
            q2, _ = self.cross_attn(q + q_pos, memory_cross, memory_cross,
                                    attn_mask=bias_exp)
        else:
            q2, _ = self.cross_attn(q + q_pos, memory_cross, memory_cross)
        q = self.norm2(q + self.drop(q2))
        q = self.norm3(q + self.drop(self.ffn(q)))
        return q


class CurveQueryDecoder(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_queries: int,
        num_styles: int,
        num_layers: int,
        num_heads: int,
        dropout: float,
        ff_mult: int,
        align_topk: int,
        cross_attn_topk: int,
        use_query_routing: bool,
        use_bato: bool = True,
        use_query_align: bool = True,
        use_position_relation: bool = True,
        use_style_head: bool = False,
        use_efd_head: bool = False,
        use_legend_queries: bool = True,
        use_polyline_head: bool = True,
        polyline_points: int = 192,
        mask_logit_bias: float = -2.0,
    ):
        super().__init__()
        self.use_query_routing = use_query_routing
        # Negative logit bias makes initial query masks background-favouring.
        # This prevents early sigmoid(mask) ~= 0.5 from flooding the image.
        self.mask_logit_bias = float(mask_logit_bias)
        self.query_feat = nn.Embedding(num_queries, d_model)
        self.query_pos = nn.Embedding(num_queries, d_model)
        self.layers = nn.ModuleList(
            [
                QueryDecoderLayer(
                    d_model=d_model,
                    nhead=num_heads,
                    ff_mult=ff_mult,
                    dropout=dropout,
                    align_topk=align_topk,
                    use_query_align=use_query_align,
                    cross_attn_topk=cross_attn_topk,
                )
                for _ in range(num_layers)
            ]
        )
        # BATO: applied to the first decoder layer to balance detection/mask branches
        self.bato = BATOModule(d_model) if use_bato else None
        # Position relation encoding between queries (Relation-DETR, ECCV 2024)
        self.position_relation = QueryPositionRelation(d_model, num_heads) if use_position_relation else None
        # Innovation E: adaptive blend gate for legend-absent robustness
        self.legend_gate = LegendQueryGate(d_model) if use_legend_queries else None
        self.ref_point_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 2),
            nn.Sigmoid(),  # reference points in [0, 1]
        )
        self.route_heads = nn.ModuleList(
            [nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, 1)) for _ in range(num_layers)]
        )
        self.class_head = nn.Linear(d_model, 2)  # background / curve
        # Start conservatively: unmatched learned queries are slightly biased to background.
        nn.init.zeros_(self.class_head.bias)
        with torch.no_grad():
            # Retrain-v2: less background-biased than v1 so curve query scores can rise.
            self.class_head.bias[0].fill_(0.5)
            self.class_head.bias[1].fill_(-0.5)
        # Style head is optional: only create when style annotations exist (use_style_head=True)
        self.style_head = nn.Linear(d_model, num_styles) if use_style_head else None
        self.quality_head = nn.Linear(d_model, 1)
        # Start neutral; quality is used for ranking but should not suppress all queries early.
        nn.init.constant_(self.quality_head.bias, 0.0)
        self.polyline_points = int(polyline_points)
        self.polyline_head = (
            nn.Sequential(
                nn.LayerNorm(d_model),
                nn.Linear(d_model, d_model),
                nn.GELU(),
                nn.Linear(d_model, self.polyline_points * 2),
            )
            if use_polyline_head else None
        )
        self.polyline_anchor_eps = 1e-4
        self.mask_embed = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )

        # EFD head: predict Elliptical Fourier Descriptors per query
        # (EFDTR, ICML 2025) — 10 harmonics × 4 coefficients = 40 dims
        self.efd_head = (
            nn.Sequential(
                nn.Linear(d_model, d_model // 2),
                nn.GELU(),
                nn.Linear(d_model // 2, 40),
            )
            if use_efd_head else None
        )

    def _predict(
        self,
        q: Tensor,
        mask_feat: Tensor,
        out_hw: Tuple[int, int],
        anchor_points: Optional[Tensor] = None,
    ) -> Dict[str, Tensor]:
        pred_logits = self.class_head(q)
        pred_quality = self.quality_head(q).squeeze(-1)
        kernel = self.mask_embed(q)
        pred_masks = torch.einsum("bqc,bchw->bqhw", kernel, mask_feat) + self.mask_logit_bias
        if pred_masks.shape[-2:] != out_hw:
            pred_masks = F.interpolate(pred_masks, size=out_hw, mode="bilinear", align_corners=False)
        out: Dict[str, Tensor] = {
            "pred_logits": pred_logits,
            "pred_quality": pred_quality,
            "pred_masks": pred_masks,
        }
        if self.polyline_head is not None:
            # Coordinates are normalized to [0, 1].  When a spatial anchor is
            # available, predict a logit residual around that anchor instead of
            # regressing absolute coordinates from an ungrounded query vector.
            raw = self.polyline_head(q).view(q.shape[0], q.shape[1], self.polyline_points, 2)
            if anchor_points is not None:
                eps = float(self.polyline_anchor_eps)
                anchor = anchor_points.clamp(eps, 1.0 - eps)
                anchor_logits = torch.logit(anchor).unsqueeze(2)
                pred_poly = torch.sigmoid(anchor_logits + raw)
                out["pred_ref_points"] = anchor_points.clamp(0.0, 1.0)
            else:
                pred_poly = torch.sigmoid(raw)
            out["pred_polylines"] = pred_poly
        if self.efd_head is not None:
            out["pred_efd"] = self.efd_head(q)
        if self.style_head is not None:
            out["pred_style_logits"] = self.style_head(q)
        return out

    def forward(
        self,
        memories: Sequence[Tensor],
        mask_feat: Tensor,
        out_hw: Tuple[int, int],
        dn_q: Optional[Tensor] = None,   # (B, N_dn, C) denoising queries, training only
        content_init: Optional[Tensor] = None,  # (B, Q, C) mask-enhanced query init
        anchor_points: Optional[Tensor] = None,  # (B, Q, 2) spatial query anchors in [0, 1]
        legend_init: Optional[Tensor] = None,   # (B, N_leg, C) legend query encodings (A)
        legend_valid: Optional[Tensor] = None,  # (B, N_leg) bool — valid legend items (E)
        legend_color_biases: Optional[List[Tensor]] = None,  # LCAB: 3×(B,Q,HW_k)
    ) -> Dict[str, Tensor]:
        b = mask_feat.shape[0]
        q = self.query_feat.weight.unsqueeze(0).expand(b, -1, -1).clone()
        q_pos = self.query_pos.weight.unsqueeze(0).expand(b, -1, -1)

        # Mask-enhanced query initialization: mix learned queries with
        # content-aware features from preliminary mask predictions
        if content_init is not None:
            q = q + content_init

        anchor_all = anchor_points

        # Innovation A + E: legend query initialisation with adaptive gate.
        # Gate collapses to 0 for missing legends → safe fallback to learned q.
        if legend_init is not None and self.legend_gate is not None:
            valid = (legend_valid if legend_valid is not None
                     else legend_init.new_ones(b, legend_init.shape[1], dtype=torch.bool))
            q = self.legend_gate(legend_init, valid, q)

        # Prepend denoising queries (with zero positional encoding)
        n_dn = 0
        if dn_q is not None:
            n_dn = dn_q.shape[1]
            dn_pos = torch.zeros_like(dn_q)
            q = torch.cat([dn_q, q], dim=1)
            q_pos = torch.cat([dn_pos, q_pos], dim=1)
            if anchor_all is not None:
                dn_anchor = self.ref_point_head(dn_q.detach())
                anchor_all = torch.cat([dn_anchor, anchor_all], dim=1)

        # Pad LCAB with zeros for DN query positions so bias shape matches Q_total
        lcab = legend_color_biases
        if n_dn > 0 and lcab is not None:
            lcab = [
                torch.cat([b_.new_zeros(b_.shape[0], n_dn, b_.shape[2]), b_], dim=1)
                for b_ in lcab
            ]

        aux: List[Dict[str, Tensor]] = []
        for i, layer in enumerate(self.layers):
            memory = memories[i % len(memories)]
            # BATO: reweight memory tokens in the first layer (if enabled)
            if i == 0 and self.bato is not None:
                memory = self.bato(q, memory)
            # Position relation bias (if enabled)
            ref_pts = anchor_all if anchor_all is not None else self.ref_point_head(q)  # (B, N_dn+Q, 2)
            attn_bias = self.position_relation(ref_pts) if self.position_relation is not None else None
            # LCAB: select bias for this layer's memory level
            cross_bias = lcab[i % len(lcab)] if lcab is not None else None
            q_new = layer(q, q_pos, memory, attn_bias=attn_bias,
                          cross_attn_bias=cross_bias)
            if self.use_query_routing:
                # Gated residual: each query autonomously decides how much of
                # the new layer output to incorporate (learned end-to-end)
                route = torch.sigmoid(self.route_heads[i](q))  # (B, N_dn+Q, 1)
                q = route * q_new + (1.0 - route) * q
            else:
                q = q_new
            aux.append(self._predict(q, mask_feat, out_hw, anchor_points=anchor_all))

        out = aux[-1]
        out["aux_outputs"] = aux[:-1]

        # Export final query feature vectors for query-level PCC contrastive loss
        out["query_feats"] = q  # (B, N_dn+Q, D)

        # Split denoising predictions from main predictions
        if n_dn > 0:
            _q_keys = (
                "pred_logits", "pred_masks", "pred_style_logits", "pred_quality",
                "pred_efd", "pred_polylines", "pred_ref_points",
            )
            out["dn_outputs"] = {k: out[k][:, :n_dn] for k in _q_keys if k in out}
            for k in _q_keys:
                if k in out:
                    out[k] = out[k][:, n_dn:]
            out["aux_outputs"] = [
                {k: (v[:, n_dn:] if k in _q_keys else v) for k, v in a.items()}
                for a in out["aux_outputs"]
            ]
            out["query_feats"] = out["query_feats"][:, n_dn:]  # strip DN queries

        return out


@dataclass
class CurveSOTAConfig:
    backbone: CurveSegConfig = field(default_factory=CurveSegConfig)
    use_hsv_features: bool = True
    use_gradient_features: bool = True
    num_queries: int = 128
    num_styles: int = 5
    query_layers: int = 5
    query_heads: int = 8
    query_dropout: float = 0.1
    query_ff_mult: int = 4
    align_topk: int = 64
    cross_attn_topk: int = 512   # sparse KV selection for cross-attn (0=disable)
    use_query_routing: bool = True
    memory_bottleneck_ratio: float = 0.375
    dn_groups: int = 2          # number of denoising query groups per image
    dn_noise_scale: float = 0.3  # Gaussian noise std for DN query initialization
    # Ablation config flags (Improvement 3 & 11)
    use_bato: bool = True               # BATO memory reweighting (layer 0)
    use_query_align: bool = True         # Top-k query-memory alignment
    use_position_relation: bool = True   # Relation-DETR pairwise bias
    # Optional heads (disabled by default — enable when annotations exist)
    use_style_head: bool = False         # Per-instance curve style classification
    use_layering_head: bool = False      # Curve layering order prediction (needs layering GT)
    use_efd_head: bool = False           # EFD contour regularisation head (only useful when efd loss enabled)
    use_polyline_head: bool = True       # Direct ordered coordinate trace per query
    polyline_points: int = 192           # Number of normalized (x,y) points predicted per curve
    mask_logit_bias: float = -2.0        # Negative bias to suppress early whole-image masks
    # Legend-guided innovations (A, LCAB, C, E)
    use_legend_queries: bool = True      # Legend-conditioned charts benefit from legend-guided query init
    lcab_temperature: float = 50.0       # LCAB: Lab colour similarity sharpness (larger=sharper)
    legend_shape_temperature: float = 0.35  # LSAB: structural template NCC temperature
    legend_shape_template_hw: Tuple[int, int] = (7, 21)  # LSAB template size
    legend_contrastive_tau: float = 0.1  # C: InfoNCE temperature for legend–curve alignment

    @classmethod
    def chart_preset(cls, **kwargs) -> "CurveSOTAConfig":
        return cls(**kwargs)

    @classmethod
    def legacy_preset(cls, **kwargs) -> "CurveSOTAConfig":
        defaults = dict(
            backbone=CurveSegConfig.legacy_preset(),
            num_queries=240,
            query_layers=6,
            align_topk=96,
            cross_attn_topk=1024,
            memory_bottleneck_ratio=0.5,
            dn_groups=2,
            use_legend_queries=True,
        )
        defaults.update(kwargs)
        return cls(**defaults)


class CurveSOTAQueryNet(nn.Module):
    """
    Output (always present):
      - pred_logits: (B,Q,2)
      - pred_masks: (B,Q,H,W)
      - pred_quality: (B,Q)
      - pred_polylines: (B,Q,K,2), normalized ordered coordinate traces
      - aux_outputs: list of decoder layer predictions
      - centerline_logits, crossing_logits, boundary_logits, direction_vectors
      - grid_logits: (B,1,H,W), only when grid suppression is enabled

    Output (optional, when enabled in CurveSOTAConfig):
      - pred_style_logits: (B,Q,S)   — requires use_style_head=True
      - layering_logits: (B,1,H,W)   — requires use_layering_head=True
      - pred_efd: (B,Q,40)           — requires use_efd_head=True
    """

    def __init__(self, cfg: CurveSOTAConfig = CurveSOTAConfig()):
        super().__init__()
        self.cfg = cfg
        extra_in = (3 if cfg.use_hsv_features else 0) + (3 if cfg.use_gradient_features else 0)
        self.backbone_cfg = replace(cfg.backbone, in_channels=cfg.backbone.in_channels + extra_in)
        self.encoder = CurveMambaEncoder(self.backbone_cfg)
        self.decoder = FPNDecoder(
            self.backbone_cfg.encoder_dims, self.backbone_cfg.decoder_dim,
            stem_dim=(
                self.backbone_cfg.encoder_dims[0] // 2
                if self.backbone_cfg.use_stem_skip else None
            ),
        )
        self.grid_branch = (
            GridSuppressionBranch(
                (
                    self.backbone_cfg.encoder_dims[0],
                    self.backbone_cfg.encoder_dims[1],
                    self.backbone_cfg.encoder_dims[2],
                ),
                decoder_dim=self.backbone_cfg.decoder_dim,
            )
            if self.backbone_cfg.use_grid_suppression else None
        )
        # Learnable scale for grid additive bias (starts at 0 for stable init, M5)
        self.grid_scale = nn.Parameter(torch.zeros(1)) if self.backbone_cfg.use_grid_suppression else None
        self.query_decoder = CurveQueryDecoder(
            d_model=self.backbone_cfg.decoder_dim,
            num_queries=cfg.num_queries,
            num_styles=cfg.num_styles,
            num_layers=cfg.query_layers,
            num_heads=cfg.query_heads,
            dropout=cfg.query_dropout,
            ff_mult=cfg.query_ff_mult,
            align_topk=cfg.align_topk,
            cross_attn_topk=cfg.cross_attn_topk,
            use_query_routing=cfg.use_query_routing,
            use_bato=cfg.use_bato,
            use_query_align=cfg.use_query_align,
            use_position_relation=cfg.use_position_relation,
            use_style_head=cfg.use_style_head,
            use_efd_head=cfg.use_efd_head,
            use_legend_queries=cfg.use_legend_queries,
            use_polyline_head=cfg.use_polyline_head,
            polyline_points=cfg.polyline_points,
            mask_logit_bias=cfg.mask_logit_bias,
        )
        # Innovation A: legend patch encoder (Lab colour + FFT line-style → d_model)
        self.legend_encoder = (
            LegendPatchEncoder(self.backbone_cfg.decoder_dim)
            if cfg.use_legend_queries else None
        )
        bottleneck_dim = max(16, int(self.backbone_cfg.decoder_dim * cfg.memory_bottleneck_ratio))
        self.memory_proj = nn.ModuleList(
            [
                nn.Conv2d(self.backbone_cfg.encoder_dims[3], self.backbone_cfg.decoder_dim, 1, bias=False),
                nn.Conv2d(self.backbone_cfg.encoder_dims[2], self.backbone_cfg.decoder_dim, 1, bias=False),
                nn.Conv2d(self.backbone_cfg.encoder_dims[1], self.backbone_cfg.decoder_dim, 1, bias=False),
            ]
        )
        self.memory_bottleneck = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(self.backbone_cfg.decoder_dim, bottleneck_dim, 1, bias=False),
                    nn.GELU(),
                    nn.Conv2d(bottleneck_dim, self.backbone_cfg.decoder_dim, 1, bias=False),
                )
                for _ in range(3)
            ]
        )
        self.centerline_head = PredictionHead(self.backbone_cfg.decoder_dim, 1)
        self.crossing_head = PredictionHead(self.backbone_cfg.decoder_dim, 1)
        self.boundary_head = PredictionHead(self.backbone_cfg.decoder_dim, 1)
        self.direction_head = PredictionHead(self.backbone_cfg.decoder_dim, 4)
        # Layering head is optional: only meaningful when layering_target annotations exist
        self.layering_head = PredictionHead(self.backbone_cfg.decoder_dim, 1) if cfg.use_layering_head else None

        # Mask-enhanced query initialization: predict preliminary attention
        # map over spatial features, then pool to produce content-aware queries
        d = self.backbone_cfg.decoder_dim
        self.query_init_scorer = nn.Sequential(
            nn.Conv2d(d, d // 2, 3, padding=1, bias=False),
            nn.GroupNorm(4, d // 2),
            nn.GELU(),
            nn.Conv2d(d // 2, cfg.num_queries, 1),
        )
        self.query_init_proj = nn.Linear(d, d)
        self.query_coord_proj = nn.Sequential(
            nn.Linear(2, d),
            nn.GELU(),
            nn.Linear(d, d),
        )

    @staticmethod
    def _normalized_xy_grid(h: int, w: int, device: torch.device, dtype: torch.dtype) -> Tensor:
        ys = torch.linspace(0.0, 1.0, h, device=device, dtype=dtype)
        xs = torch.linspace(0.0, 1.0, w, device=device, dtype=dtype)
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")
        return torch.stack([xx.reshape(-1), yy.reshape(-1)], dim=-1)

    def _augment_input(self, images: Tensor) -> Tensor:
        feats = [images]
        if self.cfg.use_hsv_features:
            feats.append(_rgb_to_hsv(images))
        if self.cfg.use_gradient_features:
            feats.append(_scharr_features(images))
        return torch.cat(feats, dim=1)

    def _make_dn_queries(
        self,
        mask_feat: Tensor,                        # (B, C, H, W)
        instance_targets: List[Dict[str, Tensor]],
    ) -> Tuple[Optional[Tensor], Optional[dict]]:
        """Create denoising queries from GT masks via masked-avg-pool + Gaussian noise."""
        b, c, h, w = mask_feat.shape
        device = mask_feat.device
        n_gts = [t["masks"].shape[0] if "masks" in t and t["masks"].numel() > 0 else 0
                 for t in instance_targets]
        max_n = max(n_gts) if n_gts else 0
        if max_n == 0:
            return None, None

        groups = self.cfg.dn_groups
        scale = self.cfg.dn_noise_scale
        all_q: List[Tensor] = []

        for i in range(b):
            if n_gts[i] == 0:
                all_q.append(torch.zeros(groups * max_n, c, device=device))
                continue
            gt = instance_targets[i]["masks"].float().to(device)   # (N, H, W)
            if gt.shape[-2:] != (h, w):
                gt = F.interpolate(gt.unsqueeze(1), size=(h, w), mode="nearest").squeeze(1)
            # Masked average pool: (N, C)
            m = gt.unsqueeze(1)                                     # (N, 1, H, W)
            feat = mask_feat[i].unsqueeze(0)                        # (1, C, H, W)
            base = (m * feat).flatten(2).sum(2) / m.flatten(2).sum(2).clamp_min(1.0)
            if n_gts[i] < max_n:
                pad = torch.zeros(max_n - n_gts[i], c, device=device)
                base = torch.cat([base, pad], dim=0)
            # Repeat with different noise for each group
            group_qs = [base + torch.randn_like(base) * scale for _ in range(groups)]
            all_q.append(torch.cat(group_qs, dim=0))               # (groups*max_n, C)

        dn_q = torch.stack(all_q, dim=0)                           # (B, groups*max_n, C)
        dn_meta = {"n_gts": n_gts, "max_n": max_n, "groups": groups}
        return dn_q, dn_meta

    def forward(
        self,
        images: Tensor,
        instance_targets: Optional[List[Dict[str, Tensor]]] = None,  # for DN during training
        legend_patches: Optional[List[Optional[Tensor]]] = None,     # B × Optional[(N_i,3,H,W)]
        legend_ids: Optional[List[Optional[Tensor]]] = None,         # B x Optional[(N_i,)]
    ) -> Dict[str, Tensor]:
        out_hw = images.shape[-2:]
        x = self._augment_input(images)
        f1, f2, f3, f4, stem_half, snake_offsets = self.encoder(x)
        fused = self.decoder(
            (f1, f2, f3, f4),
            stem_feat=stem_half if self.backbone_cfg.use_stem_skip else None,
        )

        grid_logits_low: Optional[Tensor] = None
        if self.grid_branch is not None:
            grid_bias, grid_logits_low = self.grid_branch((f1, f2, f3))
        if self.grid_scale is not None and self.grid_branch is not None:
            if grid_bias.shape[-2:] != fused.shape[-2:]:
                grid_bias = F.interpolate(
                    grid_bias, size=fused.shape[-2:], mode="bilinear", align_corners=False
                )
            fused = fused + self.grid_scale * grid_bias

        memories = [
            rearrange(self.memory_bottleneck[0](self.memory_proj[0](f4)), "b c h w -> b (h w) c"),
            rearrange(self.memory_bottleneck[1](self.memory_proj[1](f3)), "b c h w -> b (h w) c"),
            rearrange(self.memory_bottleneck[2](self.memory_proj[2](f2)), "b c h w -> b (h w) c"),
        ]

        dn_q, dn_meta = None, None
        if self.training and instance_targets is not None and self.cfg.dn_groups > 0:
            dn_q, dn_meta = self._make_dn_queries(fused, instance_targets)

        # Mask-enhanced query initialization: compute per-query attention
        # maps over spatial features, then weighted-avg-pool to init queries
        attn_maps = self.query_init_scorer(fused)  # (B, Q, H', W')
        attn_maps = attn_maps.flatten(2).softmax(dim=2)  # (B, Q, H'W')
        feat_flat = rearrange(fused, "b c h w -> b c (h w)")  # (B, C, H'W')
        content_init = torch.einsum("bqn,bcn->bqc", attn_maps, feat_flat)
        grid = self._normalized_xy_grid(
            fused.shape[-2], fused.shape[-1], fused.device, fused.dtype
        )
        query_anchors = torch.einsum("bqn,nc->bqc", attn_maps, grid).clamp(0.0, 1.0)
        content_init = (
            self.query_init_proj(content_init)
            + self.query_coord_proj(query_anchors)
        )  # (B, Q, C)

        # ── Legend-guided innovations (A, LCAB, C, E) ────────────────────────
        legend_init: Optional[Tensor] = None
        legend_valid: Optional[Tensor] = None
        legend_color_biases: Optional[List[Tensor]] = None
        legend_feats_out: Optional[Tensor] = None   # exposed for criterion (loss C)
        legend_modality_out: Optional[Tensor] = None
        legend_ids_out: Optional[Tensor] = None

        if legend_patches is not None and self.legend_encoder is not None:
            B = images.shape[0]
            device = images.device
            d = self.backbone_cfg.decoder_dim
            # Maximum legend count across batch (for padding)
            n_legs = [p.shape[0] if p is not None and p.numel() > 0 else 0
                      for p in legend_patches]
            max_n = max(n_legs) if n_legs else 0

            if max_n > 0:
                leg_q = images.new_zeros(B, max_n, d)           # (B, N_max, D)
                leg_v = images.new_zeros(B, max_n, dtype=torch.bool)  # valid mask
                leg_m = images.new_zeros(B, max_n, 3)           # (B, N_max, 3)
                leg_ids = torch.full((B, max_n), -1, dtype=torch.long, device=device)
                lab_means: List[Optional[Tensor]] = []
                modality_weights: List[Optional[Tensor]] = []

                # Batch device transfer once to minimise CPU↔GPU round-trips
                legend_patches = [
                    p.to(device) if p is not None else None
                    for p in legend_patches
                ]

                for b_idx, (patches_i, n_i) in enumerate(zip(legend_patches, n_legs)):
                    if n_i == 0:
                        lab_means.append(None)
                        modality_weights.append(None)
                        continue
                    p = patches_i.float().clamp(0.0, 1.0)  # already on device
                    enc = self.legend_encoder.encode_modalities(p)
                    leg_q[b_idx, :n_i] = enc["fused"]
                    leg_v[b_idx, :n_i] = True
                    leg_m[b_idx, :n_i] = enc["modality_weights"]
                    if legend_ids is not None and b_idx < len(legend_ids) and legend_ids[b_idx] is not None:
                        ids_i = legend_ids[b_idx].to(device=device, dtype=torch.long)[:n_i]
                    else:
                        ids_i = torch.arange(1, n_i + 1, dtype=torch.long, device=device)
                    leg_ids[b_idx, :ids_i.numel()] = ids_i
                    lab_means.append(
                        LegendPatchEncoder.extract_lab_mean(p)   # (N_i, 3)
                    )
                    modality_weights.append(enc["modality_weights"])

                legend_init = leg_q
                legend_valid = leg_v
                legend_feats_out = leg_q                        # (B, N_max, D) for loss C
                legend_modality_out = leg_m
                legend_ids_out = leg_ids

                # Precompute joint colour/shape legend guidance at 3 memory resolutions.
                memory_hws = [
                    (f4.shape[-2], f4.shape[-1]),
                    (f3.shape[-2], f3.shape[-1]),
                    (f2.shape[-2], f2.shape[-1]),
                ]
                legend_color_biases = compute_legend_guidance_biases(
                    legend_lab_means=lab_means,
                    legend_patches=legend_patches,
                    legend_modality_weights=modality_weights,
                    images_rgb=images.clamp(0.0, 1.0),
                    memory_hws=memory_hws,
                    num_queries=self.cfg.num_queries,
                    color_temperature=self.cfg.lcab_temperature,
                    shape_temperature=self.cfg.legend_shape_temperature,
                    template_hw=self.cfg.legend_shape_template_hw,
                )
        # ─────────────────────────────────────────────────────────────────────

        qout = self.query_decoder(
            memories, fused, out_hw, dn_q=dn_q,
            content_init=content_init,
            anchor_points=query_anchors,
            legend_init=legend_init,
            legend_valid=legend_valid,
            legend_color_biases=legend_color_biases,
        )
        result: Dict[str, Tensor] = {
            "pred_logits": qout["pred_logits"],
            "pred_masks": qout["pred_masks"],
            "pred_quality": qout["pred_quality"],
            "aux_outputs": qout["aux_outputs"],
            "query_feats": qout["query_feats"],   # needed for PCC contrastive loss
            "centerline_logits": self.centerline_head(fused, out_hw),
            "crossing_logits": self.crossing_head(fused, out_hw),
            "boundary_logits": self.boundary_head(fused, out_hw),
            "direction_vectors": self.direction_head(fused, out_hw),
        }
        if grid_logits_low is not None:
            result["grid_logits"] = F.interpolate(
                grid_logits_low, size=out_hw, mode="bilinear", align_corners=False
            )
        # Optional outputs: only included when the corresponding head is enabled
        if "pred_efd" in qout:
            result["pred_efd"] = qout["pred_efd"]
        if "pred_style_logits" in qout:
            result["pred_style_logits"] = qout["pred_style_logits"]
        if "pred_polylines" in qout:
            result["pred_polylines"] = qout["pred_polylines"]
        if "pred_ref_points" in qout:
            result["pred_ref_points"] = qout["pred_ref_points"]
        if self.layering_head is not None:
            result["layering_logits"] = self.layering_head(fused, out_hw)
        # Expose snake offsets for offset alignment loss (DDP-safe: from return value)
        result["snake_offsets"] = snake_offsets
        if dn_meta is not None:
            result["dn_outputs"] = qout.get("dn_outputs", {})
            result["dn_meta"] = dn_meta   # type: ignore[assignment]
        # Legend feats for contrastive loss (Group E, Innovation C)
        # Included only when legend_patches was provided to this forward call
        if legend_feats_out is not None:
            result["legend_feats"] = legend_feats_out   # (B, N_max, D)
            result["legend_valid"] = legend_valid         # (B, N_max) bool
            result["legend_ids"] = legend_ids_out         # (B, N_max) long, -1 for padding
            result["legend_modality_weights"] = legend_modality_out  # (B, N_max, 3)
        return result


def _hungarian_assign(cost: Tensor) -> Tuple[Tensor, Tensor]:
    """Optimal bipartite matching via scipy (C implementation, ~50× faster than pure Python)."""
    if cost.numel() == 0:
        z = torch.empty(0, dtype=torch.long, device=cost.device)
        return z, z
    from scipy.optimize import linear_sum_assignment
    matrix = cost.detach().float().cpu().numpy()
    rows, cols = linear_sum_assignment(matrix)
    return (
        torch.tensor(rows, dtype=torch.long, device=cost.device),
        torch.tensor(cols, dtype=torch.long, device=cost.device),
    )


class OneToManyMatcher(nn.Module):
    """
    For each GT instance, selects the top-K scoring predicted queries as positives
    (one-to-many assignment). Used as an auxiliary training signal alongside the
    main one-to-one Hungarian matching to provide denser supervision.
    """

    def __init__(self, top_k: int = 4):
        super().__init__()
        self.top_k = top_k

    @torch.no_grad()
    def forward(
        self,
        outputs: Dict[str, Tensor],
        targets: List[Dict[str, Tensor]],
    ) -> List[Tuple[Tensor, Tensor]]:
        pred_masks = torch.sigmoid(outputs["pred_masks"])          # (B, Q, H, W)
        cls_scores = outputs["pred_logits"].softmax(-1)[..., 1]    # (B, Q)
        results: List[Tuple[Tensor, Tensor]] = []
        for b_idx in range(pred_masks.shape[0]):
            gt = targets[b_idx]["masks"].float().to(pred_masks.device)
            if gt.numel() == 0:
                z = torch.empty(0, dtype=torch.long, device=pred_masks.device)
                results.append((z, z))
                continue
            if gt.shape[-2:] != pred_masks.shape[-2:]:
                gt = F.interpolate(gt.unsqueeze(1), size=pred_masks.shape[-2:], mode="nearest").squeeze(1)
            pm = pred_masks[b_idx].flatten(1)          # (Q, HW)
            tm = gt.flatten(1)                          # (N, HW)
            inter = torch.einsum("qd,nd->qn", pm, tm)        # (Q, N)
            union = pm.sum(1, keepdim=True) + tm.sum(1).unsqueeze(0) - inter  # (Q,1)+(1,N)-(Q,N)
            iou = inter / (union + 1e-6)               # (Q, N)
            combined = iou * cls_scores[b_idx].unsqueeze(1)
            src_list, tgt_list = [], []
            assigned: set = set()
            for g in range(gt.shape[0]):
                k = min(self.top_k, pred_masks.shape[1])
                topk_q = torch.topk(combined[:, g], k).indices
                # Each query assigned to at most one GT (keep first assignment)
                unique_q = [qi for qi in topk_q.tolist() if qi not in assigned]
                assigned.update(unique_q)
                if unique_q:
                    src_list.append(torch.tensor(unique_q, dtype=torch.long, device=pred_masks.device))
                    tgt_list.append(torch.full((len(unique_q),), g, dtype=torch.long, device=pred_masks.device))
            if src_list:
                results.append((torch.cat(src_list), torch.cat(tgt_list)))
            else:
                z = torch.empty(0, dtype=torch.long, device=pred_masks.device)
                results.append((z, z))
        return results


@dataclass
class MatcherWeights:
    # Centerline/coordinate-first matching.  The mask terms remain useful for
    # coarse localization, but the ordered JSON polyline is the strongest signal.
    cls: float = 1.0
    mask: float = 0.25
    dice: float = 0.25
    polyline: float = 20.0
    anchor: float = 4.0
    style: float = 1.0


def _target_curve_centers(target: Dict[str, Tensor], device: torch.device) -> Tensor:
    """Return normalized (x, y) centers for each target curve."""
    if "polylines" in target and target["polylines"].numel() > 0:
        return target["polylines"].to(device).float().clamp(0.0, 1.0).mean(dim=1)

    masks = target["masks"].to(device).float()
    centers: List[Tensor] = []
    for m in masks:
        ys, xs = torch.where(m > 0.5)
        if xs.numel() == 0:
            centers.append(m.new_tensor([0.5, 0.5]))
        else:
            h, w = m.shape[-2:]
            centers.append(torch.stack([
                xs.float().mean() / max(float(w - 1), 1.0),
                ys.float().mean() / max(float(h - 1), 1.0),
            ]))
    return torch.stack(centers, dim=0) if centers else masks.new_zeros((0, 2))


def _pairwise_polyline_cost(pred: Tensor, target: Tensor) -> Tensor:
    """Pairwise ordered-polyline cost with direction-invariant matching.

    pred:   (Q, K, 2), normalized to [0, 1]
    target: (N, K, 2), normalized to [0, 1]
    returns (Q, N) ordered L1 cost, allowing reversed GT order.
    """
    if pred.numel() == 0 or target.numel() == 0:
        return pred.new_zeros(pred.shape[0], target.shape[0])
    pred = pred.float().clamp(0.0, 1.0)
    target = target.float().clamp(0.0, 1.0)
    if target.shape[-2] != pred.shape[-2]:
        # Resample target with linear interpolation in the point dimension.
        target = F.interpolate(
            target.permute(0, 2, 1),
            size=pred.shape[-2],
            mode="linear",
            align_corners=True,
        ).permute(0, 2, 1)
    diff = (pred[:, None, :, :] - target[None, :, :, :]).abs()
    direct = diff.mean(dim=(-1, -2))
    target_rev = torch.flip(target, dims=[1])
    diff_rev = (pred[:, None, :, :] - target_rev[None, :, :, :]).abs()
    reverse = diff_rev.mean(dim=(-1, -2))
    return torch.minimum(direct, reverse)


class HungarianCurveMatcher(nn.Module):
    def __init__(self, weights: MatcherWeights = MatcherWeights()):
        super().__init__()
        self.weights = weights

    @torch.no_grad()
    def forward(self, outputs: Dict[str, Tensor], targets: List[Dict[str, Tensor]]) -> List[Tuple[Tensor, Tensor]]:
        pred_logits = outputs["pred_logits"]
        pred_masks = outputs["pred_masks"]
        pred_style = outputs.get("pred_style_logits", None)
        result: List[Tuple[Tensor, Tensor]] = []
        eps = 1e-6
        for b in range(pred_logits.shape[0]):
            tgt_masks = targets[b]["masks"].float().to(pred_masks.device)
            if tgt_masks.numel() == 0:
                z = torch.empty(0, dtype=torch.long, device=pred_masks.device)
                result.append((z, z))
                continue
            if tgt_masks.shape[-2:] != pred_masks.shape[-2:]:
                tgt_masks = F.interpolate(tgt_masks.unsqueeze(1), size=pred_masks.shape[-2:], mode="nearest").squeeze(1)

            cost_cls = -pred_logits[b].softmax(-1)[:, 1].unsqueeze(1).expand(-1, tgt_masks.shape[0])
            pm = torch.sigmoid(pred_masks[b]).flatten(1).clamp(eps, 1.0 - eps)
            tm = tgt_masks.flatten(1)
            pm_e = pm[:, None, :]
            tm_e = tm[None, :, :]
            cost_mask = -(tm_e * torch.log(pm_e) + (1 - tm_e) * torch.log(1 - pm_e)).mean(-1)
            inter = (pm_e * tm_e).sum(-1)
            denom = pm_e.sum(-1) + tm_e.sum(-1)
            cost_dice = 1.0 - (2.0 * inter + 1.0) / (denom + 1.0)
            cost = self.weights.cls * cost_cls + self.weights.mask * cost_mask + self.weights.dice * cost_dice

            if (
                self.weights.polyline > 0
                and "pred_polylines" in outputs
                and "polylines" in targets[b]
                and targets[b]["polylines"].numel() > 0
            ):
                cost_poly = _pairwise_polyline_cost(
                    outputs["pred_polylines"][b],
                    targets[b]["polylines"].to(pred_logits.device),
                )
                if cost_poly.shape == cost.shape:
                    cost = cost + self.weights.polyline * cost_poly

            if self.weights.anchor > 0 and "pred_ref_points" in outputs:
                pred_ref = outputs["pred_ref_points"][b].to(pred_logits.device).float().clamp(0.0, 1.0)
                tgt_centers = _target_curve_centers(targets[b], pred_logits.device)
                if tgt_centers.numel() > 0:
                    cost_anchor = (pred_ref[:, None, :] - tgt_centers[None, :, :]).abs().mean(dim=-1)
                    if cost_anchor.shape == cost.shape:
                        cost = cost + self.weights.anchor * cost_anchor

            if pred_style is not None and "styles" in targets[b]:
                style_prob = pred_style[b].softmax(-1)
                style_ids = targets[b]["styles"].long().to(style_prob.device).clamp(0, style_prob.shape[-1] - 1)
                cost = cost + self.weights.style * (-style_prob[:, style_ids])

            cost = torch.nan_to_num(cost, nan=1e4, posinf=1e4, neginf=-1e4)
            result.append(_hungarian_assign(cost))
        return result


def _mask_to_efd(mask: Tensor, n_harmonics: int = 10) -> Optional[Tensor]:
    """Extract Elliptical Fourier Descriptors from a binary mask contour.

    Uses cv2.findContours for efficient boundary extraction, then computes
    the first n_harmonics Fourier coefficient pairs (a_n, b_n, c_n, d_n)
    following the Kuhl-Giardina parameterization.

    Returns: (4*n_harmonics,) tensor or None if no valid contour found.
    """
    import cv2 as _cv2
    m = (mask > 0.5).cpu().numpy().astype("uint8")
    contours, _ = _cv2.findContours(m, _cv2.RETR_EXTERNAL, _cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None
    coords = max(contours, key=len).squeeze(1).tolist()  # largest contour
    if len(coords) < 8:
        return None

    pts = torch.tensor(coords, dtype=torch.float32)  # (N, 2)
    n = pts.shape[0]

    # Compute cumulative arc-length parameter
    diffs = pts[1:] - pts[:-1]
    diffs = torch.cat([diffs, (pts[0] - pts[-1]).unsqueeze(0)], dim=0)
    dt = diffs.norm(dim=1).clamp_min(1e-6)
    t = torch.cumsum(dt, dim=0)
    T = t[-1]

    # Fourier coefficients
    coeffs = []
    for k in range(1, n_harmonics + 1):
        factor = T / (2.0 * k * k * math.pi * math.pi)
        cos_term = torch.cos(2.0 * k * math.pi * t / T)
        cos_prev = torch.cos(2.0 * k * math.pi * (t - dt) / T)
        sin_term = torch.sin(2.0 * k * math.pi * t / T)
        sin_prev = torch.sin(2.0 * k * math.pi * (t - dt) / T)

        dx = diffs[:, 0] / dt
        dy = diffs[:, 1] / dt

        a_k = factor * (dx * (cos_term - cos_prev)).sum()
        b_k = factor * (dx * (sin_term - sin_prev)).sum()
        c_k = factor * (dy * (cos_term - cos_prev)).sum()
        d_k = factor * (dy * (sin_term - sin_prev)).sum()
        coeffs.extend([a_k, b_k, c_k, d_k])

    result = torch.stack(coeffs)
    # Normalize by first harmonic magnitude for scale invariance
    mag = (result[0] ** 2 + result[1] ** 2 + result[2] ** 2 + result[3] ** 2).sqrt().clamp_min(1e-6)
    return result / mag


@dataclass
class SOTALossWeights:
    """Loss weights for the SOTA objective, organised into 5 groups.

    Group A — Instance Query Losses (10): cls, mask, dice, bg_mask, quality, aux, dn_mask, otm, style, layering
    Group B — Pixel Topology Losses (5): centerline, crossing, boundary, direction, grid
    Group C — Connectivity & Contrastive (2): cape, pcc
    Group D — Snake Offset (1): snake_offset alignment
    Group E — Legend Contrastive (1): legend_contrastive (active when legend_patches passed)
    """
    no_object: float = 4.0
    # --- Group A: Instance Query Losses ---
    cls: float = 2.0
    mask: float = 0.5
    dice: float = 0.25
    mask_area: float = 0.5     # area prior to prevent over-filled matched query masks
    bg_mask: float = 1.2       # force unmatched/background queries to predict empty masks
    quality: float = 0.8
    polyline: float = 15.0      # direct ordered coordinate trace supervision
    anchor: float = 2.0         # align query spatial anchors to GT curve centers
    query_diversity: float = 0.03  # discourage duplicated high-score query polylines
    aux: float = 0.01
    dn_mask: float = 0.02       # denoising query supervision
    otm: float = 0.0            # one-to-many auxiliary matching
    style: float = 0.5          # optional per-instance style classification
    layering: float = 0.3       # optional layering head supervision
    # --- Group B: Pixel Topology Losses ---
    centerline: float = 1.0
    centerline_area: float = 0.0  # area prior for dense centerline head to prevent broad activation
    crossing: float = 0.75
    boundary: float = 0.2
    direction: float = 0.25
    grid: float = 0.0          # grid/background auxiliary loss (supervises grid_logits_conv)
    # --- Group C: Connectivity & Contrastive ---
    cape: float = 0.3           # CAPE gap + bridge connectivity (MICCAI 2025)
    pcc: float = 0.05           # query-level PCC contrastive (CAVIS, ICCV 2025)
    # --- Group D: Snake Offset ---
    snake_offset: float = 0.1   # Snake offset alignment with GT tangent direction
    # --- Group E: Legend Contrastive ---
    legend_contrastive: float = 0.05  # InfoNCE legend–curve alignment; keep small in chart preset
    # --- Optional (disabled by default) ---
    topograph: float = 0.0      # Topograph multi-threshold topology (ICLR 2025); set >0 to enable
    efd: float = 0.0            # Elliptical Fourier Descriptor (EFDTR, ICML 2025); set >0 to enable

    @classmethod
    def chart_preset(cls, **kwargs) -> "SOTALossWeights":
        return cls(**kwargs)

    @classmethod
    def legacy_preset(cls, **kwargs) -> "SOTALossWeights":
        defaults = dict(
            dn_mask=1.0,
            otm=0.5,
            style=0.5,
            layering=0.3,
            bg_mask=0.5,
            centerline=0.8,
            centerline_area=0.5,
            query_diversity=0.05,
            crossing=0.6,
            boundary=0.6,
            direction=0.3,
            grid=0.3,
            cape=0.2,
            pcc=0.3,
            snake_offset=0.1,
            legend_contrastive=0.2,
        )
        defaults.update(kwargs)
        return cls(**defaults)


class CurveSOTACriterion(nn.Module):
    def __init__(
        self,
        weights: SOTALossWeights = SOTALossWeights(),
        matcher_weights: MatcherWeights = MatcherWeights(),
        legend_contrastive_tau: float = 0.1,
        use_uncertainty_weighting: bool = True,
    ):
        super().__init__()
        self.weights = weights
        self.legend_contrastive_tau = legend_contrastive_tau
        self.matcher = HungarianCurveMatcher(matcher_weights)
        self.one_to_many_matcher = OneToManyMatcher(top_k=2)
        self.use_uncertainty_weighting = use_uncertainty_weighting
        self._loss_keys = (
            "cls", "mask", "dice", "mask_area", "bg_mask", "quality", "polyline", "anchor", "query_diversity", "aux", "dn_mask", "otm", "style", "layering",
            "centerline", "centerline_area", "crossing", "boundary", "direction", "grid",
            "cape", "pcc", "snake_offset", "legend_contrastive",
            "topograph", "efd",
        )
        if self.use_uncertainty_weighting:
            self.log_vars = nn.ParameterDict({
                k: nn.Parameter(torch.zeros(1)) for k in self._loss_keys
            })

    @staticmethod
    def _dict_to_instance_targets(targets: Dict[str, Tensor], batch_size: int, device: torch.device) -> List[Dict[str, Tensor]]:
        if "instance_masks" in targets:
            masks_b = targets["instance_masks"].to(device).float()
            valid_b = targets.get("instance_valid")
            if valid_b is None:
                valid_b = masks_b.flatten(2).sum(dim=-1) > 0
            else:
                valid_b = valid_b.to(device) > 0.5
            out: List[Dict[str, Tensor]] = []
            for b in range(batch_size):
                keep = valid_b[b]
                masks = masks_b[b, keep]
                item = {
                    "masks": masks,
                    "labels": torch.ones(masks.shape[0], dtype=torch.long, device=device),
                }
                if "curve_ids" in targets:
                    item["curve_ids"] = targets["curve_ids"].to(device).long()[b, keep]
                if "gt_polylines" in targets:
                    poly_b = targets["gt_polylines"].to(device).float()[b, keep].clone()
                    h_poly, w_poly = masks_b.shape[-2:]
                    if poly_b.numel() > 0:
                        poly_b[..., 0] = poly_b[..., 0] / max(float(w_poly - 1), 1.0)
                        poly_b[..., 1] = poly_b[..., 1] / max(float(h_poly - 1), 1.0)
                    item["polylines"] = poly_b.clamp(0.0, 1.0)
                if "instance_styles" in targets and "instance_ids" in targets:
                    ids = targets["instance_ids"].to(device).long()
                    style_map = targets["instance_styles"].to(device).long()
                    curve_ids = targets.get("curve_ids")
                    styles = []
                    for local_idx in torch.where(keep)[0]:
                        if curve_ids is not None and int(curve_ids[b, local_idx]) > 0:
                            uid = int(curve_ids[b, local_idx])
                            pix = style_map[b][ids[b] == uid]
                        else:
                            pix = style_map[b][masks_b[b, local_idx] > 0.5]
                        styles.append(torch.mode(pix).values if pix.numel() else torch.tensor(0, device=device))
                    if styles:
                        item["styles"] = torch.stack(styles).long()
                out.append(item)
            return out

        if "instance_ids" not in targets:
            raise ValueError("targets dict mode requires `instance_ids` of shape (B,H,W)")
        ids = targets["instance_ids"].to(device).long()
        out: List[Dict[str, Tensor]] = []
        for b in range(batch_size):
            uids = torch.unique(ids[b])
            uids = uids[uids > 0]
            if uids.numel() == 0:
                h, w = ids.shape[-2:]
                out.append({"masks": torch.zeros(0, h, w, device=device), "labels": torch.zeros(0, dtype=torch.long, device=device)})
                continue
            masks = torch.stack([(ids[b] == uid).float() for uid in uids], dim=0)
            item = {
                "masks": masks,
                "labels": torch.ones(uids.numel(), dtype=torch.long, device=device),
                "curve_ids": uids.long(),
            }
            if "instance_styles" in targets:
                style_map = targets["instance_styles"].to(device).long()
                styles = []
                for uid in uids:
                    pix = style_map[b][ids[b] == uid]
                    styles.append(torch.mode(pix).values if pix.numel() else torch.tensor(0, device=device))
                item["styles"] = torch.stack(styles).long()
            out.append(item)
        return out

    @staticmethod
    def _get_matched_masks(
        pred_masks: Tensor,
        targets: List[Dict[str, Tensor]],
        indices: List[Tuple[Tensor, Tensor]],
    ) -> Tuple[Optional[Tensor], Optional[Tensor]]:
        src, tgt = [], []
        for b, (src_idx, tgt_idx) in enumerate(indices):
            if src_idx.numel() == 0:
                continue
            src.append(pred_masks[b, src_idx])
            tgt.append(targets[b]["masks"][tgt_idx])
        if not src:
            return None, None
        src_t = torch.cat(src, dim=0)
        tgt_t = torch.cat(tgt, dim=0)
        if src_t.shape[-2:] != tgt_t.shape[-2:]:
            tgt_t = F.interpolate(tgt_t.unsqueeze(1), size=src_t.shape[-2:], mode="nearest").squeeze(1)
        return src_t, tgt_t

    def _loss_labels(self, pred_logits: Tensor, indices: List[Tuple[Tensor, Tensor]]) -> Tensor:
        bsz, q, _ = pred_logits.shape
        target_classes = torch.zeros((bsz, q), dtype=torch.long, device=pred_logits.device)
        for b, (src_idx, _) in enumerate(indices):
            if src_idx.numel():
                target_classes[b, src_idx] = 1
        class_weight = pred_logits.new_tensor([self.weights.no_object, 1.0])
        return F.cross_entropy(pred_logits.transpose(1, 2), target_classes, weight=class_weight)

    def _loss_masks(
        self,
        pred_masks: Tensor,
        targets: List[Dict[str, Tensor]],
        indices: List[Tuple[Tensor, Tensor]],
    ) -> Tuple[Tensor, Tensor]:
        src, tgt = self._get_matched_masks(pred_masks, targets, indices)
        if src is None or tgt is None:
            z = pred_masks.sum() * 0.0
            return z, z
        return sigmoid_focal_loss(src.unsqueeze(1), tgt.unsqueeze(1)), dice_loss_from_logits(src.unsqueeze(1), tgt.unsqueeze(1))

    def _loss_mask_area(
        self,
        pred_masks: Tensor,
        targets: List[Dict[str, Tensor]],
        indices: List[Tuple[Tensor, Tensor]],
    ) -> Tensor:
        """Match predicted instance area to thin GT curve area to stop over-filling."""
        src, tgt = self._get_matched_masks(pred_masks, targets, indices)
        if src is None or tgt is None:
            return pred_masks.sum() * 0.0
        pred_area = torch.sigmoid(src).flatten(1).mean(dim=1)
        gt_area = tgt.float().flatten(1).mean(dim=1)
        return F.smooth_l1_loss(pred_area, gt_area)

    def _loss_unmatched_bg_masks(
        self,
        pred_logits: Tensor,
        pred_masks: Tensor,
        indices: List[Tuple[Tensor, Tensor]],
    ) -> Tensor:
        """Penalise masks from queries that Hungarian did not match to any GT.

        Classification loss already labels unmatched queries as background, but
        without this term their mask logits can still stay large and later pass
        post-processing thresholds. The BCE term pushes those masks to zero;
        the area term directly discourages broad low-confidence masks.
        """
        bsz, q = pred_logits.shape[:2]
        matched = torch.zeros((bsz, q), dtype=torch.bool, device=pred_logits.device)
        for b, (src_idx, _) in enumerate(indices):
            if src_idx.numel() > 0:
                matched[b, src_idx] = True
        bg = ~matched
        if not bg.any():
            return pred_masks.sum() * 0.0
        bg_logits = pred_masks[bg]
        zero = torch.zeros_like(bg_logits)
        bce = F.binary_cross_entropy_with_logits(bg_logits, zero)
        area = torch.sigmoid(bg_logits).flatten(1).mean(dim=1).mean()
        return bce + area

    def _loss_centerline_area(
        self,
        centerline_logits: Tensor,
        centerline_target: Tensor,
    ) -> Tensor:
        """Asymmetric sparsity prior for the dense centerline head.

        A mean-area SmoothL1 is too gentle when the head lights up a large part
        of the image.  Allow a narrow tolerance band around the 1px GT centerline
        area, then penalize over-active predictions with a log-ratio term plus a
        background probability term. Positive recall is still handled by the
        centerline supervision itself.
        """
        target = _ensure_channel_first_mask(centerline_target.to(centerline_logits.device).float())
        prob = torch.sigmoid(centerline_logits)
        if prob.shape[-2:] != target.shape[-2:]:
            target = F.interpolate(target, size=prob.shape[-2:], mode="nearest")
        pred_area = prob.flatten(1).mean(dim=1)
        gt_area = target.flatten(1).mean(dim=1)
        allowed_area = (gt_area * 4.0).clamp_min(1e-4).clamp_max(0.12)
        over_ratio = (pred_area / allowed_area).clamp_min(1e-6)
        over_loss = F.relu(torch.log(over_ratio)).square().mean()

        bg = (1.0 - target).clamp(0.0, 1.0)
        bg_prob = (prob * bg).flatten(1).sum(dim=1) / bg.flatten(1).sum(dim=1).clamp_min(1.0)
        return over_loss + 0.25 * bg_prob.mean()

    def _get_matched_polylines(
        self,
        pred_polylines: Optional[Tensor],
        targets: List[Dict[str, Tensor]],
        indices: List[Tuple[Tensor, Tensor]],
    ) -> Tuple[Optional[Tensor], Optional[Tensor]]:
        if pred_polylines is None:
            return None, None
        pred_list: List[Tensor] = []
        tgt_list: List[Tensor] = []
        for b, (src_idx, tgt_idx) in enumerate(indices):
            if src_idx.numel() == 0 or "polylines" not in targets[b]:
                continue
            polys = targets[b]["polylines"].to(pred_polylines.device).float()
            if polys.numel() == 0:
                continue
            pred_list.append(pred_polylines[b, src_idx])
            tgt_list.append(polys[tgt_idx])
        if not pred_list:
            return None, None
        pred = torch.cat(pred_list, dim=0).clamp(0.0, 1.0)
        tgt = torch.cat(tgt_list, dim=0).clamp(0.0, 1.0)
        if tgt.shape[-2] != pred.shape[-2]:
            tgt = F.interpolate(
                tgt.permute(0, 2, 1),
                size=pred.shape[-2],
                mode="linear",
                align_corners=True,
            ).permute(0, 2, 1)
        return pred, tgt

    def _loss_quality(
        self,
        pred_quality: Optional[Tensor],
        pred_masks: Tensor,
        pred_polylines: Optional[Tensor],
        targets: List[Dict[str, Tensor]],
        indices: List[Tuple[Tensor, Tensor]],
    ) -> Tensor:
        """Quality supervises the score used by post-processing.

        For curve coordinate recovery, mask IoU alone is a weak target.  We use
        a hybrid target dominated by ordered-polyline agreement whenever JSON
        polylines are available, so that high-quality queries are those whose
        centerline/coordinates are correct, not just whose thick mask overlaps.
        """
        if pred_quality is None:
            return pred_masks.sum() * 0.0
        src_mask, tgt_mask = self._get_matched_masks(pred_masks, targets, indices)
        if src_mask is None or tgt_mask is None:
            return pred_quality.sum() * 0.0

        src_q: List[Tensor] = []
        for b, (src_idx, _) in enumerate(indices):
            if src_idx.numel() == 0:
                continue
            src_q.append(pred_quality[b, src_idx])
        if not src_q:
            return pred_quality.sum() * 0.0
        q_pred = torch.cat(src_q, dim=0)

        probs = torch.sigmoid(src_mask)
        tgt = tgt_mask.float()
        inter = (probs * tgt).flatten(1).sum(dim=1)
        union = (probs + tgt - probs * tgt).flatten(1).sum(dim=1)
        mask_iou = ((inter + 1e-6) / (union + 1e-6)).clamp(0.0, 1.0)

        quality_target = mask_iou
        pred_p, tgt_p = self._get_matched_polylines(pred_polylines, targets, indices)
        if pred_p is not None and tgt_p is not None and pred_p.shape[0] == mask_iou.shape[0]:
            tgt_rev = torch.flip(tgt_p, dims=[1])
            d_direct = torch.norm(pred_p - tgt_p, dim=-1).mean(dim=1)
            d_reverse = torch.norm(pred_p - tgt_rev, dim=-1).mean(dim=1)
            poly_dist = torch.minimum(d_direct, d_reverse)
            poly_score = torch.exp(-poly_dist / 0.05).clamp(0.0, 1.0)
            quality_target = (0.30 * mask_iou + 0.70 * poly_score).clamp(0.0, 1.0)
        return F.binary_cross_entropy_with_logits(q_pred, quality_target.detach())

    @staticmethod
    def _resample_points_np(points: np.ndarray, num_points: int) -> np.ndarray:
        """Resample an ordered polyline to exactly ``num_points`` points."""
        if num_points <= 0:
            return np.zeros((0, 2), dtype=np.float32)
        points = np.asarray(points, dtype=np.float32)
        if len(points) == 0:
            return np.zeros((num_points, 2), dtype=np.float32)
        if len(points) == 1:
            return np.repeat(points[:1], num_points, axis=0).astype(np.float32)
        seg = np.linalg.norm(points[1:] - points[:-1], axis=1)
        arc = np.concatenate([[0.0], np.cumsum(seg)])
        total = float(arc[-1])
        if total <= 1e-6:
            return np.repeat(points[:1], num_points, axis=0).astype(np.float32)
        sample = np.linspace(0.0, total, num_points)
        x = np.interp(sample, arc, points[:, 0])
        y = np.interp(sample, arc, points[:, 1])
        return np.stack([x, y], axis=1).astype(np.float32)

    @staticmethod
    def _mask_to_normalized_polyline(mask: Tensor, num_points: int) -> np.ndarray:
        """Trace a GT instance mask into normalized image coordinates."""
        h, w = mask.shape[-2:]
        try:
            from curve_coordinates import mask_to_polyline

            pts = mask_to_polyline(mask.detach().float().cpu(), simplify_epsilon=0.0, max_points=None)
        except Exception:
            m = (mask.detach().float().cpu() > 0.5)
            ys, xs = torch.where(m)
            if xs.numel() == 0:
                pts = np.zeros((0, 2), dtype=np.float32)
            else:
                order = torch.argsort(xs.float() + 1e-3 * ys.float())
                pts = torch.stack([xs[order].float(), ys[order].float()], dim=1).numpy()

        pts = CurveSOTACriterion._resample_points_np(np.asarray(pts, dtype=np.float32), num_points)
        if pts.size:
            pts[:, 0] = pts[:, 0] / max(float(w - 1), 1.0)
            pts[:, 1] = pts[:, 1] / max(float(h - 1), 1.0)
        return np.clip(pts, 0.0, 1.0).astype(np.float32)

    def _loss_polylines(
        self,
        pred_polylines: Optional[Tensor],
        targets: List[Dict[str, Tensor]],
        indices: List[Tuple[Tensor, Tensor]],
    ) -> Tensor:
        """Direct JSON-coordinate loss for query-predicted ordered curve traces.

        Priority is given to ``targets[b]["polylines"]`` generated from the
        original JSON annotations and transformed with the same resize/flip as
        the image.  Mask skeleton tracing remains only as a fallback.
        """
        if pred_polylines is None:
            ref = targets[0]["masks"] if targets and "masks" in targets[0] else torch.tensor(0.0)
            return ref.sum() * 0.0

        pred_list: List[Tensor] = []
        tgt_list: List[Tensor] = []
        num_points = int(pred_polylines.shape[-2])
        for b, (src_idx, tgt_idx) in enumerate(indices):
            if src_idx.numel() == 0:
                continue
            pred_list.append(pred_polylines[b, src_idx])
            if "polylines" in targets[b] and targets[b]["polylines"].numel() > 0:
                polys = targets[b]["polylines"].to(pred_polylines.device).float()
                tgt_list.append(polys[tgt_idx])
            else:
                fallback = []
                for gt_i in tgt_idx.tolist():
                    gt_np = self._mask_to_normalized_polyline(targets[b]["masks"][gt_i], num_points)
                    fallback.append(pred_polylines.new_tensor(gt_np))
                tgt_list.append(torch.stack(fallback, dim=0))

        if not pred_list:
            return pred_polylines.sum() * 0.0

        pred = torch.cat(pred_list, dim=0).clamp(0.0, 1.0)
        tgt = torch.cat(tgt_list, dim=0).to(pred.device).clamp(0.0, 1.0)
        if tgt.shape[-2] != pred.shape[-2]:
            tgt = F.interpolate(
                tgt.permute(0, 2, 1),
                size=pred.shape[-2],
                mode="linear",
                align_corners=True,
            ).permute(0, 2, 1)
        tgt_rev = torch.flip(tgt, dims=[1])

        direct = (pred - tgt).abs().mean(dim=(1, 2))
        reverse = (pred - tgt_rev).abs().mean(dim=(1, 2))
        rev_better = (reverse < direct).view(-1, 1, 1)
        tgt_best = torch.where(rev_better, tgt_rev, tgt)
        ordered = torch.minimum(direct, reverse)

        if pred.shape[1] < 3:
            return ordered.mean()

        pred_tan = F.normalize(pred[:, 1:] - pred[:, :-1], dim=-1, eps=1e-6)
        tgt_tan = F.normalize(tgt_best[:, 1:] - tgt_best[:, :-1], dim=-1, eps=1e-6)
        tangent = 1.0 - (pred_tan * tgt_tan).sum(dim=-1).clamp(-1.0, 1.0)

        pred_curv = pred[:, 2:] - 2.0 * pred[:, 1:-1] + pred[:, :-2]
        tgt_curv = tgt_best[:, 2:] - 2.0 * tgt_best[:, 1:-1] + tgt_best[:, :-2]
        curvature = F.smooth_l1_loss(pred_curv, tgt_curv, reduction="none", beta=0.02).mean(dim=(1, 2))

        endpoint = (
            (pred[:, 0] - tgt_best[:, 0]).abs().mean(dim=1)
            + (pred[:, -1] - tgt_best[:, -1]).abs().mean(dim=1)
        ) * 0.5

        # Chamfer distance is order-agnostic and stabilizes early training when
        # the point order is not yet perfect.
        cdist = torch.cdist(pred.float(), tgt_best.float(), p=2)
        chamfer = 0.5 * (cdist.min(dim=2).values.mean(dim=1) + cdist.min(dim=1).values.mean(dim=1))

        return (
            1.25 * ordered.mean()
            + 0.20 * tangent.mean()
            + 0.08 * curvature.mean()
            + 0.25 * endpoint.mean()
            + 0.20 * chamfer.mean()
        )

    def _loss_anchor_points(
        self,
        pred_ref_points: Optional[Tensor],
        targets: List[Dict[str, Tensor]],
        indices: List[Tuple[Tensor, Tensor]],
    ) -> Tensor:
        """Align each matched query anchor with the GT curve center.

        The anchor is produced by the query-init spatial attention centroid.
        Supervising it gives the query decoder a concrete place in the chart
        before the polyline residual head predicts the full ordered trace.
        """
        if pred_ref_points is None:
            ref = targets[0]["masks"] if targets and "masks" in targets[0] else torch.tensor(0.0)
            return ref.sum() * 0.0
        pred_list: List[Tensor] = []
        tgt_list: List[Tensor] = []
        for b, (src_idx, tgt_idx) in enumerate(indices):
            if src_idx.numel() == 0:
                continue
            pred_list.append(pred_ref_points[b, src_idx])
            tgt_centers = _target_curve_centers(targets[b], pred_ref_points.device)
            tgt_list.append(tgt_centers[tgt_idx])
        if not pred_list:
            return pred_ref_points.sum() * 0.0
        pred = torch.cat(pred_list, dim=0).clamp(0.0, 1.0)
        tgt = torch.cat(tgt_list, dim=0).to(pred.device).clamp(0.0, 1.0)
        return (pred - tgt).abs().mean()

    def _loss_query_diversity(
        self,
        pred_logits: Tensor,
        pred_quality: Optional[Tensor],
        pred_polylines: Optional[Tensor],
    ) -> Tensor:
        """Penalize duplicated high-confidence query polylines.

        This is intentionally weak: it discourages many queries from predicting
        the same curve while still allowing multiple true curves in one chart.
        """
        if pred_polylines is None or pred_polylines.shape[1] < 2:
            return pred_logits.sum() * 0.0
        cls = pred_logits.softmax(-1)[..., 1]
        if pred_quality is not None:
            cls = cls * torch.sigmoid(pred_quality).detach()
        total = pred_logits.new_tensor(0.0)
        valid_batches = 0
        for b in range(pred_polylines.shape[0]):
            scores = cls[b].detach().clamp(0.0, 1.0)
            keep = scores > 0.05
            if int(keep.sum()) < 2:
                continue
            pts = pred_polylines[b, keep].float().clamp(0.0, 1.0)
            sc = scores[keep]
            cost = _pairwise_polyline_cost(pts, pts)
            sim = torch.exp(-cost / 0.025)
            eye = torch.eye(sim.shape[0], dtype=torch.bool, device=sim.device)
            sim = sim.masked_fill(eye, 0.0)
            weights = sc[:, None] * sc[None, :]
            denom = (~eye).float().sum().clamp_min(1.0)
            total = total + (sim * weights).sum() / denom
            valid_batches += 1
        if valid_batches == 0:
            return pred_logits.sum() * 0.0
        return total / valid_batches

    def _loss_style(
        self,
        pred_style: Optional[Tensor],
        targets: List[Dict[str, Tensor]],
        indices: List[Tuple[Tensor, Tensor]],
    ) -> Tensor:
        if pred_style is None:
            return torch.tensor(0.0)
        logits, style_ids = [], []
        for b, (src_idx, tgt_idx) in enumerate(indices):
            if src_idx.numel() == 0 or "styles" not in targets[b]:
                continue
            logits.append(pred_style[b, src_idx])
            style_ids.append(targets[b]["styles"][tgt_idx].to(pred_style.device).long())
        if not logits:
            return pred_style.sum() * 0.0
        return F.cross_entropy(torch.cat(logits, dim=0), torch.cat(style_ids, dim=0))

    def _loss_layering(
        self,
        layering_logits: Optional[Tensor],
        layering_target: Optional[Tensor],
    ) -> Tensor:
        if layering_logits is None:
            ref = layering_target if layering_target is not None else torch.tensor(0.0)
            return ref.sum() * 0.0
        if layering_target is None:
            return layering_logits.sum() * 0.0
        target = _ensure_channel_first_mask(layering_target.to(layering_logits.device).float())
        valid = target >= 0.0
        if not valid.any():
            return layering_logits.sum() * 0.0
        target = target.clamp(0.0, 1.0)
        return F.binary_cross_entropy_with_logits(layering_logits[valid], target[valid])

    @staticmethod
    def _boundary_from_instance_ids(instance_ids: Tensor) -> Tensor:
        # boundary pixels are where adjacent labels differ.
        x = instance_ids.long()
        up = F.pad(x[:, :-1, :], (0, 0, 1, 0), value=0)
        down = F.pad(x[:, 1:, :], (0, 0, 0, 1), value=0)
        left = F.pad(x[:, :, :-1], (1, 0, 0, 0), value=0)
        right = F.pad(x[:, :, 1:], (0, 1, 0, 0), value=0)
        boundary = ((x != up) | (x != down) | (x != left) | (x != right)) & (x > 0)
        return boundary.float()

    @staticmethod
    def _positive_fraction(mask: Optional[Tensor]) -> float:
        if mask is None or mask.numel() == 0:
            return 0.0
        return float(mask.float().mean().item())

    @staticmethod
    def _clamped_inverse_ratio(value: float, target: float, lo: float, hi: float) -> float:
        if value <= 0.0:
            return hi
        return float(max(lo, min(hi, target / value)))

    def _task_weight_multipliers(
        self,
        pixel_targets: Dict[str, Tensor],
        inst_targets: List[Dict[str, Tensor]],
        instance_ids_map: Optional[Tensor],
        crossing_key: str,
        boundary_target: Optional[Tensor],
    ) -> Dict[str, float]:
        multipliers = {key: 1.0 for key in self._loss_keys}

        center_target = pixel_targets.get("centerline_mask")
        center_ratio = self._positive_fraction(
            _ensure_channel_first_mask(center_target) if center_target is not None else None
        )
        if center_ratio > 0.0:
            multipliers["centerline"] = self._clamped_inverse_ratio(center_ratio, target=0.02, lo=1.0, hi=2.0)
            multipliers["cape"] = self._clamped_inverse_ratio(center_ratio, target=0.02, lo=1.0, hi=1.6)

        if crossing_key in pixel_targets:
            cross_ratio = self._positive_fraction(_ensure_channel_first_mask(pixel_targets[crossing_key]))
            if cross_ratio > 0.0:
                multipliers["crossing"] = self._clamped_inverse_ratio(cross_ratio, target=0.005, lo=1.0, hi=3.0)

        if boundary_target is not None:
            boundary_ratio = self._positive_fraction(boundary_target.unsqueeze(1) if boundary_target.dim() == 3 else boundary_target)
            if boundary_ratio > 0.0:
                multipliers["boundary"] = self._clamped_inverse_ratio(boundary_ratio, target=0.01, lo=0.8, hi=1.5)

        if "grid_mask" not in pixel_targets:
            multipliers["grid"] = 0.5

        if instance_ids_map is not None:
            instance_counts = []
            for ids in instance_ids_map:
                instance_counts.append(int(torch.unique(ids[ids > 0]).numel()))
            avg_instances = float(np.mean(instance_counts)) if instance_counts else 0.0
        else:
            instance_counts = [
                int(t["masks"].shape[0]) if "masks" in t else 0
                for t in inst_targets
            ]
            avg_instances = float(np.mean(instance_counts)) if instance_counts else 0.0
        if avg_instances < 2.0:
            multipliers["pcc"] = 0.75
            multipliers["otm"] = 0.85

        return multipliers

    def forward(self, outputs: Dict[str, Tensor], targets: List[Dict[str, Tensor]] | Dict[str, Tensor]) -> Dict[str, Tensor]:
        device = outputs["pred_logits"].device
        bsz = outputs["pred_logits"].shape[0]
        instance_ids_map: Optional[Tensor] = None
        if isinstance(targets, dict):
            inst_targets = self._dict_to_instance_targets(targets, bsz, device)
            pixel_targets = {k: v.to(device) for k, v in targets.items() if k != "instance_ids"}
            if "instance_ids" in targets:
                instance_ids_map = targets["instance_ids"].to(device)
        else:
            inst_targets = targets
            pixel_targets = {}
            for key in (
                "centerline_mask",
                "centerline_soft_mask",
                "crossing_mask",
                "junction_mask",
                "boundary_mask",
                "direction_vectors",
                "grid_mask",
                "layering_target",
            ):
                if all(key in t for t in targets):
                    pixel_targets[key] = torch.stack([t[key].to(device) for t in targets], dim=0)

        indices = self.matcher(outputs, inst_targets)
        losses: Dict[str, Tensor] = {}

        # ═══ Group A: Instance Query Losses ═══

        losses["cls"] = self._loss_labels(outputs["pred_logits"], indices)
        losses["mask"], losses["dice"] = self._loss_masks(outputs["pred_masks"], inst_targets, indices)
        losses["mask_area"] = (
            self._loss_mask_area(outputs["pred_masks"], inst_targets, indices)
            if self.weights.mask_area > 0
            else outputs["pred_logits"].sum() * 0.0
        )
        losses["bg_mask"] = (
            self._loss_unmatched_bg_masks(outputs["pred_logits"], outputs["pred_masks"], indices)
            if self.weights.bg_mask > 0
            else outputs["pred_logits"].sum() * 0.0
        )
        losses["quality"] = self._loss_quality(
            outputs.get("pred_quality"),
            outputs["pred_masks"],
            outputs.get("pred_polylines"),
            inst_targets,
            indices,
        ) if self.weights.quality > 0 else outputs["pred_logits"].sum() * 0.0
        losses["polyline"] = (
            self._loss_polylines(outputs.get("pred_polylines"), inst_targets, indices)
            if self.weights.polyline > 0 and "pred_polylines" in outputs
            else outputs["pred_logits"].sum() * 0.0
        )
        losses["anchor"] = (
            self._loss_anchor_points(outputs.get("pred_ref_points"), inst_targets, indices)
            if self.weights.anchor > 0 and "pred_ref_points" in outputs
            else outputs["pred_logits"].sum() * 0.0
        )
        losses["query_diversity"] = (
            self._loss_query_diversity(
                outputs["pred_logits"],
                outputs.get("pred_quality"),
                outputs.get("pred_polylines"),
            )
            if self.weights.query_diversity > 0 and "pred_polylines" in outputs
            else outputs["pred_logits"].sum() * 0.0
        )

        # Deep supervision from intermediate decoder layers (cls+mask+dice averaged)
        aux_cls = outputs["pred_logits"].sum() * 0.0
        aux_mask = outputs["pred_logits"].sum() * 0.0
        aux_dice = outputs["pred_logits"].sum() * 0.0
        aux_bg = outputs["pred_logits"].sum() * 0.0
        n_aux = 0
        for aux in outputs.get("aux_outputs", []):
            aux_cls = aux_cls + self._loss_labels(aux["pred_logits"], indices)
            m, d = self._loss_masks(aux["pred_masks"], inst_targets, indices)
            aux_mask = aux_mask + m
            aux_dice = aux_dice + d
            if self.weights.bg_mask > 0:
                aux_bg = aux_bg + self._loss_unmatched_bg_masks(aux["pred_logits"], aux["pred_masks"], indices)
            n_aux += 1
        if n_aux > 0:
            aux_cls = aux_cls / n_aux
            aux_mask = aux_mask / n_aux
            aux_dice = aux_dice / n_aux
            aux_bg = aux_bg / n_aux
        losses["aux"] = aux_cls + aux_mask + aux_dice
        if self.weights.bg_mask > 0 and n_aux > 0:
            losses["bg_mask"] = losses["bg_mask"] + 0.25 * aux_bg

        # One-to-many auxiliary matching (denser supervision per GT)
        need_otm = self.weights.otm > 0 or self.weights.pcc > 0
        if need_otm:
            otm_indices = self.one_to_many_matcher(outputs, inst_targets)
            if self.weights.otm > 0:
                otm_m, otm_d = self._loss_masks(outputs["pred_masks"], inst_targets, otm_indices)
                losses["otm"] = otm_m + otm_d
            else:
                losses["otm"] = outputs["pred_logits"].sum() * 0.0
        else:
            otm_indices = [
                (
                    torch.empty(0, dtype=torch.long, device=device),
                    torch.empty(0, dtype=torch.long, device=device),
                )
                for _ in range(bsz)
            ]
            losses["otm"] = outputs["pred_logits"].sum() * 0.0

        # Denoising query direct supervision (no Hungarian matching needed)
        if self.weights.dn_mask > 0 and "dn_outputs" in outputs and "dn_meta" in outputs:
            losses["dn_mask"] = self._compute_dn_loss(
                outputs["dn_outputs"], inst_targets, outputs["dn_meta"]
            )
        else:
            losses["dn_mask"] = outputs["pred_logits"].sum() * 0.0

        if self.weights.style > 0 and "pred_style_logits" in outputs:
            losses["style"] = self._loss_style(
                outputs.get("pred_style_logits"),
                inst_targets,
                indices,
            )
        else:
            losses["style"] = outputs["pred_logits"].sum() * 0.0

        if self.weights.layering > 0 and "layering_logits" in outputs:
            losses["layering"] = self._loss_layering(
                outputs.get("layering_logits"),
                pixel_targets.get("layering_target"),
            )
        else:
            losses["layering"] = outputs["pred_logits"].sum() * 0.0

        # ═══ Group B: Pixel Topology Losses ═══

        if self.weights.centerline > 0 and "centerline_mask" in pixel_targets:
            center_src = pixel_targets.get("centerline_soft_mask", pixel_targets["centerline_mask"])
            center_t = _ensure_channel_first_mask(center_src).to(device).float()
            losses["centerline"] = dice_loss_from_logits(outputs["centerline_logits"], center_t) + sigmoid_focal_loss(outputs["centerline_logits"], center_t)
        else:
            losses["centerline"] = outputs["centerline_logits"].sum() * 0.0

        if self.weights.centerline_area > 0 and "centerline_mask" in pixel_targets:
            losses["centerline_area"] = self._loss_centerline_area(
                outputs["centerline_logits"],
                pixel_targets["centerline_mask"],
            )
        else:
            losses["centerline_area"] = outputs["centerline_logits"].sum() * 0.0

        crossing_key = "crossing_mask" if "crossing_mask" in pixel_targets else "junction_mask"
        if self.weights.crossing > 0 and crossing_key in pixel_targets:
            cross_t = _ensure_channel_first_mask(pixel_targets[crossing_key]).to(device)
            losses["crossing"] = dice_loss_from_logits(outputs["crossing_logits"], cross_t) + sigmoid_focal_loss(outputs["crossing_logits"], cross_t, alpha=0.75)
        else:
            losses["crossing"] = outputs["crossing_logits"].sum() * 0.0

        boundary_target: Optional[Tensor] = None
        if self.weights.boundary > 0 and "boundary_mask" in pixel_targets:
            boundary_target = _ensure_channel_first_mask(pixel_targets["boundary_mask"]).to(device)
            losses["boundary"] = dice_loss_from_logits(outputs["boundary_logits"], boundary_target) + sigmoid_focal_loss(outputs["boundary_logits"], boundary_target, alpha=0.75)
        elif self.weights.boundary > 0 and instance_ids_map is not None:
            boundary_target = self._boundary_from_instance_ids(instance_ids_map).unsqueeze(1)
            losses["boundary"] = dice_loss_from_logits(outputs["boundary_logits"], boundary_target) + sigmoid_focal_loss(outputs["boundary_logits"], boundary_target, alpha=0.75)
        else:
            losses["boundary"] = outputs["boundary_logits"].sum() * 0.0

        if self.weights.direction > 0 and "direction_vectors" in pixel_targets and "centerline_mask" in pixel_targets:
            dir_t = pixel_targets["direction_vectors"].to(device).float()
            valid = (_ensure_channel_first_mask(pixel_targets["centerline_mask"]).to(device) > 0.5).float()
            losses["direction"] = direction_cosine_loss(
                outputs["direction_vectors"][:, :2], dir_t[:, :2], valid
            )
            if dir_t.shape[1] >= 4 and crossing_key in pixel_targets:
                valid_cross = (_ensure_channel_first_mask(pixel_targets[crossing_key]).to(device) > 0.5).float()
                losses["direction"] = losses["direction"] + 0.5 * direction_cosine_loss(
                    outputs["direction_vectors"][:, 2:], dir_t[:, 2:], valid_cross
                )
        else:
            losses["direction"] = outputs["direction_vectors"].sum() * 0.0

        # Grid supervision is only used when the grid branch is active and the
        # dataset provides an explicit grid_mask target.
        if self.weights.grid > 0 and "grid_logits" in outputs:
            if "grid_mask" in pixel_targets:
                grid_target = _ensure_channel_first_mask(pixel_targets["grid_mask"]).to(device)
            else:
                grid_target = None
            if grid_target is not None:
                losses["grid"] = sigmoid_focal_loss(
                    outputs["grid_logits"], grid_target, alpha=0.25
                )
            else:
                losses["grid"] = outputs["pred_logits"].sum() * 0.0
        else:
            losses["grid"] = outputs["pred_logits"].sum() * 0.0

        # ═══ Group C: Connectivity & Contrastive ═══

        # CAPE: skeleton recall (gap) + inter-instance bridge penalty (MICCAI 2025)
        if self.weights.cape > 0 and instance_ids_map is not None and "centerline_mask" in pixel_targets:
            center_t_cape = _ensure_channel_first_mask(pixel_targets["centerline_mask"]).to(device)
            pred_center_probs = torch.sigmoid(outputs["centerline_logits"])
            losses["cape"] = cape_connectivity_loss(
                pred_center_probs, center_t_cape, instance_ids_map
            )
        else:
            losses["cape"] = outputs["centerline_logits"].sum() * 0.0

        # Query-level PCC contrastive: pull same-GT queries, push different-GT (CAVIS, ICCV 2025)
        if self.weights.pcc > 0 and "query_feats" in outputs and any(s.numel() > 0 for s, _ in otm_indices):
            losses["pcc"] = query_pcc_loss(outputs["query_feats"], otm_indices)
        else:
            losses["pcc"] = outputs["pred_logits"].sum() * 0.0

        # ═══ Group D: Snake Offset ═══

        # Snake offset alignment loss (Improvement 2)
        if (
            "snake_offsets" in outputs
            and self.weights.snake_offset > 0
            and "direction_vectors" in pixel_targets
            and "centerline_mask" in pixel_targets
        ):
            dir_t_snake = pixel_targets["direction_vectors"].to(device).float()
            valid_snake = (_ensure_channel_first_mask(pixel_targets["centerline_mask"]).to(device) > 0.5).float()
            losses["snake_offset"] = snake_offset_alignment_loss(
                outputs["snake_offsets"], dir_t_snake[:, :2], valid_snake
            )
        else:
            losses["snake_offset"] = outputs["pred_logits"].sum() * 0.0

        # ═══ Optional losses (disabled by default, weight=0.0) ═══

        # Topograph: multi-threshold topology consistency (ICLR 2025)
        if self.weights.topograph > 0 and "centerline_mask" in pixel_targets:
            center_t_topo = _ensure_channel_first_mask(pixel_targets["centerline_mask"]).to(device)
            losses["topograph"] = topograph_loss(
                torch.sigmoid(outputs["centerline_logits"]), center_t_topo
            )
        else:
            losses["topograph"] = outputs["centerline_logits"].sum() * 0.0

        # EFD: Elliptical Fourier Descriptor contour regularization (EFDTR, ICML 2025)
        if self.weights.efd > 0 and "pred_efd" in outputs:
            losses["efd"] = self._compute_efd_loss(
                outputs["pred_efd"], inst_targets, indices
            )
        else:
            losses["efd"] = outputs["pred_logits"].sum() * 0.0

        # ═══ Group E: Legend Contrastive (Innovation C) ═══

        # Bidirectional InfoNCE aligning legend patch encodings with matched
        # decoder query features.  Active only when legend_patches was passed
        # to the model forward; zero otherwise (no gradient, no overhead).
        if (
            self.weights.legend_contrastive > 0
            and
            "legend_feats" in outputs
            and "legend_valid" in outputs
            and "query_feats" in outputs
        ):
            leg_list: List[Tensor] = []
            qry_list: List[Tensor] = []
            leg_feats = outputs["legend_feats"]   # (B, N_max, D)
            leg_valid = outputs["legend_valid"]   # (B, N_max) bool
            leg_ids = outputs.get("legend_ids", None)  # (B, N_max), optional stable ids
            qry_feats = outputs["query_feats"]    # (B, Q, D)

            for b, (src_idx, tgt_idx) in enumerate(indices):
                if src_idx.numel() == 0:
                    continue
                n_leg_b = int(leg_valid[b].sum().item())
                curve_ids_b = inst_targets[b].get("curve_ids", None)
                for sq, tq in zip(src_idx.tolist(), tgt_idx.tolist()):
                    leg_idx: Optional[int] = None
                    curve_id = tq + 1
                    if curve_ids_b is not None and tq < curve_ids_b.numel():
                        cid_val = int(curve_ids_b[tq].item())
                        if cid_val > 0:
                            curve_id = cid_val
                    if leg_ids is not None:
                        matched = ((leg_ids[b] == curve_id) & leg_valid[b]).nonzero(as_tuple=False).flatten()
                        if matched.numel() > 0:
                            leg_idx = int(matched[0].item())
                    if leg_idx is None and tq < n_leg_b and leg_valid[b, tq]:
                        leg_idx = tq
                    if leg_idx is not None:
                        leg_list.append(leg_feats[b, leg_idx])
                        qry_list.append(qry_feats[b, sq])

            if len(leg_list) >= 2:
                losses["legend_contrastive"] = legend_contrastive_loss(
                    torch.stack(leg_list),
                    torch.stack(qry_list),
                    temperature=self.legend_contrastive_tau,
                )
            else:
                losses["legend_contrastive"] = outputs["pred_logits"].sum() * 0.0
        else:
            losses["legend_contrastive"] = outputs["pred_logits"].sum() * 0.0

        manual_weights = {
            "cls": self.weights.cls,
            "mask": self.weights.mask,
            "dice": self.weights.dice,
            "mask_area": self.weights.mask_area,
            "bg_mask": self.weights.bg_mask,
            "quality": self.weights.quality,
            "polyline": self.weights.polyline,
            "anchor": self.weights.anchor,
            "query_diversity": self.weights.query_diversity,
            "aux": self.weights.aux,
            "dn_mask": self.weights.dn_mask,
            "otm": self.weights.otm,
            "style": self.weights.style,
            "layering": self.weights.layering,
            "centerline": self.weights.centerline,
            "centerline_area": self.weights.centerline_area,
            "crossing": self.weights.crossing,
            "boundary": self.weights.boundary,
            "direction": self.weights.direction,
            "grid": self.weights.grid,
            "cape": self.weights.cape,
            "pcc": self.weights.pcc,
            "snake_offset": self.weights.snake_offset,
            "legend_contrastive": self.weights.legend_contrastive,
            "topograph": self.weights.topograph,
            "efd": self.weights.efd,
        }
        task_weight_multipliers = self._task_weight_multipliers(
            pixel_targets,
            inst_targets,
            instance_ids_map,
            crossing_key,
            boundary_target,
        )

        total = losses["cls"].new_tensor(0.0)
        for key in self._loss_keys:
            w = float(manual_weights[key]) * float(task_weight_multipliers.get(key, 1.0))
            if w == 0.0:
                continue
            if self.use_uncertainty_weighting:
                log_var = self.log_vars[key]
                precision = torch.exp(-log_var)
                total = total + w * (precision * losses[key] + 0.5 * log_var.squeeze())
            else:
                total = total + w * losses[key]
        losses["total"] = total
        return losses

    def _compute_efd_loss(
        self,
        pred_efd: Tensor,
        targets: List[Dict[str, Tensor]],
        indices: List[Tuple[Tensor, Tensor]],
    ) -> Tensor:
        """Elliptical Fourier Descriptor loss (EFDTR, ICML 2025).

        Computes GT Fourier coefficients from GT mask contours and
        supervises the predicted coefficients via smooth-L1 loss.
        """
        total = pred_efd.sum() * 0.0
        count = 0
        n_harmonics = pred_efd.shape[-1] // 4

        for b, (src_idx, tgt_idx) in enumerate(indices):
            if src_idx.numel() == 0:
                continue
            gt_masks = targets[b]["masks"][tgt_idx].float().to(pred_efd.device)
            pred_coeffs = pred_efd[b, src_idx]  # (M, 4*K)

            for m_idx in range(gt_masks.shape[0]):
                gt_coeffs = _mask_to_efd(gt_masks[m_idx], n_harmonics)
                if gt_coeffs is None:
                    continue
                gt_coeffs = gt_coeffs.to(pred_efd.device)
                total = total + F.smooth_l1_loss(pred_coeffs[m_idx], gt_coeffs)
                count += 1

        return total / max(count, 1)

    def _compute_dn_loss(
        self,
        dn_outputs: Dict[str, Tensor],
        targets: List[Dict[str, Tensor]],
        dn_meta: dict,
    ) -> Tensor:
        """Direct focal+dice supervision for denoising queries (no Hungarian matching)."""
        pred_masks = dn_outputs["pred_masks"]   # (B, groups*max_n, H, W)
        n_gts: List[int] = dn_meta["n_gts"]
        max_n: int = dn_meta["max_n"]
        groups: int = dn_meta["groups"]

        total = pred_masks.sum() * 0.0
        count = 0
        for b_idx in range(pred_masks.shape[0]):
            n = n_gts[b_idx]
            if n == 0:
                continue
            gt = targets[b_idx]["masks"].float().to(pred_masks.device)   # (N, H, W)
            for g in range(groups):
                pred_g = pred_masks[b_idx, g * max_n: g * max_n + n]    # (N, H, W)
                gt_r = gt
                if pred_g.shape[-2:] != gt.shape[-2:]:
                    gt_r = F.interpolate(gt.unsqueeze(1), size=pred_g.shape[-2:],
                                         mode="nearest").squeeze(1)
                total = total + sigmoid_focal_loss(
                    pred_g.unsqueeze(1), gt_r.unsqueeze(1)
                ) + dice_loss_from_logits(pred_g.unsqueeze(1), gt_r.unsqueeze(1))
                count += 1
        return total / max(count, 1)


@dataclass
class InferenceConfig:
    # Polyline-first defaults: the ordered coordinate trace is the primary
    # output, so validation keeps enough candidates to measure recovery instead
    # of discarding them through a conservative mask gate.
    score_thresh: float = 0.24
    mask_thresh: float = 0.65
    top_k: int = 12
    nms_iou: float = 0.6
    min_pixels: int = 64
    min_area_ratio: float = 2e-4
    recover_low_thresh: float = 0.45
    recover_score_thresh: float = 0.80
    centerline_support_thresh: float = 0.60
    boundary_suppress_thresh: float = 0.55
    boundary_conf_thresh: float = 0.90
    boundary_iou_override: float = 0.9
    component_min_pixels: int = 24
    max_components: int = 2
    binary_close_iters: int = 0
    quality_power: float = 0.60
    use_polyline_masks: bool = True
    polyline_mask_thickness: int = 2
    polyline_nms_thresh: float = 0.02
    crossing_iou_override: float = 0.92  # allow overlap up to this IoU when crossing detected
    crossing_conf_thresh: float = 0.90
    crossing_min_overlap: int = 5
    enable_centerline_recovery: bool = False
    enable_crossing_recovery: bool = False
    enable_crossing_nms_override: bool = False
    enable_boundary_nms_override: bool = False


def _binary_iou(a: Tensor, b: Tensor, eps: float = 1e-6) -> float:
    inter = (a & b).float().sum()
    union = (a | b).float().sum()
    return float((inter + eps) / (union + eps))


def _binary_close(mask: Tensor, steps: int) -> Tensor:
    if steps <= 0:
        return mask
    x = mask.float().unsqueeze(0).unsqueeze(0)
    for _ in range(steps):
        x = F.max_pool2d(x, kernel_size=3, stride=1, padding=1)
    for _ in range(steps):
        x = 1.0 - F.max_pool2d(1.0 - x, kernel_size=3, stride=1, padding=1)
    return x.squeeze(0).squeeze(0) > 0.5


def _filter_small_components(mask: Tensor, min_pixels: int, max_components: int) -> Tensor:
    if int(mask.sum()) == 0:
        return mask
    try:
        from scipy import ndimage as ndi
    except ImportError:
        return mask if int(mask.sum()) >= int(min_pixels) else torch.zeros_like(mask)

    labels, n_labels = ndi.label(mask.detach().cpu().numpy().astype(np.uint8))
    if n_labels == 0:
        return torch.zeros_like(mask)

    sizes = np.bincount(labels.ravel())[1:]
    keep = [idx + 1 for idx, size in enumerate(sizes) if int(size) >= int(min_pixels)]
    if not keep:
        keep = [int(np.argmax(sizes)) + 1]
    if max_components > 0 and len(keep) > max_components:
        keep = sorted(keep, key=lambda idx: int(sizes[idx - 1]), reverse=True)[:max_components]
    filtered = np.isin(labels, np.asarray(keep, dtype=np.int32))
    return torch.from_numpy(filtered).to(mask.device).bool()


def _resolve_min_pixels(mask_probs: Tensor, cfg: InferenceConfig) -> int:
    h, w = mask_probs.shape[-2:]
    return max(int(cfg.min_pixels), int(round(float(h * w) * float(cfg.min_area_ratio))))


def _refine_curve_mask(
    mask_probs: Tensor,
    score: float,
    centerline_map: Optional[Tensor],
    boundary_map: Optional[Tensor],
    crossing_map: Optional[Tensor],
    cfg: InferenceConfig,
) -> Tensor:
    refined = mask_probs > cfg.mask_thresh
    centerline_2d = centerline_map.squeeze(0) if centerline_map is not None else None
    boundary_2d = boundary_map.squeeze(0) if boundary_map is not None else None
    crossing_2d = crossing_map.squeeze(0) if crossing_map is not None else None

    if cfg.enable_centerline_recovery and score >= cfg.recover_score_thresh and centerline_2d is not None:
        support = (mask_probs > cfg.recover_low_thresh) & (centerline_2d > cfg.centerline_support_thresh)
        if boundary_2d is not None:
            support = support & (boundary_2d < cfg.boundary_suppress_thresh)
        refined = refined | support
        if cfg.binary_close_iters > 0:
            closed = _binary_close(refined, cfg.binary_close_iters)
            if boundary_2d is not None:
                closed = closed & ((boundary_2d < cfg.boundary_suppress_thresh) | refined)
            refined = refined | (closed & ((centerline_2d > cfg.centerline_support_thresh) | refined))

    if cfg.enable_crossing_recovery and score >= cfg.recover_score_thresh and crossing_2d is not None:
        refined = refined | (
            (mask_probs > cfg.recover_low_thresh)
            & (crossing_2d > cfg.crossing_conf_thresh)
        )

    min_pixels = _resolve_min_pixels(mask_probs, cfg)
    refined = _filter_small_components(
        refined,
        min_pixels=max(int(cfg.component_min_pixels), max(min_pixels // 3, 1)),
        max_components=int(cfg.max_components),
    )
    if int(refined.sum()) < min_pixels:
        return torch.zeros_like(refined)
    return refined


def _region_confidence(score_map: Optional[Tensor], overlap: Tensor) -> float:
    if score_map is None or int(overlap.sum()) == 0:
        return 0.0
    return float((score_map.squeeze(0) * overlap.float()).sum() / overlap.float().sum())


def _should_suppress(
    new_mask: Tensor,
    kept_masks: List[Tensor],
    crossing_map: Optional[Tensor],    # (1, H, W) sigmoid crossing prob
    boundary_map: Optional[Tensor],
    nms_iou: float,
    crossing_iou_override: float,
    crossing_conf_thresh: float,
    crossing_min_overlap: int,
    boundary_iou_override: float,
    boundary_conf_thresh: float,
    enable_crossing_override: bool = False,
    enable_boundary_override: bool = False,
) -> bool:
    """
    Returns True when new_mask should be suppressed.

    For high-IoU pairs, checks whether the overlap region has strong crossing
    signal. If so, the IoU threshold is raised to crossing_iou_override,
    allowing two crossing curves to coexist even when their masks partially
    overlap.
    """
    for km in kept_masks:
        iou = _binary_iou(new_mask, km)
        if iou <= nms_iou:
            continue
        # Above base threshold: check for crossing evidence in overlap
        overlap = new_mask & km
        if int(overlap.sum()) >= int(crossing_min_overlap):
            if enable_crossing_override:
                cross_conf = _region_confidence(crossing_map, overlap)
                if cross_conf > crossing_conf_thresh and iou < crossing_iou_override:
                    continue
            if enable_boundary_override:
                boundary_conf = _region_confidence(boundary_map, overlap)
                if boundary_conf > boundary_conf_thresh and iou < boundary_iou_override:
                    continue
        return True  # suppress
    return False  # keep


def _normalized_polyline_to_mask(
    polyline: Tensor,
    height: int,
    width: int,
    thickness: int = 2,
) -> Tensor:
    """Rasterize a normalized predicted polyline for NMS/counting only."""
    if polyline.numel() == 0 or height <= 0 or width <= 0:
        return torch.zeros(height, width, dtype=torch.bool, device=polyline.device)
    pts = polyline.detach().float().clamp(0.0, 1.0).cpu().numpy()
    if pts.ndim != 2 or pts.shape[0] == 0:
        return torch.zeros(height, width, dtype=torch.bool, device=polyline.device)
    xs = np.rint(pts[:, 0] * max(width - 1, 1)).astype(np.int32)
    ys = np.rint(pts[:, 1] * max(height - 1, 1)).astype(np.int32)
    canvas = np.zeros((height, width), dtype=np.bool_)
    radius = max(int(thickness) // 2, 0)
    for i in range(max(len(xs) - 1, 1)):
        x0, y0 = int(xs[i]), int(ys[i])
        x1, y1 = (int(xs[i + 1]), int(ys[i + 1])) if i + 1 < len(xs) else (x0, y0)
        steps = max(abs(x1 - x0), abs(y1 - y0), 1) + 1
        x_line = np.rint(np.linspace(x0, x1, steps)).astype(np.int32)
        y_line = np.rint(np.linspace(y0, y1, steps)).astype(np.int32)
        for dx in range(-radius, radius + 1):
            for dy in range(-radius, radius + 1):
                xx = np.clip(x_line + dx, 0, width - 1)
                yy = np.clip(y_line + dy, 0, height - 1)
                canvas[yy, xx] = True
    return torch.from_numpy(canvas).to(device=polyline.device, dtype=torch.bool)


def _should_suppress_polyline(
    new_polyline: Optional[Tensor],
    kept_polylines: List[Tensor],
    thresh: float,
) -> bool:
    """Suppress duplicate query traces before mask IoU NMS.

    Thin polyline masks can have low raster IoU even when two queries predict
    the same curve with a tiny offset.  A normalized ordered-distance NMS is a
    better duplicate filter for the project target: curve coordinates.
    """
    if new_polyline is None or not kept_polylines or float(thresh) <= 0:
        return False
    kept = torch.stack(kept_polylines, dim=0)
    cost = _pairwise_polyline_cost(new_polyline.unsqueeze(0), kept).min()
    return bool(float(cost) < float(thresh))


@torch.no_grad()
def postprocess_curve_instances(
    outputs: Dict[str, Tensor], cfg: InferenceConfig = InferenceConfig()
) -> List[Dict[str, Tensor]]:
    cls_scores = outputs["pred_logits"].softmax(-1)[..., 1]
    if "pred_quality" in outputs:
        cls_scores = cls_scores * torch.sigmoid(outputs["pred_quality"]).pow(cfg.quality_power)
    masks = torch.sigmoid(outputs["pred_masks"])
    style_ids = outputs.get("pred_style_logits")
    if style_ids is not None:
        style_ids = style_ids.argmax(-1)
    pred_polylines = outputs.get("pred_polylines")
    results: List[Dict[str, Tensor]] = []
    for b in range(cls_scores.shape[0]):
        # Per-image crossing map for ordering-aware NMS
        crossing_map: Optional[Tensor] = None
        if "crossing_logits" in outputs:
            crossing_map = torch.sigmoid(outputs["crossing_logits"][b])   # (1, H, W)
        centerline_map: Optional[Tensor] = None
        if "centerline_logits" in outputs:
            centerline_map = torch.sigmoid(outputs["centerline_logits"][b])
        boundary_map: Optional[Tensor] = None
        if "boundary_logits" in outputs:
            boundary_map = torch.sigmoid(outputs["boundary_logits"][b])

        order = torch.argsort(cls_scores[b], descending=True)[: cfg.top_k]
        kept_masks, kept_scores, kept_styles, kept_polylines = [], [], [], []
        for q in order:
            s = cls_scores[b, q]
            if float(s) < cfg.score_thresh:
                continue
            poly_mask: Optional[Tensor] = None
            if cfg.use_polyline_masks and pred_polylines is not None:
                poly_mask = _normalized_polyline_to_mask(
                    pred_polylines[b, q],
                    masks.shape[-2],
                    masks.shape[-1],
                    thickness=int(cfg.polyline_mask_thickness),
                )
            mb = _refine_curve_mask(
                masks[b, q],
                float(s),
                centerline_map,
                boundary_map,
                crossing_map,
                cfg,
            )
            if poly_mask is not None and int(poly_mask.sum()) >= _resolve_min_pixels(masks[b, q], cfg):
                mb = poly_mask
            if int(mb.sum()) < _resolve_min_pixels(masks[b, q], cfg):
                continue
            current_polyline = pred_polylines[b, q] if pred_polylines is not None else None
            if _should_suppress_polyline(current_polyline, kept_polylines, cfg.polyline_nms_thresh):
                continue
            if _should_suppress(
                mb,
                kept_masks,
                crossing_map,
                boundary_map,
                cfg.nms_iou,
                cfg.crossing_iou_override,
                cfg.crossing_conf_thresh,
                cfg.crossing_min_overlap,
                cfg.boundary_iou_override,
                cfg.boundary_conf_thresh,
                cfg.enable_crossing_nms_override,
                cfg.enable_boundary_nms_override,
            ):
                continue
            kept_masks.append(mb)
            kept_scores.append(s)
            if style_ids is not None:
                kept_styles.append(style_ids[b, q])
            if pred_polylines is not None:
                kept_polylines.append(pred_polylines[b, q])
        if kept_masks:
            out_masks = torch.stack(kept_masks, 0)
            out_scores = torch.stack(kept_scores, 0)
            out_styles = (torch.stack(kept_styles, 0) if kept_styles
                          else torch.zeros(out_masks.shape[0], dtype=torch.long, device=out_masks.device))
            out_polylines = (
                torch.stack(kept_polylines, 0)
                if kept_polylines
                else torch.zeros(0, 0, 2, dtype=out_masks.dtype, device=out_masks.device)
            )
        else:
            h, w = masks.shape[-2:]
            out_masks = torch.zeros(0, h, w, dtype=torch.bool, device=masks.device)
            out_scores = torch.zeros(0, device=masks.device)
            out_styles = torch.zeros(0, dtype=torch.long, device=masks.device)
            k = int(pred_polylines.shape[-2]) if pred_polylines is not None else 0
            out_polylines = torch.zeros(0, k, 2, dtype=masks.dtype, device=masks.device)
        item = {"masks": out_masks, "scores": out_scores, "styles": out_styles}
        if pred_polylines is not None:
            item["polylines"] = out_polylines
            item["polyline_normalized"] = True  # type: ignore[assignment]
        results.append(item)
    return results


if __name__ == "__main__":
    torch.manual_seed(0)
    cfg = CurveSOTAConfig(
        backbone=CurveSegConfig(
            encoder_dims=(32, 64, 128, 256),
            blocks_per_stage=(1, 1, 1, 1),
            decoder_dim=64,
            embed_dim=16,
            mamba_d_state=16,
            mamba_headdim=16,
            mamba_chunk_size=16,
        ),
        num_queries=16,
        query_layers=2,
        query_heads=4,
        num_styles=3,
        align_topk=24,
    )
    model = CurveSOTAQueryNet(cfg)
    model.eval()
    images = torch.rand(1, 3, 64, 64)
    with torch.no_grad():
        outputs = model(images)
    print("pred_logits:", tuple(outputs["pred_logits"].shape))
    print("pred_masks:", tuple(outputs["pred_masks"].shape))
    print("pred_quality:", tuple(outputs["pred_quality"].shape))
    if "snake_offsets" in outputs:
        print(f"snake_offsets: {len(outputs['snake_offsets'])} entries")

    # Print progressive branch info
    for i, stage in enumerate(model.encoder.stages):
        n_branches = stage[0].active_branches
        print(f"Stage {i}: {len(n_branches)} branches = {n_branches}")

    # Print ablation flags
    print(f"use_bato={cfg.use_bato}, use_query_align={cfg.use_query_align}, "
          f"use_position_relation={cfg.use_position_relation}")

    targets = {
        "instance_ids": torch.randint(0, 4, (1, 64, 64)),
        "centerline_mask": (torch.rand(1, 64, 64) > 0.85).float(),
        "crossing_mask": (torch.rand(1, 64, 64) > 0.95).float(),
        "direction_vectors": torch.cat([
            F.normalize(torch.randn(1, 2, 64, 64), dim=1),
            F.normalize(torch.randn(1, 2, 64, 64), dim=1),
        ], dim=1),
        "layering_target": torch.randint(-1, 2, (1, 64, 64)).float(),
        "grid_mask": (torch.rand(1, 64, 64) > 0.7).float(),
    }

    # Run with grad for loss
    model.train()
    outputs = model(images)
    criterion = CurveSOTACriterion()
    losses = criterion(outputs, targets)
    print("Loss terms:", sorted(losses.keys()))
    print("total loss:", float(losses["total"]))

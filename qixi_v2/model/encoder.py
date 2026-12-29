"""Multimodal sensor encoder (§2.3)."""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .lattice import region_grid
from ..ops.bitlinear import BitResidualBlock
from ..ops.norms import RMSNorm, apply_linear, lin


class SensorEncoder(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        e, d, n = cfg.encoder, cfg.model.d_model, cfg.model.n_regions
        c1, c2 = e.conv
        self.n = n
        self.rgrid = region_grid(n)
        self.shape2 = tuple(v // 4 for v in e.vox_shape)
        self.block_shape = tuple(s // r for s, r in zip(self.shape2, self.rgrid))
        self.mat = nn.Embedding(e.n_materials, e.mat_dim)
        self.conv1 = nn.Conv3d(e.mat_dim + e.cell_feats, c1, 2, 2, bias=False)
        self.conv2 = nn.Conv3d(c1, c2, 2, 2, bias=False)
        self.vox_proj = lin(c2 * math.prod(self.block_shape), d)
        self.byte = nn.Embedding(256, e.byte_dim)
        self.byte_proj = lin(4 * e.byte_dim, d)
        self.body = lin(e.body_dim, d)
        self.coord = lin(3, d)
        self.pos = nn.Parameter(torch.randn(n, d) * 0.02)
        # Modality offsets: voxels, text, both present.
        self.mod = nn.Parameter(torch.randn(3, d) * 0.02)
        self.block = BitResidualBlock(d, e.ffn, 1, cfg.quant)
        self.norm = RMSNorm(d)

    def _voxels(self, material: Tensor, feat: Tensor) -> Tensor:
        emb = self.mat(material).permute(0, 4, 1, 2, 3)
        h = torch.cat([emb, feat.to(emb.dtype)], 1)
        h = F.gelu(self.conv2(F.gelu(self.conv1(h))))
        B, C = h.shape[:2]
        (r0, r1, r2), (b0, b1, b2) = self.rgrid, self.block_shape
        h = h.reshape(B, C, r0, b0, r1, b1, r2, b2).permute(0, 2, 4, 6, 1, 3, 5, 7).reshape(B, self.n, -1)
        return self.vox_proj(h)

    def _text(self, text: Tensor, mask: Tensor) -> Tensor:
        h = self.byte_proj(self.byte(text).flatten(-2))
        m = mask[..., None].to(h.dtype)
        return (h * m).sum(-2) / m.sum(-2).clamp_min(1)

    def encode_text(self, text: Tensor, mask: Tensor) -> Tensor:
        tok = self._text(text, mask)
        seg = mask.any(-1)[..., None].to(tok.dtype)
        return (tok * seg).sum(-2) / seg.sum(-2).clamp_min(1)

    def forward(self, obs) -> Tensor:
        hv = obs.has_voxels[:, None, None]
        ht = obs.has_text[:, None, None]
        v = torch.where(hv, self._voxels(obs.material, obs.cell_feat), 0.0)
        t = torch.where(ht, self._text(obs.text, obs.text_mask), 0.0)
        ctx = (apply_linear(self.body, obs.body) + apply_linear(self.coord, obs.coord))[:, None]
        mod = torch.stack([hv[:, 0, 0], ht[:, 0, 0], (hv & ht)[:, 0, 0]], -1).to(self.mod.dtype) @ self.mod
        return self.norm(self.block(v + t + ctx + self.pos + mod[:, None]))

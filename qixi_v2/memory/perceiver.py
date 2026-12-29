"""Masked variable-length Perceiver memory (§8.5). No J-dependent reshapes."""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from ..ops.bitlinear import BitResidualBlock
from ..ops.norms import AttnPool, RMSNorm, apply_linear, lin


class PerceiverMemory(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        c, d = cfg.memory, cfg.model.d_model
        w = self.w = c.attn_dim
        self.h = c.heads
        self.rec, self.meta, self.rec_norm = lin(d, w), lin(8, w), RMSNorm(w)
        self.null = nn.Parameter(torch.randn(1, 1, w) * 0.02)
        self.latents = nn.Parameter(torch.randn(1, c.latents, d) * 0.02)
        self.q_norm = RMSNorm(d)
        self.q, self.k, self.v, self.o = lin(d, w), lin(w, w), lin(w, w), lin(w, d)
        self.block = BitResidualBlock(d, cfg.encoder.ffn, 1, cfg.quant)
        self.key_head = lin(cfg.model.d_latent, c.key_dim)
        self.pool = AttnPool(d)

    def _heads(self, x):
        return x.unflatten(-1, (self.h, -1)).transpose(1, 2)

    def forward(self, mb):
        B = mb.content.shape[0]
        dt = self.latents.dtype
        valid = mb.valid & torch.isfinite(mb.content).all(-1) & torch.isfinite(mb.meta).all(-1)
        content = torch.where(valid[..., None], mb.content, torch.zeros_like(mb.content)).to(dt)
        meta = torch.where(valid[..., None], mb.meta, torch.zeros_like(mb.meta)).to(dt)
        kv = self.rec_norm(self.rec(content) + self.meta(meta))
        kv = torch.cat([self.null.expand(B, 1, -1), kv.to(dt)], 1)
        mask = torch.cat([torch.ones(B, 1, dtype=torch.bool, device=valid.device), valid], 1)
        Q0 = self.latents.expand(B, -1, -1)
        q, k, v = self._heads(self.q(self.q_norm(Q0))), self._heads(self.k(kv)), self._heads(self.v(kv))
        att = F.scaled_dot_product_attention(q, k, v, attn_mask=mask[:, None, None, :])
        mem = self.block(Q0 + self.o(att.transpose(1, 2).flatten(2)))
        with torch.no_grad():
            wts = ((q.float() @ k.float().transpose(-1, -2)) / math.sqrt(q.shape[-1]))
            wts = wts.masked_fill(~mask[:, None, None, :], float("-inf")).softmax(-1)
            support = (1 - wts[..., 0].mean((1, 2))).clamp(0, 1) * valid.any(1).float()
        return mem, support

    def key(self, z):
        return F.normalize(apply_linear(self.key_head, z).float(), dim=-1)


def pad_batches(batches):
    """Pad rows of uneven record counts into one MemoryBatch."""
    from ..types import MemoryBatch
    import torch as T
    J = max(b.content.shape[1] for b in batches)
    pad = lambda t: T.cat([t, t.new_zeros(t.shape[0], J - t.shape[1], *t.shape[2:])], 1)
    return MemoryBatch(*[T.cat([pad(getattr(b, n)) for b in batches]) for n in ("content", "meta", "valid")],
                       T.cat([b.forbidden for b in batches]))

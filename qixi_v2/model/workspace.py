"""Competitive top-K Global Workspace (§3.1-3.2)."""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ..ops.norms import AttnPool, RMSNorm, apply_linear, lin

SOURCES = ("sensory", "lattice", "memory", "world", "imagination", "fast_weights", "drives", "scars")


def source_dims(m) -> list[int]:
    d, dz = m.d_model, m.d_latent
    return [d, d, d, dz, dz, d, 16, 3 * m.n_actions]


class GlobalWorkspace(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        m, self.c = cfg.model, cfg.workspace
        d, M, K = m.d_model, self.c.n_modules, self.c.top_k
        self.M, self.K = M, K
        self.sensory_pool = AttnPool(d)
        self.proj = nn.ModuleList(lin(i, d) for i in source_dims(m))
        self.emb_src = nn.Parameter(torch.randn(M, d) * 0.02)
        self.emb_slot = nn.Parameter(torch.randn(K, d) * 0.02)
        self.norm = RMSNorm(d)
        self.ctx = lin(m.d_self, d)
        self.s1 = lin(2 * d, self.c.scorer_hidden, True)
        self.s2 = lin(self.c.scorer_hidden, 1, True)
        self.swap_active = False
        self.forced_idx: Tensor | None = None   # causal-test hook

    def encode(self, sources: list[Tensor]) -> Tensor:
        if len(sources) != self.M:
            raise ValueError(f"expected {self.M} sources")
        C = torch.stack([apply_linear(p, s) for p, s in zip(self.proj, sources)], 1)
        return self.norm(C + self.emb_src.to(C.dtype))

    def compete(self, C, valid, S, bias, G_prev, idx_prev):
        B, M, d = C.shape
        ctx = apply_linear(self.ctx, S) + G_prev.float().mean(1).to(C.dtype)
        h = F.gelu(apply_linear(self.s1, torch.cat([C, ctx[:, None].expand(B, M, d).to(C.dtype)], -1)))
        s = apply_linear(self.s2, h)[..., 0].float() + bias.float()
        if self.training and self.c.noise_std > 0:
            s = s + torch.randn_like(s) * self.c.noise_std
        s = s.masked_fill(~valid, float("-inf"))
        top = s.topk(min(self.K + 1, M), dim=1)
        idx = top.indices[:, :self.K]
        if self.forced_idx is not None:
            idx = self.forced_idx
        if self.forced_idx is None and top.indices.shape[1] > self.K and self.training and self.swap_active:
            runner = top.indices[:, self.K]
            swap = (torch.rand(B, device=C.device) < self.c.swap_prob) & valid.gather(1, runner[:, None])[:, 0]
            idx = torch.cat([idx[:, :-1], torch.where(swap, runner, idx[:, -1])[:, None]], 1)
        gate = 2 * torch.sigmoid(s.gather(1, idx))
        if self.training and self.forced_idx is None and top.indices.shape[1] > self.K:
            # Finite guard when there is no valid runner-up.
            has = torch.isfinite(top.values[:, self.K])
            top_vals = torch.cat([top.values[:, self.K - 1:self.K],
                                  torch.where(has, top.values[:, self.K], top.values[:, self.K - 1].detach())[:, None]], 1)
            xi = torch.where(has, torch.sigmoid((top_vals[:, 0] - top_vals[:, 1]) / self.c.boundary_temp), 0.5)
            ste = 1 + xi - xi.detach()
            gate = torch.cat([gate[:, :-1], gate[:, -1:] * ste[:, None]], 1)
        G = gate[..., None].to(C.dtype) * C.gather(1, idx[..., None].expand(B, self.K, d)) + self.emb_slot.to(C.dtype)
        if idx_prev is not None:
            same = idx[:, :, None] == idx_prev[:, None, :]
            carried = G_prev.gather(1, same.float().argmax(-1)[..., None].expand(B, self.K, d)).to(G.dtype)
            G = torch.where(same.any(-1, keepdim=True), carried, G)
        return G, idx, s

    def balance_loss(self, scores: Tensor, idx: Tensor) -> Tensor:
        p = scores.float().softmax(-1).mean(0)
        f = F.one_hot(idx, self.M).float().sum((0, 1)) / idx.numel()
        return self.M * (f * p).sum()

"""JEPA encoder, predictor, disagreement ensemble and EMA helpers (§6.5)."""
from __future__ import annotations

import copy
import math

import torch
from torch import Tensor, nn

from ..ops.bitlinear import BitResidualBlock
from ..ops.norms import RMSNorm, apply_linear, layer_norm, lin


class JEPAEncoder(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        m, j = cfg.model, cfg.jepa
        self.proj = lin(m.n_regions * m.d_model, m.d_latent)
        self.norm = RMSNorm(m.d_latent)
        self.blocks = nn.ModuleList(BitResidualBlock(m.d_latent, j.ffn, j.enc_blocks, cfg.quant)
                                    for _ in range(j.enc_blocks))

    def forward(self, x: Tensor) -> Tensor:
        h = self.norm(apply_linear(self.proj, x.flatten(1)))
        for b in self.blocks:
            h = b(h)
        return layer_norm(h)


class JEPAPredictor(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        m, j = cfg.model, cfg.jepa
        dz = m.d_latent
        self.act = nn.Embedding(m.n_actions, dz)
        self.inp = lin(2 * dz, dz)
        self.blocks = nn.ModuleList(BitResidualBlock(dz, j.ffn, j.pred_blocks, cfg.quant)
                                    for _ in range(j.pred_blocks))
        self.out = lin(dz, dz)
        self.heads = nn.ModuleList(nn.Sequential(lin(2 * dz, j.ens_hidden), nn.GELU(), lin(j.ens_hidden, dz))
                                   for _ in range(j.ensemble))

    def act_emb(self, a: Tensor) -> Tensor:
        return self.act(a)

    def forward(self, z: Tensor, a: Tensor) -> Tensor:
        h = apply_linear(self.inp, torch.cat([z.to(self.act.weight.dtype), self.act(a)], -1))
        for b in self.blocks:
            h = b(h)
        return layer_norm(z.float() + self.out(h).float())

    def members(self, z: Tensor, a: Tensor) -> Tensor:
        zd = z.detach()
        inp = torch.cat([zd.to(self.act.weight.dtype), self.act(a).detach()], -1)
        return torch.stack([layer_norm(zd.float() + h(inp).float()) for h in self.heads])

    def disagreement(self, z: Tensor, a: Tensor) -> Tensor:
        return self.members(z, a).var(0, unbiased=False).mean(-1)


def ema_copy(module: nn.Module) -> nn.Module:
    tgt = copy.deepcopy(module).float()
    for p in tgt.parameters():
        p.requires_grad_(False)
    return tgt


def ema_tau(progress: float, lo: float = 0.996, hi: float = 0.999) -> float:
    p = min(1.0, max(0.0, progress))
    return hi - (hi - lo) * 0.5 * (1 + math.cos(math.pi * p))


@torch.no_grad()
def ema_update(target: nn.Module, online: nn.Module, tau: float, chunk: int = 1 << 22) -> None:
    tp, op = list(target.parameters()), [p.detach() for p in online.parameters()]
    if all(t.dtype == torch.float32 for t in tp) and all(o.dtype == torch.float32 for o in op):
        torch._foreach_lerp_(tp, op, 1 - tau)
        return
    for t, o in zip(tp, op):
        for i in range(0, t.numel(), chunk):
            seg = t.view(-1)[i:i + chunk]
            seg.copy_(torch.lerp(seg.float(), o.view(-1)[i:i + chunk].float(), 1 - tau))

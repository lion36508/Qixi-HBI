"""Normalization, precision guards and symlog/two-hot helpers."""
from __future__ import annotations

from contextlib import contextmanager

import torch
import torch.nn.functional as F
from torch import Tensor, nn


@contextmanager
def fp32_shield(x: Tensor | str):
    """Disable autocast for shielded computation (§8.4)."""
    dev = x if isinstance(x, str) else x.device.type
    if dev not in ("cuda", "cpu", "xpu", "mps", "xla"):
        yield
        return
    with torch.autocast(device_type=dev, enabled=False):
        yield


def rms_norm(x: Tensor, gain: Tensor | None, eps: float = 1e-6) -> Tensor:
    xf = x.float()
    y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    if gain is not None:
        y = y * gain.float()
    return y.to(x.dtype)


def layer_norm(x: Tensor) -> Tensor:
    """Affine-free LayerNorm reduced in FP32."""
    return F.layer_norm(x.float(), x.shape[-1:])


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: Tensor) -> Tensor:
        return rms_norm(x, self.weight, self.eps)


def lin(i: int, o: int, bias: bool = False) -> nn.Linear:
    return nn.Linear(i, o, bias=bias)


def apply_linear(layer: nn.Linear, x: Tensor) -> Tensor:
    return layer(x.to(layer.weight.dtype))


class AttnPool(nn.Module):
    """pool(X) = sum_i softmax_i(w^T x_i) x_i."""

    def __init__(self, dim: int):
        super().__init__()
        self.score = lin(dim, 1)

    def forward(self, x: Tensor) -> Tensor:
        w = apply_linear(self.score, x).float().softmax(dim=-2).to(x.dtype)
        return (w * x).sum(-2)


def grad_scale(x: Tensor, s: float) -> Tensor:
    return x.detach() + s * (x - x.detach())


def gather_a(x: Tensor, a: Tensor) -> Tensor:
    """Select x[b, a[b], ...]."""
    idx = a.view(-1, 1, *([1] * (x.dim() - 2))).expand(-1, 1, *x.shape[2:])
    return x.gather(1, idx).squeeze(1)


def where_rows(cond: Tensor, a: Tensor, b: Tensor) -> Tensor:
    return torch.where(cond.view(-1, *([1] * (a.dim() - 1))), a, b)


def symlog(x: Tensor) -> Tensor:
    return torch.sign(x) * torch.log1p(x.abs())


def symexp(y: Tensor) -> Tensor:
    return torch.sign(y) * torch.expm1(y.abs())


class TwoHot(nn.Module):
    def __init__(self, bins: int = 255, lo: float = -20.0, hi: float = 20.0):
        super().__init__()
        self.bins, self.lo, self.hi = bins, float(lo), float(hi)
        self.width = (self.hi - self.lo) / (bins - 1)
        self.register_buffer("support", torch.linspace(lo, hi, bins), persistent=False)

    def encode(self, value: Tensor) -> Tensor:
        y = symlog(value.float()).clamp(self.lo, self.hi)
        pos = (y - self.lo) / self.width
        below = pos.floor().long().clamp(0, self.bins - 2)
        frac = (pos - below.float()).clamp(0, 1)
        out = torch.zeros(*y.shape, self.bins, device=y.device)
        out.scatter_(-1, below.unsqueeze(-1), (1 - frac).unsqueeze(-1))
        out.scatter_(-1, (below + 1).unsqueeze(-1), frac.unsqueeze(-1))
        return out

    def mean_symlog(self, logits: Tensor) -> Tensor:
        p = logits.float().softmax(-1)
        s = self.support.to(device=logits.device, dtype=torch.float32)
        # Pairwise symmetric summation avoids drift around zero.
        h = self.bins // 2
        return ((p[..., self.bins - h:].flip(-1) - p[..., :h]) * s[self.bins - h:].flip(0)).sum(-1) \
            if self.bins % 2 else (p * s).sum(-1)

    def decode(self, logits: Tensor) -> Tensor:
        return symexp(self.mean_symlog(logits))

    def loss(self, logits: Tensor, value: Tensor) -> Tensor:
        return -(self.encode(value.detach()) * logits.float().log_softmax(-1)).sum(-1)

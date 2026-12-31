"""BitNet b1.58 ternary layers with straight-through estimators (§8.3)."""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .norms import RMSNorm


def ternary_scale(w: Tensor, eps: float = 1e-5) -> Tensor:
    """Mean |W| per [out, in] matrix; leading dims are independent banks."""
    return w.float().abs().mean(dim=(-2, -1), keepdim=True).clamp_min(eps)


def ternary_codes(w: Tensor, eps: float = 1e-5) -> tuple[Tensor, Tensor]:
    s = ternary_scale(w, eps)
    return (w.float() / s).round().clamp(-1, 1).to(torch.int8), s


def quantize_weight(w: Tensor, eps: float = 1e-5, dtype=None) -> Tensor:
    s = ternary_scale(w, eps)
    return ((w.float() / s).round().clamp(-1, 1) * s).to(dtype or w.dtype)


def act_scale(x: Tensor, eps: float = 1e-5) -> Tensor:
    return 127.0 / x.float().abs().amax(-1, keepdim=True).clamp_min(eps)


def quantize_act(x: Tensor, eps: float = 1e-5) -> Tensor:
    s = act_scale(x, eps)
    return ((x.float() * s).round().clamp(-128, 127) / s).to(x.dtype)


def _compute_dtype(x: Tensor, w: Tensor):
    dev = x.device.type
    if dev in ("cuda", "cpu", "xla", "tpu") and torch.is_autocast_enabled(dev):
        return torch.get_autocast_dtype(dev)
    return w.dtype if w.dtype in (torch.float32, torch.float16, torch.bfloat16) else x.dtype


class _BitFn(torch.autograd.Function):
    """Linear (w [out,in]) or batched (w [G,out,in], x [G,T,in]).

    Saves the master weight and recomputes W_q in backward.
    """

    @staticmethod
    def forward(ctx, x, w, eps):
        dt = _compute_dtype(x, w)
        xq = quantize_act(x.float(), eps).to(dt)
        wq = quantize_weight(w, eps, dt)
        ctx.save_for_backward(x, w)
        ctx.eps, ctx.dt = eps, dt
        y = torch.bmm(xq, wq.transpose(1, 2)) if w.dim() == 3 else F.linear(xq, wq)
        return y

    @staticmethod
    def backward(ctx, g):
        x, w = ctx.saved_tensors
        g = g.to(ctx.dt)
        gx = gw = None
        if ctx.needs_input_grad[0]:
            wq = quantize_weight(w, ctx.eps, ctx.dt)
            gx = torch.matmul(g, wq).to(x.dtype)
        if ctx.needs_input_grad[1]:
            xq = quantize_act(x.float(), ctx.eps).to(ctx.dt)
            if w.dim() == 3:
                gw = torch.bmm(g.transpose(1, 2), xq)
            else:
                gw = g.reshape(-1, g.shape[-1]).t() @ xq.reshape(-1, xq.shape[-1])
            gw = gw.to(w.dtype)
        return gx, gw, None


def bit_matmul(x: Tensor, w: Tensor, eps: float = 1e-5) -> Tensor:
    return _BitFn.apply(x, w, eps)


def relu2(x: Tensor) -> Tensor:
    return F.relu(x).square()


class BitLinear(nn.Module):
    def __init__(self, i: int, o: int, ternary: bool = True, eps: float = 1e-5):
        super().__init__()
        self.in_features, self.out_features = i, o
        self.ternary, self.eps = ternary, eps
        self.weight = nn.Parameter(torch.empty(o, i))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))

    def forward(self, x: Tensor) -> Tensor:
        if not self.ternary:
            return F.linear(x.to(self.weight.dtype), self.weight)
        return bit_matmul(x, self.weight, self.eps)


class BitResidualBlock(nn.Module):
    """x <- x + W2 RMSNorm_h(ReLU^2(W1 RMSNorm_w(x))) / sqrt(n_blocks)."""

    def __init__(self, w: int, h: int, n_blocks: int = 1, quant=None):
        super().__init__()
        kw = {} if quant is None else {"ternary": quant.ternary, "eps": quant.eps}
        self.norm1 = RMSNorm(w)
        self.fc1 = BitLinear(w, h, **kw)
        self.norm2 = RMSNorm(h)
        self.fc2 = BitLinear(h, w, **kw)
        self.scale = 1.0 / math.sqrt(max(1, n_blocks))

    def delta(self, x: Tensor) -> Tensor:
        return self.fc2(self.norm2(relu2(self.fc1(self.norm1(x))))) * self.scale

    def forward(self, x: Tensor) -> Tensor:
        return x + self.delta(x).to(x.dtype)

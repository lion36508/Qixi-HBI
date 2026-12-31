"""Exact elementwise replacements for ops missing on the native torch_tpu backend."""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def _reduce(l: torch.Tensor, reduction: str) -> torch.Tensor:
    return l.mean() if reduction == "mean" else (l.sum() if reduction == "sum" else l)


def smooth_l1_loss(input, target, size_average=None, reduce=None, reduction="mean", beta=1.0):
    input, target = torch.broadcast_tensors(input, target)
    d = (input - target).abs()
    l = torch.where(d < beta, 0.5 * d * d / beta, d - 0.5 * beta) if beta > 0 else d
    return _reduce(l, reduction)


def mse_loss(input, target, size_average=None, reduce=None, reduction="mean", weight=None):
    input, target = torch.broadcast_tensors(input, target)
    l = (input - target) ** 2
    if weight is not None:
        l = l * weight
        if reduction == "mean":
            return l.sum() / weight.sum()
    return _reduce(l, reduction)


def binary_cross_entropy_with_logits(input, target, weight=None, size_average=None, reduce=None,
                                     reduction="mean", pos_weight=None):
    x, t = input, target
    sp = torch.log1p(torch.exp(-x.abs())) + torch.relu(-x)
    l = ((1 - t) * x + (1 + (pos_weight - 1) * t) * sp) if pos_weight is not None else ((1 - t) * x + sp)
    if weight is not None:
        l = l * weight
    return _reduce(l, reduction)


def logaddexp(a, b):
    """log(exp(a) + exp(b)), stable and matching torch.logaddexp on infinities."""
    if not torch.is_tensor(a):
        a = torch.as_tensor(a, dtype=b.dtype, device=b.device)
    if not torch.is_tensor(b):
        b = torch.as_tensor(b, dtype=a.dtype, device=a.device)
    a, b = torch.broadcast_tensors(a, b)
    m = torch.maximum(a, b)
    both_neginf = (a == -math.inf) & (b == -math.inf)
    either_posinf = (a == math.inf) | (b == math.inf)
    # torch.maximum already propagates NaN, so only replace non-NaN limits.
    special = (both_neginf | either_posinf) & ~(torch.isnan(a) | torch.isnan(b))
    # Substitute safe values before subtracting: inf - inf would give NaN.
    sa = torch.where(special, torch.zeros_like(a), a)
    sb = torch.where(special, torch.zeros_like(b), b)
    result = torch.maximum(sa, sb) + torch.log1p(torch.exp(-(sa - sb).abs()))
    return torch.where(special, m, result)


def install_tpu_compat() -> None:
    """Patch torch.nn.functional losses. Idempotent; call only for native TPU."""
    F.smooth_l1_loss = smooth_l1_loss
    F.mse_loss = mse_loss
    F.binary_cross_entropy_with_logits = binary_cross_entropy_with_logits

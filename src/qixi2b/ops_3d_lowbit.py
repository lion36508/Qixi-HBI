"""Trainable ternary operations and exact-budget dense projections for QIXI-2B."""
from __future__ import annotations

import math
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F


def ternary_ste(weight: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Scale-preserving ternary {-scale,0,+scale} values with identity STE gradient.

    The per-tensor mean-absolute scale is applied after symbol quantization.
    Omitting it turns small randomly initialized dense weights into unit
    magnitude weights and can make deep residual stacks numerically unstable.
    """
    scale = weight.detach().abs().mean().clamp_min(eps)
    symbols = torch.round(weight / scale).clamp(-1.0, 1.0)
    quantized = symbols * scale
    return weight + (quantized - weight).detach()


class SurrogateSpike(torch.autograd.Function):
    """Hard threshold forward pass and smooth surrogate derivative backward."""

    @staticmethod
    def forward(ctx: Any, voltage: torch.Tensor, slope: float = 4.0) -> torch.Tensor:
        ctx.save_for_backward(voltage)
        ctx.slope = float(slope)
        return (voltage >= 0).to(voltage.dtype)

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor):
        (voltage,) = ctx.saved_tensors
        slope = ctx.slope
        derivative = 1.0 / (1.0 + slope * voltage.abs()).pow(2)
        return grad_output * derivative, None


def lif_spike(voltage_minus_threshold: torch.Tensor, slope: float = 4.0) -> torch.Tensor:
    return SurrogateSpike.apply(voltage_minus_threshold, slope)


class BudgetedStage(nn.Module):
    """One independently shardable residual projection stage."""

    def __init__(self, d_model: int, hidden: int, residual_scale: float) -> None:
        super().__init__()
        self.in_proj = nn.Linear(int(d_model), int(hidden), bias=False)
        self.out_proj = nn.Linear(int(hidden), int(d_model), bias=False)
        self.residual_scale = float(residual_scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w_in = ternary_ste(self.in_proj.weight).to(dtype=x.dtype)
        w_out = ternary_ste(self.out_proj.weight)
        hidden = F.gelu(F.linear(x, w_in))
        update = F.linear(hidden, w_out.to(dtype=hidden.dtype))
        return x + update * self.residual_scale


class BudgetedMLP(nn.Module):
    """Residual MLP whose trainable parameter count is exactly target_params.

    Each inner stage is a real nn.Module so FSDP2 can shard/all-gather it
    independently. A tiny scalar tail absorbs the integer remainder so arbitrary
    module budgets can be matched exactly without dead weight matrices.
    """

    def __init__(self, d_model: int, target_params: int, depth: int) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.target_params = int(target_params)
        self.depth = int(depth)
        if self.d_model <= 0 or self.target_params <= 0 or self.depth <= 0:
            raise ValueError("d_model, target_params and depth must be positive")
        denominator = 2 * self.d_model * self.depth
        self.hidden = self.target_params // denominator
        if self.hidden < 1:
            raise ValueError("parameter budget too small for requested depth")
        base = denominator * self.hidden
        self.remainder = self.target_params - base
        self.stages = nn.ModuleList(
            BudgetedStage(self.d_model, self.hidden, 1.0 / math.sqrt(self.depth))
            for _ in range(self.depth)
        )
        self.tail = nn.Parameter(torch.zeros(self.remainder)) if self.remainder else None

    def forward_stage(self, index: int, x: torch.Tensor) -> torch.Tensor:
        # Calling the child as a module (rather than accessing its parameters
        # directly) ensures FSDP2's pre/post-forward hooks execute on every tick.
        x = self.stages[index](x)
        if index == self.depth - 1 and self.tail is not None:
            x = x + self.tail.mean().to(dtype=x.dtype)
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for index in range(self.depth):
            x = self.forward_stage(index, x)
        return x

    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())

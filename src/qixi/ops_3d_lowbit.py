"""Trainable ternary operations and budget-bounded dense projections for QIXI-2B."""
from __future__ import annotations

import math
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F


def _ternary_values(weight: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Detached {-scale,0,+scale} values of ``weight`` (no autograd graph)."""
    scale = weight.detach().abs().mean().clamp_min(eps)
    symbols = torch.round(weight.detach() / scale).clamp(-1.0, 1.0)
    return symbols * scale


def ternary_ste(weight: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Scale-preserving ternary {-scale,0,+scale} values with identity STE gradient.

    The per-tensor mean-absolute scale is applied after symbol quantization.
    Omitting it turns small randomly initialized dense weights into unit
    magnitude weights and can make deep residual stacks numerically unstable.

    Note: a downstream matmul saves the returned tensor for backward, i.e.
    a full quantized copy of ``weight``. For the large BudgetedMLP weights
    use :func:`ternary_linear`, which recomputes the values in backward
    from the resident parameter instead of retaining that copy.
    """
    quantized = _ternary_values(weight, eps)
    return weight + (quantized - weight).detach()


class _TernaryLinear(torch.autograd.Function):
    """``F.linear(x, ternary_ste(weight))`` without retaining a weight copy.

    Plain ``F.linear`` saves its weight argument for backward, so every
    BudgetedMLP stage held a second, quantized copy of each weight until
    backward -- gigabytes of avoidable HBM on the 16 GB single-chip TPU
    path for the non-checkpointed organs. Here only ``x`` (a small
    activation) and a reference to the already-resident parameter are
    saved; the ternary values are recomputed in backward. The parameter
    cannot change between forward and backward (the optimizer steps after
    backward), and ``save_for_backward``'s version check raises if it is
    mutated in place anyway. Under FSDP2 the saved reference pins the
    all-gathered weight exactly as the old saved copy did, so sharded
    memory is no worse; on the single-chip path it costs nothing extra.
    """

    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(x, weight)
        quantized = _ternary_values(weight).to(dtype=x.dtype)
        return F.linear(x, quantized)

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor):
        x, weight = ctx.saved_tensors
        grad_x = grad_weight = None
        if ctx.needs_input_grad[0]:
            quantized = _ternary_values(weight).to(dtype=grad_output.dtype)
            grad_x = grad_output @ quantized
        if ctx.needs_input_grad[1]:
            # Identity STE: dL/dweight == dL/d(quantized weight).
            flat_grad = grad_output.reshape(-1, weight.shape[0])
            flat_x = x.reshape(-1, weight.shape[1])
            grad_weight = (flat_grad.T @ flat_x.to(dtype=grad_output.dtype)).to(
                dtype=weight.dtype
            )
        return grad_x, grad_weight


def ternary_linear(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Linear projection through ternary STE weights, copy-free in backward."""
    return _TernaryLinear.apply(x, weight)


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
        hidden = F.gelu(ternary_linear(x, self.in_proj.weight))
        update = ternary_linear(hidden, self.out_proj.weight)
        return x + update * self.residual_scale


class BudgetedMLP(nn.Module):
    """Residual MLP with at most ``target_params`` trainable parameters.

    Hidden width is floored to a whole number of stages, so the real count is
    ``2*d_model*depth*hidden`` and may sit below the requested budget. There is
    deliberately no remainder/padding tensor: reported counts are honest.
    Each inner stage is a real nn.Module so FSDP2 can shard it independently.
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
        self.remainder = self.target_params - denominator * self.hidden
        self.stages = nn.ModuleList(
            BudgetedStage(self.d_model, self.hidden, 1.0 / math.sqrt(self.depth))
            for _ in range(self.depth)
        )

    def forward_stage(self, index: int, x: torch.Tensor) -> torch.Tensor:
        # Calling the child as a module (rather than accessing its parameters
        # directly) ensures FSDP2's pre/post-forward hooks execute on every tick.
        return self.stages[index](x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for index in range(self.depth):
            x = self.forward_stage(index, x)
        return x

    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())

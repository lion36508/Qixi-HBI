"""Trainable ternary operations and budget-bounded dense projections for QIXI-2B."""
from __future__ import annotations

import math
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F


def assert_finite_no_sync(tensor: torch.Tensor, message: str) -> None:
    """Require ``tensor`` finite without a device->host synchronization.

    The natural spelling, ``if not torch.isfinite(tensor).all(): raise``,
    evaluates ``bool()`` on a device tensor: a host sync that drains the
    TPU async queue mid-forward. The wake forward carried seven such
    guards (partner/actual signals, four appraisal signals, tick
    budget), so every optimizer step stalled the queue seven times
    before backward even started -- invisible to the earlier .cpu() /
    .item() sync audits because no transfer call appears in the source.

    ``torch._assert_async`` is the device-side assert built for exactly
    this: on an accelerator it checks on device and surfaces the error
    at execution without syncing; on CPU it raises immediately, and the
    RuntimeError is translated back to the ValueError callers and tests
    have always seen for a non-finite external signal.
    """
    finite = torch.isfinite(tensor).all()
    if tensor.device.type == "cpu":
        try:
            torch._assert_async(finite, message)
        except RuntimeError:
            raise ValueError(message) from None
    else:
        torch._assert_async(finite, message)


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


def _bank_ternary_values(bank: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Detached {-scale,0,+scale} values of one bank at a shared scale."""
    symbols = torch.round(bank.detach() / scale).clamp(-1.0, 1.0)
    return symbols * scale


class _TernaryBankStates(torch.autograd.Function):
    """Top-k sparse-bank states without materializing selected weights.

    The thought core used to ``index_select`` the selected banks into a
    ``[B, k, d, d]`` tensor and run ``ternary_ste`` + einsum on it. At the
    2B profile (B=8, k=2, d=2048, BF16) that is a 128 MiB selected copy,
    several same-size ternary intermediates, and a 128 MiB quantized copy
    retained by the einsum for backward *per thought tick* -- 512 MiB
    retained over the 4 static training ticks, against the 16 GB
    single-chip TPU budget. This is the same saved-copy defect
    :class:`_TernaryLinear` removed for BudgetedMLP weights (PR #6); the
    bank path was missed.

    Here only ``x``, a reference to the already-resident ``bank_weights``
    parameter, and the ``[B, k]`` selection indices are saved. Forward and
    backward loop over the (statically known) bank count, recomputing one
    bank's ternary values at a time (8 MiB at d=2048 BF16) and routing it
    to the slots that selected it with a static-shape mask, so no
    host sync, data-dependent shape, or selected-weight copy appears.
    Total arithmetic is also lower than the old path: every bank is
    quantized/applied once instead of once per selecting slot.

    Semantics match the old composition exactly: the ternary scale is the
    mean absolute value over the selected weights *including duplicate
    selections*, symbols are ``round(w / scale)`` clamped to {-1, 0, 1},
    the gradient through the quantization is the identity STE, duplicate
    selections accumulate into the same bank's gradient, and unselected
    banks receive exactly zero gradient. Only floating-point summation
    order differs (the scale's absolute sum is accumulated in FP32 in
    bounded row chunks instead of a whole-tensor BF16 mean).
    """

    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        bank_weights: torch.Tensor,
        selected: torch.Tensor,
    ) -> torch.Tensor:
        batch, steps, width = x.shape
        top_k = selected.shape[1]
        num_banks = bank_weights.shape[0]
        # Scale over selected weights with duplicates: weight each bank's
        # absolute sum by how many slots selected it. Absolute sums stream
        # in bounded row chunks; no full-size abs copy of any bank.
        # Equality broadcast instead of F.one_hot: identical integer
        # counts, static [B, k, banks] shape, and no one_hot kernel --
        # whose CPU implementation reads back host values (two
        # aten::item syncs per thought tick in the profiler) and whose
        # XLA lowering is not needed for a [B, k] index tensor.
        counts = selected.unsqueeze(-1).eq(
            torch.arange(num_banks, device=selected.device)
        ).sum(dim=(0, 1)).to(dtype=torch.float32)
        rows_per_chunk = max(1, 2_000_000 // max(1, width))
        abs_sums = []
        for bank_index in range(num_banks):
            bank = bank_weights[bank_index].detach()
            total = torch.zeros((), dtype=torch.float32, device=bank.device)
            for start in range(0, width, rows_per_chunk):
                chunk = bank[start:start + rows_per_chunk]
                total = total + chunk.abs().sum(dtype=torch.float32)
            abs_sums.append(total)
        selected_elements = float(batch * top_k * width * width)
        scale = (
            (torch.stack(abs_sums) * counts).sum() / selected_elements
        ).clamp_min(1e-8).to(dtype=bank_weights.dtype)
        ctx.save_for_backward(x, bank_weights, selected)
        ctx.scale = scale
        states = torch.zeros(
            batch, top_k, steps, width, device=x.device, dtype=x.dtype
        )
        for bank_index in range(num_banks):
            quantized = _bank_ternary_values(
                bank_weights[bank_index], scale
            ).to(dtype=x.dtype)
            mask = selected.eq(bank_index).to(dtype=x.dtype)
            states = states + mask[:, :, None, None] * (x @ quantized)[:, None]
        return states

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor):
        x, bank_weights, selected = ctx.saved_tensors
        num_banks = bank_weights.shape[0]
        grad_x = (
            torch.zeros_like(x) if ctx.needs_input_grad[0] else None
        )
        grad_banks = (
            torch.zeros_like(bank_weights)
            if ctx.needs_input_grad[1] else None
        )
        for bank_index in range(num_banks):
            mask = selected.eq(bank_index).to(dtype=grad_output.dtype)
            # Gradient routed to this bank, summed over selecting slots.
            routed = (mask[:, :, None, None] * grad_output).sum(dim=1)
            if grad_x is not None:
                quantized = _bank_ternary_values(
                    bank_weights[bank_index], ctx.scale
                ).to(dtype=grad_output.dtype)
                grad_x = grad_x + routed @ quantized.transpose(0, 1)
            if grad_banks is not None:
                # Identity STE: dL/dbank == dL/d(ternary bank), with
                # duplicate selections accumulating via ``routed``.
                grad_banks[bank_index] = torch.einsum(
                    "btd,bto->do", x.to(dtype=grad_output.dtype), routed
                ).to(dtype=bank_weights.dtype)
        return grad_x, grad_banks, None


def ternary_bank_states(
    x: torch.Tensor, bank_weights: torch.Tensor, selected: torch.Tensor
) -> torch.Tensor:
    """``einsum("btd,bkdo->bkto", x, ternary_ste(bank_weights[selected]))``.

    Copy-free equivalent: see :class:`_TernaryBankStates`. ``x`` is
    ``[B, T, d]``, ``bank_weights`` is ``[num_banks, d, d]`` and
    ``selected`` is ``[B, k]`` bank indices.
    """
    return _TernaryBankStates.apply(x, bank_weights, selected)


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

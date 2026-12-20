"""Fisher observe_gradients: bounded workspace, no full-size FP32 cast.

``FisherConsolidator.observe_gradients`` runs on every wake step over the
active rotation window. It computed each tensor's mean squared gradient as
``torch.linalg.vector_norm(values.reshape(-1), dtype=torch.float32)`` --
but ``vector_norm`` with a wider ``dtype`` materializes a full-size FP32
cast of the BF16 gradient internally (profiler-proved, same pattern PR #17
removed from the grad report): ~150 MiB transient for the largest
37.5M-element tensor against the 16 GiB single-chip TPU budget, and the
``reshape(-1)`` additionally copies a non-contiguous gradient whole.

The squared norm needs no full-size copy: it streams fixed 2M-element
chunks (8 MiB FP32) sliced along dim 0, accumulating in FP32. These tests
pin the exact semantics (per-tensor skip on NaN/Inf, sparse values over
the full numel, empty / 0-dim / no-grad handling, EMA update) and prove
no allocation proportional to gradient size remains.
"""
from __future__ import annotations

import math

import pytest
import torch
from torch import nn
from torch.profiler import ProfilerActivity, profile

from src.qixi.sleep_cycle import FisherConsolidator


class _Bag(nn.Module):
    def __init__(self, params):
        super().__init__()
        for name, parameter in params.items():
            setattr(self, name, parameter)


def _param(shape, grad, dtype=torch.float32):
    parameter = nn.Parameter(torch.zeros(shape, dtype=dtype))
    if grad is not None:
        parameter.grad = grad
    return parameter


def test_fisher_observe_exact_semantics():
    model = _Bag({
        "dense": _param((2, 2), torch.tensor([[3.0, 4.0], [0.0, 0.0]])),
        "nan": _param((2,), torch.tensor([1.0, float("nan")])),
        "inf": _param((2,), torch.tensor([float("inf"), 1.0])),
        "neg_inf": _param((1,), torch.tensor([float("-inf")])),
        "no_grad": _param((2,), None),
        "scalar": _param((), torch.tensor(3.0)),
        "empty": _param((0,), torch.zeros(0)),
        # Non-contiguous (transposed) BF16 gradient: FP32 accumulation.
        "bf16_t": _param(
            (2, 3),
            torch.tensor([[0.5, -0.25], [1.0, 0.0], [0.0, 2.0]],
                         dtype=torch.bfloat16).t(),
            dtype=torch.bfloat16),
    })
    fisher = FisherConsolidator(model, decay=0.5)
    for name in fisher.fisher:
        fisher.fisher[name].fill_(2.0)
    fisher.observe_gradients(model)
    # EMA: 0.5 * old + 0.5 * mean(g^2); non-finite / no-grad untouched.
    assert float(fisher.fisher["dense"]) == pytest.approx(
        1.0 + 0.5 * 25.0 / 4)
    assert float(fisher.fisher["scalar"]) == pytest.approx(1.0 + 0.5 * 9.0)
    assert float(fisher.fisher["empty"]) == pytest.approx(1.0)  # observed 0
    assert float(fisher.fisher["bf16_t"]) == pytest.approx(
        1.0 + 0.5 * (0.25 + 0.0625 + 1.0 + 4.0) / 6, rel=1e-6)
    for name in ("nan", "inf", "neg_inf", "no_grad"):
        assert float(fisher.fisher[name]) == 2.0, name
    assert all(math.isfinite(float(v)) for v in fisher.fisher.values())


def test_fisher_observe_sparse_gradient_over_full_numel():
    model = nn.Embedding(10, 4, sparse=True)
    fisher = FisherConsolidator(model, decay=0.0)
    model(torch.tensor([1, 1, 3])).sum().backward()
    values = model.weight.grad.coalesce().values()
    # Denominator is the full parameter numel (implicit zeros included),
    # not the number of stored sparse values.
    reference = float(values.float().square().sum()) / model.weight.numel()
    fisher.observe_gradients(model)
    assert float(fisher.fisher["weight"]) == pytest.approx(
        reference, rel=1e-6)


def _largest_allocation(model, fisher):
    with profile(activities=[ProfilerActivity.CPU],
                 profile_memory=True) as prof:
        fisher.observe_gradients(model)
    return max((event.cpu_memory_usage for event in prof.events()),
               default=0)


def test_fisher_observe_no_full_size_fp32_cast():
    # 16M-element BF16 gradient: vector_norm(dtype=float32) allocated a
    # 64 MiB full-size FP32 cast. Chunked workspace is bounded by the
    # 2M-element (8 MiB FP32) chunk, independent of gradient size.
    torch.manual_seed(5)
    grad = (torch.randn(4096, 4096) * 0.01).to(torch.bfloat16)
    model = _Bag({"big": _param((4096, 4096), grad, dtype=torch.bfloat16)})
    fisher = FisherConsolidator(model, decay=0.0)
    largest = _largest_allocation(model, fisher)
    assert largest < 12 * 1024 * 1024, (
        f"largest single allocation {largest / 2**20:.1f} MiB")
    reference = float(grad.float().square().mean())
    assert float(fisher.fisher["big"]) == pytest.approx(reference, rel=1e-4)


def test_fisher_observe_noncontiguous_no_full_copy():
    # Transposed 16M-element BF16 gradient: reshape(-1) copied it whole
    # (32 MiB BF16) before the 64 MiB FP32 cast. Dim-0 slicing is views.
    torch.manual_seed(6)
    grad = (torch.randn(4096, 4096) * 0.01).to(torch.bfloat16).t()
    assert not grad.is_contiguous()
    model = _Bag({"big": _param((4096, 4096), grad, dtype=torch.bfloat16)})
    fisher = FisherConsolidator(model, decay=0.0)
    largest = _largest_allocation(model, fisher)
    assert largest < 12 * 1024 * 1024, (
        f"largest single allocation {largest / 2**20:.1f} MiB")
    reference = float(grad.float().square().mean())
    assert float(fisher.fisher["big"]) == pytest.approx(reference, rel=1e-4)

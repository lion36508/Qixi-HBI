"""Window grad report: one host transfer, no full-size gradient copies.

``_window_grad_report`` runs after every ``loss.backward()`` in the wake
loop. The original implementation looped over the active rotation window
(13-32 tensors at 2B scale) and, per tensor, materialized a full FP32
copy of the gradient plus full-size bool copies (``isfinite``, ``!= 0``)
and a full FP32 square, and forced up to three host syncs per tensor
(``bool(isfinite.all())``, ``bool((g != 0).any())``, ``float(sum)``) --
39-96 queue-draining syncs per optimizer step, and for the largest
37.5M-element tensor a ~286 MiB FP32-copy-plus-square transient against
the 16 GiB single-chip budget. It reintroduced exactly the per-tensor
sync/copy pattern PRs #7/#10 removed elsewhere.

These tests pin the exact report semantics (finite/nonzero/NaN counts,
grad norm over finite tensors only) and prove the batched version makes
one stacked device->host transfer with no allocation proportional to
gradient size.
"""
from __future__ import annotations

import math

import pytest
import torch
from torch import nn
from torch.profiler import ProfilerActivity, profile

from train_stage2_xla import _window_grad_report


@pytest.fixture
def cpu_transfers(monkeypatch):
    """Count torch.Tensor.cpu() calls (each is a host sync on TPU)."""
    calls = []
    original = torch.Tensor.cpu

    def counting(self, *args, **kwargs):
        calls.append(tuple(self.shape))
        return original(self, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "cpu", counting)
    return calls


def _param(shape, grad, dtype=torch.float32):
    parameter = nn.Parameter(torch.zeros(shape, dtype=dtype))
    if grad is not None:
        parameter.grad = grad
    return parameter


def test_grad_report_exact_semantics():
    named = [
        ("nonzero", _param((2, 2), torch.tensor([[3.0, 4.0], [0.0, 0.0]]))),
        ("zero", _param((3,), torch.zeros(3))),
        ("nan", _param((2,), torch.tensor([1.0, float("nan")]))),
        ("inf", _param((2,), torch.tensor([float("inf"), 1.0]))),
        ("neg_inf", _param((1,), torch.tensor([float("-inf")]))),
        ("no_grad", _param((2,), None)),
        # BF16 gradient: norm must accumulate in FP32, not BF16.
        ("bf16", _param((2,), torch.tensor([0.5, -0.25], dtype=torch.bfloat16),
                        dtype=torch.bfloat16)),
        ("empty", _param((0,), torch.zeros(0))),
    ]
    report = _window_grad_report(named)
    assert report["tensors"] == 8
    assert report["with_grad"] == 7
    # NaN/+Inf/-Inf tensors are counted and excluded from nonzero + norm,
    # exactly as the per-tensor implementation did.
    assert report["nan_grad_tensors"] == 3
    assert report["nonzero_grad_tensors"] == 2  # nonzero + bf16 only
    expected_norm = math.sqrt(25.0 + 0.25 + 0.0625)
    assert report["grad_norm"] == pytest.approx(expected_norm, rel=1e-6)


def test_grad_report_no_grads_no_transfer(cpu_transfers):
    named = [("a", _param((4,), None)), ("b", _param((2, 2), None))]
    report = _window_grad_report(named)
    assert report == {"tensors": 2, "with_grad": 0,
                      "nonzero_grad_tensors": 0, "nan_grad_tensors": 0,
                      "grad_norm": 0.0}
    assert cpu_transfers == []


def test_grad_report_one_stacked_transfer(cpu_transfers):
    torch.manual_seed(11)
    named = []
    for index in range(16):
        grad = torch.randn(8, 8) * 0.01
        named.append((f"t{index}", _param((8, 8), grad)))
    named[3][1].grad[0, 0] = float("nan")
    named[5][1].grad.zero_()
    expected_norm = math.sqrt(sum(
        float(p.grad.float().square().sum())
        for i, (_, p) in enumerate(named) if i != 3))
    cpu_transfers.clear()
    report = _window_grad_report(named)
    # One stacked [n_tensors, 3] transfer for the whole window, not one
    # sync per tensor (the old code synced via bool()/float() per tensor
    # and never made a single batched transfer).
    assert len(cpu_transfers) == 1, cpu_transfers
    assert report["tensors"] == 16
    assert report["with_grad"] == 16
    assert report["nan_grad_tensors"] == 1
    assert report["nonzero_grad_tensors"] == 14
    assert report["grad_norm"] == pytest.approx(expected_norm, rel=1e-5)


def test_grad_report_no_full_size_copies():
    # 16M-element BF16 gradient: the old code allocated a 64 MiB FP32
    # copy, 16 MiB bool copies and a 64 MiB FP32 square. Reductions
    # (amax/amin/vector_norm) need no allocation proportional to size.
    grad = (torch.randn(4096, 4096) * 0.01).to(torch.bfloat16)
    named = [("big", _param((4096, 4096), grad, dtype=torch.bfloat16))]
    with profile(activities=[ProfilerActivity.CPU],
                 profile_memory=True) as prof:
        report = _window_grad_report(named)
    largest = max(
        (event.cpu_memory_usage for event in prof.events()), default=0)
    # Bounded by the 2M-element (8 MiB FP32) norm chunk, independent of
    # gradient size; the old full-size copies were 64 MiB here.
    assert largest < 12 * 1024 * 1024, (
        f"largest single allocation {largest / 2**20:.1f} MiB")
    assert report["nonzero_grad_tensors"] == 1
    assert report["grad_norm"] == pytest.approx(
        float(grad.float().square().sum()) ** 0.5, rel=1e-4)

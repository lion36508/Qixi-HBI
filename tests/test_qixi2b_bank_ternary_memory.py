"""Sparse-bank tick: no selected-weight copy materialized or retained.

The cortical thought core applied its top-k sparse banks by
``index_select``-ing the selected banks into a ``[B, k, d, d]`` tensor,
running ``ternary_ste`` on it, and feeding the result to an einsum. At the
2B profile (B=8, k=2, d=2048, BF16) that materializes a 128 MiB selected
copy plus several same-size ternary intermediates (the division/rounding
chain even promotes to FP32, 256 MiB), and the einsum retains the 128 MiB
quantized copy for backward *per thought tick* -- 512 MiB retained over
the 4 static training ticks against the 16 GB single-chip TPU budget.
Measured on the old code at d=1024: 32 MiB retained per tick, 128.5 MiB
over 4 ticks, largest single transient allocation 64 MiB. This is the
same saved-copy defect PR #6 removed for BudgetedMLP weights; the bank
path was missed.

``ternary_bank_states`` is the copy-free equivalent: it saves only the
activation, a reference to the resident bank parameter, and the selection
indices, and recomputes one bank's ternary values at a time in both
passes. These tests pin the exact semantics of the old composition
(shared scale over selected weights including duplicates, identity STE,
duplicate gradient accumulation, zero gradient for unselected banks) and
prove no allocation or retained tensor proportional to ``B*k*d*d``
remains.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.profiler import ProfilerActivity, profile

from src.qixi.ops_3d_lowbit import ternary_bank_states, ternary_ste
from src.qixi.thought_core import CorticalThoughtCore


def _old_spec(x, bank_weights, selected):
    batch, top_k = selected.shape
    width = x.shape[-1]
    selected_weights = bank_weights.index_select(
        0, selected.reshape(-1)
    ).reshape(batch, top_k, width, width)
    ternary_weights = ternary_ste(selected_weights).to(dtype=x.dtype)
    return torch.einsum("btd,bkdo->bkto", x, ternary_weights)


def _run_both(dtype, seed=0):
    torch.manual_seed(seed)
    batch, steps, width, banks, top_k = 6, 3, 48, 5, 2
    # Duplicates within and across samples; bank 4 never selected.
    selected = torch.tensor(
        [[0, 0], [1, 2], [2, 1], [3, 3], [0, 2], [1, 1]]
    )
    base_bank = torch.randn(banks, width, width) * 0.05
    base_x = torch.randn(batch, steps, width)
    grad_seed = torch.randn(batch, top_k, steps, width)
    results = []
    for fn in (_old_spec, ternary_bank_states):
        bank = nn.Parameter(base_bank.clone().to(dtype))
        x = base_x.clone().to(dtype).requires_grad_(True)
        states = fn(x, bank, selected)
        states.backward(grad_seed.clone().to(dtype))
        results.append((states.detach(), x.grad, bank.grad))
    return results, selected


def test_bank_states_match_old_spec_forward_and_gradients_fp32():
    (old, new), _ = _run_both(torch.float32)
    for old_tensor, new_tensor in zip(old, new):
        assert torch.allclose(old_tensor, new_tensor, rtol=1e-5, atol=1e-6)


def test_bank_states_match_old_spec_bf16_and_unselected_bank_zero_grad():
    (old, new), selected = _run_both(torch.bfloat16, seed=1)
    # BF16: the scale's absolute sum is accumulated in FP32 instead of a
    # whole-tensor BF16 mean and matmul summation order differs, so pin
    # the relative Frobenius error instead of elementwise equality.
    for old_tensor, new_tensor in zip(old, new):
        old_f, new_f = old_tensor.float(), new_tensor.float()
        rel = (old_f - new_f).norm() / old_f.norm().clamp_min(1e-6)
        assert rel < 0.02, f"relative error {float(rel):.4f}"
    assert 4 not in selected.tolist()
    assert torch.equal(new[2][4], torch.zeros_like(new[2][4]))


def test_bank_states_no_grad_and_frozen_bank_paths():
    torch.manual_seed(2)
    bank = nn.Parameter(torch.randn(4, 32, 32) * 0.05)
    selected = torch.tensor([[0, 1], [2, 2]])
    x = torch.randn(2, 3, 32, requires_grad=True)
    # Frozen bank (rotation window elsewhere): grad_x still flows.
    bank.requires_grad_(False)
    ternary_bank_states(x, bank, selected).sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert bank.grad is None
    with torch.no_grad():
        states = ternary_bank_states(x.detach(), bank, selected)
    assert states.shape == (2, 2, 3, 32)


def test_bank_states_transient_allocation_bounded_by_one_bank():
    # d=1024, B=8, k=2 BF16: the old composition's largest transient
    # allocation measured 64 MiB (FP32 ternary intermediates over the
    # [8, 2, 1024, 1024] selected copy). One bank is 2 MiB BF16; the
    # largest remaining allocation is the bank gradient tensor itself
    # ([8, 1024, 1024] BF16 = 16 MiB, allocated by the old path too).
    torch.manual_seed(3)
    width, banks = 1024, 8
    bank = nn.Parameter(
        (torch.randn(banks, width, width) * 0.02).to(torch.bfloat16)
    )
    x = torch.randn(8, 4, width, dtype=torch.bfloat16, requires_grad=True)
    selected = torch.randint(0, banks, (8, 2))
    with profile(
        activities=[ProfilerActivity.CPU], profile_memory=True
    ) as prof:
        states = ternary_bank_states(x, bank, selected)
        states.sum().backward()
    largest = max(
        (event.cpu_memory_usage for event in prof.events()), default=0
    )
    assert largest < 20 * 2**20, f"largest allocation {largest / 2**20:.1f} MiB"


def test_thought_core_tick_retains_no_selected_weight_copy():
    # Defect proof through the real module: on the old code each of the 4
    # static ticks retained a [B, k, d, d] quantized copy (distinct storage
    # from the bank parameter) for backward.
    torch.manual_seed(4)
    core = CorticalThoughtCore(
        d_model=256,
        budget=2_000_000,
        stages=2,
        sparse_banks=4,
        top_k=2,
        min_thought_ticks=1,
        max_thought_ticks=4,
        cortex_shape=(4, 4, 4),
        cortex_channels=4,
    )
    core.train()
    core.static_training = True
    core.train_ticks = 4
    batch, steps, width = 8, 4, 256
    x = torch.randn(batch, steps, width, requires_grad=True)
    saved = []

    def pack(tensor):
        saved.append((tensor.data_ptr(), tensor.numel()))
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        output = core(x)
    selected_copy_numel = batch * core.top_k * width * width
    offenders = [
        numel for ptr, numel in saved
        if numel >= selected_copy_numel
        and ptr != core.bank_weights.data_ptr()
    ]
    assert not offenders, (
        f"retained selected-weight copies (numel): {offenders}"
    )
    output["thought"].sum().backward()
    assert core.bank_weights.grad is not None
    assert torch.isfinite(core.bank_weights.grad).all()

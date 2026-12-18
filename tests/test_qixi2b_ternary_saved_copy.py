"""Ternary BudgetedMLP must not retain a quantized copy of every weight.

On the single-chip TPU path the BF16 weights are already resident (~4 GB).
``F.linear(x, ternary_ste(w))`` additionally saves the full ternary copy
for backward, so every non-checkpointed organ (perception, JEPA, memory,
policy) holds a second copy of its weights until backward runs -- up to
gigabytes of avoidable HBM against the 16 GB budget. The fix recomputes
the ternary values in backward from the resident parameter instead.
"""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
from torch.nn import functional as F  # noqa: E402

from src.qixi.ops_3d_lowbit import BudgetedMLP, ternary_ste  # noqa: E402


def _reference_stage(x, w_in, w_out, residual_scale):
    hidden = F.gelu(F.linear(x, ternary_ste(w_in).to(x.dtype)))
    update = F.linear(hidden, ternary_ste(w_out).to(hidden.dtype))
    return x + update * residual_scale


def test_budgeted_mlp_saves_no_quantized_weight_copy():
    module = BudgetedMLP(d_model=64, target_params=200_000, depth=2)
    weight_ptrs = {p.data_ptr() for p in module.parameters()}
    weight_numels = {p.numel() for p in module.parameters()}
    saved = []

    def pack(tensor):
        saved.append(tensor)
        return tensor

    def unpack(tensor):
        return tensor

    x = torch.randn(2, 3, 64, requires_grad=True)
    with torch.autograd.graph.saved_tensors_hooks(pack, unpack):
        out = module(x)
    # Any saved tensor as large as a weight must be the resident parameter
    # itself, never a second (quantized) copy of it.
    copies = [
        t for t in saved
        if t.numel() in weight_numels and t.data_ptr() not in weight_ptrs
    ]
    assert copies == [], (
        f"{len(copies)} quantized weight copies retained for backward "
        f"({sum(t.numel() for t in copies)} elements)"
    )
    out.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    for p in module.parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all()


def test_budgeted_stage_matches_reference_forward_and_gradients():
    torch.manual_seed(7)
    module = BudgetedMLP(d_model=32, target_params=50_000, depth=1)
    stage = module.stages[0]
    x = torch.randn(2, 5, 32, requires_grad=True)
    out = stage(x)
    out.square().sum().backward()

    w_in = stage.in_proj.weight.detach().clone().requires_grad_(True)
    w_out = stage.out_proj.weight.detach().clone().requires_grad_(True)
    x_ref = x.detach().clone().requires_grad_(True)
    ref = _reference_stage(x_ref, w_in, w_out, stage.residual_scale)
    ref.square().sum().backward()

    assert torch.allclose(out.detach(), ref.detach(), atol=1e-6)
    assert torch.allclose(x.grad, x_ref.grad, atol=1e-5)
    assert torch.allclose(stage.in_proj.weight.grad, w_in.grad, atol=1e-5)
    assert torch.allclose(stage.out_proj.weight.grad, w_out.grad, atol=1e-5)


def test_frozen_window_still_gets_exact_input_gradient():
    # Rotating-window training freezes most organs; input gradient must
    # still flow through the (recomputed) ternary weights exactly.
    torch.manual_seed(11)
    module = BudgetedMLP(d_model=32, target_params=50_000, depth=2)
    for p in module.parameters():
        p.requires_grad_(False)
    x = torch.randn(2, 4, 32, requires_grad=True)
    module(x).square().sum().backward()

    x_ref = x.detach().clone().requires_grad_(True)
    h = x_ref
    for stage in module.stages:
        h = _reference_stage(
            h, stage.in_proj.weight, stage.out_proj.weight, stage.residual_scale
        )
    h.square().sum().backward()
    assert torch.allclose(x.grad, x_ref.grad, atol=1e-5)


def test_mixed_dtype_weight_and_input():
    # BF16 activations with FP32 master weights (and vice versa) must keep
    # the old cast semantics: quantize in weight dtype, compute in x dtype,
    # return weight gradient in weight dtype.
    torch.manual_seed(3)
    module = BudgetedMLP(d_model=16, target_params=20_000, depth=1)
    x = torch.randn(2, 3, 16, dtype=torch.bfloat16, requires_grad=True)
    out = module(x)
    assert out.dtype == torch.bfloat16
    out.float().square().sum().backward()
    assert x.grad.dtype == torch.bfloat16
    for p in module.parameters():
        assert p.grad is not None and p.grad.dtype == torch.float32
        assert torch.isfinite(p.grad).all()

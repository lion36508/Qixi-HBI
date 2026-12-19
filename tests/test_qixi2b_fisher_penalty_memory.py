"""Idle Fisher penalty must not retain FP32 diffs for the active window.

The plain penalty expression kept an FP32 (parameter - anchor) copy of
every gradient-active tensor alive until backward. At 2B scale the
active rotation window holds 153M-430M parameters, so idle replay
retained 0.57-1.60 GiB of FP32 diffs in HBM (plus a full FP32 anchor
transfer per tensor) against the 16 GB single-chip budget. The chunked
term streams the CPU BF16 anchor and recomputes the diff in backward,
retaining only the resident parameters themselves.
"""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
from torch import nn  # noqa: E402

from src.qixi import sleep_cycle  # noqa: E402
from src.qixi.sleep_cycle import FisherConsolidator  # noqa: E402


def _model_with_fisher(dtype=torch.bfloat16):
    torch.manual_seed(11)
    model = nn.Sequential(
        nn.Linear(64, 48, bias=True),
        nn.Linear(48, 32, bias=False),
    ).to(dtype)
    fisher = FisherConsolidator(model, decay=0.0)
    # Move parameters away from their anchors, then give every tensor a
    # distinct observed importance.
    with torch.no_grad():
        for index, parameter in enumerate(model.parameters()):
            parameter.add_(torch.randn_like(parameter.float()).to(dtype) * 0.05)
    for index, name in enumerate(fisher.fisher):
        fisher.fisher[name].fill_(0.25 * (index + 1))
    return model, fisher


def _reference_penalty(model, fisher, strength):
    terms = []
    for name, parameter in model.named_parameters():
        anchor = fisher.anchor[name].float()
        terms.append(float(fisher.fisher[name])
                     * (parameter.float() - anchor).square().mean())
    return 0.5 * strength * torch.stack(terms).sum()


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_penalty_value_and_gradients_match_reference(dtype):
    model, fisher = _model_with_fisher(dtype)
    strength = 37.0
    penalty = fisher.penalty(model, strength=strength)
    penalty.backward()
    grads = [parameter.grad.clone() for parameter in model.parameters()]

    for parameter in model.parameters():
        parameter.grad = None
    reference = _reference_penalty(model, fisher, strength)
    reference.backward()

    assert float(penalty.detach()) == pytest.approx(
        float(reference.detach()), rel=1e-6)
    for parameter, grad in zip(model.parameters(), grads):
        assert torch.allclose(parameter.grad, grad, rtol=1e-5, atol=1e-8)


def test_penalty_retains_no_parameter_sized_copy():
    model, fisher = _model_with_fisher()
    weight_ptrs = {p.data_ptr() for p in model.parameters()}
    weight_numels = {p.numel() for p in model.parameters()}
    saved = []

    def pack(tensor):
        saved.append(tensor)
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        penalty = fisher.penalty(model, strength=10.0)
    # Any saved tensor as large as a weight must be the resident
    # parameter itself, never an FP32 diff/anchor copy of it.
    copies = [
        t for t in saved
        if t.numel() in weight_numels and t.data_ptr() not in weight_ptrs
    ]
    assert copies == [], (
        f"{len(copies)} parameter-sized copies retained for backward "
        f"({sum(t.numel() for t in copies)} elements)"
    )
    penalty.backward()
    for parameter in model.parameters():
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()


def test_penalty_chunk_boundaries_match_reference(monkeypatch):
    # Force many small chunks (including a ragged final chunk) so the
    # streaming loop is exercised, not just the single-chunk path.
    monkeypatch.setattr(sleep_cycle, "_FISHER_CHUNK_ELEMENTS", 100)
    model, fisher = _model_with_fisher()
    penalty = fisher.penalty(model, strength=5.0)
    penalty.backward()
    grads = [parameter.grad.clone() for parameter in model.parameters()]

    for parameter in model.parameters():
        parameter.grad = None
    reference = _reference_penalty(model, fisher, 5.0)
    reference.backward()

    assert float(penalty.detach()) == pytest.approx(
        float(reference.detach()), rel=1e-6)
    for parameter, grad in zip(model.parameters(), grads):
        assert torch.allclose(parameter.grad, grad, rtol=1e-5, atol=1e-8)


def test_anchor_is_not_aliased_to_cpu_bf16_parameter():
    # When .to(cpu, bf16) is a no-op the anchor must still be a copy:
    # later in-place parameter updates must not move the anchor.
    model = nn.Linear(8, 8).to(torch.bfloat16)
    fisher = FisherConsolidator(model)
    anchor_before = fisher.anchor["weight"].clone()
    with torch.no_grad():
        model.weight.add_(1.0)
    assert torch.equal(fisher.anchor["weight"], anchor_before)

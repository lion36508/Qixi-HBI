"""JEPA EMA cadence + bounded workspace.

Regression: the rotating-window trainer called update_target() on every
wake step (and every idle replay), but the online encoder only trains
in the sensory_jepa window -- 1 of 6 steps. On the other steps the EMA
still moved the target toward an unchanged online encoder, so the
effective decay per actual online update was decay**6 (~0.976 instead
of the configured 0.996, target tracking ~6x too fast) and an
80M-parameter pass ran 5 of every 6 steps for nothing. The BF16 path
also materialized several whole-tensor FP32 copies (plus int32 rounding
noise) of the largest ~20M-element encoder matrix per EMA step.
"""
import torch
from torch.profiler import ProfilerActivity, profile

import src.qixi.world_jepa as world_jepa
from src.qixi.world_jepa import WorldJEPA


def _targets(model):
    return [t.detach().clone() for t in model.target_encoder.parameters()]


def test_ema_skips_when_online_encoder_not_trained():
    torch.manual_seed(0)
    model = WorldJEPA(d_model=32, budget=10_000, ema_decay=0.996)
    with torch.no_grad():
        for online in model.online_encoder.parameters():
            online.add_(0.01)
    # Rotation window inactive: online encoder frozen this step.
    for parameter in model.online_encoder.parameters():
        parameter.requires_grad_(False)
    before = _targets(model)
    assert model.update_target(only_if_online_trained=True) is False
    for target, old in zip(model.target_encoder.parameters(), before):
        assert torch.equal(target.detach(), old)
    # Explicit unconditional sync still works with a frozen online
    # encoder (manual/final sync callers keep the old behaviour).
    assert model.update_target() is True
    assert any(not torch.equal(t.detach(), old)
               for t, old in zip(model.target_encoder.parameters(), before))


def test_ema_runs_when_online_encoder_trained():
    torch.manual_seed(1)
    model = WorldJEPA(d_model=32, budget=10_000, ema_decay=0.996)
    with torch.no_grad():
        for online in model.online_encoder.parameters():
            online.add_(0.01)
    before = _targets(model)
    assert model.update_target(only_if_online_trained=True) is True
    for target, old, online in zip(model.target_encoder.parameters(),
                                   before,
                                   model.online_encoder.parameters()):
        expected = old * 0.996 + online.detach() * 0.004
        assert torch.allclose(target.detach(), expected, atol=1e-7)


def test_chunked_ema_matches_whole_tensor_across_boundaries(monkeypatch):
    # Tiny chunk size forces many boundaries inside every tensor; the
    # FP32 result must stay bit-exact vs the whole-tensor formula.
    monkeypatch.setattr(world_jepa, "_EMA_CHUNK_ELEMENTS", 97)
    torch.manual_seed(2)
    model = WorldJEPA(d_model=64, budget=400_000, ema_decay=0.99)
    with torch.no_grad():
        for online in model.online_encoder.parameters():
            online.add_(0.003)
    before = _targets(model)
    model.update_target()
    for target, old, online in zip(model.target_encoder.parameters(),
                                   before,
                                   model.online_encoder.parameters()):
        # Reference is the pre-chunking in-place spec (mul_ then add_),
        # which rounds differently from a fused a*b + c*d expression.
        expected = old.clone().mul_(0.99).add_(online.detach(), alpha=0.01)
        assert torch.equal(target.detach(), expected)


def test_bf16_chunked_ema_allocation_is_bounded():
    torch.manual_seed(3)
    # Largest encoder matrix is 256 x 15625 = 4M elements: one
    # whole-tensor FP32 copy is 16 MiB and must never appear; chunk
    # workspace is a few 8 MiB blocks.
    model = WorldJEPA(d_model=256, budget=48_000_000, ema_decay=0.996)
    model.to(torch.bfloat16)
    with torch.no_grad():
        for online in model.online_encoder.parameters():
            online.add_(0.01)
    with profile(activities=[ProfilerActivity.CPU],
                 profile_memory=True) as prof:
        model.update_target()
    largest = max(
        (event.cpu_memory_usage for event in prof.events()), default=0)
    assert largest < 12 * 1024 * 1024, (
        f"largest single allocation {largest / 2**20:.1f} MiB")

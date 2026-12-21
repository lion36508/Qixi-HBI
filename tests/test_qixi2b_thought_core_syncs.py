"""Dynamic thought-core forward must not host-sync per stage/tick.

Measured on the old code (CPU profiler, aten::item count, scaled core
stages=6/ticks=8): 33 item syncs for an uncertain input and 8 for an
easy one; at the 2B profile shape (stages=24, ticks=16) 75. The sources
were ``bool(all_halted)`` after every cortical stage,
``bool(all_finished)`` after every thought tick, a
``global_stage_limit.item()`` that always read back the constant stage
count, the tick-budget ``.item()``, and two aten::item reads inside
``F.one_hot`` per bank tick. Each bool()/item() on a device tensor
drains the TPU async queue mid-forward and fragments the XLA graph --
even when nothing halted and the early break saved no compute.

The loops now run their host-known bounds with the existing device-side
halt masks discarding halted samples' work, so the only remaining item
reads are the tick-budget bound and the CPU form of the finite assert
(device-side async on accelerator). Measured after: 2 in both cases
above, 2 at the 24/16 shape. Outputs are unchanged: thought, stages
used, halted flags, thought ticks, certainty, selection, router aux
loss are bit-identical and the spike-fraction mean (fresh for
executed stages, stale from the previous forward for the rest) is
identical up to float summation order; only
``stage_gates`` becomes the static [B, stages] shape it already has in
static-training mode, with an exactly-zero halted tail. The honest
trade-off is compute: an easy input now pays the masked stages/ticks
instead of the syncs.
"""
from __future__ import annotations

import pytest
import torch
from torch.profiler import ProfilerActivity, profile

from src.qixi.ops_3d_lowbit import ternary_bank_states
from src.qixi.thought_core import CorticalThoughtCore


def _core(certainty_target: float, stages: int = 6) -> CorticalThoughtCore:
    torch.manual_seed(0)
    core = CorticalThoughtCore(
        d_model=256, budget=500_000, stages=stages, sparse_banks=4,
        top_k=2, min_cortical_stages=2, min_thought_ticks=1,
        max_thought_ticks=8, certainty_target=certainty_target,
        cortex_shape=(4, 4, 4), cortex_channels=4,
        gradient_checkpointing=False,
    )
    core.eval()
    return core


def _item_syncs(fn) -> int:
    with torch.no_grad():
        with profile(activities=[ProfilerActivity.CPU]) as prof:
            fn()
    return sum(
        event.count for event in prof.key_averages()
        if event.key == "aten::item"
    )


def test_uncertain_forward_has_no_per_stage_or_tick_syncs():
    core = _core(certainty_target=1.0)
    x = torch.randn(2, 2, 256)
    syncs = _item_syncs(
        lambda: core(x, tick_budget=torch.tensor([8.0, 8.0])))
    # Tick-budget bound + CPU finite-assert only; old code: 33.
    assert syncs <= 3


def test_easy_forward_has_no_per_stage_or_tick_syncs():
    core = _core(certainty_target=0.0)
    x = torch.randn(2, 2, 256)
    syncs = _item_syncs(
        lambda: core(x, tick_budget=torch.tensor([8.0, 8.0])))
    # Old code: 8, and it broke out after 2 stages / 1 tick.
    assert syncs <= 3


def test_bank_states_has_no_one_hot_item_syncs():
    core = _core(certainty_target=1.0)
    x = torch.randn(2, 2, 256)
    selected = torch.tensor([[0, 1], [2, 3]])
    syncs = _item_syncs(
        lambda: ternary_bank_states(x, core.bank_weights, selected))
    # Old code: 2 aten::item reads inside F.one_hot.
    assert syncs == 0


def test_easy_input_semantics_and_static_stage_gates():
    core = _core(certainty_target=0.0)
    with torch.no_grad():
        result = core(
            torch.randn(2, 2, 256), tick_budget=torch.tensor([8.0, 8.0]))
    assert result["cortical_stages_used"].tolist() == [2, 2]
    assert result["cortical_halted"].tolist() == [True, True]
    assert result["thought_ticks"].tolist() == [1, 1]
    assert result["halted"].tolist() == [True, True]
    # Static shape (old dynamic code returned [2, 2] here): executed
    # prefix is one, halted tail exactly zero.
    assert result["stage_gates"].shape == (2, 6)
    assert result["stage_gates"][:, :2].eq(1.0).all()
    assert result["stage_gates"][:, 2:].eq(0.0).all()


def test_mixed_tick_budgets_still_honoured_per_sample():
    core = _core(certainty_target=1.0)
    with torch.no_grad():
        result = core(
            torch.randn(2, 2, 256), tick_budget=torch.tensor([1.0, 8.0]))
    assert result["thought_ticks"].tolist() == [1, 8]
    assert result["cortical_stages_used"].tolist() == [6, 6]
    assert result["halted"].tolist() == [False, False]


def test_spike_fraction_keeps_fresh_stale_mean_across_forwards():
    core = _core(certainty_target=0.0)
    # Stale spike fractions left by a hypothetical previous forward.
    stale = [0.11, 0.22, 0.33, 0.44, 0.55, 0.66]
    for stage, value in zip(core.voxel_stages, stale):
        stage.last_spike_fraction = torch.tensor(value)
    with torch.no_grad():
        result = core(
            torch.randn(2, 2, 256), tick_budget=torch.tensor([8.0, 8.0]))
    # Easy input executes 2 stages: fresh mean over those two, stale
    # constants for the four the old break never reached.
    fresh = [
        core.voxel_stages[index].last_spike_fraction.item()
        for index in range(2)
    ]
    expected = (sum(fresh) + sum(stale[2:])) / 6
    assert result["active_spike_fraction"].item() == pytest.approx(expected, abs=1e-7)

    # Second forward, now uncertain: every stage runs, so the mean is
    # over all six fresh values regardless of the previous break.
    core.certainty_target = 1.0
    with torch.no_grad():
        result = core(
            torch.randn(2, 2, 256), tick_budget=torch.tensor([8.0, 8.0]))
    fresh = [
        stage.last_spike_fraction.item() for stage in core.voxel_stages
    ]
    assert result["active_spike_fraction"].item() == pytest.approx(sum(fresh) / 6, abs=1e-7)


def test_dynamic_training_gradients_still_flow():
    core = _core(certainty_target=0.0)
    core.train()
    x = torch.randn(2, 2, 256, requires_grad=True)
    result = core(x, tick_budget=torch.tensor([8.0, 8.0]))
    loss = result["thought"].square().mean() + result["router_aux_loss"]
    loss.backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert core.router.weight.grad is not None
    assert torch.isfinite(core.router.weight.grad).all()
    assert core.bank_weights.grad is not None
    assert torch.isfinite(core.bank_weights.grad).all()

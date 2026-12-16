"""Adaptive cortical thought-tick boundary tests."""
from __future__ import annotations

import torch

from src.qixi.thought_core import CorticalThoughtCore


def test_thought_core_respects_minimum_tick_count():
    core = CorticalThoughtCore(
        d_model=2048,
        budget=9_000_000,
        stages=1,
        sparse_banks=2,
        top_k=1,
        min_thought_ticks=2,
        max_thought_ticks=3,
        certainty_target=0.0,
    )
    with torch.no_grad():
        core.router.weight.zero_()
        core.router.bias.zero_()
    result = core(torch.zeros(1, 1, 2048))
    assert result["cortical_stages_used"].tolist() == [1]
    assert result["thought_ticks"].tolist() == [2]
    assert result["halted"].tolist() == [True]


def test_thought_core_caps_uncertain_samples_at_maximum_ticks():
    core = CorticalThoughtCore(
        d_model=2048,
        budget=9_000_000,
        stages=1,
        sparse_banks=2,
        top_k=1,
        min_thought_ticks=1,
        max_thought_ticks=3,
        certainty_target=1.0,
    )
    with torch.no_grad():
        core.router.weight.zero_()
        core.router.bias.zero_()
    result = core(torch.zeros(1, 1, 2048))
    assert result["cortical_stages_used"].tolist() == [1]
    assert result["thought_ticks"].tolist() == [3]
    assert result["halted"].tolist() == [False]



def test_easy_input_exits_after_minimum_cortical_stages():
    core = CorticalThoughtCore(
        d_model=256, budget=500_000, stages=6,
        sparse_banks=4, top_k=2,
        min_cortical_stages=2,
        min_thought_ticks=1, max_thought_ticks=1,
        certainty_target=0.0,
        cortex_shape=(4, 4, 4), cortex_channels=4,
        gradient_checkpointing=False,
    )
    with torch.no_grad():
        core.router.weight.zero_()
        core.router.bias.zero_()
    result = core(torch.zeros(1, 2, 256))
    assert result["cortical_stages_used"].tolist() == [2]
    assert result["cortical_halted"].tolist() == [True]


def test_uncertain_input_uses_all_cortical_stages():
    core = CorticalThoughtCore(
        d_model=256, budget=500_000, stages=4,
        sparse_banks=4, top_k=2,
        min_cortical_stages=2,
        min_thought_ticks=1, max_thought_ticks=1,
        certainty_target=1.0,
        cortex_shape=(4, 4, 4), cortex_channels=4,
        gradient_checkpointing=False,
    )
    with torch.no_grad():
        core.router.weight.zero_()
        core.router.bias.zero_()
    result = core(torch.zeros(1, 2, 256))
    assert result["cortical_stages_used"].tolist() == [4]
    assert result["cortical_halted"].tolist() == [False]

def test_static_xla_unroll_is_also_stable_during_policy_evaluation():
    core = CorticalThoughtCore(
        d_model=256, budget=500_000, stages=4,
        sparse_banks=4, top_k=2,
        min_cortical_stages=2, min_thought_ticks=1, max_thought_ticks=8,
        certainty_target=1.0,
        cortex_shape=(4, 4, 4), cortex_channels=4,
        gradient_checkpointing=False,
    )
    core.static_training = True
    core.eval()
    result = core(
        torch.zeros(1, 2, 256),
        tick_budget=torch.tensor([4.0]),
    )
    assert result["thought_ticks"].tolist() == [4]
    assert result["cortical_stages_used"].tolist() == [4]

def test_static_xla_mode_keeps_full_soft_gate_trace_at_zero_certainty_target():
    core = CorticalThoughtCore(
        d_model=256, budget=500_000, stages=4,
        sparse_banks=4, top_k=2,
        min_cortical_stages=2,
        min_thought_ticks=1, max_thought_ticks=8,
        certainty_target=0.0,
        cortex_shape=(4, 4, 4), cortex_channels=4,
        gradient_checkpointing=False,
    )
    core.static_training = True
    result = core(
        torch.zeros(1, 2, 256),
        tick_budget=torch.tensor([4.0]),
    )
    assert result["thought_ticks"].tolist() == [4]
    assert result["halted"].tolist() == [False]
    assert result["stage_gates"].shape == (1, 4)
    assert (result["stage_gates"][:, 2:] > 0.0).all()
    assert result["cortical_stages_used"].tolist() == [2]

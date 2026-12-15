"""Adaptive cortical thought-tick boundary tests."""
from __future__ import annotations

import torch

from src.qixi2b.thought_core import CorticalThoughtCore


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
    assert result["thought_ticks"].tolist() == [3]
    assert result["halted"].tolist() == [False]

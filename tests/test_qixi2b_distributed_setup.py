"""Distributed launch policy tests for compact single-GPU and 2B sharded runs."""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from train_stage1 import _wrap_distributed


@pytest.mark.parametrize("budget", [15_000_000, 50_000_000])
def test_compact_profiles_can_use_one_cuda_device_without_fsdp(monkeypatch, budget):
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "1")
    model = torch.nn.Linear(2, 2)
    model.total_parameter_budget = budget

    wrapped = _wrap_distributed(model, torch.device("cuda:0"))
    assert wrapped is model
    assert not torch.distributed.is_initialized()


def test_two_billion_profile_still_requires_multi_device_fsdp(monkeypatch):
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "1")
    model = torch.nn.Linear(2, 2)
    model.total_parameter_budget = 2_000_000_000

    with pytest.raises(RuntimeError, match="2B requires a multi-device FSDP2"):
        _wrap_distributed(model, torch.device("cuda:0"))


def test_cpu_training_remains_blocked_for_single_device(monkeypatch):
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "1")
    model = torch.nn.Linear(2, 2)
    model.total_parameter_budget = 15_000_000

    with pytest.raises(RuntimeError, match="Single-device training"):
        _wrap_distributed(model, torch.device("cpu"))

"""Per-step host-sync batching: one transfer where there were dozens.

Every .cpu() on an accelerator tensor forces a host sync that drains the
async queue. The wake loop used to sync per Fisher tensor (13-32), per
replay tensor per episode (6*B = 48), per log metric (~13) and per
finite-check tensor (7) on every optimizer step. These tests count the
transfers and pin the values so batching cannot change semantics.
"""
from __future__ import annotations

import math

import pytest
import torch
from torch import nn

from src.qixi.sleep_cycle import FisherConsolidator
from train_stage2_xla import (
    _all_finite,
    _policy_gates_and_finite,
    _replay_cpu_copies,
    _step_metrics,
)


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


def test_fisher_observe_one_transfer_and_exact_ema(cpu_transfers):
    torch.manual_seed(7)
    model = nn.Sequential(*[nn.Linear(16, 16, bias=True) for _ in range(4)])
    fisher = FisherConsolidator(model, decay=0.95)
    expected = {}
    for name, parameter in model.named_parameters():
        parameter.grad = torch.randn_like(parameter) * 0.01
        estimate = float(parameter.grad.float().square().mean())
        expected[name] = 0.05 * estimate
    cpu_transfers.clear()
    fisher.observe_gradients(model)
    assert len(cpu_transfers) == 1, cpu_transfers
    for name, value in expected.items():
        assert float(fisher.fisher[name]) == pytest.approx(value, rel=1e-5)
    # Second observation continues the same EMA, still one transfer.
    cpu_transfers.clear()
    fisher.observe_gradients(model)
    assert len(cpu_transfers) == 1
    for name, value in expected.items():
        assert float(fisher.fisher[name]) == pytest.approx(
            0.95 * value + value, rel=1e-5)


def test_fisher_observe_skips_nonfinite_tensor_only(cpu_transfers):
    model = nn.Sequential(nn.Linear(8, 8), nn.Linear(8, 8))
    fisher = FisherConsolidator(model, decay=0.5)
    params = list(model.named_parameters())
    for _, parameter in params:
        parameter.grad = torch.full_like(parameter, 0.1)
    params[0][1].grad[0, 0] = float("nan")
    cpu_transfers.clear()
    fisher.observe_gradients(model)
    assert len(cpu_transfers) == 1
    assert float(fisher.fisher[params[0][0]]) == 0.0  # not poisoned
    assert float(fisher.fisher[params[1][0]]) == pytest.approx(0.005)
    assert all(math.isfinite(float(v)) for v in fisher.fisher.values())


def test_fisher_observe_bf16_gradients_match_float_reference():
    torch.manual_seed(3)
    model = nn.Linear(64, 64, bias=False).to(torch.bfloat16)
    fisher = FisherConsolidator(model, decay=0.0)
    model.weight.grad = (torch.randn(64, 64) * 0.01).to(torch.bfloat16)
    reference = float(model.weight.grad.float().square().mean())
    fisher.observe_gradients(model)
    assert float(fisher.fisher["weight"]) == pytest.approx(reference, rel=1e-4)


def test_all_finite_one_transfer(cpu_transfers):
    tensors = [torch.randn(4), torch.tensor(1.0), torch.randn(2, 3)]
    cpu_transfers.clear()
    assert _all_finite(tensors) is True
    assert len(cpu_transfers) == 1
    tensors[1] = torch.tensor(float("inf"))
    cpu_transfers.clear()
    assert _all_finite(tensors) is False
    assert len(cpu_transfers) == 1
    tensors[1] = torch.tensor(float("nan"))
    assert _all_finite(tensors) is False


def test_policy_gates_and_finite_one_transfer(cpu_transfers):
    policy = {"disgust": torch.tensor([0.25, 0.5, 1.0])}
    probabilities = torch.tensor([[0.5, 0.5], [0.25, 0.75], [1.0, 0.0]])
    cpu_transfers.clear()
    gates, finite = _policy_gates_and_finite(policy, probabilities)
    assert len(cpu_transfers) == 1
    assert gates == pytest.approx([0.75, 0.5, 0.0])
    assert finite is True
    probabilities[1, 0] = float("nan")
    gates, finite = _policy_gates_and_finite(policy, probabilities)
    assert finite is False
    assert gates == pytest.approx([0.75, 0.5, 0.0])


def _fake_outputs(batch=3):
    outputs = {
        "jepa_loss": torch.tensor(0.5),
        "surprise_score": torch.tensor([0.1, 0.2, 0.6])[:batch],
        "thought_ticks": torch.tensor([2.0, 3.0, 4.9])[:batch],
        "active_spike_pct": torch.tensor(12.5),
    }
    for index, name in enumerate((
            "boredom", "learning_progress", "disgust", "safe_eta",
            "coupled_bond", "calibrated_conf", "sys1_gate", "tick_budget")):
        outputs[name] = torch.full((batch,), float(index + 1))
    return outputs


def test_step_metrics_one_transfer_and_values(cpu_transfers):
    cpu_transfers.clear()
    metrics, surprises = _step_metrics(_fake_outputs(), torch.tensor(1.25))
    assert len(cpu_transfers) == 1, cpu_transfers
    assert metrics["loss"] == pytest.approx(1.25)
    assert metrics["jepa_loss"] == pytest.approx(0.5)
    assert metrics["boredom"] == pytest.approx(1.0)
    assert metrics["tick_budget"] == pytest.approx(8.0)
    # int(mean) truncation preserved from the old per-metric logging.
    assert metrics["thought_ticks"] == 3
    assert metrics["active_spike_pct"] == pytest.approx(12.5)
    assert surprises == pytest.approx([0.1, 0.2, 0.6])


def test_replay_cpu_copies_one_transfer_per_tensor(cpu_transfers):
    stacked = {
        "patches": torch.arange(24, dtype=torch.float32).reshape(4, 2, 3),
        "frames": torch.arange(8, dtype=torch.float32).reshape(4, 2),
    }
    cpu_transfers.clear()
    copies = _replay_cpu_copies(stacked)
    assert len(cpu_transfers) == len(stacked), cpu_transfers
    for name, tensor in stacked.items():
        assert len(copies[name]) == 4
        for index in range(4):
            assert copies[name][index].shape == (1, *tensor.shape[1:])
            assert torch.equal(copies[name][index], tensor[index:index + 1])
    # Copies are independent of the stacked source.
    stacked["patches"].fill_(-1.0)
    assert float(copies["patches"][0].abs().sum()) > 0.0

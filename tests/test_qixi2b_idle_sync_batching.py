"""Idle deliberation host-sync batching: loss/penalty in one transfer.

idle_deliberation used to sync device->host four times on the success
path (pre-backward finite guard, re-measured surprise, then loss and
Fisher penalty separately for the report) and twice on the
non-finite-gradients path. Each .cpu() drains the TPU async queue.
The loss and penalty are now read in one stacked transfer before
backward; the finite guard and both report paths reuse those values.
The surprise transfer stays separate: it is re-measured after the
optimizer step. These tests count .cpu() calls (the pattern from
test_qixi2b_host_sync_batching) and pin exact values/semantics.

The stub model is a real nn.Module with real autograd through the real
training_objective; only the brain forward is replaced, so transfer
counts are attributable to idle_deliberation itself (plus, where
noted, Fisher observe / the optimizer's own finite check).
"""
from __future__ import annotations

import math

import pytest
import torch
from torch import nn

from src.qixi.sleep_cycle import (
    FisherConsolidator, ReplayTransition, SurpriseReplayBuffer,
    idle_deliberation,
)
from src.qixi.xla_training import FactoredAdafactor, training_objective

BATCH = 4
APPRAISAL = {key: 0.0 for key in (
    "harm_signal", "prosocial_signal", "success_signal",
    "obstruction_signal")}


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


class _StubBrain(nn.Module):
    """Minimal brain: every objective input derived from one parameter."""

    def __init__(self, dtype=torch.float32, *, nan_grad=False,
                 remeasure_surprise=None):
        super().__init__()
        self.weight = nn.Parameter(
            torch.tensor([0.3, -0.2, 0.1], dtype=dtype))
        self.nan_grad = nan_grad
        self.remeasure_surprise = remeasure_surprise
        self.calls = 0

    def forward(self, patches, frames, actions, *args, **kwargs):
        self.calls += 1
        batch = patches.shape[0]
        w = self.weight
        base = w.square().sum()
        if self.nan_grad:
            # Finite loss, NaN gradient: sqrt at exactly zero.
            jepa = torch.sqrt((w * 0.0).sum()) + base * 0.0
        else:
            jepa = base
        scores = w[:1].expand(batch, 8) + torch.arange(
            8, dtype=w.dtype) * 0.01
        if self.calls > 1 and self.remeasure_surprise is not None:
            surprise = torch.tensor(
                self.remeasure_surprise, dtype=w.dtype)
        else:
            surprise = torch.full((batch,), 0.25, dtype=w.dtype) + base * 0.1
        return {
            "jepa_loss": jepa,
            "action_probabilities": torch.softmax(scores.float(), dim=-1),
            "action_scores": scores,
            "risk_logits": scores,
            "preference": scores,
            "ambiguity_logits": scores,
            "epistemic_logits": scores,
            "calibration_loss": base * 0.5,
            "allostasis_loss": base * 0.25,
            "tom_loss": base * 0.125,
            "router_aux_loss": base * 0.0625,
            "surprise_score": surprise,
            "next_prior_state": base.detach().clone(),
            "affect": torch.zeros(batch, 7),
        }


def _buffer(surprises=None):
    buffer = SurpriseReplayBuffer(capacity=16)
    empty = torch.zeros(1, 2)
    for index in range(BATCH):
        buffer.add(ReplayTransition(
            patches=empty, frames=empty, next_patches=empty,
            next_frames=empty, memory_patches=empty, memory_frames=empty,
            action=index % 8, reward=0.1 * index, reward_baseline=0.0,
            event={}, appraisal=dict(APPRAISAL), partner_delta=0.0,
            actual_ok=0.0,
            # Descending surprise: buffer.top() replays in index order,
            # matching the action/reward order _expected_values uses.
            surprise=4.0 - index if surprises is None else surprises[index]))
    return buffer


def _run(model, optimizer, buffer, fisher=None):
    return idle_deliberation(
        model, optimizer, buffer, batch_size=BATCH, prior_state=None,
        affect_state=torch.zeros(BATCH, 7), fisher=fisher,
        fisher_strength=2.0)


def _expected_values(model, fisher):
    """Replicate idle's forward/objective/penalty to pin exact floats."""
    empty = torch.zeros(BATCH, 2)
    outputs = model(empty, empty, torch.arange(BATCH) % 8)
    objective = training_objective(
        outputs, action_ids=list(range(BATCH)),
        rewards=[0.1 * i for i in range(BATCH)],
        reward_baselines=[0.0] * BATCH, events=[{}] * BATCH,
        probabilities=outputs["action_probabilities"])
    penalty = (fisher.penalty(model, strength=2.0) if fisher is not None
               else torch.zeros(()))
    return (float((objective["loss"] + penalty).detach()),
            float(penalty.detach()))


def _fisher_with_importance(model):
    fisher = FisherConsolidator(model, decay=0.0)
    for name in fisher.fisher:
        fisher.fisher[name] = torch.tensor(0.37)
    with torch.no_grad():
        model.weight.add_(0.05)  # move off the anchor: penalty > 0
    return fisher


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64,
                                   torch.bfloat16])
@pytest.mark.parametrize("with_fisher", [False, True])
def test_idle_success_two_syncs_exact_values(cpu_transfers, dtype,
                                             with_fisher):
    model = _StubBrain(dtype)
    fisher = _fisher_with_importance(model) if with_fisher else None
    expected_loss, expected_penalty = _expected_values(model, fisher)
    model.calls = 0
    buffer = _buffer()
    # lr=0: weights (and the re-measured surprise) stay put, so the
    # reported floats must equal the replicated ones bit for bit,
    # whatever dtype promotion the stacked transfer performs.
    optimizer = torch.optim.SGD(model.parameters(), lr=0.0)
    cpu_transfers.clear()
    result = _run(model, optimizer, buffer, fisher)
    assert result["ran"] is True
    assert result["loss"] == expected_loss
    assert result["fisher_penalty"] == expected_penalty
    assert result["buffered"] == BATCH
    if with_fisher:
        assert result["fisher_penalty"] > 0.0
    else:
        assert result["fisher_penalty"] == 0.0
    # Surprise writeback: every stored value re-measured finite.
    assert all(math.isfinite(item.surprise) for item in buffer.top(BATCH))
    assert result["surprise_after"] == pytest.approx(
        sum(item.surprise for item in buffer.top(BATCH)) / BATCH)
    # Idle's own: stacked loss/penalty + re-measured surprise = 2.
    # Fisher observe adds its one already-batched transfer.
    assert len(cpu_transfers) == 2 + (1 if with_fisher else 0), cpu_transfers


def test_idle_nonfinite_loss_one_sync_no_update(cpu_transfers):
    model = _StubBrain()
    with torch.no_grad():
        model.weight[0] = float("nan")
    before = model.weight.detach().clone()
    buffer = _buffer()
    surprises_before = [item.surprise for item in buffer.top(BATCH)]
    model.eval()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    cpu_transfers.clear()
    result = _run(model, optimizer, buffer)
    assert len(cpu_transfers) == 1, cpu_transfers
    assert result == {"ran": False, "reason": "non_finite_loss",
                      "buffered": BATCH}
    assert torch.equal(torch.nan_to_num(model.weight.detach()),
                       torch.nan_to_num(before))
    assert [item.surprise for item in buffer.top(BATCH)] == surprises_before
    assert model.training is False  # finally-restore preserved


def test_idle_nonfinite_gradients_one_idle_sync(cpu_transfers):
    model = _StubBrain(nan_grad=True)
    expected_loss, _ = _expected_values(model, None)
    model.calls = 0
    buffer = _buffer()
    optimizer = FactoredAdafactor(model.parameters(), lr=0.01)
    cpu_transfers.clear()
    result = _run(model, optimizer, buffer)
    assert result["ran"] is False
    assert result["reason"] == "non_finite_gradients"
    assert result["loss"] == expected_loss
    assert result["buffered"] == BATCH
    # Idle's own transfer is 1 (stacked loss/penalty, reused for the
    # report); FactoredAdafactor's own finite check adds 1. Old code
    # synced 3 times here (guard + optimizer + separate loss read).
    assert len(cpu_transfers) == 2, cpu_transfers


def test_idle_surprise_writeback_finite_only(cpu_transfers):
    # Remeasured surprise: one NaN (kept old value), rest written back.
    model = _StubBrain(remeasure_surprise=[float("nan"), 0.11, 0.22, 0.33])
    buffer = _buffer(surprises=[4.0, 3.0, 2.0, 1.0])
    optimizer = torch.optim.SGD(model.parameters(), lr=0.0)
    cpu_transfers.clear()
    result = _run(model, optimizer, buffer)
    assert result["ran"] is True
    stored = sorted(item.surprise for item in buffer.top(BATCH))
    assert stored == pytest.approx([0.11, 0.22, 0.33, 4.0])
    assert result["surprise_before"] == pytest.approx(2.5)
    assert result["surprise_after"] == pytest.approx(
        (4.0 + 0.11 + 0.22 + 0.33) / BATCH)
    assert len(cpu_transfers) == 2, cpu_transfers

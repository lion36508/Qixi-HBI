"""Idle-replay inputs: one transfer per tensor, not per item/signal.

Measured on the old idle_deliberation (meta device standing in for
the accelerator, batch 8): 58 host->device creations/transfers per
call -- the six replay tensor fields each moved every item
separately before the on-device cat (6 x 8 ``aten._to_copy``), the
four appraisal signals were ``torch.tensor(..., device=device)``
creations, and forward() rebuilt action / partner_delta / actual_ok
on both the training and re-measure passes (3 x 2 ``aten.lift_fresh``;
10 lift_fresh in total). Replay transitions are host tensors, so
``_idle_input_tensors`` cat's each field on host and transfers it
once, stacks the six float signals into one transferred tensor, and
transfers the long actions once: exactly 8 transfers at any batch
size, built once and reused by both forwards, bit-identical
values/dtypes/shapes.
"""
from __future__ import annotations

import collections

import pytest
import torch
from torch import nn
from torch.utils._python_dispatch import TorchDispatchMode

from src.qixi.sleep_cycle import (
    ReplayTransition, SurpriseReplayBuffer, idle_deliberation,
)

CPU = torch.device("cpu")
META = torch.device("meta")
FIELDS = ("patches", "frames", "next_patches", "next_frames",
          "memory_patches", "memory_frames")
APPRAISAL_KEYS = ("harm_signal", "prosocial_signal", "success_signal",
                  "obstruction_signal")
SIGNAL_KEYS = APPRAISAL_KEYS + ("partner_delta", "actual_ok")


def _items(batch: int):
    """Transitions with distinct values/shapes/dtypes per field/signal."""
    items = []
    for i in range(batch):
        items.append(ReplayTransition(
            patches=torch.tensor([[i, i + 10, i + 20]], dtype=torch.int64),
            frames=torch.tensor([[0.25 * i, -0.5 * i]]),
            next_patches=torch.tensor([[i + 30, i + 40, i + 50]],
                                      dtype=torch.int32),
            next_frames=torch.tensor([[1.0 + i, 2.0 - i]],
                                     dtype=torch.float64),
            memory_patches=torch.arange(i, i + 4).reshape(1, 4),
            memory_frames=torch.full((1, 5), 0.125 * i,
                                     dtype=torch.bfloat16),
            action=(3 * i + 1) % 8, reward=0.1 * i, reward_baseline=0.0,
            event={},
            appraisal={
                "harm_signal": 0.125 * i,
                "prosocial_signal": 1.0 - 0.0625 * i,
                "success_signal": float(i % 2),
                "obstruction_signal": 0.5 if i % 3 == 0 else 0.0,
            },
            partner_delta=-0.375 + 0.03125 * i,
            actual_ok=float((i + 1) % 2),
            surprise=float(batch - i),
        ))
    return items


def _old_idle_inputs(items, device):
    """The pre-fix construction, verbatim, as value/count oracle.

    Includes both forward() calls' action/partner_delta/actual_ok
    creations, as the old idle_deliberation paid them.
    """
    from src.qixi.xla_training import stack_static

    batch = {
        field: stack_static(
            [getattr(item, field).to(device) for item in items], len(items))
        for field in FIELDS
    }
    signals = {
        key: torch.tensor([float(item.appraisal[key]) for item in items],
                          device=device)
        for key in APPRAISAL_KEYS
    }
    actions = None
    for _ in range(2):
        actions = torch.tensor([item.action for item in items],
                               device=device)
        signals["partner_delta"] = torch.tensor(
            [item.partner_delta for item in items], device=device)
        signals["actual_ok"] = torch.tensor(
            [item.actual_ok for item in items], device=device)
    return batch, actions, signals


class _TransferCounter(TorchDispatchMode):
    """Host->device creations/transfers landing on the meta device."""

    def __init__(self):
        self.counts: collections.Counter = collections.Counter()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        if isinstance(out, torch.Tensor) and out.device.type == "meta":
            self.counts[str(func)] += 1
        return out

    @property
    def transfers(self) -> int:
        return (self.counts["aten._to_copy.default"]
                + self.counts["aten.lift_fresh.default"])


def test_values_bit_identical_to_old_construction():
    from src.qixi.sleep_cycle import _idle_input_tensors

    for batch_size in (1, 8):
        items = _items(batch_size)
        batch, actions, signals = _idle_input_tensors(
            items, batch_size, CPU)
        expected_batch, expected_actions, expected_signals = \
            _old_idle_inputs(items, CPU)
        assert set(batch) == set(FIELDS)
        for field, expected in expected_batch.items():
            assert batch[field].dtype == expected.dtype, field
            assert batch[field].shape == expected.shape, field
            assert torch.equal(batch[field], expected), field
        assert actions.dtype == torch.long
        assert actions.shape == (batch_size,)
        assert torch.equal(actions, expected_actions)
        assert set(signals) == set(SIGNAL_KEYS)
        for key, expected in expected_signals.items():
            assert signals[key].dtype == torch.float32, key
            assert signals[key].shape == (batch_size,), key
            assert signals[key].is_contiguous(), key
            assert torch.equal(signals[key], expected), key
        # All six signals are row views of the one transferred tensor.
        ordered = [signals[key] for key in SIGNAL_KEYS]
        base = ordered[0].data_ptr()
        assert [row.data_ptr() - base for row in ordered] == [
            row * batch_size * 4 for row in range(6)]


def test_exactly_eight_transfers_regardless_of_batch_size():
    from src.qixi.sleep_cycle import _idle_input_tensors

    for batch_size in (1, 8):
        counter = _TransferCounter()
        with counter:
            batch, actions, signals = _idle_input_tensors(
                _items(batch_size), batch_size, META)
        assert all(t.device.type == "meta" for t in batch.values())
        assert actions.device.type == "meta"
        assert all(t.device.type == "meta" for t in signals.values())
        # Six replay fields + one stacked float tensor + long actions.
        assert counter.transfers == 8, counter.counts
        assert counter.counts["aten._to_copy.default"] == 8
        assert counter.counts["aten.lift_fresh.default"] == 0


def test_old_construction_paid_58_at_batch_8():
    # The defect being removed, under the same counter.
    for batch_size, expected in ((1, 16), (8, 58)):
        counter = _TransferCounter()
        with counter:
            _old_idle_inputs(_items(batch_size), META)
        assert counter.transfers == expected, counter.counts
        assert counter.counts["aten.lift_fresh.default"] == 10
        assert counter.counts["aten._to_copy.default"] == 6 * batch_size


def test_validation_errors_preserved():
    from src.qixi.sleep_cycle import _idle_input_tensors

    items = _items(4)
    with pytest.raises(ValueError, match="static batch requires exactly 8"):
        _idle_input_tensors(items, 8, CPU)
    mismatched = _items(4)
    mismatched[2].frames = torch.zeros(1, 3)
    with pytest.raises(ValueError, match=r"share one \[1,\.\.\.\] shape"):
        _idle_input_tensors(mismatched, 4, CPU)
    not_single = _items(4)
    for item in not_single:
        item.patches = torch.zeros(2, 3, dtype=torch.int64)
    with pytest.raises(ValueError, match=r"share one \[1,\.\.\.\] shape"):
        _idle_input_tensors(not_single, 4, CPU)
    # Old code read the four appraisal keys by name: a missing key is
    # a KeyError, an extra key is ignored (not silently permuted).
    missing = _items(4)
    del missing[1].appraisal["harm_signal"]
    with pytest.raises(KeyError, match="harm_signal"):
        _idle_input_tensors(missing, 4, CPU)
    extra = _items(4)
    for item in extra:
        item.appraisal["surprise_signal"] = 9.0
    _, _, signals = _idle_input_tensors(extra, 4, CPU)
    _, _, expected = _old_idle_inputs(extra, CPU)
    for key in SIGNAL_KEYS:
        assert torch.equal(signals[key], expected[key]), key


class _CapturingBrain(nn.Module):
    """Stub brain recording the exact input tensors of each forward."""

    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor([0.3, -0.2, 0.1]))
        self.seen = []

    def forward(self, patches, frames, actions, next_patches, next_frames,
                **kwargs):
        self.seen.append({
            "patches": patches, "frames": frames, "actions": actions,
            "next_patches": next_patches, "next_frames": next_frames,
            "memory_patches": kwargs["external_memory_byte_patches"],
            "memory_frames": kwargs["external_memory_frames"],
            **{key: kwargs[key] for key in SIGNAL_KEYS},
        })
        batch = patches.shape[0]
        base = self.weight.square().sum()
        scores = self.weight[:1].expand(batch, 8) + torch.arange(8) * 0.01
        return {
            "jepa_loss": base,
            "action_probabilities": torch.softmax(scores.float(), dim=-1),
            "action_scores": scores, "risk_logits": scores,
            "preference": scores, "ambiguity_logits": scores,
            "epistemic_logits": scores,
            "calibration_loss": base * 0.5, "allostasis_loss": base * 0.25,
            "tom_loss": base * 0.125, "router_aux_loss": base * 0.0625,
            "surprise_score": torch.full((batch,), 0.25) + base * 0.1,
            "next_prior_state": base.detach().clone(),
            "affect": torch.zeros(batch, 7),
        }


def _run_idle():
    items = _items(4)
    buffer = SurpriseReplayBuffer(capacity=16)
    for item in items:  # descending surprise: replayed in index order
        buffer.add(item)
    model = _CapturingBrain()
    result = idle_deliberation(
        model, torch.optim.SGD(model.parameters(), lr=0.0), buffer,
        batch_size=4, prior_state=None, affect_state=torch.zeros(4, 7))
    assert result["ran"] is True
    assert len(model.seen) == 2  # training forward + re-measure
    return items, model


def test_idle_forwards_receive_old_construction_values():
    # Semantics: passes on old and new code alike.
    items, model = _run_idle()
    expected_batch, expected_actions, expected_signals = \
        _old_idle_inputs(items, CPU)
    for seen in model.seen:
        for field in FIELDS:
            assert seen[field].dtype == expected_batch[field].dtype, field
            assert torch.equal(seen[field], expected_batch[field]), field
        assert torch.equal(seen["actions"], expected_actions)
        for key in SIGNAL_KEYS:
            assert seen[key].dtype == torch.float32, key
            assert torch.equal(seen[key], expected_signals[key]), key


def test_idle_inputs_built_once_reused_by_both_forwards():
    # The old forward() rebuilt actions/partner_delta/actual_ok per
    # pass, so identity across the two forwards fails there.
    _, model = _run_idle()
    first, second = model.seen
    for key in FIELDS + ("actions",) + SIGNAL_KEYS:
        assert first[key] is second[key], key

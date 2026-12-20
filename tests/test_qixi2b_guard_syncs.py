"""Finite-validation guards must not host-sync every training step.

Earlier sync audits (PR #7/#20) counted .cpu()/.item() calls, but the
wake forward also carried seven implicit syncs with no transfer call in
the source: ``bool(torch.isfinite(signal).all())`` on device tensors
(partner_delta, actual_ok, the four appraisal signals, tick_budget).
Each bool() drains the TPU async queue mid-forward. training_objective
added two more per step -- bool(isfinite(advantage).all()) and
actions.tolist() -- reading back values that arrived from the host.

Measured on the old code with the probe below: 7 guard bool-syncs per
forward + 1 bool-sync + 1 tolist sync per objective = 9 per wake step
(16 per idle step, which forwards twice). The guards now use a
device-side assert (torch._assert_async) and the objective validates
host sequences on the host. CPU semantics are unchanged: a non-finite
external signal still raises ValueError with the same message.
"""
from __future__ import annotations

import pytest
import torch

from src.qixi.ops_3d_lowbit import assert_finite_no_sync
from src.qixi.xla_training import training_objective
from tests.test_qixi2b_phase_c import scaled_model

BATCH = 4


class _BoolProbe(torch.Tensor):
    """Tensor subclass recording every bool() evaluation (a host sync
    when the tensor lives on an accelerator)."""

    events: list = []

    @staticmethod
    def __new__(cls, data):
        return torch.Tensor._make_subclass(cls, data, require_grad=False)

    @classmethod
    def __torch_function__(cls, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}

        def unwrap(value):
            return (value.as_subclass(torch.Tensor)
                    if isinstance(value, _BoolProbe) else value)

        out = func(*[unwrap(arg) for arg in args],
                   **{key: unwrap(value) for key, value in kwargs.items()})
        return _BoolProbe(out) if isinstance(out, torch.Tensor) else out

    def __bool__(self):
        _BoolProbe.events.append(tuple(self.shape))
        return bool(self.as_subclass(torch.Tensor))


@pytest.fixture
def guard_syncs(monkeypatch):
    """Count bool() evaluations of isfinite results and .tolist() calls."""
    _BoolProbe.events = []
    tolist_calls = []
    original_isfinite = torch.isfinite
    original_tolist = torch.Tensor.tolist

    def probing_isfinite(value):
        return _BoolProbe(original_isfinite(value))

    def counting_tolist(self, *args, **kwargs):
        tolist_calls.append(tuple(self.shape))
        return original_tolist(self, *args, **kwargs)

    monkeypatch.setattr(torch, "isfinite", probing_isfinite)
    monkeypatch.setattr(torch.Tensor, "tolist", counting_tolist)
    return _BoolProbe.events, tolist_calls


def _forward(model):
    patches = torch.randint(0, 256, (BATCH, 8, 4))
    frames = torch.rand(BATCH, 8, 6)
    signal = lambda value: torch.full((BATCH,), value)  # noqa: E731
    return model(
        patches, frames, torch.zeros(BATCH, dtype=torch.long),
        patches, frames, partner_delta=signal(0.1), actual_ok=signal(1.0),
        harm_signal=signal(0.0), prosocial_signal=signal(0.0),
        success_signal=signal(1.0), obstruction_signal=signal(0.0))


def test_wake_forward_and_objective_have_no_guard_syncs(guard_syncs):
    bool_syncs, tolist_calls = guard_syncs
    model = scaled_model()
    outputs = _forward(model)
    assert bool_syncs == [], f"forward guard syncs: {bool_syncs}"
    objective = training_objective(
        outputs, action_ids=[0] * BATCH, rewards=[0.5] * BATCH,
        reward_baselines=[0.0] * BATCH, events=[{}] * BATCH,
        probabilities=outputs["action_probabilities"])
    assert bool_syncs == [], f"objective guard syncs: {bool_syncs}"
    assert tolist_calls == [], f"objective tolist syncs: {tolist_calls}"
    assert torch.isfinite(objective["loss"])


def test_assert_finite_no_sync_cpu_semantics():
    assert_finite_no_sync(torch.tensor([1.0, -2.0]), "must be finite")
    for bad in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="must be finite"):
            assert_finite_no_sync(torch.tensor([bad]), "must be finite")


def test_nonfinite_external_signals_still_raise_value_error():
    model = scaled_model()
    patches = torch.randint(0, 256, (BATCH, 8, 4))
    frames = torch.rand(BATCH, 8, 6)
    nan_signal = torch.full((BATCH,), float("nan"))
    with pytest.raises(ValueError, match="finite"):
        model(patches, frames, torch.zeros(BATCH, dtype=torch.long),
              patches, frames, partner_delta=nan_signal)
    with pytest.raises(ValueError, match="harm_signal must be finite"):
        model(patches, frames, torch.zeros(BATCH, dtype=torch.long),
              patches, frames, harm_signal=nan_signal)


def test_objective_host_validation_semantics():
    model = scaled_model()
    outputs = _forward(model)
    probabilities = outputs["action_probabilities"]
    base = dict(action_ids=[0] * BATCH, rewards=[0.5] * BATCH,
                reward_baselines=[0.0] * BATCH, events=[{}] * BATCH,
                probabilities=probabilities)
    with pytest.raises(ValueError, match="rewards/baselines"):
        training_objective(outputs, **{**base,
                                        "rewards": [float("inf")] * BATCH})
    with pytest.raises(ValueError, match="rewards/baselines"):
        training_objective(outputs, **{**base, "rewards": [0.5]})
    with pytest.raises(ValueError, match="action_ids"):
        training_objective(outputs, **{**base, "action_ids": [0]})
    # Generator rewards are consumed once, not twice.
    objective = training_objective(
        outputs, **{**base, "rewards": iter([0.5] * BATCH)})
    assert torch.isfinite(objective["loss"])

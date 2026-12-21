"""Runtime inference step host-sync batching: one stacked transfer.

QixiAgentRuntime.step() used to sync device->host ~41 times per step
(measured with the full-output stub below on the old code: 24 .cpu()
+ 9 .item() + 4 bool(isfinite) + 5 plain bool() guards in the shield /
probability checks). Each sync drains the TPU async queue. PR #7/#20
batched training/idle and PR #21 removed wake/idle guard syncs; the
inference runtime was left.

Now every host-needed value (probabilities, the seven vectors, affect,
scalars, ticks, halted flag, argmax id, first-element drives) rides
one stacked float64 transfer, and the guards are device-side asserts
(assert_finite_no_sync pattern). The stochastic path keeps one extra
.item(): sampling must stay after deliberation so the RNG does not
advance when deliberation engages.
"""
from __future__ import annotations

import pytest
import torch

from src.qixi.runtime import (
    ACTION_NAMES, QixiAgentRuntime, apply_verified_memory_shield,
)

PROBS = [0.01, 0.01, 0.01, 0.01, 0.01, 0.70, 0.05, 0.20]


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
def syncs(monkeypatch):
    """Count .cpu()/.item()/.tolist() calls and bool(isfinite) syncs."""
    counts = {"cpu": [], "item": [], "tolist": []}
    _BoolProbe.events = []
    originals = {name: getattr(torch.Tensor, name) for name in counts}
    original_isfinite = torch.isfinite

    def make_counter(name):
        def counting(self, *args, **kwargs):
            counts[name].append(tuple(self.shape))
            return originals[name](self, *args, **kwargs)
        return counting

    for name in counts:
        monkeypatch.setattr(torch.Tensor, name, make_counter(name))
    monkeypatch.setattr(
        torch, "isfinite", lambda value: _BoolProbe(original_isfinite(value))
    )
    counts["bool"] = _BoolProbe.events
    return counts


class FullStub(torch.nn.Module):
    """Every optional runtime output present, distinct known values."""

    d_model = 64

    def __init__(self, *, probabilities=None, certainty=0.7,
                 critic_uncertainty=0.3, affect_value=0.1, optional=True):
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(()))
        self.permanent_store = None
        self.probabilities = probabilities or PROBS
        self.certainty = certainty
        self.critic_uncertainty = critic_uncertainty
        self.affect_value = affect_value
        self.optional = optional

    def forward(self, byte_patches, frames, action_ids, **kwargs):
        device = byte_patches.device
        probs = torch.tensor([self.probabilities], device=device)
        vec = lambda value: torch.full_like(probs, value)  # noqa: E731
        scal = lambda value: torch.tensor([value], device=device)  # noqa: E731
        outputs = {
            "action_probabilities": probs,
            "action_scores": probs.log(),
            "expected_free_energy": -probs.log(),
            "preference": vec(0.1),
            "risk": vec(0.2),
            "ambiguity": vec(0.3),
            "epistemic_value": vec(0.4),
            "thought_ticks": torch.tensor([3], device=device),
            "certainty": scal(self.certainty),
            "critic_uncertainty": scal(self.critic_uncertainty),
            "affect": torch.full((1, 7), self.affect_value, device=device),
            "repair_drive": scal(0.15),
        }
        if self.optional:
            outputs.update({
                "rollout_candidate_efe": vec(0.5),
                "cortical_stages_used": torch.tensor([2], device=device),
                "cortical_halted": torch.tensor([True], device=device),
                "total_drive": scal(0.21),
                "boredom": scal(0.22),
                "curiosity_gain": scal(0.23),
                "disgust": scal(0.24),
                "safe_eta": scal(0.25),
                "coupled_bond": scal(0.26),
                "calibrated_conf": scal(0.27),
                "sys1_gate": scal(0.28),
                "tick_budget": scal(0.29),
            })
        return outputs


def observation():
    return {
        "position": {"x": 1, "y": 2},
        "objects": [{"id": "object-a", "distance": 1, "features": {}}],
        "energy": 0.8,
        "partner": {"trust": 0.4},
        "step": 5,
        "episode_id": "episode-a",
        "goal": "inspect_unknown_object_before_interacting",
        "rule_revision": 0,
        "last_event": {},
    }


def harmful_rule(action):
    return {
        "kind": "rule",
        "content": {
            "conditions": {"scope": "global"},
            "effects": {"outcome": "harmful", "forbid_action": action},
        },
        "confidence": 0.95,
        "coordinates": [0.0, 0.9, -0.8],
        "distance": 0.1,
        "verified": True,
    }


class StubStore:
    def __init__(self, records):
        self.records = records

    def query_3d_neighborhood(self, center, *, radius, top_k, kind=None):
        return [r for r in self.records if r["kind"] == kind][:top_k]


def test_step_is_one_stacked_transfer_with_exact_values(syncs):
    runtime = QixiAgentRuntime(FullStub())
    result = runtime.step(observation())

    assert len(syncs["cpu"]) == 1, syncs
    assert syncs["item"] == []
    assert len(syncs["tolist"]) == 1
    assert syncs["bool"] == []

    assert result["action"] == "TEST"
    assert result["action_id"] == ACTION_NAMES.index("TEST")
    assert result["action_probabilities"] == pytest.approx(PROBS)
    assert result["preference"] == pytest.approx([0.1] * 8)
    assert result["risk"] == pytest.approx([0.2] * 8)
    assert result["rollout_candidate_efe"] == pytest.approx([0.5] * 8)
    assert result["affect"] == pytest.approx([0.1] * 7)
    assert result["thought_ticks"] == 3
    assert isinstance(result["thought_ticks"], int)
    assert result["cortical_stages_used"] == 2
    assert result["cortical_halted"] is True
    assert result["certainty"] == pytest.approx(0.7)
    assert result["critic_uncertainty"] == pytest.approx(0.3)
    assert result["repair_drive"] == pytest.approx(0.15)
    assert result["total_drive"] == pytest.approx(0.21)
    assert result["tick_budget"] == pytest.approx(0.29)
    assert result["matched_harmful_rules"] == 0
    assert torch.allclose(
        runtime.affect_state, torch.full((1, 7), 0.1)
    )


def test_step_without_optional_outputs_returns_none(syncs):
    runtime = QixiAgentRuntime(FullStub(optional=False))
    result = runtime.step(observation())

    assert len(syncs["cpu"]) == 1, syncs
    assert syncs["item"] == [] and syncs["bool"] == []
    assert result["rollout_candidate_efe"] is None
    assert result["cortical_stages_used"] is None
    assert result["cortical_halted"] is None
    assert result["total_drive"] is None
    assert result["action"] == "TEST"


def test_deliberation_engaged_still_one_transfer(syncs):
    # Low certainty engages the deliberator; it now reads host lists
    # sliced from the same stacked transfer.
    runtime = QixiAgentRuntime(FullStub(certainty=0.2))
    result = runtime.step(observation())

    assert len(syncs["cpu"]) == 1, syncs
    assert syncs["item"] == [] and syncs["bool"] == []
    assert result["deliberation"]["engaged"] is True
    assert result["action_id"] == result["deliberation"]["selected_id"]
    assert result["action"] == ACTION_NAMES[result["action_id"]]


def test_stochastic_path_pays_one_sampling_sync(syncs):
    torch.manual_seed(0)
    runtime = QixiAgentRuntime(FullStub(), deterministic=False)
    result = runtime.step(observation())

    assert len(syncs["cpu"]) == 1, syncs
    assert len(syncs["item"]) == 1  # multinomial result only
    assert syncs["bool"] == []
    assert result["action"] == ACTION_NAMES[result["action_id"]]


def test_shield_rule_masking_without_per_rule_syncs(syncs):
    store = StubStore([harmful_rule("TEST"), harmful_rule("TEST")])
    runtime = QixiAgentRuntime(FullStub(), memory_store=store)
    result = runtime.step(observation())

    assert len(syncs["cpu"]) == 1, syncs
    assert syncs["item"] == [] and syncs["bool"] == []
    # Duplicate rule for the same action counts once, as before.
    assert result["matched_harmful_rules"] == 1
    assert result["action_probabilities"][ACTION_NAMES.index("TEST")] == 0.0
    assert sum(result["action_probabilities"]) == pytest.approx(1.0)
    assert result["action"] == "REST"


def test_shield_rest_fallback_and_all_blocked():
    probs = torch.tensor([PROBS])
    observation_view = {"objects": [], "position": {}, "episode_id": "e",
                        "rule_revision": 0}
    # Every non-REST action forbidden: masked mass is REST's own 0.20.
    rules = [harmful_rule(name) for name in ACTION_NAMES if name != "REST"]
    masked, matched = apply_verified_memory_shield(
        probs, rules, observation_view
    )
    assert matched == len(rules)
    assert masked[0, ACTION_NAMES.index("REST")] == pytest.approx(1.0)

    # REST itself has zero probability and everything else is forbidden:
    # zero masked mass falls back to REST exactly.
    restless = [0.125] * 8
    restless[ACTION_NAMES.index("REST")] = 0.0
    masked, _ = apply_verified_memory_shield(
        torch.tensor([restless]), rules, observation_view
    )
    assert masked[0, ACTION_NAMES.index("REST")] == pytest.approx(1.0)
    assert masked.sum() == pytest.approx(1.0)

    # REST forbidden too: hard failure, same type and message as before.
    with pytest.raises(RuntimeError, match="block every action"):
        apply_verified_memory_shield(
            torch.tensor([restless]),
            rules + [harmful_rule("REST")],
            observation_view,
        )


def test_guards_keep_cpu_error_semantics():
    observation_view = {"objects": [], "position": {}, "episode_id": "e",
                        "rule_revision": 0}
    with pytest.raises(ValueError, match="finite and non-negative"):
        apply_verified_memory_shield(
            torch.tensor([[float("nan")] + [0.1] * 7]), [], observation_view
        )
    with pytest.raises(ValueError, match="positive value"):
        apply_verified_memory_shield(
            torch.zeros(1, 8), [], observation_view
        )

    nan_probs = [float("nan")] + PROBS[1:]
    with pytest.raises(ValueError, match="positive mass"):
        QixiAgentRuntime(FullStub(probabilities=nan_probs)).step(observation())
    with pytest.raises(ValueError, match="positive mass"):
        QixiAgentRuntime(
            FullStub(probabilities=[0.0] * 8)
        ).step(observation())
    with pytest.raises(ValueError, match="finite \\[1,7\\]"):
        QixiAgentRuntime(
            FullStub(affect_value=float("inf"))
        ).step(observation())

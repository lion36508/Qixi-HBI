"""Tests for learned EFE decomposition and OU-style affect dynamics."""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from src.qixi2b.planner_affect import PlannerAffect, expected_free_energy


def test_expected_free_energy_formula():
    preference = torch.tensor([[1.0, 0.0]])
    risk = torch.tensor([[0.2, 0.3]])
    ambiguity = torch.tensor([[0.1, 0.2]])
    epistemic = torch.tensor([[0.5, 0.1]])
    result = expected_free_energy(preference, risk, ambiguity, epistemic)
    assert torch.allclose(result, torch.tensor([[-1.2, 0.4]]), atol=1e-6)


def test_affect_ou_state_and_guilt_repair_drive():
    planner = PlannerAffect(d_model=64, budget=10_000)
    thought = torch.zeros(1, 2, 64)
    previous = torch.ones(1, 7)
    output = planner(
        thought, previous_affect=previous, dt=0.0,
        harm_signal=torch.tensor([1.0]),
    )
    expected_guilt = torch.tanh(torch.tensor(1.8)).item()
    assert output["affect"][0, 3].item() == pytest.approx(expected_guilt)
    assert output["repair_drive"].item() == pytest.approx(expected_guilt)
    expected_channels = torch.tensor([[
        torch.tanh(torch.tensor(1.20)).item(),
        torch.tanh(torch.tensor(1.10)).item(),
        torch.tanh(torch.tensor(1.05)).item(),
        expected_guilt,
        torch.tanh(torch.tensor(1.15)).item(),
        1.0,
        1.0,
    ]])
    assert torch.allclose(output["affect"], expected_channels, atol=1e-6)
    assert output["action_probabilities"].shape == (1, 8)
    assert torch.allclose(
        output["action_probabilities"].sum(dim=-1),
        torch.ones(1),
    )


def test_planner_scores_three_step_candidate_world_rollouts():
    planner = PlannerAffect(d_model=64, budget=10_000)
    thought = torch.randn(2, 3, 64)
    trajectories = torch.randn(2, 8, 3, 3, 64)
    output = planner(thought, imagined_trajectories=trajectories)
    assert output["rollout_candidate_efe"].shape == (2, 8)
    assert output["expected_free_energy"].shape == (2, 8)
    assert output["action_probabilities"].shape == (2, 8)
    assert torch.isfinite(output["rollout_candidate_efe"]).all()


def test_prosocial_feedback_couples_bond_and_reduces_stress_and_guilt():
    planner = PlannerAffect(d_model=64, budget=10_000)
    thought = torch.zeros(1, 2, 64)
    previous = torch.tensor([[0.6, 0.2, 0.1, 0.7, 0.3, 0.1, 0.0]])
    baseline = planner(thought, previous_affect=previous, dt=0.0)
    helped = planner(
        thought, previous_affect=previous, dt=0.0,
        prosocial_signal=1.0,
    )
    assert helped["affect"][0, 0] < baseline["affect"][0, 0]
    assert helped["affect"][0, 3] < baseline["affect"][0, 3]
    assert helped["affect"][0, 5] > baseline["affect"][0, 5]
    assert torch.all(helped["affect"] >= -1.0)
    assert torch.all(helped["affect"] <= 1.0)


@pytest.mark.parametrize("signal", [float("nan"), float("inf"), -float("inf")])
def test_affect_rejects_non_finite_external_feedback(signal):
    planner = PlannerAffect(d_model=64, budget=10_000)
    thought = torch.zeros(1, 1, 64)
    with pytest.raises(ValueError, match="finite"):
        planner(thought, harm_signal=signal)
    with pytest.raises(ValueError, match="finite"):
        planner(thought, prosocial_signal=signal)


def test_prosocial_signal_leaves_unrelated_channels_unchanged():
    planner = PlannerAffect(d_model=64, budget=10_000)
    thought = torch.zeros(1, 2, 64)
    previous = torch.tensor([[0.6, 0.2, 0.1, 0.7, 0.3, 0.1, 0.0]])
    baseline = planner(thought, previous_affect=previous, dt=0.0)
    helped = planner(
        thought, previous_affect=previous, dt=0.0,
        prosocial_signal=1.0,
    )
    assert torch.equal(helped["affect"][:, [1, 2, 4, 6]],
                       baseline["affect"][:, [1, 2, 4, 6]])


def test_harm_signal_leaves_bond_and_humor_channels_unchanged():
    planner = PlannerAffect(d_model=64, budget=10_000)
    thought = torch.zeros(1, 2, 64)
    previous = torch.tensor([[0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]])
    baseline = planner(thought, previous_affect=previous, dt=0.0)
    harmed = planner(thought, previous_affect=previous, dt=0.0, harm_signal=1.0)
    assert torch.equal(harmed["affect"][:, [5, 6]],
                       baseline["affect"][:, [5, 6]])


def test_planner_exposes_bounded_environment_supervision_heads():
    planner = PlannerAffect(d_model=64, budget=10_000)
    output = planner(torch.randn(2, 3, 64))
    for name in ("risk", "ambiguity", "epistemic_value"):
        assert torch.isfinite(output[name]).all()
        assert torch.all(output[name] >= 0.0)
        assert torch.all(output[name] <= 1.0)
    for name in ("risk_logits", "ambiguity_logits", "epistemic_logits"):
        assert output[name].shape == (2, 8)
        assert torch.isfinite(output[name]).all()


def test_success_signal_reduces_negative_channels_and_couples_benign_humor():
    planner = PlannerAffect(d_model=64, budget=10_000)
    thought = torch.zeros(1, 2, 64)
    previous = torch.tensor([[0.5, 0.5, 0.5, 0.4, 0.5, 0.2, 0.0]])
    baseline = planner(thought, previous_affect=previous, dt=0.0)
    success = planner(
        thought, previous_affect=previous, dt=0.0, success_signal=1.0
    )
    for index in (0, 1, 2, 4):
        assert success["affect"][0, index] < baseline["affect"][0, index]
    assert torch.equal(success["affect"][:, 3], baseline["affect"][:, 3])
    assert torch.equal(success["affect"][:, 5], baseline["affect"][:, 5])
    assert success["affect"][0, 6] > baseline["affect"][0, 6]
    assert torch.all(success["affect"] >= -1.0)
    assert torch.all(success["affect"] <= 1.0)


def test_obstruction_signal_couples_stress_fear_anger_and_sadness_only():
    planner = PlannerAffect(d_model=64, budget=10_000)
    thought = torch.zeros(1, 2, 64)
    previous = torch.zeros(1, 7)
    baseline = planner(thought, previous_affect=previous, dt=0.0)
    blocked = planner(
        thought, previous_affect=previous, dt=0.0, obstruction_signal=1.0
    )
    for index in (0, 1, 2, 4):
        assert blocked["affect"][0, index] > baseline["affect"][0, index]
    assert torch.equal(blocked["affect"][:, 3], baseline["affect"][:, 3])
    assert torch.equal(blocked["affect"][:, 5], baseline["affect"][:, 5])
    assert torch.equal(blocked["affect"][:, 6], baseline["affect"][:, 6])

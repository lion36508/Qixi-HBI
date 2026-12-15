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
    assert torch.equal(output["affect"][:, [0, 1, 2, 4, 5, 6]], torch.ones(1, 6))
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

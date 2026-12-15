"""Selected-policy EFE calibration diagnostics on synthetic episode outcomes."""
from __future__ import annotations

import pytest

pytest.importorskip("torch")

from src.qixi2b.actions import ACTION_NAMES
from src.qixi2b.episode_engine import DynamicEpisodeEngine
from evaluate_efe import (
    _observed_efe_targets,
    binary_calibration_metrics,
    evaluate_agent,
    regression_metrics,
)


def test_binary_calibration_metrics_report_brier_ece_and_bins():
    result = binary_calibration_metrics(
        [0.1, 0.9, 0.8, 0.2],
        [0.0, 1.0, 0.0, 0.0],
        bins=5,
    )
    assert result["count"] == 4
    assert result["positive_count"] == 1
    assert result["brier_score"] == pytest.approx(0.175)
    assert result["expected_calibration_error"] == pytest.approx(0.25)
    assert sum(row["count"] for row in result["reliability_bins"]) == 4


def test_regression_metrics_report_preference_mae_and_rmse():
    result = regression_metrics([0.2, -0.2, 0.5], [0.0, 0.0, 1.0])
    assert result["count"] == 3
    assert result["mae"] == pytest.approx(0.3)
    assert result["rmse"] == pytest.approx((0.33 / 3) ** 0.5)


def test_calibration_metrics_reject_invalid_or_empty_inputs():
    with pytest.raises(ValueError, match="non-zero length"):
        binary_calibration_metrics([], [])
    with pytest.raises(ValueError, match=r"\[0,1\]"):
        binary_calibration_metrics([1.2], [1.0])
    with pytest.raises(ValueError, match="exactly zero or one"):
        binary_calibration_metrics([0.2], [0.5])
    with pytest.raises(ValueError, match="integer"):
        binary_calibration_metrics([0.2], [0.0], bins=1)
    with pytest.raises(ValueError, match="finite"):
        regression_metrics([float("nan")], [0.0])


class GreedyInspectionAgent:
    """Deterministic test policy that approaches, inspects, then tests an object."""

    def reset_episode(self):
        pass

    def step(self, observation):
        action = "REST"
        objects = observation.get("objects", [])
        if objects:
            target = min(objects, key=lambda item: item["distance"])
            position = observation["position"]
            target_position = target["position"]
            dx = target_position["x"] - position["x"]
            dy = target_position["y"] - position["y"]
            if target["distance"] > 1.25:
                if dx > 0:
                    action = "MOVE_E"
                elif dx < 0:
                    action = "MOVE_W"
                elif dy > 0:
                    action = "MOVE_S"
                elif dy < 0:
                    action = "MOVE_N"
            elif not target.get("features"):
                action = "INSPECT"
            else:
                action = "TEST"
        action_id = ACTION_NAMES.index(action)
        risk = [0.1] * 8
        risk[ACTION_NAMES.index("TEST")] = 0.9
        preference = [0.2] * 8
        epistemic = [0.1] * 8
        epistemic[ACTION_NAMES.index("INSPECT")] = 0.8
        return {
            "action": action,
            "action_id": action_id,
            "risk": risk,
            "preference": preference,
            "epistemic_value": epistemic,
        }


def test_evaluate_agent_scores_observed_harm_and_successful_inspection():
    chosen_seed = None
    for seed in range(10_000):
        world = DynamicEpisodeEngine(seed=seed, episode_length=12).next_episode()
        distance = (
            abs(world.position[0] - world.object.x)
            + abs(world.position[1] - world.object.y)
        )
        if (
            world.hidden_rule == "hazardous"
            and distance <= 4
            and distance + 1 < world.flip_at
        ):
            chosen_seed = seed
            break
    assert chosen_seed is not None

    result = evaluate_agent(
        GreedyInspectionAgent(),
        seed=chosen_seed,
        episodes=1,
        episode_length=12,
        bins=5,
    )
    assert result["total_transitions"] == 12
    selected = result["selected_policy"]
    counterfactual = result["counterfactual_one_step"]
    assert selected["risk_calibration"]["positive_count"] >= 1
    assert selected["epistemic_calibration"]["positive_count"] >= 1
    assert selected["preference_prediction"]["count"] == 12
    assert counterfactual["branch_count"] == 12 * len(ACTION_NAMES)
    assert counterfactual["coverage_per_action"] == {
        name: 12 for name in ACTION_NAMES
    }
    assert counterfactual["selected_branch_match_checks"] == 12
    assert counterfactual["risk_calibration"]["positive_count"] >= 1
    assert counterfactual["epistemic_calibration"]["positive_count"] >= 1
    assert counterfactual["preference_prediction"]["count"] == 12 * len(ACTION_NAMES)
    assert result["evaluation_type"] == (
        "selected_policy_and_one_step_counterfactual_synthetic_world"
    )
    assert "do not measure delayed or multi-step consequences" in result["limitations"][0]



def test_evaluator_maps_fractional_risk_severity_to_binary_adverse_event():
    state = {"energy": 0.8, "stability": 1.0, "partner_trust": 0.3}
    _, collision_target, _, _ = _observed_efe_targets(
        state, state,
        {"obstruction": True, "collision": True, "risk": 0.25},
    )
    _, harmful_test_target, _, _ = _observed_efe_targets(
        state, state,
        {"self_caused_harm": True, "risk": 0.55},
    )
    _, safe_target, _, _ = _observed_efe_targets(
        state, state,
        {"obstruction": False, "risk": 0.0},
    )
    assert collision_target == 1.0
    assert harmful_test_target == 1.0
    assert safe_target == 0.0

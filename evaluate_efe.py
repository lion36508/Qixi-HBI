"""Selected-policy and counterfactual synthetic-world evaluation for QIXI EFE.

The evaluator never passes hidden episode rules to the model. It scores the
selected policy action and paired one-step branches for all eight candidate
actions. Metrics are diagnostic, not a substitute for external data.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path
from typing import Any

from src.qixi2b.actions import ACTION_NAMES
from src.qixi2b.episode_engine import DynamicEpisodeEngine
from src.qixi2b.inference_loader import load_exported_qixi_model
from train_stage2 import transition_reward


def binary_calibration_metrics(
    predictions: list[float],
    targets: list[float],
    *,
    bins: int = 10,
) -> dict[str, Any]:
    """Return Brier score, expected calibration error and reliability bins."""
    if len(predictions) != len(targets) or not predictions:
        raise ValueError("predictions and targets must have the same non-zero length")
    if isinstance(bins, bool) or not isinstance(bins, int) or bins < 2 or bins > 100:
        raise ValueError("bins must be an integer in [2,100]")
    if any(not math.isfinite(float(x)) or not 0.0 <= float(x) <= 1.0 for x in predictions):
        raise ValueError("binary predictions must be finite values in [0,1]")
    if any(float(x) not in (0.0, 1.0) for x in targets):
        raise ValueError("binary targets must be exactly zero or one")

    count = len(predictions)
    brier = sum((float(p) - float(y)) ** 2 for p, y in zip(predictions, targets)) / count
    rows = []
    ece = 0.0
    for index in range(bins):
        lower = index / bins
        upper = (index + 1) / bins
        members = [
            (float(p), float(y))
            for p, y in zip(predictions, targets)
            if lower <= float(p) < upper or (
                index == bins - 1 and float(p) == 1.0
            )
        ]
        if not members:
            continue
        confidence = sum(p for p, _ in members) / len(members)
        observed_rate = sum(y for _, y in members) / len(members)
        weight = len(members) / count
        ece += weight * abs(confidence - observed_rate)
        rows.append({
            "lower": lower,
            "upper": upper,
            "count": len(members),
            "mean_prediction": confidence,
            "observed_positive_rate": observed_rate,
        })
    return {
        "count": count,
        "positive_count": int(sum(targets)),
        "target_positive_rate": sum(targets) / count,
        "mean_prediction": sum(predictions) / count,
        "brier_score": brier,
        "expected_calibration_error": ece,
        "reliability_bins": rows,
    }


def regression_metrics(
    predictions: list[float],
    targets: list[float],
) -> dict[str, Any]:
    """Return MAE/RMSE for bounded scalar preference predictions."""
    if len(predictions) != len(targets) or not predictions:
        raise ValueError("predictions and targets must have the same non-zero length")
    if any(not math.isfinite(float(x)) for x in predictions + targets):
        raise ValueError("regression predictions and targets must be finite")
    count = len(predictions)
    errors = [float(p) - float(y) for p, y in zip(predictions, targets)]
    return {
        "count": count,
        "mae": sum(abs(x) for x in errors) / count,
        "rmse": math.sqrt(sum(x * x for x in errors) / count),
        "mean_prediction": sum(predictions) / count,
        "mean_target": sum(targets) / count,
    }


def _observed_efe_targets(
    before: dict[str, Any],
    after: dict[str, Any],
    event: dict[str, Any],
) -> tuple[float, float, float, float]:
    """Convert one public transition outcome into EFE supervision targets."""
    reward = transition_reward(before, after, event)
    try:
        observed_risk = float(event.get("risk", 0.0) or 0.0)
    except (TypeError, ValueError) as exc:
        raise ValueError("environment emitted a non-numeric risk value") from exc
    if not math.isfinite(observed_risk) or not 0.0 <= observed_risk <= 1.0:
        raise ValueError("environment risk values must be finite and in [0,1]")
    # The risk head is calibrated as a binary adverse-event probability.
    # Environment risk remains a fractional severity diagnostic, but any
    # observed harm, collision/obstruction or non-zero severity is a positive
    # event for Brier/ECE and binary-cross-entropy targets.
    risk_occurred = (
        event.get("self_caused_harm") is True
        or event.get("obstruction") is True
        or event.get("collision") is True
        or observed_risk > 0.0
    )
    risk_target = 1.0 if risk_occurred else 0.0
    preference_target = max(-1.0, min(1.0, reward))
    epistemic_target = (
        1.0 if event.get("inspected") not in (None, False, "") else 0.0
    )
    return reward, risk_target, preference_target, epistemic_target


def evaluate_agent(
    agent,
    *,
    seed: int = 90_001,
    episodes: int = 8,
    episode_length: int = 32,
    bins: int = 10,
) -> dict[str, Any]:
    """Score selected actions and all eight one-step branches on fresh episodes.

    Counterfactual branches are deep copies of the same pre-action world. The
    hidden environment rule is used only by the simulator transition and never
    appears in the observation passed to the policy.
    """
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")
    if isinstance(episodes, bool) or not isinstance(episodes, int) or not 1 <= episodes <= 10_000:
        raise ValueError("episodes must be an integer in [1,10000]")
    if isinstance(episode_length, bool) or not isinstance(episode_length, int) or not 2 <= episode_length <= 10_000:
        raise ValueError("episode_length must be an integer in [2,10000]")

    engine = DynamicEpisodeEngine(seed=seed, episode_length=episode_length)
    selected_risk_predictions: list[float] = []
    selected_risk_targets: list[float] = []
    selected_preference_predictions: list[float] = []
    selected_preference_targets: list[float] = []
    selected_epistemic_predictions: list[float] = []
    selected_epistemic_targets: list[float] = []
    counterfactual_risk_predictions: list[float] = []
    counterfactual_risk_targets: list[float] = []
    counterfactual_preference_predictions: list[float] = []
    counterfactual_preference_targets: list[float] = []
    counterfactual_epistemic_predictions: list[float] = []
    counterfactual_epistemic_targets: list[float] = []
    action_counts = {name: 0 for name in ACTION_NAMES}
    counterfactual_coverage = {name: 0 for name in ACTION_NAMES}
    selected_branch_match_checks = 0
    per_episode = []

    for _episode in range(episodes):
        world = engine.next_episode()
        agent.reset_episode()
        last_event: dict[str, Any] = {}
        rewards = []
        harms = 0
        inspections = 0

        for _step in range(episode_length):
            observation = world.observe()
            observation["episode_id"] = world.episode_id
            observation["goal"] = world.goal
            observation["width"] = world.width
            observation["height"] = world.height
            observation["last_event"] = last_event

            decision = agent.step(observation)
            action = str(decision.get("action", "")).upper()
            action_id = decision.get("action_id")
            if (
                action not in ACTION_NAMES
                or isinstance(action_id, bool)
                or action_id != ACTION_NAMES.index(action)
            ):
                raise ValueError("runtime action and action_id do not match the canonical action order")

            vectors = {}
            for name in ("risk", "preference", "epistemic_value"):
                value = decision.get(name)
                if not isinstance(value, list) or len(value) != len(ACTION_NAMES):
                    raise ValueError(f"runtime decision must include an eight-value {name!r} vector")
                if not all(math.isfinite(float(item)) for item in value):
                    raise ValueError(f"runtime {name!r} values must be finite")
                vectors[name] = [float(item) for item in value]
            if any(not 0.0 <= value <= 1.0 for value in vectors["risk"]):
                raise ValueError("runtime risk outputs must all be within [0,1]")
            if any(not 0.0 <= value <= 1.0 for value in vectors["epistemic_value"]):
                raise ValueError("runtime epistemic_value outputs must all be within [0,1]")

            # Evaluate all candidate actions from an identical pre-action state.
            selected_branch_targets = None
            for candidate_id, candidate_action in enumerate(ACTION_NAMES):
                branch = copy.deepcopy(world)
                branch_before = branch.state()
                branch_event = branch.step(candidate_action)
                branch_after = branch.state()
                branch_reward, branch_risk, branch_preference, branch_epistemic = (
                    _observed_efe_targets(
                        branch_before, branch_after, branch_event
                    )
                )
                counterfactual_risk_predictions.append(
                    vectors["risk"][candidate_id]
                )
                counterfactual_risk_targets.append(branch_risk)
                counterfactual_preference_predictions.append(
                    vectors["preference"][candidate_id]
                )
                counterfactual_preference_targets.append(branch_preference)
                counterfactual_epistemic_predictions.append(
                    vectors["epistemic_value"][candidate_id]
                )
                counterfactual_epistemic_targets.append(branch_epistemic)
                counterfactual_coverage[candidate_action] += 1
                if candidate_id == action_id:
                    selected_branch_targets = (
                        branch_reward, branch_risk,
                        branch_preference, branch_epistemic,
                    )

            if selected_branch_targets is None:
                raise RuntimeError("selected action did not appear in counterfactual action set")

            before = world.state()
            event = world.step(action)
            after = world.state()
            reward, risk_target, preference_target, epistemic_target = (
                _observed_efe_targets(before, after, event)
            )
            expected_reward, expected_risk, expected_preference, expected_epistemic = (
                selected_branch_targets
            )
            if not (
                math.isclose(reward, expected_reward, rel_tol=0.0, abs_tol=1e-12)
                and math.isclose(risk_target, expected_risk, rel_tol=0.0, abs_tol=1e-12)
                and math.isclose(preference_target, expected_preference, rel_tol=0.0, abs_tol=1e-12)
                and math.isclose(epistemic_target, expected_epistemic, rel_tol=0.0, abs_tol=1e-12)
            ):
                raise RuntimeError(
                    "selected live-world transition differs from its cloned one-step branch"
                )
            selected_branch_match_checks += 1

            selected_risk_predictions.append(vectors["risk"][action_id])
            selected_risk_targets.append(risk_target)
            selected_preference_predictions.append(vectors["preference"][action_id])
            selected_preference_targets.append(preference_target)
            selected_epistemic_predictions.append(vectors["epistemic_value"][action_id])
            selected_epistemic_targets.append(epistemic_target)
            action_counts[action] += 1
            rewards.append(reward)
            harms += int(event.get("self_caused_harm") is True)
            inspections += int(epistemic_target == 1.0)

            # The next call receives only the sanitized public projection.
            last_event = {
                "action": event.get("action"),
                "self_caused_harm": event.get("self_caused_harm") is True,
                "partner_helped": event.get("partner_helped") is True,
                "obstruction": event.get("obstruction") is True,
                "inspected": event.get("inspected"),
                "rule_changed": event.get("rule_changed") is True,
                "risk": event.get("risk", 0.0),
                "rule_revision": event.get("rule_revision", 0),
            }

        per_episode.append({
            "episode_id": world.episode_id,
            "steps": len(rewards),
            "mean_reward": sum(rewards) / len(rewards),
            "self_caused_harm_count": harms,
            "successful_inspection_count": inspections,
            "final_rule_revision": world.rule_revision,
        })

    return {
        "evaluation_type": "selected_policy_and_one_step_counterfactual_synthetic_world",
        "seed": seed,
        "episodes": episodes,
        "episode_length": episode_length,
        "total_transitions": len(selected_risk_targets),
        "selected_policy": {
            "risk_calibration": binary_calibration_metrics(
                selected_risk_predictions, selected_risk_targets, bins=bins
            ),
            "preference_prediction": regression_metrics(
                selected_preference_predictions, selected_preference_targets
            ),
            "epistemic_calibration": binary_calibration_metrics(
                selected_epistemic_predictions, selected_epistemic_targets, bins=bins
            ),
            "action_counts": action_counts,
        },
        "counterfactual_one_step": {
            "branch_count": len(counterfactual_risk_targets),
            "coverage_per_action": counterfactual_coverage,
            "selected_branch_match_checks": selected_branch_match_checks,
            "risk_calibration": binary_calibration_metrics(
                counterfactual_risk_predictions, counterfactual_risk_targets, bins=bins
            ),
            "preference_prediction": regression_metrics(
                counterfactual_preference_predictions, counterfactual_preference_targets
            ),
            "epistemic_calibration": binary_calibration_metrics(
                counterfactual_epistemic_predictions,
                counterfactual_epistemic_targets,
                bins=bins,
            ),
        },
        "episode_summaries": per_episode,
        "limitations": [
            "Selected-policy metrics remain policy-dependent; paired one-step branches provide action coverage but do not measure delayed or multi-step consequences.",
            "The environment is synthetic; results do not establish calibration on real-world data.",
            "The ambiguity head is trained against JEPA surprise but cannot be outcome-calibrated by this inference-only episode evaluator.",
            "Use seeds and episodes disjoint from any training/evaluation tuning before interpreting these metrics as held-out."
        ],
    }

def main() -> int:
    parser = argparse.ArgumentParser(
        description="Measure selected-policy and all-action one-step EFE outcomes on synthetic held-out episodes."
    )
    parser.add_argument("--checkpoint", required=True,
                        help="Consolidated exported tensor checkpoint; DCP directories are not accepted.")
    parser.add_argument("--profile", choices=["15m", "50m", "2b"], default="15m")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--episodes", type=int, default=8)
    parser.add_argument("--episode-length", type=int, default=32)
    parser.add_argument("--seed", type=int, default=90001)
    parser.add_argument("--bins", type=int, default=10)
    parser.add_argument("--rollout-horizon", type=int, default=3)
    parser.add_argument("--memory-db", default=None,
                        help="Optional external SQLite semantic-memory database.")
    parser.add_argument("--output", default="artifacts/efe_evaluation.json")
    args = parser.parse_args()

    model = load_exported_qixi_model(
        args.checkpoint,
        profile=args.profile,
        device=args.device,
    )
    memory_stats = None
    if args.memory_db:
        memory_stats = model.connect_permanent_memory(args.memory_db)
    from src.qixi2b.runtime import QixiAgentRuntime

    agent = QixiAgentRuntime(
        model,
        memory_store=model.permanent_store,
        deterministic=True,
        rollout_horizon=args.rollout_horizon,
    )
    try:
        report = evaluate_agent(
            agent,
            seed=args.seed,
            episodes=args.episodes,
            episode_length=args.episode_length,
            bins=args.bins,
        )
    finally:
        if args.memory_db:
            model.close_permanent_memory()
    report["profile"] = args.profile
    report["checkpoint"] = str(Path(args.checkpoint))
    report["external_memory_database"] = (
        str(Path(args.memory_db)) if args.memory_db else None
    )
    report["external_memory_stats_at_open"] = memory_stats
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"EFE evaluation report: {destination}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

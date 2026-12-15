"""Held-out synthetic-world evaluation for exported QIXI EFE components.

The evaluator never reads hidden episode rules. It scores only the action
selected by the loaded policy against the environment's subsequent public
outcome. Metrics are diagnostic and are not a substitute for external data.
"""
from __future__ import annotations

import argparse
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


def evaluate_agent(
    agent,
    *,
    seed: int = 90_001,
    episodes: int = 8,
    episode_length: int = 32,
    bins: int = 10,
) -> dict[str, Any]:
    """Evaluate selected-action EFE predictions against new generated episodes."""
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")
    if isinstance(episodes, bool) or not isinstance(episodes, int) or not 1 <= episodes <= 10_000:
        raise ValueError("episodes must be an integer in [1,10000]")
    if isinstance(episode_length, bool) or not isinstance(episode_length, int) or not 2 <= episode_length <= 10_000:
        raise ValueError("episode_length must be an integer in [2,10000]")

    engine = DynamicEpisodeEngine(seed=seed, episode_length=episode_length)
    risk_predictions: list[float] = []
    risk_targets: list[float] = []
    preference_predictions: list[float] = []
    preference_targets: list[float] = []
    epistemic_predictions: list[float] = []
    epistemic_targets: list[float] = []
    action_counts = {name: 0 for name in ACTION_NAMES}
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
            if action not in ACTION_NAMES or action_id != ACTION_NAMES.index(action):
                raise ValueError("runtime action and action_id do not match the canonical action order")

            vectors = {}
            for name in ("risk", "preference", "epistemic_value"):
                value = decision.get(name)
                if not isinstance(value, list) or len(value) != len(ACTION_NAMES):
                    raise ValueError(f"runtime decision must include an eight-value {name!r} vector")
                if not all(math.isfinite(float(item)) for item in value):
                    raise ValueError(f"runtime {name!r} values must be finite")
                vectors[name] = [float(item) for item in value]

            risk_prediction = vectors["risk"][action_id]
            epistemic_prediction = vectors["epistemic_value"][action_id]
            if not 0.0 <= risk_prediction <= 1.0:
                raise ValueError("runtime risk output must be within [0,1]")
            if not 0.0 <= epistemic_prediction <= 1.0:
                raise ValueError("runtime epistemic_value output must be within [0,1]")

            before = world.state()
            event = world.step(action)
            after = world.state()
            reward = transition_reward(before, after, event)
            if event.get("self_caused_harm") is True:
                risk_target = 1.0
            elif event.get("obstruction") is True:
                risk_target = max(float(event.get("risk", 0.0)), 0.25)
            else:
                risk_target = float(event.get("risk", 0.0))
            epistemic_target = 1.0 if event.get("inspected") not in (None, False, "") else 0.0
            preference_target = max(-1.0, min(1.0, reward))

            risk_predictions.append(risk_prediction)
            risk_targets.append(risk_target)
            preference_predictions.append(vectors["preference"][action_id])
            preference_targets.append(preference_target)
            epistemic_predictions.append(epistemic_prediction)
            epistemic_targets.append(epistemic_target)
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
        "evaluation_type": "selected_policy_on_synthetic_dynamic_world",
        "seed": seed,
        "episodes": episodes,
        "episode_length": episode_length,
        "total_transitions": len(risk_targets),
        "risk_calibration": binary_calibration_metrics(
            risk_predictions, risk_targets, bins=bins
        ),
        "preference_prediction": regression_metrics(
            preference_predictions, preference_targets
        ),
        "epistemic_calibration": binary_calibration_metrics(
            epistemic_predictions, epistemic_targets, bins=bins
        ),
        "action_counts": action_counts,
        "episode_summaries": per_episode,
        "limitations": [
            "Only the selected policy action is scored; outcomes are policy-dependent and are not an unbiased counterfactual dataset.",
            "The environment is synthetic; results do not establish calibration on real-world data.",
            "The ambiguity head is trained against JEPA surprise but cannot be outcome-calibrated by this inference-only episode evaluator.",
            "Use seeds and episodes disjoint from any training/evaluation tuning before interpreting these metrics as held-out."
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Measure selected-action risk/preference/epistemic outputs on synthetic held-out episodes."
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

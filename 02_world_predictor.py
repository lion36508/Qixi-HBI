"""Part 2: an explicit, interpretable latent-state transition model.

This is a small tabular learner, not a pretrained V-JEPA model. It learns
average numeric state deltas for each action and reports uncertainty.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import sqrt
from typing import Any


@dataclass
class Transition:
    action: str
    samples: int
    mean_delta: dict[str, float]
    squared_error: dict[str, float]

    @property
    def confidence(self) -> float:
        return self.samples / (self.samples + 3.0)


class AbstractWorldModel:
    def __init__(self) -> None:
        self.transitions: dict[str, Transition] = {}

    def learn(self, action: str, before: dict[str, Any], after: dict[str, Any]) -> None:
        delta: dict[str, float] = {}
        for key, old in before.items():
            new = after.get(key)
            if isinstance(old, (int, float)) and isinstance(new, (int, float)):
                delta[key] = float(new) - float(old)
        if not delta:
            return
        rule = self.transitions.get(action)
        if rule is None:
            self.transitions[action] = Transition(action, 1, delta, {k: 0.0 for k in delta})
            return
        n = rule.samples
        for key, value in delta.items():
            previous = rule.mean_delta.get(key, 0.0)
            updated = previous + (value - previous) / (n + 1)
            rule.squared_error[key] = rule.squared_error.get(key, 0.0) + (value - previous) * (value - updated)
            rule.mean_delta[key] = updated
        rule.samples += 1

    def predict(self, state: dict[str, Any], action: str) -> dict[str, Any]:
        result = dict(state)
        rule = self.transitions.get(action)
        if rule is None:
            result["_prediction_confidence"] = 0.0
            result["_prediction_note"] = "No learned transition for this action."
            return result
        for key, delta in rule.mean_delta.items():
            if isinstance(result.get(key), (int, float)):
                result[key] = float(result[key]) + delta
        result["_prediction_confidence"] = rule.confidence
        result["_prediction_samples"] = rule.samples
        return result

    def uncertainty(self, action: str) -> float:
        rule = self.transitions.get(action)
        if rule is None:
            return 1.0
        errors = [v / max(rule.samples - 1, 1) for v in rule.squared_error.values()]
        return sqrt(sum(errors) / len(errors)) if errors else 1.0

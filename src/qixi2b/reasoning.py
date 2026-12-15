"""Bounded host-side deliberation and exact arithmetic for QIXI-2B.

The neural policy remains the default action source. This module only reranks a
small set of already-proposed, already-shielded actions when model certainty
is low. It never generates arbitrary environment commands.
"""
from __future__ import annotations

import ast
import math
import operator
from fractions import Fraction
from typing import Any, Iterable

from .actions import ACTION_NAMES


def _finite_vector(values: Iterable[float] | None, *, default: float = 0.0) -> list[float]:
    if values is None:
        return [float(default)] * len(ACTION_NAMES)
    result = [float(value) for value in values]
    if len(result) != len(ACTION_NAMES):
        raise ValueError("action metric vectors must match the action vocabulary")
    if not all(math.isfinite(value) for value in result):
        raise ValueError("action metric vectors must contain only finite values")
    return result


def _unit_scale(values: list[float], *, invert: bool = False) -> list[float]:
    low, high = min(values), max(values)
    if high - low <= 1e-12:
        return [0.5] * len(values)
    scaled = [(value - low) / (high - low) for value in values]
    return [1.0 - value for value in scaled] if invert else scaled


class BoundedDeliberator:
    """Proposer → critic → verifier over at most three existing actions."""

    def __init__(
        self,
        *,
        max_candidates: int = 3,
        certainty_threshold: float = 0.55,
        critic_uncertainty_threshold: float = 0.45,
    ) -> None:
        self.max_candidates = max(2, min(3, int(max_candidates)))
        self.certainty_threshold = float(certainty_threshold)
        self.critic_uncertainty_threshold = float(critic_uncertainty_threshold)
        if not 0.0 <= self.certainty_threshold <= 1.0:
            raise ValueError("certainty_threshold must be within [0,1]")
        if not 0.0 <= self.critic_uncertainty_threshold <= 1.0:
            raise ValueError("critic_uncertainty_threshold must be within [0,1]")

    def should_deliberate(self, certainty: float, critic_uncertainty: float) -> bool:
        certainty = float(certainty)
        critic_uncertainty = float(critic_uncertainty)
        if not math.isfinite(certainty) or not math.isfinite(critic_uncertainty):
            raise ValueError("certainty and critic uncertainty must be finite")
        return (
            certainty < self.certainty_threshold
            or critic_uncertainty > self.critic_uncertainty_threshold
        )

    def propose(
        self,
        probabilities: Iterable[float],
        *,
        epistemic_value: Iterable[float] | None = None,
        expected_free_energy: Iterable[float] | None = None,
    ) -> list[int]:
        """Propose likely, informative, and low-EFE actions from the existing policy."""
        probs = _finite_vector(probabilities)
        if any(value < 0.0 for value in probs) or sum(probs) <= 0.0:
            raise ValueError("probabilities must be non-negative with positive mass")
        epistemic = _finite_vector(epistemic_value)
        efe = _finite_vector(expected_free_energy)

        ranked_probability = sorted(range(len(probs)), key=lambda i: (-probs[i], i))
        ranked_epistemic = sorted(range(len(probs)), key=lambda i: (-epistemic[i], i))
        ranked_efe = sorted(range(len(probs)), key=lambda i: (efe[i], i))

        proposals: list[int] = []
        for index in (
            ranked_probability[0],
            ranked_epistemic[0],
            ranked_efe[0],
            *ranked_probability[1:],
        ):
            if probs[index] > 0.0 and index not in proposals:
                proposals.append(index)
            if len(proposals) >= self.max_candidates:
                break
        return proposals

    def critic(
        self,
        proposals: list[int],
        *,
        probabilities: Iterable[float],
        preference: Iterable[float] | None = None,
        risk: Iterable[float] | None = None,
        ambiguity: Iterable[float] | None = None,
        epistemic_value: Iterable[float] | None = None,
        expected_free_energy: Iterable[float] | None = None,
    ) -> list[dict[str, Any]]:
        """Score candidates from grounded model heads; lower risk/ambiguity wins."""
        probs = _finite_vector(probabilities)
        pref = _finite_vector(preference)
        risks = _finite_vector(risk)
        ambiguities = _finite_vector(ambiguity)
        epistemic = _finite_vector(epistemic_value)
        efe = _finite_vector(expected_free_energy)

        pref_scaled = _unit_scale(pref)
        efe_scaled = _unit_scale(efe, invert=True)
        prob_scaled = _unit_scale(probs)
        results = []
        for index in proposals:
            score = (
                0.30 * prob_scaled[index]
                + 0.20 * pref_scaled[index]
                - 0.45 * max(0.0, min(1.0, risks[index]))
                - 0.20 * max(0.0, min(1.0, ambiguities[index]))
                + 0.20 * max(0.0, min(1.0, epistemic[index]))
                + 0.10 * efe_scaled[index]
            )
            results.append({
                "action_id": index,
                "action": ACTION_NAMES[index],
                "critic_score": float(score),
                "probability": probs[index],
                "risk": risks[index],
                "ambiguity": ambiguities[index],
                "epistemic_value": epistemic[index],
                "expected_free_energy": efe[index],
            })
        return sorted(results, key=lambda item: (-item["critic_score"], item["action_id"]))

    def verify(
        self,
        ranked: list[dict[str, Any]],
        *,
        probabilities: Iterable[float],
        allowed_actions: Iterable[str] | None = None,
    ) -> dict[str, Any]:
        """Reject zero-mass, malformed, or non-allowlisted proposals."""
        probs = _finite_vector(probabilities)
        permitted = (
            set(ACTION_NAMES) if allowed_actions is None
            else {str(name).upper() for name in allowed_actions}
        )
        verified = []
        rejected = []
        for item in ranked:
            index = item.get("action_id")
            action = item.get("action")
            if (
                isinstance(index, bool) or not isinstance(index, int)
                or not 0 <= index < len(ACTION_NAMES)
                or action != ACTION_NAMES[index]
                or action not in permitted
                or probs[index] <= 0.0
                or not math.isfinite(float(item.get("critic_score", float("nan"))))
            ):
                rejected.append(action)
                continue
            verified.append(item)
        if not verified:
            raise RuntimeError("Proposer/Critic produced no action that passed verification")
        return {
            "selected_id": int(verified[0]["action_id"]),
            "selected": verified[0]["action"],
            "verified": True,
            "rejected": rejected,
            "ranked": verified,
        }

    def choose(
        self,
        probabilities: Iterable[float],
        *,
        certainty: float,
        critic_uncertainty: float,
        preference: Iterable[float] | None = None,
        risk: Iterable[float] | None = None,
        ambiguity: Iterable[float] | None = None,
        epistemic_value: Iterable[float] | None = None,
        expected_free_energy: Iterable[float] | None = None,
    ) -> dict[str, Any]:
        """Run the bounded deliberation only when model certainty is insufficient."""
        probs = _finite_vector(probabilities)
        if not self.should_deliberate(certainty, critic_uncertainty):
            return {
                "engaged": False,
                "reason": "model_certainty_sufficient",
                "candidate_actions": [],
                "selected_id": None,
                "verified": False,
            }
        proposals = self.propose(
            probs,
            epistemic_value=epistemic_value,
            expected_free_energy=expected_free_energy,
        )
        ranked = self.critic(
            proposals,
            probabilities=probs,
            preference=preference,
            risk=risk,
            ambiguity=ambiguity,
            epistemic_value=epistemic_value,
            expected_free_energy=expected_free_energy,
        )
        result = self.verify(ranked, probabilities=probs)
        result.update({
            "engaged": True,
            "reason": "low_certainty_or_high_critic_uncertainty",
            "candidate_actions": [ACTION_NAMES[index] for index in proposals],
            "certainty": float(certainty),
            "critic_uncertainty": float(critic_uncertainty),
        })
        return result


_ARITHMETIC = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
}


def exact_alu(expression: str) -> Any:
    """Evaluate bounded numeric arithmetic exactly; no names, calls or attributes.

    SymPy is used when installed. A Fraction backend preserves exact results
    for the same allowed grammar when the optional research dependency is absent.
    """
    if not isinstance(expression, str) or not expression.strip() or len(expression) > 256:
        raise ValueError("expression must be a non-empty string of at most 256 characters")
    tree = ast.parse(expression, mode="eval")
    nodes = list(ast.walk(tree))
    if len(nodes) > 64:
        raise ValueError("expression is too complex for the bounded ALU")

    try:
        import sympy as sp
    except ImportError:
        sp = None

    def visit(node: ast.AST):
        if isinstance(node, ast.Expression):
            return visit(node.body)
        if isinstance(node, ast.Constant) and not isinstance(node.value, bool):
            if isinstance(node.value, (int, float)):
                if isinstance(node.value, float) and not math.isfinite(node.value):
                    raise ValueError("numeric literals must be finite")
                if sp is not None:
                    return sp.Rational(str(node.value))
                return Fraction(str(node.value))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            value = visit(node.operand)
            return value if isinstance(node.op, ast.UAdd) else -value
        if isinstance(node, ast.BinOp):
            left, right = visit(node.left), visit(node.right)
            if isinstance(node.op, ast.Pow):
                exponent = int(right) if getattr(right, "is_Integer", None) is True else None
                if exponent is None and isinstance(right, Fraction) and right.denominator == 1:
                    exponent = int(right)
                if exponent is None or abs(exponent) > 12:
                    raise ValueError("ALU exponent must be an integer in [-12,12]")
                if left == 0 and exponent < 0:
                    raise ZeroDivisionError("zero cannot be raised to a negative exponent")
                return left ** exponent
            operation = _ARITHMETIC.get(type(node.op))
            if operation is None:
                raise ValueError("unsupported arithmetic operator")
            if right == 0 and isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)):
                raise ZeroDivisionError("division by zero")
            if sp is not None:
                if isinstance(node.op, ast.FloorDiv):
                    return sp.floor(left / right)
                if isinstance(node.op, ast.Mod):
                    return sp.Mod(left, right)
            return operation(left, right)
        raise ValueError("Only numeric literals and basic arithmetic are allowed")

    return visit(tree)

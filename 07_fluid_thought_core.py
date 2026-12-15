"""Part 7: bounded deliberation and exact arithmetic helpers."""
from __future__ import annotations

import ast
import operator
from dataclasses import dataclass
from fractions import Fraction
from typing import Callable, Iterable


_ALLOWED_OPERATORS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod,
}


def exact_arithmetic(expression: str) -> Fraction:
    """Evaluate a small arithmetic expression without eval() or floating point."""
    tree = ast.parse(expression, mode="eval")

    def visit(node: ast.AST) -> Fraction:
        if isinstance(node, ast.Expression):
            return visit(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return Fraction(str(node.value))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            value = visit(node.operand)
            return value if isinstance(node.op, ast.UAdd) else -value
        if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_OPERATORS:
            left, right = visit(node.left), visit(node.right)
            if isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)) and right == 0:
                raise ZeroDivisionError("division by zero")
            return Fraction(_ALLOWED_OPERATORS[type(node.op)](left, right))
        raise ValueError("Only numeric literals and basic arithmetic are allowed.")

    return visit(tree)


@dataclass
class ThoughtResult:
    selected: str
    ticks_used: int
    confidence: float
    rejected: list[str]


class FluidThoughtCore:
    """A deterministic propose-critic-verify loop; not an independent AGI core."""

    def __init__(self, max_ticks: int = 12) -> None:
        self.max_ticks = max(1, min(30, int(max_ticks)))

    def deliberate(self, proposals: Iterable[str], evidence: Iterable[str] = (),
                   verifier: Callable[[str, set[str]], bool] | None = None) -> ThoughtResult:
        candidates = list(dict.fromkeys(str(p) for p in proposals if str(p).strip()))
        if not candidates:
            return ThoughtResult("INSUFFICIENT_INFORMATION", 1, 0.0, [])
        evidence_set = {str(item) for item in evidence}
        rejected: list[str] = []
        check = verifier or (lambda candidate, evidence_items: candidate in evidence_items)
        for tick, candidate in enumerate(candidates[:self.max_ticks], start=1):
            if check(candidate, evidence_set):
                confidence = 0.55 + 0.45 / max(1, len(candidates))
                return ThoughtResult(candidate, tick, min(1.0, confidence), rejected)
            rejected.append(candidate)
        return ThoughtResult("UNVERIFIED", min(len(candidates), self.max_ticks), 0.0, rejected)

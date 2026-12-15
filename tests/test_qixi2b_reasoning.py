"""Bounded action deliberation and exact ALU tests."""
from __future__ import annotations

import pytest

from src.qixi2b.reasoning import BoundedDeliberator, exact_alu


def test_socratic_loop_is_bounded_and_only_engages_on_uncertainty():
    deliberator = BoundedDeliberator(max_candidates=3)
    probabilities = [0.05, 0.05, 0.05, 0.05, 0.20, 0.25, 0.10, 0.25]
    result = deliberator.choose(
        probabilities,
        certainty=0.2,
        critic_uncertainty=0.8,
        preference=[0.1] * 8,
        risk=[0.1, 0.1, 0.1, 0.1, 0.2, 0.95, 0.2, 0.1],
        ambiguity=[0.3] * 8,
        epistemic_value=[0.1, 0.1, 0.1, 0.1, 0.95, 0.1, 0.2, 0.1],
        expected_free_energy=[2.9, 2.9, 2.9, 2.9, 1.6, 1.4, 2.3, 1.4],
    )
    assert result["engaged"] is True
    assert result["verified"] is True
    assert len(result["candidate_actions"]) <= 3
    assert result["selected"] == "INSPECT"


def test_socratic_loop_does_not_run_on_confident_policy():
    result = BoundedDeliberator().choose(
        [0.01, 0.01, 0.01, 0.01, 0.01, 0.90, 0.02, 0.03],
        certainty=0.95,
        critic_uncertainty=0.05,
    )
    assert result["engaged"] is False
    assert result["selected_id"] is None


def test_verifier_rejects_zero_mass_or_unknown_candidates():
    deliberator = BoundedDeliberator()
    with pytest.raises(RuntimeError, match="no action"):
        deliberator.verify(
            [{"action_id": 5, "action": "TEST", "critic_score": 1.0}],
            probabilities=[1, 0, 0, 0, 0, 0, 0, 0],
        )


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        ("(1/3) + (1/6)", "1/2"),
        ("2**8 + 7", "263"),
        ("5 // 2", "2"),
        ("5 % 2", "1"),
        ("-5 // 2", "-3"),
    ],
)
def test_sympy_exact_alu(expression, expected):
    assert str(exact_alu(expression)) == expected


@pytest.mark.parametrize(
    "expression",
    [
        "__import__('os').system('id')",
        "open('secret.txt').read()",
        "x + 1",
        "2 ** 1000000",
        "1 / 0",
    ],
)
def test_exact_alu_rejects_code_names_huge_exponents_and_zero_division(expression):
    with pytest.raises((ValueError, ZeroDivisionError)):
        exact_alu(expression)


def test_exact_alu_rejects_oversized_expression():
    with pytest.raises(ValueError, match="256 characters"):
        exact_alu("1+" * 129 + "1")



def test_exact_alu_rejects_nonfinite_float_literal_and_zero_negative_power():
    with pytest.raises(ValueError, match="finite"):
        exact_alu("1e9999")
    with pytest.raises(ZeroDivisionError, match="negative exponent"):
        exact_alu("0**-1")

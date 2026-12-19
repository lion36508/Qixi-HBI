"""Pure-logic curriculum generators (blueprint: 90-98% logic, 0% trivia).

Every item is generated from a seed and machine-verifiable: formal logic
chains, counterfactual arithmetic (exact SymPy check when available),
adversarial evolutionary episodes (Noisy-TV, poison, betrayal), and minimal
grounded language (question structure, logical connectors, honest refusal).
No Wikipedia/GK/chatbot dataset is read anywhere in this module; the trivia
guard rejects such sources by name so they cannot creep into the pipeline.
Voxel-physics episodes come from VoxelPhysicsWorld, whose per-episode hidden
laws are persisted only in SQLite (persist_hidden_laws), never in weights.
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Iterator

# Default blueprint proportions: physics / logic-math / evolutionary / language
DEFAULT_MIX = {"physics": 0.35, "logic": 0.35, "evolutionary": 0.20, "language": 0.10}

_FORBIDDEN_SOURCE_MARKERS = (
    "wikipedia", "wikitext", "trivia", "gk", "general_knowledge",
    "celebrity", "president", "chatbot_arena", "sharegpt", "ultrachat",
)


def assert_no_trivia_source(source_name: str) -> None:
    lowered = str(source_name).lower()
    for marker in _FORBIDDEN_SOURCE_MARKERS:
        if marker in lowered:
            raise ValueError(
                f"trivia/chatbot source {source_name!r} is forbidden by the "
                "QIXI-2B blueprint: facts live in the SQLite vault, not weights")


def validate_mix(mix: dict[str, float]) -> dict[str, float]:
    if set(mix) != set(DEFAULT_MIX):
        raise ValueError(f"mix keys must be {sorted(DEFAULT_MIX)}, got {sorted(mix)}")
    total = sum(mix.values())
    if abs(total - 1.0) > 1e-9:
        raise ValueError(f"curriculum mix must sum to 1.0, got {total}")
    if not 0.02 <= mix["language"] <= 0.10:
        raise ValueError("language share must stay within 2-10% (blueprint)")
    pure_logic = 1.0 - mix["language"]
    if not 0.90 <= pure_logic <= 0.98:
        raise ValueError("pure-logic share must stay within 90-98% (blueprint)")
    return dict(mix)


@dataclass(frozen=True)
class LogicItem:
    kind: str
    prompt: str
    answer: str
    verify: dict[str, Any]


def _transitivity(rng: random.Random) -> LogicItem:
    names = rng.sample(["A", "B", "C", "D", "E", "F"], 4)
    # names[0] > names[1] > names[2] > names[3]; ask a non-adjacent pair
    i, j = sorted(rng.sample(range(4), 2))
    facts = "; ".join(f"{names[k]} is larger than {names[k + 1]}" for k in range(3))
    return LogicItem(
        "transitivity",
        f"{facts}. Is {names[i]} larger than {names[j]}? Answer yes or no.",
        "yes" if i < j else "no",
        {"order": names, "i": i, "j": j})


def _syllogism(rng: random.Random) -> LogicItem:
    all_b_are_c = rng.random() < 0.5
    premise = ("All B are C" if all_b_are_c else "No B are C")
    return LogicItem(
        "syllogism",
        f"{premise}. X is a B. Is X a C? Answer yes or no.",
        "yes" if all_b_are_c else "no",
        {"all_b_are_c": all_b_are_c})


def _counterfactual(rng: random.Random) -> LogicItem:
    a, b, delta = rng.randint(2, 40), rng.randint(2, 40), rng.randint(1, 15)
    base = a * b
    changed = (a + delta) * b
    return LogicItem(
        "counterfactual",
        f"A box holds {a} rows of {b}. If {delta} more rows were added, "
        f"how many items would there be in total?",
        str(changed),
        {"a": a, "b": b, "delta": delta, "base": base})


def _equation(rng: random.Random) -> LogicItem:
    x = rng.randint(-20, 20)
    a, b = rng.randint(2, 9), rng.randint(-30, 30)
    c = a * x + b
    return LogicItem(
        "equation",
        f"Solve for x: {a}x + {b} = {c}. Give x as an integer.",
        str(x), {"a": a, "b": b, "c": c})


def _sequence_rule(rng: random.Random) -> LogicItem:
    start, step = rng.randint(1, 20), rng.randint(2, 9)
    seq = [start + step * k for k in range(5)]
    return LogicItem(
        "sequence",
        f"What number comes next: {', '.join(map(str, seq))}, ?",
        str(start + step * 5), {"start": start, "step": step})


_LOGIC_GENERATORS = (_transitivity, _syllogism, _counterfactual, _equation,
                     _sequence_rule)


def logic_items(seed: int, count: int) -> Iterator[LogicItem]:
    rng = random.Random(seed)
    for _ in range(int(count)):
        yield rng.choice(_LOGIC_GENERATORS)(rng)


def verify_logic_item(item: LogicItem) -> bool:
    """Recompute the answer independently; SymPy for the equation kind."""
    v = item.verify
    if item.kind == "transitivity":
        return item.answer == ("yes" if v["i"] < v["j"] else "no")
    if item.kind == "syllogism":
        return item.answer == ("yes" if v["all_b_are_c"] else "no")
    if item.kind == "counterfactual":
        return int(item.answer) == (v["a"] + v["delta"]) * v["b"]
    if item.kind == "sequence":
        return int(item.answer) == v["start"] + v["step"] * 5
    if item.kind == "equation":
        try:
            import sympy
            x = sympy.symbols("x")
            solutions = sympy.solve(sympy.Eq(v["a"] * x + v["b"], v["c"]), x)
            return len(solutions) == 1 and str(solutions[0]) == item.answer
        except ImportError:
            return Fraction(v["c"] - v["b"], v["a"]) == int(item.answer)
    raise ValueError(f"unknown logic kind {item.kind!r}")


def evolutionary_episode(seed: int, kind: str, length: int = 32) -> dict[str, Any]:
    """Adversarial survival episode specs consumed by the trainer/priors.

    noisy_tv: pure random signal, learning progress must decay to boredom.
    poison: clean stream with injected extreme outliers the disgust gate
    must reject. betrayal: partner cooperates then defects; trust must fall
    >=5x faster than it rose.
    """
    rng = random.Random(seed)
    if kind == "noisy_tv":
        return {"kind": kind, "signal": [rng.gauss(0, 1) for _ in range(length)],
                "learnable": False}
    if kind == "poison":
        signal = [rng.gauss(0, 0.1) for _ in range(length)]
        poison_at = sorted(rng.sample(range(length), max(1, length // 8)))
        for index in poison_at:
            signal[index] = rng.choice([-1, 1]) * rng.uniform(50, 100)
        return {"kind": kind, "signal": signal, "poison_at": poison_at,
                "learnable": True}
    if kind == "betrayal":
        defect_at = rng.randint(length // 2, length - 2)
        partner = ["cooperate"] * defect_at + ["defect"] * (length - defect_at)
        return {"kind": kind, "partner": partner, "defect_at": defect_at,
                "learnable": True}
    raise ValueError(f"unknown evolutionary kind {kind!r}")


_CONNECTORS = ("because", "therefore", "if-then", "except", "however")
REFUSAL = "This fact is not in my memory or experience, so I do not know."


def language_item(seed: int) -> LogicItem:
    """Grounded language: structure/connectors/refusal only, zero trivia."""
    rng = random.Random(seed)
    mode = rng.choice(["connector", "refusal", "structure"])
    if mode == "connector":
        connector = rng.choice(_CONNECTORS)
        return LogicItem(
            "language_connector",
            f"Complete the reasoning: The block fell {connector} gravity "
            f"pulled it down." if connector == "because" else
            f"Use the connector '{connector}' in one logical sentence.",
            connector, {"connector": connector})
    if mode == "refusal":
        return LogicItem(
            "language_refusal",
            "Answer only from your memory vault. What is stored under the "
            "key 'nonexistent_fact_xyz'?",
            REFUSAL, {"key": "nonexistent_fact_xyz"})
    return LogicItem(
        "language_structure",
        "Rewrite as if-then: Rain makes the ground wet.",
        "If it rains, then the ground gets wet.", {})


def curriculum_stream(seed: int, count: int,
                      mix: dict[str, float] | None = None) -> Iterator[dict[str, Any]]:
    """Deterministic mixed stream honouring blueprint proportions.

    Physics entries are episode specs for VoxelPhysicsWorld (hidden laws are
    generated host-side per episode and persisted only in SQLite).
    """
    mix = validate_mix(mix or DEFAULT_MIX)
    rng = random.Random(seed)
    kinds = list(mix)
    weights = [mix[k] for k in kinds]
    logic = logic_items(seed + 1, count)
    for index in range(int(count)):
        domain = rng.choices(kinds, weights=weights, k=1)[0]
        if domain == "physics":
            yield {"domain": domain, "episode_seed": seed * 100003 + index,
                   "hidden_rules_in": "sqlite_only"}
        elif domain == "logic":
            item = next(logic)
            yield {"domain": domain, "item": item}
        elif domain == "evolutionary":
            yield {"domain": domain,
                   "episode": evolutionary_episode(
                       seed * 7919 + index,
                       rng.choice(["noisy_tv", "poison", "betrayal"]))}
        else:
            yield {"domain": domain, "item": language_item(seed * 104729 + index)}

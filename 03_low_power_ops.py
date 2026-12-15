"""Part 3: low-bit arithmetic helpers and event-driven neuron primitive.

These are algorithmic building blocks. They do not guarantee a particular
battery saving; actual energy depends on hardware, compiler and workload.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import copysign
from typing import Iterable


def ternary_quantize(value: float, threshold: float = 0.5) -> int:
    if threshold < 0:
        raise ValueError("threshold must be non-negative")
    if abs(value) < threshold:
        return 0
    return 1 if value > 0 else -1


def ternary_dot(weights: Iterable[int], inputs: Iterable[int]) -> int:
    """Integer-only dot product for values in {-1, 0, 1}."""
    pairs = list(zip(weights, inputs))
    if any(w not in (-1, 0, 1) or x not in (-1, 0, 1) for w, x in pairs):
        raise ValueError("ternary_dot accepts only -1, 0, 1 values")
    return sum(w * x for w, x in pairs)


@dataclass
class LIFNeuron:
    threshold: float = 1.0
    decay: float = 0.9
    membrane: float = 0.0

    def __post_init__(self) -> None:
        if self.threshold <= 0 or not 0 <= self.decay <= 1:
            raise ValueError("threshold must be positive and decay must be in [0, 1]")

    def step(self, current: float) -> int:
        self.membrane = self.decay * self.membrane + float(current)
        if self.membrane >= self.threshold:
            self.membrane -= self.threshold
            return 1
        return 0


@dataclass
class EventGate:
    threshold: float = 0.1
    last_value: float | None = None

    def changed(self, value: float) -> bool:
        if self.last_value is None:
            self.last_value = float(value)
            return True
        delta = abs(float(value) - self.last_value)
        self.last_value = float(value)
        return delta >= self.threshold

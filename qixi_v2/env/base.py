"""Environment adapter contract (§11.4)."""
from __future__ import annotations

import struct
from typing import Protocol

import torch

from ..cognition.veto import SafeAction, require_safe
from ..types import Feedback, Observation


def harm_from_health(delta: float) -> float:
    return max(0.0, min(1.0, 5.0 * delta))


def clip1(x: float) -> float:
    return max(-1.0, min(1.0, float(x)))


def norm_coord(v: float, size: float) -> float:
    return clip1(2.0 * v / max(size, 1e-6) - 1.0)


def cell_offsets(shape) -> torch.Tensor:
    """[3,D,H,W] relative offsets in [-1,1]."""
    ax = [torch.linspace(-1, 1, s) for s in shape]
    return torch.stack(torch.meshgrid(*ax, indexing="ij"))


class EnvAdapter(Protocol):
    env_id: str

    def reset(self, seed: int) -> Observation: ...
    def step(self, action: SafeAction) -> tuple[Observation, Feedback]: ...


class BaseAdapter:
    env_id = "base"
    has_next_episode = True

    def step(self, action: SafeAction):
        ids = require_safe(action)
        if len(ids) != 1:
            raise ValueError("this adapter drives one agent")
        return self._step(int(ids[0]))

    def _step(self, a: int):
        raise NotImplementedError

    def poll_stimulus(self) -> bool:
        """Idle-time probe for wake-up events."""
        return False

    def memory_records(self) -> list[str]:
        return []

    def close(self):
        pass


def frame(payload: bytes) -> bytes:
    return struct.pack(">I", len(payload)) + payload

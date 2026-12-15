"""Part 4: bounded working-memory scratchpad (fixed number of slots)."""
from __future__ import annotations

from dataclasses import dataclass
from time import monotonic
from typing import Any


@dataclass
class Slot:
    key: str
    value: Any
    priority: float
    touched_at: float


class WorkingBuffer:
    def __init__(self, capacity: int = 6) -> None:
        if not 1 <= capacity <= 8:
            raise ValueError("capacity must be between 1 and 8")
        self.capacity = capacity
        self._slots: dict[str, Slot] = {}

    def put(self, key: str, value: Any, priority: float = 0.5) -> None:
        key = str(key)
        now = monotonic()
        priority = max(0.0, min(1.0, float(priority)))
        if key in self._slots:
            self._slots[key] = Slot(key, value, priority, now)
            return
        if len(self._slots) >= self.capacity:
            victim = min(self._slots.values(), key=lambda slot: (slot.priority, slot.touched_at))
            if victim.priority > priority:
                return
            del self._slots[victim.key]
        self._slots[key] = Slot(key, value, priority, now)

    def get(self, key: str, default: Any = None) -> Any:
        slot = self._slots.get(key)
        if slot is None:
            return default
        slot.touched_at = monotonic()
        return slot.value

    def snapshot(self) -> list[dict[str, Any]]:
        return [{"key": slot.key, "value": slot.value, "priority": slot.priority}
                for slot in sorted(self._slots.values(), key=lambda s: s.priority, reverse=True)]

    def clear(self) -> None:
        self._slots.clear()

    def __len__(self) -> int:
        return len(self._slots)

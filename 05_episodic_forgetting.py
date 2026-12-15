"""Part 5: bounded surprise-gated episodic memory with decay."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from math import log
from time import time
from typing import Any


@dataclass
class Episode:
    event_id: str
    content: dict[str, Any]
    surprise: float
    created_at: float
    strength: float


class EpisodicMemory:
    def __init__(self, capacity: int = 256, surprise_threshold: float = 1.0,
                 decay_per_day: float = 0.02) -> None:
        if capacity < 1 or decay_per_day < 0:
            raise ValueError("capacity must be positive and decay non-negative")
        self.capacity = capacity
        self.surprise_threshold = surprise_threshold
        self.decay_per_day = decay_per_day
        self.episodes: list[Episode] = []

    @staticmethod
    def surprise(probability: float) -> float:
        return -log(max(1e-9, min(1.0, float(probability))))

    def write(self, event_id: str, content: dict[str, Any], probability: float) -> bool:
        score = self.surprise(probability)
        if score < self.surprise_threshold:
            return False
        self.episodes = [episode for episode in self.episodes if episode.event_id != event_id]
        self.episodes.append(Episode(str(event_id), dict(content), score, time(), min(1.0, score / 5)))
        self._prune()
        return True

    def _prune(self) -> None:
        self.episodes.sort(key=lambda e: (e.strength, e.created_at), reverse=True)
        del self.episodes[self.capacity:]

    def decay(self, now: float | None = None) -> None:
        current = time() if now is None else float(now)
        for episode in self.episodes:
            age_days = max(0.0, current - episode.created_at) / 86400
            episode.strength *= max(0.0, 1.0 - self.decay_per_day * age_days)
        self.episodes = [e for e in self.episodes if e.strength >= 0.01]
        self._prune()

    def recall(self, limit: int = 5) -> list[dict[str, Any]]:
        return [asdict(e) for e in sorted(self.episodes, key=lambda e: e.strength, reverse=True)[:limit]]

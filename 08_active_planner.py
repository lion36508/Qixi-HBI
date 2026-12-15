"""Part 8: small grid planner with bounded lookahead and information value."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from math import hypot
from typing import Iterable


@dataclass(frozen=True)
class GridPoint:
    x: int
    y: int


class ActivePlanner:
    ACTIONS = (("UP", 0, -1), ("DOWN", 0, 1), ("LEFT", -1, 0), ("RIGHT", 1, 0))

    def __init__(self, width: int = 10, height: int = 10) -> None:
        if width < 1 or height < 1:
            raise ValueError("grid dimensions must be positive")
        self.width, self.height = width, height

    def _valid(self, p: GridPoint, blocked: set[GridPoint]) -> bool:
        return 0 <= p.x < self.width and 0 <= p.y < self.height and p not in blocked

    def route(self, start: GridPoint, goal: GridPoint,
              obstacles: Iterable[GridPoint] = ()) -> list[GridPoint]:
        blocked = set(obstacles)
        if not self._valid(start, blocked) or not self._valid(goal, blocked):
            return []
        queue = deque([start])
        parent: dict[GridPoint, GridPoint | None] = {start: None}
        while queue:
            current = queue.popleft()
            if current == goal:
                path, node = [], current
                while node is not None:
                    path.append(node)
                    node = parent[node]
                return list(reversed(path))
            for _, dx, dy in self.ACTIONS:
                nxt = GridPoint(current.x + dx, current.y + dy)
                if self._valid(nxt, blocked) and nxt not in parent:
                    parent[nxt] = current
                    queue.append(nxt)
        return []

    def choose_action(self, state: GridPoint, goal: GridPoint,
                      obstacles: Iterable[GridPoint] = (), uncertainty: float = 0.0) -> dict[str, object]:
        path = self.route(state, goal, obstacles)
        if not path:
            return {"action": "OBSERVE", "path": [], "reason": "No safe path is known."}
        if len(path) == 1:
            return {"action": "REST", "path": [state], "reason": "Goal reached."}
        next_point = path[1]
        dx, dy = next_point.x - state.x, next_point.y - state.y
        action = next(name for name, ax, ay in self.ACTIONS if (ax, ay) == (dx, dy))
        return {
            "action": action, "path": [{"x": p.x, "y": p.y} for p in path],
            "lookahead_steps": min(5, len(path) - 1),
            "epistemic_value": max(0.0, min(1.0, float(uncertainty))),
            "reason": "Shortest known route; uncertainty can motivate an OBSERVE action.",
        }

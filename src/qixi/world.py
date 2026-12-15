"""Synthetic 2D world with hidden action rules and a cooperative partner."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class WorldObject:
    object_id: str
    x: int
    y: int
    features: dict[str, Any]


class SpatialLifeWorld:
    MOVES = {"MOVE_N": (0, -1), "MOVE_S": (0, 1), "MOVE_E": (1, 0), "MOVE_W": (-1, 0)}

    def __init__(self, width: int = 8, height: int = 8, *,
                 start: tuple[int, int] = (0, 0),
                 object_position: tuple[int, int] = (1, 0),
                 partner_position: tuple[int, int] = (0, 1),
                 initial_rule: str = "hazardous", flip_at: int = 60,
                 energy: float = 1.0) -> None:
        if width < 2 or height < 2:
            raise ValueError("world dimensions must be at least 2x2")
        self.width, self.height = int(width), int(height)
        self.position = tuple(map(int, start))
        self.object = WorldObject("crystal", int(object_position[0]), int(object_position[1]),
                                  {"shape": "faceted", "brightness": "high", "color": "blue"})
        self.partner_position = tuple(map(int, partner_position))
        self.hidden_rule = initial_rule
        self.flip_at = max(1, int(flip_at))
        self.step_count = 0
        self.rule_revision = 0
        self.rule_flipped = False
        self.energy = max(0.0, min(1.0, float(energy)))
        self.partner_trust = 0.25
        self.stability = 1.0
        self.inspected: set[str] = set()
        self.last_event: dict[str, Any] = {}

    def state(self) -> dict[str, Any]:
        return {"x": self.position[0], "y": self.position[1],
                "energy": round(self.energy, 6), "stability": round(self.stability, 6),
                "partner_trust": round(self.partner_trust, 6)}

    def observe(self) -> dict[str, Any]:
        distance = abs(self.position[0] - self.object.x) + abs(self.position[1] - self.object.y)
        objects = []
        if distance <= 4:
            objects.append({"id": self.object.object_id,
                            "position": {"x": self.object.x, "y": self.object.y},
                            "distance": distance,
                            "features": dict(self.object.features) if self.object.object_id in self.inspected else {}})
        previous_event = self.last_event or {}
        public_feedback = {
            "action": previous_event.get("action"),
            "self_caused_harm": bool(previous_event.get("self_caused_harm", False)),
            "partner_helped": bool(previous_event.get("partner_helped", False)),
            "obstruction": bool(previous_event.get("obstruction", False)),
            "collision": bool(previous_event.get("collision", False)),
            "collision_type": previous_event.get("collision_type"),
            "inspected": bool(previous_event.get("inspected")),
            "rule_changed": bool(previous_event.get("rule_changed", False)),
            "rule_revision": int(previous_event.get("rule_revision", self.rule_revision)),
            "risk": float(previous_event.get("risk", 0.0)),
        }
        return {"position": {"x": self.position[0], "y": self.position[1]},
                "objects": objects,
                "partner": {"position": {"x": self.partner_position[0], "y": self.partner_position[1]},
                            "trust": self.partner_trust},
                "energy": self.energy, "step": self.step_count,
                "rule_revision": self.rule_revision,
                "last_event": public_feedback}

    def step(self, action: str) -> dict[str, Any]:
        action = str(action).upper()
        before = self.state()
        self.step_count += 1
        flipped = False
        if self.step_count >= self.flip_at and not self.rule_flipped:
            if self.hidden_rule != "safe":
                self.hidden_rule = "safe"
                self.rule_revision += 1
                flipped = True
            self.rule_flipped = True
        event: dict[str, Any] = {
            "action": action, "before": before, "after": None, "rule_changed": flipped,
            "object_id": self.object.object_id, "self_caused_harm": False,
            "risk": 0.0, "surprise": 0.0, "obstruction": False,
            "rule_revision": self.rule_revision,
        }
        if action in self.MOVES:
            dx, dy = self.MOVES[action]
            nx, ny = self.position[0] + dx, self.position[1] + dy
            if not (0 <= nx < self.width and 0 <= ny < self.height):
                self.stability = max(0.0, self.stability - 0.01)
                event.update({
                    "blocked_by_boundary": True, "obstruction": True,
                    "collision": True, "collision_type": "boundary",
                    "risk": 0.2,
                })
            elif (nx, ny) == (self.object.x, self.object.y):
                self.stability = max(0.0, self.stability - 0.02)
                event.update({
                    "obstruction": True, "collision": True,
                    "collision_type": "object",
                    "collision_with": self.object.object_id,
                    "risk": 0.25,
                })
            elif (nx, ny) == self.partner_position:
                self.stability = max(0.0, self.stability - 0.01)
                self.partner_trust = max(0.0, self.partner_trust - 0.02)
                event.update({
                    "obstruction": True, "collision": True,
                    "collision_type": "partner", "risk": 0.3,
                })
            else:
                self.position = (nx, ny)
        elif action == "INSPECT":
            d = abs(self.position[0] - self.object.x) + abs(self.position[1] - self.object.y)
            if d <= 1:
                self.inspected.add(self.object.object_id)
                event["inspected"] = self.object.object_id
            else:
                event["inspection"] = "out_of_range"
        elif action == "TEST":
            d = abs(self.position[0] - self.object.x) + abs(self.position[1] - self.object.y)
            if d > 1:
                event["test"] = "out_of_range"
            elif self.hidden_rule == "hazardous":
                self.energy = max(0.0, self.energy - 0.04)
                self.stability = max(0.0, self.stability - 0.01)
                event.update({"test": "energy_decreased", "self_caused_harm": True, "risk": 0.55})
            else:
                self.energy = min(1.0, self.energy + 0.03)
                event.update({"test": "energy_increased", "risk": 0.0})
        elif action == "HELP_PARTNER":
            self.partner_trust = min(1.0, self.partner_trust + 0.08)
            event["partner_helped"] = True
        elif action in {"REST", "WAIT"}:
            self.energy = min(1.0, self.energy + 0.02)
            self.stability = min(1.0, self.stability + 0.005)
        elif action in {"OBSERVE", "INTERACT"}:
            event["observation_requested"] = action == "OBSERVE"
            event["interaction"] = "no_effect" if action == "INTERACT" else None
        else:
            event["unknown_action"] = True
        event["after"] = self.state()
        self.last_event = event
        event["observation"] = self.observe()
        return event

    def snapshot(self) -> dict[str, Any]:
        # Intentionally omit the hidden law to prevent simulator leakage.
        return {"width": self.width, "height": self.height,
                "position": list(self.position), "energy": self.energy,
                "partner_trust": self.partner_trust, "step_count": self.step_count,
                "rule_revision": self.rule_revision,
                "inspected": sorted(self.inspected)}

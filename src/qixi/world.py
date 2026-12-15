"""3D height-field world with hidden action rules and a cooperative partner."""
from __future__ import annotations
from dataclasses import dataclass
import math
from typing import Any


@dataclass(frozen=True)
class WorldObject:
    object_id: str
    x: int
    y: int
    features: dict[str, Any]
    z: float = 0.0


class SpatialLifeWorld:
    """3D terrain world; planar actions traverse a height field with 3D contact.

    Movement changes x/y while terrain supplies the resulting z elevation.
    Reach, slope blocking and object/partner contact use 3D Euclidean distance.
    """

    MOVES = {
        "MOVE_N": (0, -1), "MOVE_S": (0, 1),
        "MOVE_E": (1, 0), "MOVE_W": (-1, 0),
    }

    def __init__(
        self,
        width: int = 8,
        height: int = 8,
        *,
        start: tuple[float, ...] = (0, 0),
        object_position: tuple[float, ...] = (1, 0),
        partner_position: tuple[float, ...] = (0, 1),
        terrain_heights: dict[str, float] | None = None,
        initial_rule: str = "hazardous",
        flip_at: int = 60,
        energy: float = 1.0,
    ) -> None:
        if width < 2 or height < 2:
            raise ValueError("world dimensions must be at least 2x2")
        self.width, self.height = int(width), int(height)
        self.depth = 4.0
        self.terrain_heights = {
            str(key): float(value)
            for key, value in (terrain_heights or {}).items()
        }
        if any(
            not math.isfinite(value) or not 0.0 <= value <= self.depth
            for value in self.terrain_heights.values()
        ):
            raise ValueError("terrain heights must be finite and within [0, depth]")

        def normalize_position(raw: tuple[float, ...], name: str) -> tuple[float, float, float]:
            if len(raw) not in (2, 3):
                raise ValueError(f"{name} must contain x/y or x/y/z")
            x, y = float(raw[0]), float(raw[1])
            if not (math.isfinite(x) and math.isfinite(y)):
                raise ValueError(f"{name} coordinates must be finite")
            z = (
                float(raw[2]) if len(raw) == 3
                else self.terrain_heights.get(f"{int(x)},{int(y)}", 0.0)
            )
            if not math.isfinite(z) or not 0.0 <= z <= self.depth:
                raise ValueError(f"{name}.z must be finite and within [0, depth]")
            return x, y, z

        self.position = normalize_position(start, "start")
        object_xyz = normalize_position(object_position, "object_position")
        partner_xyz = normalize_position(partner_position, "partner_position")
        self.object = WorldObject(
            "crystal", int(object_xyz[0]), int(object_xyz[1]),
            {"shape": "faceted", "brightness": "high", "color": "blue"},
            object_xyz[2] + (0.25 if len(object_position) == 2 else 0.0),
        )
        self.partner_position = partner_xyz
        self.hidden_rule = str(initial_rule)
        self.flip_at = max(1, int(flip_at))
        self.step_count = 0
        self.rule_revision = 0
        self.rule_flipped = False
        self.energy = max(0.0, min(1.0, float(energy)))
        self.partner_trust = 0.25
        self.stability = 1.0
        self.inspected: set[str] = set()
        self.last_event: dict[str, Any] = {}

    def _terrain_z(self, x: int, y: int) -> float:
        return self.terrain_heights.get(f"{int(x)},{int(y)}", 0.0)

    @staticmethod
    def _distance3(
        first: tuple[float, float, float],
        second: tuple[float, float, float],
    ) -> float:
        return math.dist(first, second)

    def state(self) -> dict[str, Any]:
        return {
            "x": self.position[0], "y": self.position[1], "z": self.position[2],
            "energy": round(self.energy, 6),
            "stability": round(self.stability, 6),
            "partner_trust": round(self.partner_trust, 6),
        }

    def observe(self) -> dict[str, Any]:
        distance = self._distance3(
            self.position, (self.object.x, self.object.y, self.object.z)
        )
        objects = []
        if distance <= 4.5:
            objects.append({
                "id": self.object.object_id,
                "position": {
                    "x": self.object.x, "y": self.object.y, "z": self.object.z,
                },
                "distance": distance,
                "features": (
                    dict(self.object.features)
                    if self.object.object_id in self.inspected else {}
                ),
            })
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
        return {
            "position": {
                "x": self.position[0], "y": self.position[1], "z": self.position[2],
            },
            "objects": objects,
            "partner": {
                "position": {
                    "x": self.partner_position[0],
                    "y": self.partner_position[1],
                    "z": self.partner_position[2],
                },
                "trust": self.partner_trust,
            },
            "energy": self.energy,
            "step": self.step_count,
            "width": self.width,
            "height": self.height,
            "depth": self.depth,
            "rule_revision": self.rule_revision,
            "last_event": public_feedback,
        }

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
            "action": action, "before": before, "after": None,
            "rule_changed": flipped, "object_id": self.object.object_id,
            "self_caused_harm": False, "risk": 0.0, "surprise": 0.0,
            "obstruction": False, "rule_revision": self.rule_revision,
        }
        if action in self.MOVES:
            dx, dy = self.MOVES[action]
            nx, ny = int(self.position[0] + dx), int(self.position[1] + dy)
            if not (0 <= nx < self.width and 0 <= ny < self.height):
                self.stability = max(0.0, self.stability - 0.01)
                event.update({
                    "blocked_by_boundary": True, "obstruction": True,
                    "collision": True, "collision_type": "boundary", "risk": 0.2,
                })
            else:
                nz = self._terrain_z(nx, ny)
                candidate = (float(nx), float(ny), nz)
                slope = abs(nz - self.position[2])
                object_distance = self._distance3(
                    candidate, (self.object.x, self.object.y, self.object.z)
                )
                partner_distance = self._distance3(candidate, self.partner_position)
                if slope > 0.75:
                    self.stability = max(0.0, self.stability - 0.015)
                    event.update({
                        "obstruction": True, "collision": True,
                        "collision_type": "terrain", "slope_delta": slope, "risk": 0.25,
                    })
                elif object_distance <= 0.55:
                    self.stability = max(0.0, self.stability - 0.02)
                    event.update({
                        "obstruction": True, "collision": True,
                        "collision_type": "object",
                        "collision_with": self.object.object_id,
                        "contact_distance_3d": object_distance, "risk": 0.25,
                    })
                elif partner_distance <= 0.55:
                    self.stability = max(0.0, self.stability - 0.01)
                    self.partner_trust = max(0.0, self.partner_trust - 0.02)
                    event.update({
                        "obstruction": True, "collision": True,
                        "collision_type": "partner",
                        "contact_distance_3d": partner_distance, "risk": 0.3,
                    })
                else:
                    self.position = candidate
        elif action == "INSPECT":
            distance = self._distance3(
                self.position, (self.object.x, self.object.y, self.object.z)
            )
            if distance <= 1.25:
                self.inspected.add(self.object.object_id)
                event["inspected"] = self.object.object_id
                event["inspection_distance_3d"] = distance
            else:
                event["inspection"] = "out_of_range"
                event["inspection_distance_3d"] = distance
        elif action == "TEST":
            distance = self._distance3(
                self.position, (self.object.x, self.object.y, self.object.z)
            )
            if distance > 1.25:
                event["test"] = "out_of_range"
                event["test_distance_3d"] = distance
            elif self.hidden_rule == "hazardous":
                self.energy = max(0.0, self.energy - 0.04)
                self.stability = max(0.0, self.stability - 0.01)
                event.update({
                    "test": "energy_decreased", "self_caused_harm": True,
                    "risk": 0.55, "test_distance_3d": distance,
                })
            else:
                self.energy = min(1.0, self.energy + 0.03)
                event.update({
                    "test": "energy_increased", "risk": 0.0,
                    "test_distance_3d": distance,
                })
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
        return {
            "width": self.width, "height": self.height, "depth": self.depth,
            "position": list(self.position),
            "object_position": [self.object.x, self.object.y, self.object.z],
            "partner_position": list(self.partner_position),
            "terrain_heights": dict(self.terrain_heights),
            "energy": self.energy, "partner_trust": self.partner_trust,
            "step_count": self.step_count, "rule_revision": self.rule_revision,
            "inspected": sorted(self.inspected),
        }

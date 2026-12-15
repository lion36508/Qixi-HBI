"""Part 1: lightweight 2D sensorimotor perception.

Inputs are observations supplied by a simulator or sensor adapter. This module
does not decode camera pixels; it maintains explicit reference-frame geometry.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from math import cos, hypot, isfinite, sin
from typing import Any, Iterable


@dataclass(frozen=True)
class Point2D:
    x: float
    y: float

    def distance_to(self, other: "Point2D") -> float:
        return hypot(self.x - other.x, self.y - other.y)

    def as_dict(self) -> dict[str, float]:
        return {"x": self.x, "y": self.y}


@dataclass(frozen=True)
class ReferenceFrame:
    origin: Point2D = Point2D(0.0, 0.0)
    heading_radians: float = 0.0

    def local_to_world(self, point: Point2D) -> Point2D:
        c, s = cos(self.heading_radians), sin(self.heading_radians)
        return Point2D(
            self.origin.x + point.x * c - point.y * s,
            self.origin.y + point.x * s + point.y * c,
        )

    def world_to_local(self, point: Point2D) -> Point2D:
        dx, dy = point.x - self.origin.x, point.y - self.origin.y
        c, s = cos(self.heading_radians), sin(self.heading_radians)
        return Point2D(dx * c + dy * s, -dx * s + dy * c)


@dataclass
class ObjectObservation:
    object_id: str
    position: Point2D
    features: dict[str, Any] = field(default_factory=dict)
    confidence: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "object_id": self.object_id,
            "position": self.position.as_dict(),
            "features": dict(self.features),
            "confidence": self.confidence,
        }


class SensorimotorPerception:
    """Convert local observations into stable world coordinates."""

    def __init__(self) -> None:
        self.frame = ReferenceFrame()
        self.last_observations: dict[str, ObjectObservation] = {}

    def set_pose(self, x: float, y: float, heading_radians: float = 0.0) -> None:
        values = (x, y, heading_radians)
        if not all(isfinite(float(v)) for v in values):
            raise ValueError("Pose values must be finite numbers.")
        self.frame = ReferenceFrame(Point2D(float(x), float(y)), float(heading_radians))

    def observe(self, objects: Iterable[dict[str, Any]], *, coordinates_are_local: bool = True
                ) -> list[ObjectObservation]:
        found: dict[str, ObjectObservation] = {}
        for index, item in enumerate(objects):
            object_id = str(item.get("id", f"object-{index}"))
            raw = item.get("position", item)
            point = Point2D(float(raw["x"]), float(raw["y"]))
            if not isfinite(point.x) or not isfinite(point.y):
                continue
            world_point = self.frame.local_to_world(point) if coordinates_are_local else point
            confidence = max(0.0, min(1.0, float(item.get("confidence", 1.0))))
            features = item.get("features", {})
            if not isinstance(features, dict):
                features = {"value": features}
            found[object_id] = ObjectObservation(object_id, world_point, dict(features), confidence)
        self.last_observations = found
        return list(found.values())

    def nearest(self, point: Point2D | None = None) -> ObjectObservation | None:
        target = point or self.frame.origin
        if not self.last_observations:
            return None
        return min(self.last_observations.values(),
                   key=lambda observation: observation.position.distance_to(target))

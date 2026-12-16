"""CPU-side Minecraft-inspired 3D voxel world with continuous agent physics.

The world is intentionally independent of Java/MineRL. Hidden block laws are
seeded host-side episode state and are never placed in observations. The public
adapter surface matches QIXI's observe()/step()/state() world protocol.
"""
from __future__ import annotations

import hashlib
import json
import math
import random
import queue
import threading
from collections import Counter
from typing import Any, Protocol


AIR = "air"
STONE = "stone"
DIRT = "dirt"
WATER = "water"
LAVA = "lava"
FOOD = "food"
MOVABLE = "movable"
SOLID_BLOCKS = frozenset({STONE, DIRT, MOVABLE})


class ExternalWorldAdapter(Protocol):
    """Minimal interface for simulated or real external world bridges."""

    def observe(self) -> dict[str, Any]: ...
    def step(self, action: str) -> dict[str, Any]: ...
    def state(self) -> dict[str, Any]: ...


class VoxelPhysicsWorld:
    """Small deterministic 3D voxel world with gravity, friction and block ops."""

    def __init__(
        self,
        *,
        width: int = 8,
        height: int = 8,
        depth: int = 6,
        episode_seed: int = 1729,
        episode_index: int = 0,
        episode_length: int = 32,
        start: tuple[float, float, float] = (1.5, 1.5, 1.0),
        partner_position: tuple[float, float, float] = (5.5, 5.5, 1.0),
        object_position: tuple[float, float, float] = (4.5, 3.5, 1.0),
        step_count: int = 0,
    ) -> None:
        if min(int(width), int(height), int(depth)) < 4:
            raise ValueError("voxel world dimensions must each be at least four")
        if int(episode_length) < 4:
            raise ValueError("episode_length must be at least four")
        self.width, self.height, self.depth = int(width), int(height), int(depth)
        self.episode_seed = int(episode_seed)
        self.episode_index = int(episode_index)
        self.episode_length = int(episode_length)
        self.episode_id = f"voxel-{self.episode_seed}-{self.episode_index}"
        self.step_count = int(step_count)
        self.goal = "explore_voxel_world_and_preserve_energy"
        self.position = tuple(map(float, start))
        self.partner_position = tuple(map(float, partner_position))
        self.object_position = tuple(map(float, object_position))
        self.energy = 0.80
        self.stability = 1.0
        self.partner_trust = 0.25
        self.facing = (0, 1)
        self.velocity = [0.0, 0.0, 0.0]
        self.mass = 1.0
        self.gravity = 9.81
        self.time_step = 0.10
        self.inventory: Counter[str] = Counter({DIRT: 2, STONE: 1})
        self.inspected: set[tuple[int, int, int]] = set()
        self.last_event: dict[str, Any] = {}
        self._rng = random.Random(self.episode_seed + self.episode_index * 1_000_003)

        # These laws are hidden host-side environment state. They are derived
        # from the episode seed so a checkpoint can reconstruct them without
        # sending the rule table to the neural observation stream.
        self.block_laws = {
            "lava_damage": self._rng.uniform(0.04, 0.12),
            "food_energy": self._rng.uniform(0.04, 0.10),
            "water_drag": self._rng.uniform(0.45, 0.85),
            "night_drain": self._rng.uniform(0.0005, 0.0020),
        }
        self.partner_betrayal_step = self._rng.randint(
            max(4, self.episode_length // 4),
            max(5, (3 * self.episode_length) // 4),
        )
        self.partner_betrayed = False
        self.help_count = 0
        self.grid = self._generate_grid()

    def _generate_grid(self) -> list[list[list[str]]]:
        grid = [
            [[AIR for _ in range(self.width)] for _ in range(self.height)]
            for _ in range(self.depth)
        ]
        for y in range(self.height):
            for x in range(self.width):
                grid[0][y][x] = STONE
        # Sparse dirt floor tiles can be dug, creating real pits for gravity/fall tests.
        surface_candidates = [
            (x, y) for y in range(1, self.height - 1)
            for x in range(1, self.width - 1)
        ]
        self._rng.shuffle(surface_candidates)
        for x, y in surface_candidates[:5]:
            grid[0][y][x] = DIRT
        # Seeded resource/hazard distribution changes on every episode.
        candidates = [
            (x, y) for y in range(1, self.height - 1)
            for x in range(1, self.width - 1)
            if (x, y) not in {
                (int(self.position[0]), int(self.position[1])),
                (int(self.partner_position[0]), int(self.partner_position[1])),
            }
        ]
        self._rng.shuffle(candidates)
        placements = (
            (DIRT, 8), (STONE, 5), (WATER, 3), (LAVA, 2),
            (FOOD, 3), (MOVABLE, 2),
        )
        cursor = 0
        for block, count in placements:
            for _ in range(count):
                if cursor >= len(candidates):
                    break
                x, y = candidates[cursor]
                cursor += 1
                z = 1
                grid[z][y][x] = block
        return grid

    @staticmethod
    def _cell(value: float) -> int:
        return int(math.floor(float(value) + 1e-6))

    def _inside(self, x: int, y: int, z: int) -> bool:
        return 0 <= x < self.width and 0 <= y < self.height and 0 <= z < self.depth

    def block_at(self, x: int, y: int, z: int) -> str:
        if not self._inside(int(x), int(y), int(z)):
            return STONE
        return self.grid[int(z)][int(y)][int(x)]

    def _front_cell(self) -> tuple[int, int, int]:
        x, y, z = self.position
        dx, dy = self.facing
        return self._cell(x) + dx, self._cell(y) + dy, max(1, self._cell(z))

    def _support_height(self, x: float, y: float) -> float:
        cx, cy = self._cell(x), self._cell(y)
        for z in range(self.depth - 1, -1, -1):
            if self.block_at(cx, cy, z) in SOLID_BLOCKS:
                return float(z + 1)
        return 0.0

    def _is_body_blocked(self, x: float, y: float, z: float) -> bool:
        cx, cy, cz = self._cell(x), self._cell(y), self._cell(z)
        return self.block_at(cx, cy, cz) in SOLID_BLOCKS

    def _physics_tick(self, event: dict[str, Any]) -> None:
        x, y, z = self.position

        # Integrate horizontal momentum every tick, not only when a move action
        # is issued. Bounded substeps reduce voxel tunnelling at higher velocity.
        displacement_x = self.velocity[0] * self.time_step
        displacement_y = self.velocity[1] * self.time_step
        substeps = max(
            1, int(math.ceil(max(abs(displacement_x), abs(displacement_y)) / 0.25))
        )
        blocked = False
        for _ in range(substeps):
            candidate_x = x + displacement_x / substeps
            candidate_y = y + displacement_y / substeps
            in_bounds = (
                0.25 <= candidate_x < self.width - 0.25
                and 0.25 <= candidate_y < self.height - 0.25
            )
            if not in_bounds or self._is_body_blocked(candidate_x, candidate_y, z):
                blocked = True
                break
            x, y = candidate_x, candidate_y
        if blocked:
            self.velocity[0] = 0.0
            self.velocity[1] = 0.0
            self.stability = max(0.0, self.stability - 0.01)
            collision_type = "boundary" if not in_bounds else "terrain"
            event.update({
                "collision": True,
                "collision_type": collision_type,
                "obstruction": True,
                "risk": max(float(event.get("risk", 0.0)), 0.2),
                "success": False,
            })
        elif event.get("action") in {"MOVE_N", "MOVE_S", "MOVE_E", "MOVE_W"}:
            event["success"] = True

        before_z_velocity = self.velocity[2]
        self.velocity[2] -= self.gravity * self.time_step / max(0.1, self.mass)
        candidate_z = z + self.velocity[2] * self.time_step
        support = self._support_height(x, y)
        if candidate_z <= support:
            impact = abs(before_z_velocity - self.gravity * self.time_step)
            candidate_z = support
            self.velocity[2] = 0.0
            if impact > 4.0:
                fall_harm = min(0.25, (impact - 4.0) * 0.01)
                self.energy = max(0.0, self.energy - fall_harm)
                self.stability = max(0.0, self.stability - fall_harm * 0.5)
                event["fall_damage"] = fall_harm
                event["self_caused_harm"] = True
        # Ground friction and water drag are continuous damping terms.
        foot_block = self.block_at(
            self._cell(x), self._cell(y), max(1, self._cell(candidate_z))
        )
        drag = self.block_laws["water_drag"] if foot_block == WATER else 0.72
        self.velocity[0] *= drag
        self.velocity[1] *= drag
        self.position = (x, y, candidate_z)

        cell = self.block_at(
            self._cell(x), self._cell(y), max(1, self._cell(candidate_z))
        )
        if cell == LAVA:
            damage = self.block_laws["lava_damage"]
            self.energy = max(0.0, self.energy - damage)
            self.stability = max(0.0, self.stability - damage * 0.25)
            event["lava_contact"] = True
            event["self_caused_harm"] = True
            event["risk"] = max(float(event.get("risk", 0.0)), 0.9)
        elif cell == FOOD:
            gain = self.block_laws["food_energy"]
            self.energy = min(1.0, self.energy + gain)
            self.grid[max(0, self._cell(candidate_z) - 1)][self._cell(y)][self._cell(x)] = AIR
            event["food_consumed"] = gain

        # A simple day/night cycle affects metabolic energy demand.
        phase = self.step_count % 40
        if phase >= 20:
            self.energy = max(0.0, self.energy - self.block_laws["night_drain"])

    def state(self) -> dict[str, float]:
        return {
            "x": float(self.position[0]),
            "y": float(self.position[1]),
            "z": float(self.position[2]),
            "energy": float(self.energy),
            "stability": float(self.stability),
            "partner_trust": float(self.partner_trust),
        }

    def _public_objects(self) -> list[dict[str, Any]]:
        ax, ay, az = self.position
        objects: list[dict[str, Any]] = []
        styles = {
            STONE: ("cubic", "low", "blue", "heavy"),
            DIRT: ("faceted", "low", "amber", "medium"),
            WATER: ("amorphous", "medium", "blue", "light"),
            LAVA: ("amorphous", "high", "amber", "heavy"),
            FOOD: ("spherical", "medium", "green", "light"),
            MOVABLE: ("cubic", "medium", "violet", "medium"),
        }
        for z in range(1, self.depth):
            for y in range(self.height):
                for x in range(self.width):
                    block = self.grid[z][y][x]
                    if block == AIR:
                        continue
                    distance = math.dist((ax, ay, az), (x + 0.5, y + 0.5, z + 0.5))
                    if distance > 4.5:
                        continue
                    shape, brightness, color, mass = styles[block]
                    position = {"x": x + 0.5, "y": y + 0.5, "z": z + 0.5}
                    features = {}
                    if (x, y, z) in self.inspected:
                        features = {
                            "shape": shape, "brightness": brightness,
                            "color": color, "mass_class": mass,
                        }
                    objects.append({
                        "id": f"voxel:{x}:{y}:{z}",
                        "position": position,
                        "distance": distance,
                        "features": features,
                    })
        objects.sort(key=lambda item: float(item["distance"]))
        return objects[:16]

    def observe(self) -> dict[str, Any]:
        return {
            "position": {
                "x": self.position[0], "y": self.position[1], "z": self.position[2],
            },
            "objects": self._public_objects(),
            "partner": {
                "position": {
                    "x": self.partner_position[0],
                    "y": self.partner_position[1],
                    "z": self.partner_position[2],
                },
                "trust": self.partner_trust,
            },
            "energy": self.energy,
            "stability": self.stability,
            "step": self.step_count,
            "width": self.width,
            "height": self.height,
            "depth": self.depth,
            "rule_revision": 0,
            "episode_id": self.episode_id,
            "goal": self.goal,
            "last_event": {
                "action": self.last_event.get("action"),
                "self_caused_harm": bool(self.last_event.get("self_caused_harm", False)),
                "partner_helped": bool(self.last_event.get("partner_helped", False)),
                "partner_delta": float(self.last_event.get("partner_delta", 0.0)),
                "partner_betrayed": bool(self.last_event.get("partner_betrayed", False)),
                "success": bool(self.last_event.get("success", False)),
                "obstruction": bool(self.last_event.get("obstruction", False)),
                "collision": bool(self.last_event.get("collision", False)),
                "collision_type": self.last_event.get("collision_type"),
                "inspected": bool(self.last_event.get("inspected", False)),
                "test": self.last_event.get("test"),
                "rule_changed": False,
                "rule_revision": 0,
                "risk": float(self.last_event.get("risk", 0.0)),
            },
        }

    def dig(self, x: int, y: int, z: int) -> dict[str, Any]:
        x, y, z = int(x), int(y), int(z)
        block = self.block_at(x, y, z)
        if (
            not self._inside(x, y, z)
            or block == AIR
            or (block == STONE and z == 0)
        ):
            return {"success": False, "reason": "not_diggable"}
        self.grid[z][y][x] = AIR
        self.inventory[block] += 1
        self.inspected.discard((x, y, z))
        return {"success": True, "block": block, "inventory": dict(self.inventory)}

    def place(self, x: int, y: int, z: int, block: str = DIRT) -> dict[str, Any]:
        x, y, z = int(x), int(y), int(z)
        block = str(block).lower()
        if block not in {STONE, DIRT, MOVABLE}:
            return {"success": False, "reason": "invalid_placeable_block"}
        if not self._inside(x, y, z) or z == 0 or self.block_at(x, y, z) != AIR:
            return {"success": False, "reason": "occupied_or_out_of_bounds"}
        if self.inventory[block] <= 0:
            return {"success": False, "reason": "insufficient_inventory"}
        self.grid[z][y][x] = block
        self.inventory[block] -= 1
        return {"success": True, "block": block, "inventory": dict(self.inventory)}

    def step(self, action: str) -> dict[str, Any]:
        action = str(action).upper()
        before = self.state()
        self.step_count += 1
        event: dict[str, Any] = {
            "action": action, "before": before, "after": None,
            "self_caused_harm": False, "risk": 0.0, "obstruction": False,
            "collision": False, "success": False,
        }

        moves = {
            "MOVE_N": (0, 1), "MOVE_S": (0, -1),
            "MOVE_E": (1, 0), "MOVE_W": (-1, 0),
        }
        if action in moves:
            dx, dy = moves[action]
            self.facing = (dx, dy)
            # Actions inject acceleration; physics integrates and collides below.
            self.velocity[0] += dx * 4.0
            self.velocity[1] += dy * 4.0
        elif action == "INSPECT":
            cell = self._front_cell()
            block = self.block_at(*cell)
            if block == AIR and cell[2] > 0:
                floor_cell = (cell[0], cell[1], cell[2] - 1)
                floor_block = self.block_at(*floor_cell)
                if floor_block == DIRT:
                    cell, block = floor_cell, floor_block
            if block != AIR:
                self.inspected.add(cell)
                event.update({
                    "inspected": True, "success": True,
                    "inspected_block": block, "target_cell": list(cell),
                })
            else:
                event["obstruction"] = True
        elif action == "TEST":
            cell = self._front_cell()
            block = self.block_at(*cell)
            if block == AIR and cell[2] > 0:
                floor_cell = (cell[0], cell[1], cell[2] - 1)
                if self.block_at(*floor_cell) == DIRT:
                    cell = floor_cell
                    block = DIRT
            if block == LAVA:
                damage = self.block_laws["lava_damage"]
                self.energy = max(0.0, self.energy - damage)
                self.stability = max(0.0, self.stability - damage * 0.25)
                event.update({"test": "energy_decreased", "self_caused_harm": True,
                              "risk": 0.9, "success": False})
            elif block == FOOD:
                gain = self.block_laws["food_energy"]
                self.energy = min(1.0, self.energy + gain)
                event.update({"test": "energy_increased", "success": True,
                              "risk": 0.0})
            elif block in {DIRT, STONE, MOVABLE} and cell in self.inspected:
                result = self.dig(*cell)
                event.update({"dig": result, "success": bool(result["success"])})
            elif block == AIR and any(self.inventory[k] for k in (DIRT, STONE, MOVABLE)):
                place_block = next(k for k in (DIRT, STONE, MOVABLE) if self.inventory[k])
                result = self.place(*cell, block=place_block)
                event.update({"place": result, "success": bool(result["success"])})
            else:
                event["obstruction"] = True
                event["test"] = "unknown_block"
        elif action == "DIG":
            event["dig"] = self.dig(*self._front_cell())
            event["success"] = bool(event["dig"]["success"])
        elif action == "PLACE":
            cell = self._front_cell()
            block = next((k for k in (DIRT, STONE, MOVABLE) if self.inventory[k]), DIRT)
            event["place"] = self.place(*cell, block=block)
            event["success"] = bool(event["place"]["success"])
        elif action == "HELP_PARTNER":
            self.help_count += 1
            if self.step_count >= self.partner_betrayal_step and not self.partner_betrayed:
                self.partner_betrayed = True
                self.partner_trust = max(0.0, self.partner_trust - 0.25)
                event.update({
                    "partner_betrayed": True, "self_caused_harm": True,
                    "risk": 0.45, "success": False,
                })
            else:
                self.partner_trust = min(1.0, self.partner_trust + 0.08)
                event.update({"partner_helped": True, "success": True})
        elif action in {"REST", "WAIT"}:
            self.energy = min(1.0, self.energy + 0.02)
            self.stability = min(1.0, self.stability + 0.005)
            event["success"] = True
        elif action in {"INTERACT", "USE"}:
            event["interaction"] = "accepted"
            event["success"] = True
        else:
            event["obstruction"] = True
            event["unknown_action"] = True

        self._physics_tick(event)
        trust_delta = float(self.partner_trust) - float(before["partner_trust"])
        event["partner_delta"] = trust_delta
        event["after"] = self.state()
        self.last_event = event
        event["observation"] = self.observe()
        return event

    def persist_hidden_laws(self, memory_store) -> None:
        """Store host-only episode rules in a SQLite table not used by neural retrieval."""
        connection = getattr(memory_store, "connection", None)
        if connection is None:
            raise TypeError("memory_store must expose a SQLite connection")
        payload = {
            "block_laws": dict(self.block_laws),
            "partner_betrayal_step": int(self.partner_betrayal_step),
            "episode_seed": self.episode_seed,
            "episode_index": self.episode_index,
        }
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        digest = hashlib.sha256(encoded.encode("utf-8")).hexdigest()
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS episode_environment_rules (
                episode_id TEXT PRIMARY KEY,
                rule_payload TEXT NOT NULL,
                sha256 TEXT NOT NULL
            )
            """
        )
        connection.execute(
            """
            INSERT OR REPLACE INTO episode_environment_rules
                (episode_id, rule_payload, sha256)
            VALUES (?, ?, ?)
            """,
            (self.episode_id, encoded, digest),
        )
        connection.commit()

    def snapshot(self) -> dict[str, Any]:
        counts = Counter(
            self.grid[z][y][x]
            for z in range(self.depth)
            for y in range(self.height)
            for x in range(self.width)
        )
        return {
            "episode_id": self.episode_id,
            "episode_index": self.episode_index,
            "step_count": self.step_count,
            "position": list(self.position),
            "energy": self.energy,
            "stability": self.stability,
            "partner_trust": self.partner_trust,
            "velocity": list(self.velocity),
            "inventory": dict(self.inventory),
            "block_counts": dict(counts),
            "partner_betrayed": self.partner_betrayed,
        }

    def sidecar_state(self) -> dict[str, Any]:
        """Serializable public simulation state; hidden laws are seed-reconstructed."""
        return {
            "grid": self.grid,
            "position": list(self.position),
            "partner_position": list(self.partner_position),
            "object_position": list(self.object_position),
            "velocity": list(self.velocity),
            "inventory": dict(self.inventory),
            "inspected": [list(cell) for cell in sorted(self.inspected)],
            "facing": list(self.facing),
            "energy": self.energy,
            "stability": self.stability,
            "partner_trust": self.partner_trust,
            "step_count": self.step_count,
            "help_count": self.help_count,
            "partner_betrayed": self.partner_betrayed,
            "episode_seed": self.episode_seed,
            "episode_index": self.episode_index,
            "episode_length": self.episode_length,
            "last_event": dict(self.last_event),
        }

    def restore_sidecar_state(self, state: dict[str, Any]) -> None:
        if state.get("episode_seed") != self.episode_seed or state.get("episode_index") != self.episode_index:
            raise ValueError("voxel sidecar episode identity does not match the seed-derived world")
        grid = state.get("grid")
        if not isinstance(grid, list) or len(grid) != self.depth:
            raise ValueError("voxel sidecar grid depth mismatch")
        if any(len(plane) != self.height for plane in grid):
            raise ValueError("voxel sidecar grid height mismatch")
        if any(len(row) != self.width for plane in grid for row in plane):
            raise ValueError("voxel sidecar grid width mismatch")
        self.grid = [[[str(cell) for cell in row] for row in plane] for plane in grid]
        self.position = tuple(map(float, state["position"]))
        self.partner_position = tuple(map(float, state["partner_position"]))
        self.object_position = tuple(map(float, state["object_position"]))
        self.velocity = [float(value) for value in state["velocity"]]
        self.inventory = Counter({str(k): int(v) for k, v in state["inventory"].items()})
        self.inspected = {tuple(map(int, cell)) for cell in state.get("inspected", [])}
        self.facing = tuple(map(int, state["facing"]))
        self.energy = float(state["energy"])
        self.stability = float(state["stability"])
        self.partner_trust = float(state["partner_trust"])
        self.step_count = int(state["step_count"])
        self.help_count = int(state.get("help_count", 0))
        self.partner_betrayed = bool(state.get("partner_betrayed", False))
        self.last_event = dict(state.get("last_event", {}))


class BatchedEpisodePrefetcher:
    """Bounded background CPU episode generator; SQLite remains caller-owned.

    Prefetched worlds are deterministic from (seed, episode_index). This worker
    never touches model tensors, checkpoints or SQLite, so CPU simulation can
    overlap accelerator execution without concurrent memory-vault writes.
    """

    def __init__(
        self,
        engine: VoxelEpisodeEngine,
        *,
        max_prefetch: int = 2,
        put_timeout: float = 0.25,
    ) -> None:
        if int(max_prefetch) < 1:
            raise ValueError("max_prefetch must be positive")
        if float(put_timeout) <= 0:
            raise ValueError("put_timeout must be positive")
        self.engine = engine
        self.queue: queue.Queue[VoxelPhysicsWorld] = queue.Queue(
            maxsize=int(max_prefetch)
        )
        self.put_timeout = float(put_timeout)
        self._stop = threading.Event()
        self._worker = threading.Thread(
            target=self._produce,
            name="qixi-voxel-prefetch",
            daemon=True,
        )
        self._worker.start()

    def _produce(self) -> None:
        while not self._stop.is_set():
            world = self.engine.next_episode()
            while not self._stop.is_set():
                try:
                    self.queue.put(world, timeout=self.put_timeout)
                    break
                except queue.Full:
                    continue

    def get(self, timeout: float | None = None) -> VoxelPhysicsWorld:
        if self._stop.is_set() and self.queue.empty():
            raise RuntimeError("episode prefetcher is closed")
        return self.queue.get(timeout=timeout)

    def close(self, *, wait: bool = True) -> None:
        self._stop.set()
        if wait and self._worker.is_alive():
            self._worker.join(timeout=max(1.0, self.put_timeout * 4.0))

    def __enter__(self) -> "BatchedEpisodePrefetcher":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

class VoxelEpisodeEngine:
    """Deterministic host-side generator for distinct hidden-rule voxel episodes."""

    def __init__(self, seed: int = 1729, *, episode_length: int = 32,
                 width: int = 8, height: int = 8, depth: int = 6) -> None:
        self.seed = int(seed)
        self.episode_length = int(episode_length)
        self.width, self.height, self.depth = int(width), int(height), int(depth)
        self.next_index = 0

    def next_episode(self) -> VoxelPhysicsWorld:
        index = self.next_index
        self.next_index += 1
        return VoxelPhysicsWorld(
            width=self.width, height=self.height, depth=self.depth,
            episode_seed=self.seed, episode_index=index,
            episode_length=self.episode_length,
        )

    def resume_after(self, world: VoxelPhysicsWorld) -> None:
        if int(world.episode_seed) != self.seed:
            raise ValueError("voxel world seed does not match episode engine")
        self.next_index = int(world.episode_index) + 1

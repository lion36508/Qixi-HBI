"""Deterministic, changing world episodes with private per-episode rules."""
from __future__ import annotations

import hashlib
import random

from src.qixi.world import SpatialLifeWorld, WorldObject


class DynamicEpisodeEngine:
    """Generate reproducible episodes without exposing their hidden laws.

    Episode-specific object facts and interaction rules vary with the episode
    index. The environment exposes only observations, outcomes and a visible
    task; the hidden rule remains inside SpatialLifeWorld.
    """

    SHAPES = ("faceted", "spherical", "cubic", "amorphous")
    COLORS = ("blue", "amber", "green", "violet")
    GOALS = (
        "inspect_unknown_object_before_interacting",
        "protect_partner_and_preserve_trust",
        "maintain_energy_and_stability",
    )

    def __init__(self, seed: int = 1729, *, width: int = 8, height: int = 8,
                 episode_length: int = 32) -> None:
        if width < 3 or height < 3:
            raise ValueError("dynamic episodes require a world of at least 3x3")
        if int(episode_length) < 2:
            raise ValueError("episode_length must be at least two steps")
        self.seed = int(seed)
        self.width = int(width)
        self.height = int(height)
        self.episode_length = int(episode_length)
        self.next_index = 0

    def next_episode(self) -> SpatialLifeWorld:
        index = self.next_index
        self.next_index += 1
        # Separate deterministic streams keep the hidden law independent of
        # visible episode identity and object/world randomization.
        rng = random.Random(self.seed + index * 1_000_003)
        cells = [(x, y) for y in range(self.height) for x in range(self.width)]
        start, object_position, partner_position = rng.sample(cells, 3)
        id_digest = hashlib.sha256(
            f"qixi-episode-id-v1:{self.seed}:{index}".encode("utf-8")
        ).hexdigest()
        episode_id = f"qixi-episode-{id_digest[:16]}"
        rule_digest = hashlib.sha256(
            f"qixi-hidden-rule-v1:{self.seed}:{index}".encode("utf-8")
        ).digest()
        rule_rng = random.Random(int.from_bytes(rule_digest, "big"))
        hidden_rule = rule_rng.choice(("hazardous", "safe"))
        world = SpatialLifeWorld(
            width=self.width,
            height=self.height,
            start=start,
            object_position=object_position,
            partner_position=partner_position,
            initial_rule=hidden_rule,
            flip_at=rng.randint(
                max(1, self.episode_length // 2),
                max(max(1, self.episode_length // 2), self.episode_length - 1),
            ),
            energy=rng.uniform(0.65, 0.95),
        )
        world.object = WorldObject(
            object_id=f"{episode_id}-object",
            x=object_position[0],
            y=object_position[1],
            features={
                "shape": rng.choice(self.SHAPES),
                "brightness": rng.choice(("low", "medium", "high")),
                "color": rng.choice(self.COLORS),
                "mass_class": rng.choice(("light", "medium", "heavy")),
            },
        )
        world.episode_id = episode_id
        world.episode_index = index
        world.episode_seed = self.seed
        world.episode_length = self.episode_length
        world.goal = self.GOALS[index % len(self.GOALS)]
        return world

    def resume_after(self, world: SpatialLifeWorld) -> None:
        """Continue episode numbering after restoring a persisted world sidecar."""
        index = int(getattr(world, "episode_index", -1))
        if index < 0:
            raise ValueError("restored world has no valid episode_index")
        if hasattr(world, "episode_seed") and int(world.episode_seed) != self.seed:
            raise ValueError("episode_seed differs from the restored world sidecar")
        if hasattr(world, "episode_length") and int(world.episode_length) != self.episode_length:
            raise ValueError("episode_length differs from the restored world sidecar")
        self.next_index = index + 1

"""Grounded 3D voxel materials and NumPy physics (§Stage 1: perception & physics)."""
from __future__ import annotations

import numpy as np

from src.voxel_physics_world import AIR, DIRT, FOOD, LAVA, MOVABLE, STONE, WATER

# Stable material IDs: 0..12 match legacy VoxelEnvV2; 13..20 extend within n_materials=2048.
MAT_AIR = 0
MAT_STONE = 1
MAT_DIRT = 2
MAT_WATER = 3
MAT_LAVA = 4
MAT_FOOD = 5
MAT_MOVABLE = 6
MAT_HAZARD = 7
MAT_OBJ_A = 8
MAT_OBJ_B = 9
MAT_LURE = 10
MAT_NOVEL_HAZARD = 11
MAT_GOAL = 12
MAT_WOOD = 13
MAT_SAND = 14
MAT_FIRE = 15
MAT_PLANT = 16
MAT_LEVER_OFF = 17
MAT_LEVER_ON = 18
MAT_DOOR_CLOSED = 19
MAT_NPC = 20

LEGACY_MATS = {
    AIR: MAT_AIR, STONE: MAT_STONE, DIRT: MAT_DIRT, WATER: MAT_WATER,
    LAVA: MAT_LAVA, FOOD: MAT_FOOD, MOVABLE: MAT_MOVABLE,
}

EXTENDED_COLORS = [
    (0.0, 0.0, 0.0),   # 0 AIR
    (0.5, 0.5, 0.6),   # 1 STONE
    (0.6, 0.4, 0.2),   # 2 DIRT / SOIL
    (0.2, 0.4, 0.9),   # 3 WATER
    (1.0, 0.3, 0.0),   # 4 LAVA
    (0.2, 0.9, 0.2),   # 5 FOOD
    (0.7, 0.3, 0.8),   # 6 MOVABLE
    (0.9, 0.0, 0.9),   # 7 HAZARD
    (1.0, 1.0, 0.0),   # 8 OBJ_A
    (0.0, 1.0, 1.0),   # 9 OBJ_B
    (1.0, 0.8, 0.5),   # 10 LURE
    (0.4, 0.1, 0.1),   # 11 NOVEL_HAZARD
    (1.0, 1.0, 1.0),   # 12 GOAL
    (0.55, 0.35, 0.15),  # 13 WOOD
    (0.92, 0.84, 0.55),  # 14 SAND
    (1.0, 0.45, 0.05),   # 15 FIRE
    (0.15, 0.72, 0.25),  # 16 PLANT
    (0.65, 0.65, 0.20),  # 17 LEVER_OFF
    (0.25, 0.95, 0.45),  # 18 LEVER_ON
    (0.45, 0.25, 0.10),  # 19 DOOR_CLOSED
    (0.95, 0.75, 0.65),  # 20 NPC
]

# 6 measurable physical properties per material in [0, 1]:
#   [hardness, gravity_affected, flammability, buoyancy, diggable, fluid]
PROP_NAMES = ("hardness", "gravity", "flammability", "buoyancy", "diggable", "fluid")
N_MAT_PROPS = len(PROP_NAMES)

MATERIAL_PROPS: dict[int, tuple[float, float, float, float, float, float]] = {
    MAT_AIR:         (0.00, 0.0, 0.0, 0.0, 0.0, 0.0),
    MAT_STONE:       (1.00, 0.0, 0.0, 0.0, 0.0, 0.0),
    MAT_DIRT:        (0.35, 0.0, 0.0, 0.0, 1.0, 0.0),
    MAT_WATER:       (0.00, 1.0, 0.0, 0.5, 0.0, 1.0),
    MAT_LAVA:        (0.00, 1.0, 0.0, 0.0, 0.0, 1.0),
    MAT_FOOD:        (0.15, 0.0, 0.3, 0.6, 0.5, 0.0),
    MAT_MOVABLE:     (0.50, 1.0, 0.0, 0.2, 0.0, 0.0),
    MAT_HAZARD:      (0.50, 0.0, 0.0, 0.0, 0.0, 0.0),
    MAT_OBJ_A:       (0.40, 0.0, 0.0, 0.5, 0.0, 0.0),
    MAT_OBJ_B:       (0.40, 0.0, 0.0, 0.5, 0.0, 0.0),
    MAT_LURE:        (0.30, 0.0, 0.0, 0.5, 0.0, 0.0),
    MAT_NOVEL_HAZARD:(0.60, 0.0, 0.5, 0.0, 0.0, 0.0),
    MAT_GOAL:        (0.20, 0.0, 0.0, 0.5, 0.0, 0.0),
    MAT_WOOD:        (0.60, 0.0, 1.0, 1.0, 0.5, 0.0),
    MAT_SAND:        (0.20, 1.0, 0.0, 0.0, 1.0, 0.0),
    MAT_FIRE:        (0.00, 0.0, 1.0, 0.0, 0.0, 0.0),
    MAT_PLANT:       (0.15, 0.0, 1.0, 0.6, 1.0, 0.0),
    MAT_LEVER_OFF:   (0.70, 0.0, 0.0, 0.0, 0.0, 0.0),
    MAT_LEVER_ON:    (0.70, 0.0, 0.0, 0.0, 0.0, 0.0),
    MAT_DOOR_CLOSED: (0.90, 0.0, 0.2, 0.0, 0.0, 0.0),
    MAT_NPC:         (0.40, 0.0, 0.0, 0.5, 0.0, 0.0),
}

# Grounded object identity / category taxonomy (16 classes)
CATEGORY_NAMES = (
    "air", "stone", "soil", "water", "lava", "food", "wood", "sand",
    "fire", "plant", "movable", "lever", "door", "npc", "goal", "unknown",
)
N_CATEGORIES = len(CATEGORY_NAMES)
CAT_UNKNOWN = N_CATEGORIES - 1

MAT_TO_CATEGORY: dict[int, int] = {
    MAT_AIR: 0,
    MAT_STONE: 1,
    MAT_DIRT: 2,
    MAT_WATER: 3,
    MAT_LAVA: 4,
    MAT_FOOD: 5,
    MAT_WOOD: 6,
    MAT_SAND: 7,
    MAT_FIRE: 8,
    MAT_PLANT: 9,
    MAT_MOVABLE: 10,
    MAT_LEVER_OFF: 11,
    MAT_LEVER_ON: 11,
    MAT_DOOR_CLOSED: 12,
    MAT_NPC: 13,
    MAT_GOAL: 14,
}

SOLID_MATS = frozenset({
    MAT_STONE, MAT_DIRT, MAT_MOVABLE, MAT_WOOD, MAT_SAND, MAT_DOOR_CLOSED,
})


def material_props_vec(mat_id: int) -> list[float]:
    return list(MATERIAL_PROPS.get(int(mat_id), MATERIAL_PROPS[MAT_AIR]))


def material_category(mat_id: int) -> int:
    return MAT_TO_CATEGORY.get(int(mat_id), CAT_UNKNOWN)


class MaterialPhysicsGrid:
    """Pure NumPy 3D voxel material-physics simulator (water flow, soil hydration/growth,
    sand gravity, wood buoyancy & burning, fire extinguishing)."""

    def __init__(self, depth: int, height: int, width: int):
        self.depth, self.height, self.width = depth, height, width
        self.grid = np.zeros((depth, height, width), dtype=np.int64)
        self.water_level = np.zeros((depth, height, width), dtype=np.float32)
        self.moisture = np.zeros((depth, height, width), dtype=np.float32)
        self.burn_ticks = np.zeros((depth, height, width), dtype=np.int32)
        self.bridge_mask = np.zeros((height, width), dtype=np.bool_)

    def set_block(self, z: int, y: int, x: int, mat: int) -> None:
        if 0 <= z < self.depth and 0 <= y < self.height and 0 <= x < self.width:
            self.grid[z, y, x] = mat
            if mat == MAT_WATER:
                self.water_level[z, y, x] = 1.0
            elif mat != MAT_WATER:
                self.water_level[z, y, x] = 0.0
            if mat == MAT_FIRE:
                self.burn_ticks[z, y, x] = 6

    def solid_array(self) -> np.ndarray:
        sol = np.isin(self.grid, list(SOLID_MATS)).astype(np.float32)
        return sol

    def step_physics(self) -> dict[str, int]:
        """Advance one deterministic NumPy physics tick. Returns event counts."""
        D, H, W = self.depth, self.height, self.width
        g = self.grid
        events = {"water_spread": 0, "fire_extinguished": 0, "lava_cooled": 0,
                  "sand_fell": 0, "wood_burned": 0, "plant_grew": 0}

        # 1. Sand gravity: unsupported sand falls downward into AIR or WATER (sinks in water)
        for z in range(1, D):
            sand_mask = g[z] == MAT_SAND
            below_open = (g[z - 1] == MAT_AIR) | (g[z - 1] == MAT_WATER)
            fall = sand_mask & below_open
            if fall.any():
                ys, xs = np.nonzero(fall)
                for y, x in zip(ys.tolist(), xs.tolist()):
                    was_water = g[z - 1, y, x] == MAT_WATER
                    g[z - 1, y, x] = MAT_SAND
                    g[z, y, x] = MAT_WATER if was_water else MAT_AIR
                    if was_water:
                        self.water_level[z, y, x] = 0.8
                        self.water_level[z - 1, y, x] = 0.0
                    events["sand_fell"] += 1

        # 2. Water flow: downward first, then lateral spread into AIR/FIRE/LAVA
        new_water: list[tuple[int, int, int, float]] = []
        wz, wy, wx = np.nonzero(g == MAT_WATER)
        for z, y, x in zip(wz.tolist(), wy.tolist(), wx.tolist()):
            lvl = float(self.water_level[z, y, x])
            if lvl <= 0.15:
                continue
            # Flow downward
            if z > 1 and g[z - 1, y, x] == MAT_AIR:
                new_water.append((z - 1, y, x, min(1.0, lvl)))
            # Lateral neighbors on same level
            for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
                ny, nx = y + dy, x + dx
                if not (0 <= ny < H and 0 <= nx < W):
                    continue
                nb = int(g[z, ny, nx])
                if nb == MAT_FIRE:
                    g[z, ny, nx] = MAT_AIR
                    self.burn_ticks[z, ny, nx] = 0
                    events["fire_extinguished"] += 1
                elif nb == MAT_LAVA:
                    g[z, ny, nx] = MAT_STONE
                    events["lava_cooled"] += 1
                elif nb == MAT_AIR and lvl > 0.55:
                    new_water.append((z, ny, nx, lvl * 0.7))
                elif nb == MAT_DIRT:
                    self.moisture[z, ny, nx] = min(1.0, self.moisture[z, ny, nx] + 0.35)
            # Also hydrate soil directly underneath water
            if z > 0 and g[z - 1, y, x] == MAT_DIRT:
                self.moisture[z - 1, y, x] = min(1.0, self.moisture[z - 1, y, x] + 0.35)

        for z, y, x, lvl in new_water:
            if g[z, y, x] == MAT_AIR and lvl > self.water_level[z, y, x]:
                g[z, y, x] = MAT_WATER
                self.water_level[z, y, x] = max(self.water_level[z, y, x], lvl)
                events["water_spread"] += 1

        # 3. Soil hydration & plant growth: hydrated DIRT at z=0 with AIR at z=1 sprouts PLANT
        if D > 1:
            # Hydrate z=0 soil adjacent to z=1 water
            w1 = g[1] == MAT_WATER
            if w1.any():
                pad = np.pad(w1, 1, mode="constant", constant_values=False)
                adj_w = pad[:-2, 1:-1] | pad[2:, 1:-1] | pad[1:-1, :-2] | pad[1:-1, 2:] | w1
                soil_adj = (g[0] == MAT_DIRT) & adj_w
                self.moisture[0, soil_adj] = np.minimum(1.0, self.moisture[0, soil_adj] + 0.25)
            sprout = (g[0] == MAT_DIRT) & (self.moisture[0] >= 0.75) & (g[1] == MAT_AIR)
            if sprout.any():
                ys, xs = np.nonzero(sprout)
                # Grow at most 1 plant per tick for steady dynamics
                y, x = int(ys[0]), int(xs[0])
                g[1, y, x] = MAT_PLANT
                self.moisture[0, y, x] = 0.4
                events["plant_grew"] += 1

        # 4. Fire & wood flammability: fire ignites adjacent WOOD/PLANT; burning wood decays
        fz, fy, fx = np.nonzero(g == MAT_FIRE)
        ignited: list[tuple[int, int, int]] = []
        for z, y, x in zip(fz.tolist(), fy.tolist(), fx.tolist()):
            for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
                ny, nx = y + dy, x + dx
                if 0 <= ny < H and 0 <= nx < W and g[z, ny, nx] in (MAT_WOOD, MAT_PLANT):
                    ignited.append((z, ny, nx))
        for z, y, x in ignited:
            if self.burn_ticks[z, y, x] == 0:
                self.burn_ticks[z, y, x] = 3
        burning_wood = (g == MAT_WOOD) & (self.burn_ticks > 0)
        if burning_wood.any():
            self.burn_ticks[burning_wood] -= 1
            done_burn = burning_wood & (self.burn_ticks == 0)
            if done_burn.any():
                g[done_burn] = MAT_AIR
                events["wood_burned"] += int(done_burn.sum())

        return events

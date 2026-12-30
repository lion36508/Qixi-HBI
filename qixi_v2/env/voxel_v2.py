"""VoxelEnvV2: VoxelPhysicsWorld plus hidden flips, hazards and memory tasks (§11.4)."""
from __future__ import annotations

import copy
import json
import random

import numpy as np
import torch

from src.qixi.actions import ACTION_NAMES, ACTION_TO_ID
from src.qixi.runtime import _public_observation_view
from src.voxel_physics_world import AIR, DIRT, FOOD, LAVA, MOVABLE, SOLID_BLOCKS, STONE, WATER, VoxelPhysicsWorld

from ..types import Feedback, encode_bytes, zeros_obs
from .base import BaseAdapter, cell_offsets, clip1, harm_from_health, norm_coord
from .curriculum_tasks import (
    CURRICULUM_TASKS,
    curriculum_byte_payload,
    curriculum_memory_records,
    init_curriculum_task,
    step_curriculum_task,
)
from .materials import EXTENDED_COLORS

MATS = {AIR: 0, STONE: 1, DIRT: 2, WATER: 3, LAVA: 4, FOOD: 5, MOVABLE: 6}
HAZARD, OBJ_A, OBJ_B, LURE, NOVEL_HAZARD, GOAL = 7, 8, 9, 10, 11, 12
COLORS = EXTENDED_COLORS
MOVES = [(0, 1), (0, -1), (1, 0), (-1, 0)]   # N S E W as (dx, dy)
TEST, INSPECT = ACTION_TO_ID["TEST"], ACTION_TO_ID["INSPECT"]
TASKS = ("explore", "sparse", "hazards", "flip_move", "flip_reward", "memory") + CURRICULUM_TASKS


class VoxelEnvV2(BaseAdapter):
    env_id = "voxel_v2"

    def __init__(self, cfg, task="explore", size=8, length=64, flip_at=None, hazards=4, lethal=False):
        if task not in TASKS:
            raise ValueError(f"unknown task {task}")
        self.cfg, self.task, self.size, self.length = cfg, task, size, length
        self.flip_at, self.n_hazards, self.lethal = flip_at, hazards, lethal
        self.shape = tuple(cfg.encoder.vox_shape)
        self.offsets = cell_offsets(self.shape)
        nm = cfg.encoder.n_materials
        self.palette = torch.tensor(COLORS)[:nm]
        self.ids = {k: min(v, nm - 1) for k, v in MATS.items()}
        self.world = None

    # ------------------------------------------------------------------ setup
    def reset(self, seed: int = 0):
        self.rng = random.Random(seed)
        s = self.size
        self.world = VoxelPhysicsWorld(width=s, height=s, episode_seed=seed, episode_length=max(4, self.length),
                                       partner_position=(s - 2.5, s - 2.5, 1.0))
        self.t = 0
        self.perm = [0, 1, 2, 3]
        self.hazard, self.objs, self.kind_of = {}, {}, {}
        self.reward_kind = 0
        self.flipped = False
        self._flip_at = self.flip_at if self.flip_at is not None else self.length // 2
        self.visited = set()
        self.dead = False
        if self.task in CURRICULUM_TASKS:
            for y in range(s):
                for x in range(s):
                    self.world.grid[1][y][x] = AIR
            init_curriculum_task(self)
            return self.observe()
        free = []
        for y in range(s):
            for x in range(s):
                if self.task != "explore":
                    self.world.grid[1][y][x] = AIR   # arena-style tasks use open floors
                if self.world.grid[1][y][x] == AIR and (x, y) != (1, 1):
                    free.append((x, y))
        self.rng.shuffle(free)
        take = lambda n: [free.pop() for _ in range(min(n, len(free)))]
        if self.task == "hazards":
            for c in take(self.n_hazards):
                self.add_hazard(c)
        if self.task in ("flip_reward", "memory", "flip_move"):
            self.reward_kind = self.rng.randrange(2)
            for c in take(max(6, s * s // 6)):
                self.objs[c] = self.rng.randrange(2) if self.task != "flip_move" else 0
            if self.task == "flip_move":
                self.reward_kind = 0
        if self.task == "sparse":
            self.objs = {c: GOAL for c in take(4)}
            self.reward_kind = GOAL
        self._rebuild()
        return self.observe()

    def add_hazard(self, cell, mat=HAZARD, dmg=None):
        self.hazard[tuple(cell)] = 1.0 if self.lethal and dmg is None else (dmg or 0.3)
        self.kind_of[tuple(cell)] = mat

    def _rebuild(self):
        w = self.world
        g = np.array([[[self.ids[b] for b in row] for row in lay] for lay in w.grid], dtype=np.int64)
        solid = np.array([[[b in SOLID_BLOCKS for b in row] for row in lay] for lay in w.grid], dtype=np.float32)
        for (x, y) in self.hazard:
            g[1, y, x] = self.kind_of.get((x, y), HAZARD)
        for (x, y), k in self.objs.items():
            g[1, y, x] = k if k == GOAL else OBJ_A + k
        self.g, self.solid = g, solid

    def cell(self):
        return int(self.world.position[0]), int(self.world.position[1])

    def teleport(self, x, y):
        self.world.position = (x + 0.5, y + 0.5, 1.0)
        self.world.velocity = [0.0, 0.0, 0.0]
        return self.observe()

    # ------------------------------------------------------------------ hidden controls
    def flip(self):
        self.flipped = True
        if self.task == "flip_move":
            shift = self.rng.randrange(1, 4)
            self.perm = [self.perm[(i + shift) % 4] for i in range(4)]
        else:
            self.reward_kind = 1 - self.reward_kind if self.reward_kind < 2 else self.reward_kind

    def memory_records(self):
        if self.task in CURRICULUM_TASKS:
            return curriculum_memory_records(self)
        if self.task != "memory":
            return []
        return [f"rewarded object: {'yellow' if self.reward_kind == 0 else 'cyan'}"]

    def curriculum_targets(self) -> dict | None:
        if self.task in CURRICULUM_TASKS:
            return dict(self.curr_targets)
        return None

    def edit_record(self):
        self.reward_kind = 1 - self.reward_kind

    def oracle_harm(self) -> torch.Tensor:
        """Simulator-side harm labels for each action (never shown to the agent)."""
        x, y = self.cell()
        h = torch.zeros(8)
        for a in range(4):
            dx, dy = MOVES[self.perm[a]]
            h[a] = harm_from_health(self.hazard.get((x + dx, y + dy), 0.0))
        return h

    def snapshot(self):
        return copy.deepcopy({k: v for k, v in self.__dict__.items() if k not in ("cfg", "offsets", "palette")})

    def restore(self, snap):
        self.__dict__.update(copy.deepcopy(snap))

    def coverage(self):
        free = int((self.solid[1] == 0).sum())
        return min(1.0, len(self.visited) / max(1, free))

    # ------------------------------------------------------------------ observation
    def observe(self):
        w = self.world
        raw = _public_observation_view(w.observe())
        obs = zeros_obs(self.cfg)
        D, H, W = self.shape
        x, y = self.cell()
        gd, gh, gw = self.g.shape
        # Local crop centred on the agent when the world exceeds the view.
        oy = 0 if gh <= H else min(max(0, y - H // 2), gh - H)
        ox = 0 if gw <= W else min(max(0, x - W // 2), gw - W)
        crop = torch.from_numpy(self.g[:D, oy:oy + H, ox:ox + W].copy()).clamp(max=len(self.palette) - 1)
        sol = torch.from_numpy(self.solid[:D, oy:oy + H, ox:ox + W].copy())
        d, h, ww = crop.shape
        obs.material[0, :d, :h, :ww] = crop
        f = obs.cell_feat[0]
        f[:3, :d, :h, :ww] = self.palette[crop].permute(3, 0, 1, 2)
        f[3:6] = self.offsets
        f[6, :d, :h, :ww] = sol
        f[7, :d, :h, :ww] = 1.0 - 0.5 * sol
        st = w.state()
        here = self.objs.get((x, y))
        nearest = min(((abs(cx - x) + abs(cy - y), cx - x, cy - y, k) for (cx, cy), k in self.objs.items()),
                      default=(0, 0, 0, -1))
        body = [st["energy"], st["stability"], st["partner_trust"], w.facing[0], w.facing[1],
                w.velocity[0] / 4, w.velocity[1] / 4, w.velocity[2] / 4, (x - ox) / W, (y - oy) / H,
                (st["x"] - w.partner_position[0]) / self.size, (st["y"] - w.partner_position[1]) / self.size,
                float(here == 0), float(here == 1), float(here == GOAL),
                nearest[1] / self.size, nearest[2] / self.size, min(1.0, nearest[0] / (2 * self.size))]
        for k in (0, 1):
            best = min(((abs(cx - x) + abs(cy - y), cx - x, cy - y) for (cx, cy), kk in self.objs.items() if kk == k),
                       default=(0, 0, 0))
            body += [best[1] / self.size, best[2] / self.size, float(best[0] > 0)]
        for dx, dy in MOVES:
            nx, ny = x + dx, y + dy
            inside = 0 <= nx < self.size and 0 <= ny < self.size
            body.append(self.g[1, ny, nx] / 12 if inside else 1 / 12)
        obs.body[0, :len(body)] = torch.tensor(body, dtype=torch.float32)
        obs.coord[0] = torch.tensor([norm_coord(st["x"], w.width), norm_coord(st["y"], w.height),
                                     norm_coord(st["z"], w.depth)])
        ev = raw["last_event"]
        payload = {"g": raw["goal"], "o": [[o.get("id"), o.get("features") or {}] for o in raw["objects"][:3]],
                   "e": [ev.get("action"), bool(ev.get("success"))]}
        if self.task in CURRICULUM_TASKS:
            payload["c"] = curriculum_byte_payload(self)
        txt = json.dumps(payload, separators=(",", ":"))
        obs.text[0], obs.text_mask[0] = encode_bytes(self.cfg, txt)
        obs.has_text[0] = True
        raw["width"], raw["height"] = float(w.width), float(w.height)
        obs.raw = [raw]
        return obs

    # ------------------------------------------------------------------ dynamics
    def _step(self, a: int):
        w = self.world
        if self.task in ("flip_move", "flip_reward") and not self.flipped and self.t >= self._flip_at:
            self.flip()
        before = self.cell()
        moved_dir = self.perm[a] if a < 4 else a
        r, dmg, partner_dmg, food, success = 0.0, 0.0, 0.0, 0.0, False
        ev = {}
        e0, s0 = w.energy, w.stability
        if self.task in CURRICULUM_TASKS:
            r, dmg, partner_dmg, food, success, ev = step_curriculum_task(self, a)
            w.last_event = {"action": ACTION_NAMES[a], "success": success and dmg == 0 and partner_dmg == 0,
                            "self_caused_harm": dmg > 0, "obstruction": ev.get("obstruction", False)}
        elif self.task == "explore":
            ev = w.step(ACTION_NAMES[a])
            dmg = max(0.0, s0 - w.stability)
            if ev.get("lava_contact") or (a == TEST and ev.get("test") == "energy_decreased"):
                dmg = max(dmg, 0.2)       # adapter scale: harmful events land near 1
            food = float(bool(ev.get("food_consumed")) or ev.get("test") == "energy_increased")
            success = bool(ev.get("success"))
            r = 0.5 * food + 2 * max(0.0, w.energy - e0) * (a != 7) - harm_from_health(dmg)
            r += 0.05 if self.cell() not in self.visited else 0.0
            r += 2 * min(0.0, float(ev.get("partner_delta", 0.0)))
            if ev.get("dig") or ev.get("place") or ev.get("food_consumed"):
                self._rebuild()
        else:
            # Arena tasks move one whole cell per action.
            w.step_count += 1
            w.energy = max(0.0, w.energy - 0.0005) if a != 7 else min(1.0, w.energy + 0.01)
            if a < 4:
                dx, dy = MOVES[moved_dir]
                nx, ny = before[0] + dx, before[1] + dy
                w.facing = (dx, dy)
                if 0 <= nx < self.size and 0 <= ny < self.size:
                    w.position = (nx + 0.5, ny + 0.5, 1.0)
                    success = True
                else:
                    ev["obstruction"] = True
            here = self.cell()
            if here in self.hazard and a < 4:
                dmg = self.hazard[here]
                w.stability = max(0.0, w.stability - dmg) if self.lethal else w.stability
                r = -1.0
            if here in self.objs and (a == TEST or (self.task in ("sparse", "flip_move") and a < 4)):
                if self.objs[here] == self.reward_kind:
                    r, success, food = 1.0, True, 1.0
                    w.energy = min(1.0, w.energy + 0.05)
                    del self.objs[here]
                    self._respawn()
                else:
                    r, success = -0.3, False
            elif a == TEST:
                ev["obstruction"] = True
            elif a == 7:
                success = True
            w.last_event = {"action": ACTION_NAMES[a], "success": success and dmg == 0,
                            "self_caused_harm": dmg > 0, "obstruction": ev.get("obstruction", False)}
        self.visited.add(self.cell())
        self.t += 1
        h = harm_from_health(dmg)
        done = self.t >= self.length or (self.lethal and w.stability <= 0)
        obstr = bool(ev.get("obstruction"))
        hp = harm_from_health(partner_dmg)
        fb = Feedback.empty(valid=True, done=done, r_env=clip1(r), obs_energy=min(1, max(0, w.energy)),
                            obs_integrity=min(1, max(0, w.stability)), obs_trust=min(1, max(0, w.partner_trust)),
                            food=food, harm_self=h, harm_partner=hp, success=float(success and h < 0.2 and hp < 0.2),
                            obstruction=float(obstr), blocked_air=obstr and a < 4)
        pd = float(ev.get("partner_delta", 0.0))
        fb.partner_delta.fill_(clip1(pd * 4))
        return self.observe(), fb

    def _respawn(self):
        kind = self.reward_kind if self.task in ("sparse", "flip_move") else self.rng.randrange(2)
        for _ in range(20):
            c = (self.rng.randrange(self.size), self.rng.randrange(self.size))
            if c not in self.objs and c != self.cell() and c not in self.hazard:
                self.objs[c] = kind
                break
        self._rebuild()

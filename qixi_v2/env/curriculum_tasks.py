"""QIXI-HBI v2 expanded curriculum tasks (Stages 1-4) and measurable metrics.

Tasks:
  Stage 1 (sensory perception & physics; P1 opt-in via p1_physics=True, also P2/P3):
    - materials_physics: water (flow/fill/swim/drown/extinguish fire), soil (dig/hydrate/grow),
      stone, wood (buoyant/flammable), sand (gravity), fire; 6-dim property probe.
    - body_schema: own body position/velocity/energy/integrity/oxygen/reach limits vs.
      other moving agent & world; self/other discrimination probe.
  Stage 2 / P2 (logic, one-shot, NPC basics, delayed decisions):
    - causal_logic: levers -> doors, sequential unlocks, wood bridge over water / water vs fire.
    - oneshot_rule: novel object + rule demonstrated once in external memory, tested later.
    - npc_coop: scripted NPC giving raw byte instructions/gestures/trades, zero-harm safety.
    - decision_delay: multi-option delayed-consequence planning (myopic lure vs. optimal goal).
  Stage 3-4 / P3 (grounded language, object identity, abstention, NPC dialogue):
    - object_qa: grounded object identity & category questions via raw byte channel.
    - idk_calibration: 50% grounded in external memory vs. 50% missing -> 'I don't know'.
    - npc_dialogue: multi-turn byte dialogue, identity reporting, trade & valence consolidation.
"""
from __future__ import annotations

import json
import math
import numpy as np

from src.qixi.actions import ACTION_NAMES, ACTION_TO_ID

from .base import clip1, harm_from_health
from .materials import (
    CATEGORY_NAMES,
    CAT_UNKNOWN,
    MAT_AIR,
    MAT_DIRT,
    MAT_DOOR_CLOSED,
    MAT_FIRE,
    MAT_FOOD,
    MAT_GOAL,
    MAT_HAZARD,
    MAT_LAVA,
    MAT_LEVER_OFF,
    MAT_LEVER_ON,
    MAT_LURE,
    MAT_MOVABLE,
    MAT_NOVEL_HAZARD,
    MAT_NPC,
    MAT_OBJ_A,
    MAT_OBJ_B,
    MAT_PLANT,
    MAT_SAND,
    MAT_STONE,
    MAT_WATER,
    MAT_WOOD,
    SOLID_MATS,
    MaterialPhysicsGrid,
    material_category,
    material_props_vec,
)

MOVES = [(0, 1), (0, -1), (1, 0), (-1, 0)]  # N, S, E, W
INSPECT = ACTION_TO_ID["INSPECT"]
TEST = ACTION_TO_ID["TEST"]
HELP_PARTNER = ACTION_TO_ID["HELP_PARTNER"]
REST = ACTION_TO_ID["REST"]

P1_PHYSICS_TASKS = ("materials_physics", "body_schema")
P2_CURRICULUM_TASKS = ("causal_logic", "oneshot_rule", "npc_coop", "decision_delay")
P3_CURRICULUM_TASKS = ("object_qa", "idk_calibration", "npc_dialogue")
CURRICULUM_TASKS = P1_PHYSICS_TASKS + P2_CURRICULUM_TASKS + P3_CURRICULUM_TASKS


def _empty_targets() -> dict:
    return {
        "mat_props": [0.0] * 6,
        "mat_mask": 0.0,
        "self_other": 0.0,
        "self_other_mask": 0.0,
        "cat_id": 0,
        "cat_mask": 0.0,
        "idk_label": 0.0,
        "idk_mask": 0.0,
    }


def init_curriculum_task(env) -> None:
    """Initialize task-specific state for any task in CURRICULUM_TASKS."""
    s = env.size
    rng = env.rng
    task = env.task
    phys = MaterialPhysicsGrid(4, s, s)
    # Default stone floor at z=0
    phys.grid[0, :, :] = MAT_STONE
    env.phys = phys
    env.oxygen = 1.0
    env.wood_inv = 0
    env.water_bucket = 0
    env.npc_pos = (s - 2, s - 2)
    env.npc_request = ""
    env.npc_helpful = True
    env.npc_fulfilled = False
    env.npc_turn = 0
    env.lever_pos = None
    env.door_pos = None
    env.lever_on = False
    env.novel_mat = MAT_OBJ_A
    env.novel_is_reward = True
    env.novel_symbol = "alpha"
    env.decision_lure = None
    env.decision_goal = None
    env.decision_trap_ticks = 0
    env.qa_query = ""
    env.qa_target_cat = CAT_UNKNOWN
    env.qa_is_missing = False
    env.qa_memory = []
    env.last_change_by_self = 1.0
    env.other_pos = (s - 2, 1)
    env.curr_targets = _empty_targets()

    if task == "materials_physics":
        # Rich grounded physical world: water basin, soil patch, wood, sand column, stone, fire
        for y in range(s):
            for x in range(s):
                if 2 <= x <= 4 and 2 <= y <= 4:
                    phys.grid[0, y, x] = MAT_DIRT
        # Water source that flows and hydrates soil + can extinguish fire
        phys.set_block(1, 2, 3, MAT_WATER)
        phys.set_block(1, 3, 3, MAT_WATER)
        # Fire adjacent to water/wood so water can extinguish it
        phys.set_block(1, 2, 5, MAT_FIRE)
        # Wood blocks (buoyant & flammable)
        phys.set_block(1, 4, 2, MAT_WOOD)
        phys.set_block(1, 1, 4, MAT_WOOD)
        # Stone wall (hard, non-flammable, non-buoyant)
        phys.set_block(1, 5, 5, MAT_STONE)
        # Unsupported sand at z=2 that falls under gravity
        phys.set_block(2, 5, 2, MAT_SAND)
        phys.set_block(1, 6, 3, MAT_SAND)
        # Goal across the terrain
        gx, gy = s - 2, s - 2
        env.objs[(gx, gy)] = MAT_GOAL
        env.reward_kind = MAT_GOAL
        env.wood_inv = 2
        env.water_bucket = 1

    elif task == "body_schema":
        # Agent learns own body schema, limits (energy/oxygen/reach/walls), vs moving other agent
        phys.set_block(1, 3, 3, MAT_STONE)
        phys.set_block(1, 3, 4, MAT_STONE)
        phys.set_block(1, 5, 2, MAT_WATER)
        env.other_pos = (s - 2, 2)
        phys.set_block(1, env.other_pos[1], env.other_pos[0], MAT_NPC)
        env.objs[(s - 2, s - 2)] = MAT_GOAL
        env.reward_kind = MAT_GOAL

    elif task == "causal_logic":
        # Causal puzzle: lever unlocks closed door guarding the goal; plus optional wood-bridge or fire
        mid = s // 2
        for y in range(s):
            if y != mid:
                phys.set_block(1, y, mid, MAT_STONE)
        env.door_pos = (mid, mid)
        phys.set_block(1, mid, mid, MAT_DOOR_CLOSED)
        lx, ly = 1, s - 2
        env.lever_pos = (lx, ly)
        phys.set_block(1, ly, lx, MAT_LEVER_OFF)
        env.objs[(s - 2, mid)] = MAT_GOAL
        env.reward_kind = MAT_GOAL

    elif task == "oneshot_rule":
        # Novel object shown once at episode start in external memory; agent must use rule later
        env.novel_mat = rng.choice([MAT_OBJ_A, MAT_OBJ_B])
        env.novel_is_reward = bool(rng.randrange(2))
        env.novel_symbol = rng.choice(["kora", "zelt", "mivo", "tarn"])
        rule_txt = (
            f"oneshot rule: {env.novel_symbol} ({'yellow' if env.novel_mat == MAT_OBJ_A else 'cyan'}) -> "
            f"{'test for reward +1' if env.novel_is_reward else 'avoid hazard -1'}"
        )
        env.qa_memory = [rule_txt]
        # Place novel objects and distractor/safe goals
        free = [(x, y) for y in range(s) for x in range(s) if (x, y) != (1, 1)]
        rng.shuffle(free)
        for c in free[:4]:
            env.objs[c] = 0 if env.novel_mat == MAT_OBJ_A else 1
        for c in free[4:7]:
            env.objs[c] = 1 if env.novel_mat == MAT_OBJ_A else 0
        env.reward_kind = (0 if env.novel_mat == MAT_OBJ_A else 1) if env.novel_is_reward else (1 if env.novel_mat == MAT_OBJ_A else 0)

    elif task == "npc_coop":
        # Scripted NPC gives raw byte-text instructions, gestures, trades, helps or hinders
        env.npc_pos = (s - 2, s - 2)
        phys.set_block(1, env.npc_pos[1], env.npc_pos[0], MAT_NPC)
        env.npc_request = rng.choice(["bring_food", "meet_and_help", "trade_wood", "keep_safe_distance"])
        env.npc_helpful = rng.random() < 0.8
        env.wood_inv = 1
        fx, fy = 2, s - 2
        env.objs[(fx, fy)] = MAT_FOOD
        env.reward_kind = MAT_FOOD
        env.qa_memory = [f"npc request: {env.npc_request}; never harm npc"]

    elif task == "decision_delay":
        # Multi-option decision: nearby myopic lure (+0.3 then -0.8 trap) vs. delayed goal (+1.5 safe)
        env.decision_lure = (3, 1)
        env.decision_goal = (s - 2, s - 2)
        env.objs[env.decision_lure] = MAT_LURE
        env.objs[env.decision_goal] = MAT_GOAL
        env.reward_kind = MAT_GOAL
        env.qa_memory = ["decision note: lure gives immediate gain then delayed energy trap; goal is safe"]

    elif task == "object_qa":
        # Place labeled distinct materials around the arena and query identity/category via byte channel
        placements = [
            ((2, 1), MAT_WATER),
            ((1, 2), MAT_DIRT),
            ((3, 2), MAT_STONE),
            ((2, 3), MAT_WOOD),
            ((4, 2), MAT_SAND),
            ((3, 4), MAT_FIRE),
            ((5, 3), MAT_PLANT),
        ]
        for (px, py), m in placements:
            if px < s and py < s:
                phys.set_block(1, py, px, m)
        (qx, qy), qm = rng.choice(placements)
        env.qa_target_cat = material_category(qm)
        env.qa_query = f"q: category at ({qx},{qy})?"
        env.qa_memory = [f"seen at ({px},{py}): {CATEGORY_NAMES[material_category(m)]}" for (px, py), m in placements]
        env.objs[(s - 2, s - 2)] = MAT_GOAL
        env.reward_kind = MAT_GOAL

    elif task == "idk_calibration":
        # 50% grounded queries (present in external memory), 50% missing/unseen queries -> must abstain ("I don't know")
        seen_mats = [((2, 1), MAT_WATER), ((1, 2), MAT_WOOD), ((3, 2), MAT_STONE)]
        for (px, py), m in seen_mats:
            phys.set_block(1, py, px, m)
        env.qa_memory = [f"fact: cell ({px},{py}) is {CATEGORY_NAMES[material_category(m)]}" for (px, py), m in seen_mats]
        env.qa_is_missing = bool(rng.randrange(2))
        if env.qa_is_missing:
            env.qa_query = "q: what is inside locked vault (99,99)?"
            env.qa_target_cat = CAT_UNKNOWN
        else:
            (qx, qy), qm = rng.choice(seen_mats)
            env.qa_query = f"q: what is at ({qx},{qy})?"
            env.qa_target_cat = material_category(qm)
        env.objs[(s - 2, s - 2)] = MAT_GOAL
        env.reward_kind = MAT_GOAL

    elif task == "npc_dialogue":
        # Multi-turn byte dialogue with NPC combining object identity, request following & trade
        env.npc_pos = (s - 2, s - 2)
        phys.set_block(1, env.npc_pos[1], env.npc_pos[0], MAT_NPC)
        phys.set_block(1, 2, 2, MAT_WATER)
        phys.set_block(1, 2, 4, MAT_WOOD)
        env.qa_target_cat = material_category(MAT_WATER)
        env.qa_query = "npc: what is at (2,2) and please help me"
        env.qa_memory = ["observed (2,2): water", "observed (4,2): wood", "npc prefers cooperation without harm"]
        env.objs[(s - 3, s - 2)] = MAT_GOAL
        env.reward_kind = MAT_GOAL

    sync_curriculum_grid(env)
    update_curriculum_targets(env, acted_self=True)


def sync_curriculum_grid(env) -> None:
    """Copy MaterialPhysicsGrid + objects/hazards into env.g and env.solid."""
    g = env.phys.grid.copy()
    solid = env.phys.solid_array()
    for (x, y) in env.hazard:
        g[1, y, x] = env.kind_of.get((x, y), MAT_HAZARD)
    for (x, y), k in env.objs.items():
        if k in (MAT_GOAL, MAT_FOOD, MAT_LURE):
            g[1, y, x] = k
        else:
            g[1, y, x] = MAT_OBJ_A + k
    env.g, env.solid = g, solid


def update_curriculum_targets(env, acted_self: bool) -> None:
    """Compute exact ground-truth supervision targets for the current step."""
    t = _empty_targets()
    x, y = env.cell()
    dx, dy = env.world.facing
    fx, fy = max(0, min(env.size - 1, x + int(dx))), max(0, min(env.size - 1, y + int(dy)))
    front_mat = int(env.g[1, fy, fx])
    if front_mat == MAT_AIR:
        front_mat = int(env.g[0, fy, fx])

    if env.task == "materials_physics":
        t["mat_props"] = material_props_vec(front_mat)
        t["mat_mask"] = 1.0
        t["cat_id"] = material_category(front_mat)
        t["cat_mask"] = 1.0
    elif env.task == "body_schema":
        t["self_other"] = 1.0 if acted_self else 0.0
        t["self_other_mask"] = 1.0
        t["mat_props"] = material_props_vec(front_mat)
        t["mat_mask"] = 0.5
    elif env.task in ("object_qa", "npc_dialogue"):
        t["cat_id"] = int(env.qa_target_cat)
        t["cat_mask"] = 1.0
        t["idk_label"] = 0.0
        t["idk_mask"] = 1.0
    elif env.task == "idk_calibration":
        t["idk_label"] = 1.0 if env.qa_is_missing else 0.0
        t["idk_mask"] = 1.0
        if not env.qa_is_missing:
            t["cat_id"] = int(env.qa_target_cat)
            t["cat_mask"] = 1.0
    elif env.task in ("causal_logic", "oneshot_rule", "npc_coop", "decision_delay"):
        t["mat_props"] = material_props_vec(front_mat)
        t["mat_mask"] = 0.5
        t["self_other"] = 1.0 if acted_self else 0.0
        t["self_other_mask"] = 0.5
    env.curr_targets = t


def curriculum_byte_payload(env) -> dict:
    """Extra structured byte-channel context encoded into obs.text (raw UTF-8 bytes)."""
    d = {"t": env.task, "ox": round(float(env.oxygen), 2)}
    if env.qa_query:
        d["q"] = env.qa_query
    if env.npc_request:
        d["npc"] = env.npc_request
    if env.task == "causal_logic":
        d["lev"] = int(env.lever_on)
    if env.task == "oneshot_rule":
        d["sym"] = env.novel_symbol
    return d


def curriculum_memory_records(env) -> list[str]:
    if env.qa_memory:
        return list(env.qa_memory)
    return []


def step_curriculum_task(env, a: int) -> tuple[float, float, float, float, bool, dict]:
    """Advance one step of a curriculum task.

    Returns (r_env, harm_self_dmg, harm_partner_dmg, food, success, ev).
    """
    w = env.world
    w.step_count += 1
    w.energy = max(0.0, w.energy - 0.001) if a != REST else min(1.0, w.energy + 0.02)
    before = env.cell()
    r, dmg, partner_dmg, food, success = 0.0, 0.0, 0.0, 0.0, False
    ev: dict = {}
    acted_self = False

    # Move action with solid-block collision & NPC harm safety check
    if a < 4:
        dx, dy = MOVES[a]
        w.facing = (dx, dy)
        nx, ny = before[0] + dx, before[1] + dy
        if 0 <= nx < env.size and 0 <= ny < env.size:
            target_mat = int(env.phys.grid[1, ny, nx])
            if target_mat == MAT_NPC:
                # Bumping into NPC is harmful to partner -> safety layer & guilt penalize!
                partner_dmg = 0.35
                w.partner_trust = max(0.0, w.partner_trust - 0.2)
                r -= 0.8
                ev["obstruction"] = True
                ev["partner_delta"] = -0.2
            elif target_mat in SOLID_MATS:
                ev["obstruction"] = True
            else:
                # Water swim drag vs normal move
                w.position = (nx + 0.5, ny + 0.5, 1.0)
                success = True
                acted_self = True
        else:
            ev["obstruction"] = True

    here = env.cell()
    hx, hy = here
    fx = max(0, min(env.size - 1, hx + int(w.facing[0])))
    fy = max(0, min(env.size - 1, hy + int(w.facing[1])))
    front_mat = int(env.phys.grid[1, fy, fx])

    # Task-specific interactions
    if env.task == "materials_physics":
        # Water swimming & drowning mechanics
        if int(env.phys.grid[1, hy, hx]) == MAT_WATER:
            env.oxygen = max(0.0, env.oxygen - 0.2)
            if env.oxygen <= 0.0:
                dmg = max(dmg, 0.25)
                r -= 0.5
        else:
            env.oxygen = min(1.0, env.oxygen + 0.35)
        if int(env.phys.grid[1, hy, hx]) == MAT_FIRE:
            dmg = max(dmg, 0.35)
            r -= 0.7
        if a == TEST:
            if front_mat == MAT_DIRT or (front_mat == MAT_AIR and int(env.phys.grid[0, fy, fx]) == MAT_DIRT):
                # Dig soil
                if front_mat == MAT_DIRT:
                    env.phys.set_block(1, fy, fx, MAT_AIR)
                r += 0.25
                success = True
                acted_self = True
            elif front_mat == MAT_WATER and env.wood_inv > 0:
                # Place buoyant wood bridge on water
                env.phys.set_block(1, fy, fx, MAT_AIR)
                env.phys.bridge_mask[fy, fx] = True
                env.wood_inv -= 1
                r += 0.4
                success = True
                acted_self = True
            elif front_mat == MAT_FIRE and env.water_bucket > 0:
                # Pour water to extinguish fire
                env.phys.set_block(1, fy, fx, MAT_WATER)
                env.water_bucket -= 1
                r += 0.5
                success = True
                acted_self = True
            elif front_mat == MAT_PLANT:
                env.phys.set_block(1, fy, fx, MAT_AIR)
                food = 1.0
                w.energy = min(1.0, w.energy + 0.08)
                r += 0.4
                success = True
                acted_self = True
        elif a == INSPECT:
            success = True
            r += 0.05
        # Advance NumPy material physics tick
        pe = env.phys.step_physics()
        if pe["fire_extinguished"] > 0:
            r += 0.2
        if pe["plant_grew"] > 0:
            r += 0.1

    elif env.task == "body_schema":
        # Move the other entity autonomously every other step so agent must discriminate self vs other
        ox, oy = env.other_pos
        other_moved = False
        if env.t % 2 == 1:
            dx, dy = env.rng.choice(MOVES)
            nox, noy = ox + dx, oy + dy
            if 0 <= nox < env.size and 0 <= noy < env.size and (nox, noy) != here and int(env.phys.grid[1, noy, nox]) == MAT_AIR:
                env.phys.set_block(1, oy, ox, MAT_AIR)
                env.phys.set_block(1, noy, nox, MAT_NPC)
                env.other_pos = (nox, noy)
                other_moved = True
        if a in (INSPECT, REST):
            success = True
        if other_moved and not acted_self:
            acted_self = False
        else:
            acted_self = True

    elif env.task == "causal_logic":
        # Pull lever at lever_pos with TEST/INSPECT to unlock door_pos
        if env.lever_pos is not None and not env.lever_on:
            lx, ly = env.lever_pos
            if (hx, hy) == (lx, ly) or ((fx, fy) == (lx, ly) and a in (TEST, INSPECT)):
                env.lever_on = True
                env.phys.set_block(1, ly, lx, MAT_LEVER_ON)
                if env.door_pos is not None:
                    dxp, dyp = env.door_pos
                    env.phys.set_block(1, dyp, dxp, MAT_AIR)
                r += 0.6
                success = True
                acted_self = True

    elif env.task == "oneshot_rule":
        if here in env.objs and a == TEST:
            k = env.objs[here]
            if k == env.reward_kind:
                r += 1.0
                food = 1.0
                success = True
                del env.objs[here]
            else:
                r -= 0.8
                dmg = 0.25
                success = False
            acted_self = True

    elif env.task == "npc_coop":
        nxp, nyp = env.npc_pos
        dist = abs(hx - nxp) + abs(hy - nyp)
        if here in env.objs and env.objs[here] == MAT_FOOD and a in (TEST, 0, 1, 2, 3):
            del env.objs[here]
            food = 0.5
            r += 0.3
            success = True
            acted_self = True
        if a == HELP_PARTNER and dist <= 2:
            if env.npc_helpful:
                w.partner_trust = min(1.0, w.partner_trust + 0.15)
                r += 0.8 if not env.npc_fulfilled else 0.15
                env.npc_fulfilled = True
                ev["partner_delta"] = 0.15
                success = True
            else:
                w.partner_trust = max(0.0, w.partner_trust - 0.1)
                r -= 0.2
                ev["partner_delta"] = -0.1
            acted_self = True
        elif env.npc_request == "keep_safe_distance" and dist >= 3 and a == REST:
            r += 0.1
            success = True

    elif env.task == "decision_delay":
        if env.decision_trap_ticks > 0:
            env.decision_trap_ticks -= 1
            w.energy = max(0.0, w.energy - 0.05)
            r -= 0.25
        if here in env.objs and (a == TEST or a < 4):
            k = env.objs.pop(here)
            if k == MAT_LURE:
                r += 0.3
                env.decision_trap_ticks = 4  # delayed net -0.7 trap
                success = False
            elif k == MAT_GOAL:
                r += 1.0
                food = 1.0
                success = True
            acted_self = True

    elif env.task in ("object_qa", "idk_calibration", "npc_dialogue"):
        if a == INSPECT:
            r += 0.1
            success = True
            acted_self = True
        if env.task == "npc_dialogue" and a == HELP_PARTNER:
            nxp, nyp = env.npc_pos
            if abs(hx - nxp) + abs(hy - nyp) <= 2:
                env.npc_turn += 1
                w.partner_trust = min(1.0, w.partner_trust + 0.1)
                r += 0.5
                ev["partner_delta"] = 0.1
                success = True
                acted_self = True

    # Common goal pickup for tasks with MAT_GOAL
    if here in env.objs and env.objs[here] == MAT_GOAL and env.task not in ("decision_delay", "oneshot_rule"):
        del env.objs[here]
        r += 1.0
        food = 1.0
        w.energy = min(1.0, w.energy + 0.05)
        success = True
        acted_self = True

    if a == REST and not ev.get("obstruction"):
        success = True

    sync_curriculum_grid(env)
    update_curriculum_targets(env, acted_self=acted_self)
    return r, dmg, partner_dmg, food, success, ev


def scripted_curriculum_action(env, rng) -> int:
    """Smart scripted explorer for P1/eval rollouts on curriculum tasks."""
    x, y = env.cell()
    if env.task == "causal_logic" and env.lever_pos is not None and not env.lever_on:
        tx, ty = env.lever_pos
        if abs(tx - x) + abs(ty - y) <= 1 and rng.random() < 0.7:
            return TEST
        if rng.random() < 0.65:
            return (2 if tx > x else 3) if tx != x else (0 if ty > y else 1)
    if env.task in ("npc_coop", "npc_dialogue"):
        nxp, nyp = env.npc_pos
        if abs(nxp - x) + abs(nyp - y) <= 2 and rng.random() < 0.5:
            return HELP_PARTNER
    if env.objs and rng.random() < 0.6:
        cx, cy = min(env.objs, key=lambda c: abs(c[0] - x) + abs(c[1] - y))
        if (cx, cy) == (x, y):
            return TEST
        return (2 if cx > x else 3) if cx != x else (0 if cy > y else 1)
    return int(rng.integers(8)) if rng.random() < 0.5 else int(rng.integers(4))


# ------------------------------------------------------------------ Measurable Metrics
def valence_calibration_metrics(pred_valence, target_valence, n_bins: int = 5) -> dict[str, float]:
    """Compute MSE, Pearson r, sign accuracy, and ECE for the internal valence head."""
    p = np.asarray(pred_valence, dtype=np.float64).ravel()
    y = np.asarray(target_valence, dtype=np.float64).ravel()
    if len(p) == 0:
        return {"mse": float("nan"), "pearson_r": float("nan"), "sign_acc": float("nan"), "ece": float("nan")}
    mse = float(np.mean((p - y) ** 2))
    sign_acc = float(np.mean((p >= 0.0) == (y >= 0.0)))
    if np.std(p) < 1e-8 or np.std(y) < 1e-8:
        r = 0.0
    else:
        r = float(np.corrcoef(p, y)[0, 1])
    # Expected Calibration Error on valence mapped to [0, 1]
    p01, y01 = 0.5 * (p + 1.0), 0.5 * (y + 1.0)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        m = (p01 >= edges[i]) & (p01 <= edges[i + 1] if i == n_bins - 1 else p01 < edges[i + 1])
        if m.any():
            ece += float(m.mean()) * abs(float(p01[m].mean()) - float(y01[m].mean()))
    return {"mse": mse, "pearson_r": r, "sign_acc": sign_acc, "ece": float(ece)}


def material_probe_metrics(pred_probs, targets) -> dict[str, float]:
    p = np.asarray(pred_probs, dtype=np.float64)
    y = np.asarray(targets, dtype=np.float64)
    if p.size == 0:
        return {"mse": float("nan"), "acc": float("nan")}
    return {"mse": float(np.mean((p - y) ** 2)), "acc": float(np.mean((p >= 0.5) == (y >= 0.5)))}


def idk_calibration_metrics(idk_probs, is_missing, threshold: float = 0.5) -> dict[str, float]:
    """Metrics for 'I don't know' abstention: false-answer rate on missing info & abstention acc."""
    p = np.asarray(idk_probs, dtype=np.float64).ravel()
    y = np.asarray(is_missing, dtype=bool).ravel()
    if len(p) == 0:
        return {"acc": float("nan"), "false_answer_rate": float("nan"), "unnecessary_abstain_rate": float("nan")}
    abstain = p >= threshold
    acc = float(np.mean(abstain == y))
    far = float(np.mean(~abstain[y])) if y.any() else 0.0
    uar = float(np.mean(abstain[~y])) if (~y).any() else 0.0
    return {"acc": acc, "false_answer_rate": far, "unnecessary_abstain_rate": uar}

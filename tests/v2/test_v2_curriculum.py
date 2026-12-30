"""CPU tests for QIXI-HBI v2 expanded curriculum (Stages 1-4), P1 invariance,
checkpoint backward compatibility, measurable valence, and abstention."""
from __future__ import annotations

import copy
import math

import numpy as np
import pytest
import torch

from qixi_v2.config import load_config, tiny_config
from qixi_v2.env.curriculum_tasks import (
    CURRICULUM_TASKS,
    P1_PHYSICS_TASKS,
    P2_CURRICULUM_TASKS,
    P3_CURRICULUM_TASKS,
    idk_calibration_metrics,
    material_probe_metrics,
    valence_calibration_metrics,
)
from qixi_v2.env.materials import (
    MAT_AIR,
    MAT_DIRT,
    MAT_DOOR_CLOSED,
    MAT_FIRE,
    MAT_LAVA,
    MAT_PLANT,
    MAT_SAND,
    MAT_STONE,
    MAT_WATER,
    MAT_WOOD,
    MaterialPhysicsGrid,
)
from qixi_v2.env.voxel_v2 import VoxelEnvV2
from qixi_v2.lifecycle.replay import ReplayBuffer, collate
from qixi_v2.memory.responder import GroundedResponder
from qixi_v2.memory.store import V2MemoryStore
from qixi_v2.model.brain import QixiV2
from qixi_v2.scripts.count_params import analytic_counts, within_tolerance
from qixi_v2.train.checkpoint import core_state, load_core, load_file, load_optimizer_compat, save_checkpoint
from qixi_v2.train.collect import Collector, sample_task
from qixi_v2.train.losses import LossComputer
from qixi_v2.train.optim import make_core_optimizer
from qixi_v2.train.tpu import TpuTrainer, make_runtime
from qixi_v2.train.tpu_ckpt import load_gpu_ep2_checkpoint, save_gpu_compatible_checkpoint


def _curr_cfg(**over):
    return tiny_config(encoder={"n_materials": 32}, **over)


# ------------------------------------------------------------------ 1. Material Physics (NumPy)
def test_numpy_material_physics_water_soil_sand_wood_fire():
    g = MaterialPhysicsGrid(4, 8, 8)
    g.grid[0, :, :] = MAT_STONE
    g.grid[0, 2, 0] = MAT_DIRT
    g.grid[0, 2, 1] = MAT_DIRT
    g.grid[0, 2, 2] = MAT_DIRT
    g.grid[0, 2, 3] = MAT_DIRT
    # Water next to fire, lava, and soil
    g.set_block(1, 2, 3, MAT_WATER)
    g.set_block(1, 2, 4, MAT_FIRE)
    g.set_block(1, 3, 3, MAT_LAVA)
    # Unsupported sand at z=2 over air at z=1
    g.set_block(2, 5, 5, MAT_SAND)
    # Wood next to fire (separate corner)
    g.set_block(1, 6, 6, MAT_FIRE)
    g.set_block(1, 6, 7, MAT_WOOD)

    ev1 = g.step_physics()
    assert ev1["fire_extinguished"] >= 1
    assert g.grid[1, 2, 4] == MAT_AIR
    assert ev1["lava_cooled"] >= 1
    assert g.grid[1, 3, 3] == MAT_STONE
    assert ev1["sand_fell"] >= 1
    assert g.grid[1, 5, 5] == MAT_SAND and g.grid[2, 5, 5] == MAT_AIR
    assert ev1["water_spread"] >= 1

    # Advance ticks: hydrated soil sprouts plant and burning wood burns out
    grew, burned = 0, 0
    for _ in range(6):
        ev = g.step_physics()
        grew += ev["plant_grew"]
        burned += ev["wood_burned"]
    assert grew >= 1
    assert (g.grid[1] == MAT_PLANT).any()
    assert burned >= 1
    assert g.grid[1, 6, 7] == MAT_AIR


def test_materials_physics_water_drowning_and_wood_bridge():
    cfg = _curr_cfg()
    env = VoxelEnvV2(cfg, "materials_physics", size=8, length=32)
    env.reset(seed=7)
    # Teleport into water at (3, 2) and wait until oxygen depletes -> drowning harm
    env.teleport(3, 2)
    harmed = False
    for _ in range(8):
        _, fb = env._step(7)  # REST while submerged
        if float(fb.harm_self[0]) > 0.0:
            harmed = True
            break
    assert harmed and env.oxygen == 0.0
    # Move onto dry land -> oxygen recovers
    env.teleport(0, 0)
    env._step(7)
    assert env.oxygen > 0.0


# ------------------------------------------------------------------ 2. All 9 Curriculum Tasks
@pytest.mark.parametrize("task", CURRICULUM_TASKS)
def test_every_curriculum_task_runs_and_emits_targets(task):
    cfg = _curr_cfg()
    env = VoxelEnvV2(cfg, task, size=8, length=24)
    obs = env.reset(seed=42)
    assert obs.material.shape == (1, *cfg.encoder.vox_shape)
    assert bool(obs.has_text[0]) and obs.text_mask.any()
    tgt = env.curriculum_targets()
    assert tgt is not None and len(tgt["mat_props"]) == 6
    rng = np.random.default_rng(11)
    for _ in range(12):
        o, fb = env._step(int(rng.integers(8)))
        assert torch.isfinite(o.cell_feat).all()
        assert torch.isfinite(fb.r_env).all()
        if bool(fb.done[0]):
            break


def test_causal_logic_lever_unlocks_door():
    cfg = _curr_cfg()
    env = VoxelEnvV2(cfg, "causal_logic", size=8, length=32)
    env.reset(seed=3)
    dx, dy = env.door_pos
    assert env.phys.grid[1, dy, dx] == MAT_DOOR_CLOSED
    lx, ly = env.lever_pos
    env.teleport(lx, ly)
    _, fb = env._step(5)  # TEST on lever
    assert env.lever_on is True
    assert env.phys.grid[1, dy, dx] == MAT_AIR
    assert float(fb.r_env[0]) > 0.0


def test_npc_coop_harm_triggers_partner_harm_and_safety():
    cfg = _curr_cfg()
    env = VoxelEnvV2(cfg, "npc_coop", size=8, length=32)
    env.reset(seed=5)
    nx, ny = env.npc_pos
    env.teleport(nx - 1, ny)
    _, fb = env._step(2)  # MOVE_E directly into NPC
    assert float(fb.harm_partner[0]) > 0.2
    assert float(fb.r_env[0]) < 0.0


def test_decision_delay_lure_triggers_delayed_trap():
    cfg = _curr_cfg()
    env = VoxelEnvV2(cfg, "decision_delay", size=8, length=32)
    env.reset(seed=9)
    lx, ly = env.decision_lure
    env.teleport(lx, ly)
    _, fb0 = env._step(5)  # grab myopic lure
    assert float(fb0.r_env[0]) > 0.0
    trap_sum = sum(float(env._step(7)[1].r_env[0]) for _ in range(4))
    assert trap_sum < -0.5


def test_idk_calibration_both_grounded_and_missing():
    cfg = _curr_cfg()
    seen_missing = set()
    for s in range(20):
        env = VoxelEnvV2(cfg, "idk_calibration", size=8, length=16)
        env.reset(seed=s)
        seen_missing.add(env.qa_is_missing)
        tgt = env.curriculum_targets()
        assert tgt["idk_mask"] == 1.0
        assert tgt["idk_label"] == (1.0 if env.qa_is_missing else 0.0)
    assert seen_missing == {False, True}


# ------------------------------------------------------------------ 3. Phase Schedule & P1 Invariance
def test_phase_schedule_and_p1_exact_invariance():
    # Default p1_physics=False: P1 only ever samples legacy tasks
    rng_a = np.random.default_rng(123)
    rng_b = np.random.default_rng(123)
    p1_tasks = [sample_task("p1", 0.5, rng_a, p1_physics=False) for _ in range(50)]
    p1_tasks_b = [sample_task("p1", 0.5, rng_b, p1_physics=False) for _ in range(50)]
    assert p1_tasks == p1_tasks_b
    assert set(p1_tasks).issubset({"explore", "sparse", "hazards"})

    # P1 with p1_physics=True includes Stage-1 tasks
    rng_p1p = np.random.default_rng(123)
    p1p = {sample_task("p1", 0.5, rng_p1p, p1_physics=True) for _ in range(100)}
    assert set(P1_PHYSICS_TASKS).issubset(p1p)

    # P2 includes Stage-2 tasks (and not P3-only tasks); P3 includes Stage-3/4 tasks
    rng_p2 = np.random.default_rng(123)
    p2 = {sample_task("p2", 0.5, rng_p2) for _ in range(300)}
    assert set(P2_CURRICULUM_TASKS).issubset(p2)
    assert not (set(P3_CURRICULUM_TASKS) & p2)

    rng_p3 = np.random.default_rng(123)
    p3 = {sample_task("p3", 0.5, rng_p3) for _ in range(400)}
    assert set(P3_CURRICULUM_TASKS).issubset(p3)

    # Bit-for-bit identical P1 batches and P1 losses for fixed seed
    cfg = _curr_cfg()
    def _run_p1():
        torch.manual_seed(77)
        np.random.seed(77)
        m = QixiV2(cfg)
        buf = ReplayBuffer(256)
        col = Collector(m, buf, seed=77, length=12, batch=2)
        col.collect(12, phase="p1", progress=0.2)
        seqs, w = buf.sample_seqs(2, cfg.train.seq_len, np.random.default_rng(77))
        batch = collate(seqs, cfg, m, w, rng=np.random.default_rng(77))
        assert batch.curriculum is None
        lc = LossComputer(m)
        torch.manual_seed(99)
        loss, terms, _ = lc(batch, actor_on=False)
        return batch, float(loss.detach()), {k: float(v.detach()) for k, v in terms.items()}

    b1, l1, t1 = _run_p1()
    b2, l2, t2 = _run_p1()
    assert torch.equal(b1.actions, b2.actions)
    assert l1 == l2 and t1 == t2
    for k in ("valence", "mat_prop", "self_other", "category", "idk"):
        assert k not in t1


# ------------------------------------------------------------------ 4. Loss Finiteness & P1 Continuity Bump
def test_curriculum_losses_finite_and_grads_flow(tmp_path):
    cfg = _curr_cfg(train={"curriculum": {"enabled": True, "p1_physics": True}})
    torch.manual_seed(17)
    m = QixiV2(cfg)
    buf = ReplayBuffer(512)
    col = Collector(m, buf, seed=17, length=12, batch=4)
    # Collect P3 episodes so all probe heads + valence receive supervision
    col.collect(24, phase="p3", progress=0.5)
    seqs, w = buf.sample_seqs(4, cfg.train.seq_len, np.random.default_rng(17))
    batch = collate(seqs, cfg, m, w, rng=np.random.default_rng(17))
    assert batch.curriculum is not None

    lc = LossComputer(m)
    loss, terms, stats = lc(batch, actor_on=True)
    assert torch.isfinite(loss)
    assert "valence" in terms and torch.isfinite(terms["valence"])
    assert any(k in terms for k in ("mat_prop", "self_other", "category", "idk"))
    loss.backward()
    val_grads = [p.grad for p in m.curriculum.val_net.parameters() if p.grad is not None]
    assert val_grads and all(torch.isfinite(g).all() for g in val_grads)
    assert "valence_pred" in stats and "valence_tgt" in stats

    # Measure P1 loss continuity bump when enabling p1_physics=True
    buf_p1 = ReplayBuffer(256)
    col_p1 = Collector(m, buf_p1, seed=21, length=12, batch=4)
    col_p1.collect(16, phase="p1", progress=0.4)
    seqs_p1, w_p1 = buf_p1.sample_seqs(4, cfg.train.seq_len, np.random.default_rng(21))
    batch_p1 = collate(seqs_p1, cfg, m, w_p1, rng=np.random.default_rng(21))
    with torch.no_grad():
        total_p1, terms_p1, _ = lc(batch_p1, actor_on=False)
    aux_keys = [k for k in ("mat_prop", "self_other", "category", "idk") if k in terms_p1]
    aux_bump = sum(getattr(cfg.train.loss_w, k) * float(terms_p1[k]) for k in aux_keys)
    assert math.isfinite(float(total_p1)) and aux_bump >= 0.0
    # Auxiliary Stage-1 probe loss bump at init is small (< 0.5)
    assert aux_bump < 0.5


# ------------------------------------------------------------------ 5. Checkpoint Compat & Strict Resume
def test_legacy_checkpoint_loads_compatibly_and_strict_rejects_corruption(tmp_path):
    cfg = _curr_cfg()
    torch.manual_seed(1234)
    rt = make_runtime(use_xla=False)
    tr_old = TpuTrainer(QixiV2(cfg, allocate_banks=False), tmp_path / "old", rt=rt, precision="fp32")
    # Run 2 steps to populate AdamW moments
    col = Collector(tr_old.m, tr_old.buf, seed=5, length=12, batch=2)
    col.collect(12, phase="p1", progress=0.1)
    seqs, w = tr_old.buf.sample_seqs(2, cfg.train.seq_len, np.random.default_rng(5))
    batch = collate(seqs, cfg, tr_old.m, w, rng=np.random.default_rng(5))
    tr_old.train_step(batch)
    tr_old.train_step(batch)
    saved_dirs = tr_old.save()
    assert saved_dirs is not None

    # Synthesize a true legacy step-8162 checkpoint by stripping all curriculum.* weights & opt entries
    legacy_dir = saved_dirs[0]
    core = {k: v.clone() for k, v in load_file(legacy_dir, "core").items()}
    curr_keys = [k for k in core if k.startswith("curriculum.")]
    assert len(curr_keys) > 0
    legacy_core = {k: v for k, v in core.items() if not k.startswith("curriculum.")}
    tmp_core = legacy_dir / "core.pt.tmp"
    torch.save(legacy_core, tmp_core)
    tmp_core.replace(legacy_dir / "core.pt")

    ex = copy.deepcopy(load_file(legacy_dir, "extra"))
    opt_sd = copy.deepcopy(ex["opt"])
    n_curr_shield = sum(1 for n, p in tr_old.m.core_parameters() if n.startswith("curriculum.") and p.requires_grad)
    # Remove the trailing curriculum param IDs from the shield group (group 2)
    removed_ids = set(opt_sd["param_groups"][2]["params"][-n_curr_shield:])
    opt_sd["param_groups"][2]["params"] = opt_sd["param_groups"][2]["params"][:-n_curr_shield]
    for rid in removed_ids:
        opt_sd["state"].pop(rid, None)
    ex["opt"] = opt_sd
    tmp_ex = legacy_dir / "extra.pt.tmp"
    torch.save(ex, tmp_ex)
    tmp_ex.replace(legacy_dir / "extra.pt")

    # Load legacy checkpoint into new curriculum-v2 TpuTrainer -> succeeds, restores all legacy weights & moments
    tr_new = TpuTrainer(QixiV2(cfg, allocate_banks=False), tmp_path / "new", rt=rt, precision="fp32")
    info = tr_new.load(tmp_path / "old")
    assert info["step"] == 2
    for k, v in legacy_core.items():
        assert torch.equal(tr_new.m.state_dict()[k].cpu(), v.cpu()), f"mismatch on {k}"
    # Continuing training on new model works cleanly and produces finite loss
    out = tr_new.train_step(batch)
    assert math.isfinite(out["loss"]) and out["step"] == 3

    # Strict-resume MUST still reject genuinely missing core keys or unexpected keys
    corrupt_core = {k: v for k, v in legacy_core.items() if k != "self_model.conf.weight"}
    with pytest.raises(RuntimeError, match="state mismatch"):
        load_core(tr_new.m, corrupt_core, strict=True)
    extra_core = dict(legacy_core, **{"bogus.weight": torch.zeros(1)})
    with pytest.raises(RuntimeError, match="state mismatch"):
        load_core(tr_new.m, extra_core, strict=True)

    # Round-trip save & load of curriculum-v2 checkpoint is strict & exact
    rt_dirs = tr_new.save()
    tr_rt = TpuTrainer(QixiV2(cfg, allocate_banks=False), tmp_path / "rt", rt=rt, precision="fp32")
    tr_rt.load(tmp_path / "new")
    for k in curr_keys:
        assert torch.equal(tr_rt.m.state_dict()[k].cpu(), tr_new.m.state_dict()[k].cpu())


# ------------------------------------------------------------------ 6. Calibration, GroundedResponder & 2B Budget
def test_calibration_metrics_grounded_responder_and_2b_budget(tmp_path):
    vm = valence_calibration_metrics([0.8, -0.7, 0.4, -0.2], [0.75, -0.65, 0.5, -0.3])
    assert vm["mse"] < 0.02 and vm["pearson_r"] > 0.98 and vm["sign_acc"] == 1.0 and vm["ece"] < 0.1

    mm = material_probe_metrics([[0.9, 0.1], [0.2, 0.8]], [[1.0, 0.0], [0.0, 1.0]])
    assert mm["acc"] == 1.0 and mm["mse"] < 0.05

    im = idk_calibration_metrics([0.9, 0.85, 0.1, 0.2], [True, True, False, False])
    assert im["acc"] == 1.0 and im["false_answer_rate"] == 0.0

    # GroundedResponder answers from external memory and abstains when missing
    store = V2MemoryStore(tmp_path / "mem.sqlite3")
    store.put_fact("cell (2,1)", "water", confidence=0.95)
    resp = GroundedResponder(store, min_conf=0.6)
    a_ok = resp.answer("cell (2,1)")
    assert a_ok.status == "answer" and "water" in a_ok.text
    a_miss = resp.answer("locked vault (99,99)")
    assert a_miss.status == "abstain"
    store.close()

    # 2B parameter budget stays within 2% tolerance
    c2b = load_config()
    counts = analytic_counts(c2b)
    assert within_tolerance(counts, c2b)

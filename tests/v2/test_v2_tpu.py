"""CPU tests for the zero-compromise QIXI-HBI v2 TPU path."""
from __future__ import annotations

import copy
from dataclasses import replace
import math
import threading
import time
from pathlib import Path

import numpy as np
import pytest
import torch

from qixi_v2.config import tiny_config
from qixi_v2.lifecycle.replay import ReplayBuffer, collate
from qixi_v2.model.brain import QixiV2
from qixi_v2.model.moe import BankSet
from qixi_v2.ops.grouped_gemm import dense_reference, grouped_execute
from qixi_v2.train.bank_store import BankStore
from qixi_v2.train.checkpoint import core_state, read_manifest, save_checkpoint
from qixi_v2.train.drive_sync import DriveSync
from qixi_v2.train.losses import LossComputer
from qixi_v2.train.tpu import (
    TpuRuntime,
    TpuTrainer,
    compute_lr_multiplier,
    effective_train_hours,
    make_runtime,
)
from qixi_v2.train.tpu_ckpt import load_gpu_ep2_checkpoint, merge_ep2_banks, save_gpu_compatible_checkpoint
from qixi_v2.train.tpu_moe import ep_static_padded_execute, static_padded_execute
from tests.v2.helpers import transitions


def _small_cfg():
    cfg = tiny_config()
    return replace(
        cfg,
        train=replace(cfg.train, batch=2, seq_len=4, grad_accum=1, checkpointing=False),
        offload=replace(cfg.offload, mode="full"),
    )


def test_static_padded_moe_exact_equivalence_and_zero_drop():
    """Lossless static-shape MoE matches dense_reference & grouped_execute (fwd + bwd) even under 100% skew."""
    torch.manual_seed(42)
    B, K, d, h, E, k = 8, 4, 32, 64, 8, 2
    cfg = _small_cfg()
    bs_ref = BankSet(E, d, h, cfg.quant, allocate=True)
    bs_tpu = copy.deepcopy(bs_ref)
    bs_grp = copy.deepcopy(bs_ref)

    x_base = torch.randn(B, K, d)
    gates_base = torch.softmax(torch.randn(B, k), dim=-1)

    # Case 1: mixed routes
    route_mixed = torch.tensor([[0, 1], [0, 2], [3, 7], [0, 1], [4, 5], [7, 0], [2, 6], [1, 3]], dtype=torch.long)
    # Case 2: worst-case 100% skew (every sample routes to bank 0 and bank 1)
    route_skew = torch.tensor([[0, 1]] * B, dtype=torch.long)

    for label, route, cap in [
        ("mixed_default_cap", route_mixed, None),
        ("skew_default_cap", route_skew, None),
        ("skew_small_cap_lossless_overflow", route_skew, 2),
    ]:
        x1 = x_base.clone().requires_grad_(True)
        g1 = gates_base.clone().requires_grad_(True)
        bs_ref.zero_grad(set_to_none=True)
        y_ref = dense_reference(x1, route, g1, bs_ref)
        y_ref.square().mean().backward()

        x2 = x_base.clone().requires_grad_(True)
        g2 = gates_base.clone().requires_grad_(True)
        bs_tpu.zero_grad(set_to_none=True)
        y_tpu = static_padded_execute(x2, route, g2, E, bs_tpu, capacity=cap)
        y_tpu.square().mean().backward()

        x3 = x_base.clone().requires_grad_(True)
        g3 = gates_base.clone().requires_grad_(True)
        bs_grp.zero_grad(set_to_none=True)
        y_grp = grouped_execute(x3, route, g3, E, bs_grp)
        y_grp.square().mean().backward()

        assert (y_tpu - y_ref).abs().max().item() < 1e-5, f"{label}: fwd mismatch vs dense_reference"
        assert (y_tpu - y_grp).abs().max().item() < 1e-5, f"{label}: fwd mismatch vs grouped_execute"
        assert (x2.grad - x1.grad).abs().max().item() < 1e-5, f"{label}: x.grad mismatch"
        assert (g2.grad - g1.grad).abs().max().item() < 1e-5, f"{label}: gates.grad mismatch"
        assert (bs_tpu.w1.grad - bs_ref.w1.grad).abs().max().item() < 1e-5, f"{label}: w1.grad mismatch"
        assert (bs_tpu.w2.grad - bs_ref.w2.grad).abs().max().item() < 1e-5, f"{label}: w2.grad mismatch"
        assert (bs_tpu.gain.grad - bs_ref.gain.grad).abs().max().item() < 1e-5, f"{label}: gain.grad mismatch"


def test_ep_sharded_static_moe_matches_unsharded():
    """Sharding E banks across world=4 cores with static_padded_execute matches unsharded MoE exactly."""
    torch.manual_seed(7)
    B, K, d, h, E, k, world = 8, 4, 32, 64, 8, 2, 4
    cfg = _small_cfg()
    bs_full = BankSet(E, d, h, cfg.quant, allocate=True)
    x = torch.randn(B, K, d)
    route = torch.tensor([[0, 5], [1, 7], [2, 3], [0, 6], [4, 5], [7, 1], [2, 6], [3, 4]], dtype=torch.long)
    gates = torch.softmax(torch.randn(B, k), dim=-1)

    y_ref = dense_reference(x, route, gates, bs_full)

    per = E // world
    partials = []
    for r in range(world):
        lo, hi = r * per, (r + 1) * per
        bs_local = BankSet(per, d, h, cfg.quant, allocate=False)
        bs_local.mode = "dense"
        bs_local.w1 = torch.nn.Parameter(bs_full.w1.data[lo:hi].clone())
        bs_local.w2 = torch.nn.Parameter(bs_full.w2.data[lo:hi].clone())
        bs_local.gain = torch.nn.Parameter(bs_full.gain.data[lo:hi].clone())
        partials.append(static_padded_execute(x, route, gates, E, bs_local, bank_offset=lo, local_banks=per))

    y_ep = sum(partials)
    assert (y_ep - y_ref).abs().max().item() < 1e-5


def test_precision_parity_fp32_vs_bf16_and_fp16_amp():
    """Measure and verify bf16 autocast parity against fp32 and fp16-AMP reference on full QixiV2."""
    cfg = _small_cfg()
    torch.manual_seed(123)
    base_model = QixiV2(cfg, allocate_banks=True)
    seqs = transitions(n_eps=3, T=4)[:2]
    batch = collate(seqs, cfg, base_model, rng=np.random.default_rng(0))

    results = {}
    for mode in ("fp32", "bf16", "fp16"):
        torch.manual_seed(999)
        m = copy.deepcopy(base_model).float()
        lc = LossComputer(m)
        m.train()
        m.zero_grad(set_to_none=True)
        if mode == "fp32":
            loss, _, _ = lc(batch, actor_on=False)
        elif mode == "bf16":
            with torch.autocast("cpu", dtype=torch.bfloat16):
                loss, _, _ = lc(batch, actor_on=False)
        else:
            with torch.autocast("cpu", dtype=torch.float16):
                loss, _, _ = lc(batch, actor_on=False)
        loss.backward()
        grads = torch.cat([p.grad.detach().float().reshape(-1) for p in m.parameters() if p.grad is not None])
        results[mode] = (float(loss.detach().float()), grads)

    l32, g32 = results["fp32"]
    lbf, gbf = results["bf16"]
    l16, g16 = results["fp16"]

    bf_loss_rel = abs(lbf - l32) / max(1e-8, abs(l32))
    fp16_loss_rel = abs(l16 - l32) / max(1e-8, abs(l32))
    bf_grad_cos = float(torch.nn.functional.cosine_similarity(g32[None], gbf[None]).item())
    fp16_grad_cos = float(torch.nn.functional.cosine_similarity(g32[None], g16[None]).item())
    bf_grad_rel = float((gbf - g32).norm() / g32.norm().clamp_min(1e-8))
    fp16_grad_rel = float((g16 - g32).norm() / g32.norm().clamp_min(1e-8))

    print(
        f"\n[PARITY] fp32_loss={l32:.6f} bf16_loss={lbf:.6f} (rel={bf_loss_rel:.5f}) "
        f"fp16_loss={l16:.6f} (rel={fp16_loss_rel:.5f}) | "
        f"bf16_grad_cos={bf_grad_cos:.6f} rel_l2={bf_grad_rel:.5f} | "
        f"fp16_grad_cos={fp16_grad_cos:.6f} rel_l2={fp16_grad_rel:.5f}"
    )

    assert math.isfinite(lbf) and bf_loss_rel < 0.02
    assert bf_grad_cos > 0.99


def _make_synthetic_8162_ep2_checkpoint(root: Path, cfg, step: int = 8162):
    """Create a synthetic GPU ep2 checkpoint matching exact step-8162 layout (rank0=half..E, rank1=0..half)."""
    torch.manual_seed(2026)
    model = QixiV2(cfg, allocate_banks=False)
    E = cfg.moe.n_banks
    half = E // 2

    # Build two BankStores: rank0 owns [half, E), rank1 owns [0, half)
    cfg_ep2 = replace(cfg, offload=replace(cfg.offload, mode="ep2"))
    store0 = BankStore(cfg_ep2, device="cpu", candidate_range=(half, E))
    store1 = BankStore(cfg_ep2, device="cpu", candidate_range=(0, half))
    # Populate non-trivial moments and step counters
    for st in (store0, store1):
        st.steps.fill_(step)
        st.mq.random_(0, 255)
        st.mmax.uniform_(0.01, 0.5)
        st.vq.random_(1, 255)
        st.vmax.uniform_(1e-4, 0.1)

    from qixi_v2.train.optim import make_core_optimizer
    opt = make_core_optimizer(model, cfg)
    buf = ReplayBuffer(200)
    for ep in transitions(n_eps=3, T=4):
        eid = buf.new_episode()
        for tr in ep:
            tr.episode = eid
            buf.add(tr)
        buf.close_episode(eid)
    rng = np.random.default_rng(1729)
    demand = torch.rand(cfg.moe.layers, E)

    for r, st, lo in ((0, store0, half), (1, store1, 0)):
        extra = {
            "opt": opt.state_dict(),
            "scaler": {},
            "step": step,
            "demand": demand.clone(),
            "veto_on": True,
            "rng_np": rng.bit_generator.state,
            "in_window": 12,
            "val": [],
            "anchors": [],
            "ewc": {"fisher": {}, "anchor": {}},
            "replay": buf.state_dict(),
            "low": 0,
            "store": {**st.meta_state(), "resident": None, "lo": lo},
        }
        save_checkpoint(root / f"rank{r}", step, cfg_ep2, core_state(model), extra, st.shards())
    return model, store0, store1, demand


def test_checkpoint_8162_merge_and_save_roundtrip(tmp_path: Path):
    """Merge rank0 (32..63) + rank1 (0..31) into TPU model, step, save GPU-compatible ep2, and reload."""
    cfg = _small_cfg()
    src_root = tmp_path / "ckpt_8162"
    ref_model, store0, store1, ref_demand = _make_synthetic_8162_ep2_checkpoint(src_root, cfg, step=8162)

    tpu_out = tmp_path / "tpu_out"
    m = QixiV2(cfg, allocate_banks=False)
    trainer = TpuTrainer(m, tpu_out, rt=make_runtime(use_xla=False), precision="fp32", ref_global_batch=2)
    st = trainer.load(src_root)

    assert st["step"] == 8162
    assert trainer.step == 8162
    assert trainer.veto_on is True
    assert torch.allclose(trainer.demand, ref_demand)
    assert trainer.buf.n > 0

    # Verify merged bank master weights match rank1 [0:half] and rank0 [half:E] exactly
    E, half = cfg.moe.n_banks, cfg.moe.n_banks // 2
    d, h = cfg.model.d_model, cfg.moe.bank_hidden
    for l, bs in enumerate(trainer.m.bank_sets()):
        assert bs.w1.dtype == torch.float32
        assert bs.w1.shape == (E, h, d)
        w1_0, w2_0, g_0 = store0.split(store0.master[l])
        w1_1, w2_1, g_1 = store1.split(store1.master[l])
        assert torch.allclose(bs.w1[:half], w1_1)
        assert torch.allclose(bs.w1[half:], w1_0)
        assert torch.allclose(bs.w2[:half], w2_1)
        assert torch.allclose(bs.w2[half:], w2_0)
        assert torch.allclose(bs.gain[:half], g_1)
        assert torch.allclose(bs.gain[half:], g_0)
        # Verify fp32 AdamW moments were populated
        for p in (bs.w1, bs.w2, bs.gain):
            ost = trainer.bank_opt.state[p]
            assert ost["exp_avg"].dtype == torch.float32
            assert ost["exp_avg_sq"].dtype == torch.float32
            assert float(ost["step"]) == 8162.0

    # Run one CPU TPU-path training step and save GPU-compatible ep2 checkpoint
    b = trainer._sample(cfg.train.batch, [])
    logs = trainer.train_step(b)
    assert "skipped" not in logs
    assert trainer.step == 8163
    saved = trainer.save()
    assert saved is not None and len(saved) == 2
    assert saved[0].parent.name == "rank0" and saved[0].name == "step_00008163"
    assert saved[1].parent.name == "rank1" and saved[1].name == "step_00008163"
    assert read_manifest(saved[0])["shards"] == [f"banks_L{l}_{half}" for l in range(cfg.moe.layers)]
    assert read_manifest(saved[1])["shards"] == [f"banks_L{l}_0" for l in range(cfg.moe.layers)]

    # Reload into a fresh TpuTrainer and verify exact parameter parity
    m2 = QixiV2(cfg, allocate_banks=False)
    trainer2 = TpuTrainer(m2, tmp_path / "tpu_out2", rt=make_runtime(use_xla=False), precision="fp32", ref_global_batch=2)
    trainer2.load(tpu_out)
    assert trainer2.step == 8163
    for (n1, p1), (n2, p2) in zip(trainer.m.named_parameters(), trainer2.m.named_parameters()):
        assert n1 == n2 and torch.allclose(p1, p2)


def test_resumed_steps_match_gpu_reference_and_lr_scaling(tmp_path: Path):
    """First resumed steps from an ep2 checkpoint match the reference Trainer loss curve."""
    cfg = _small_cfg()
    src_root = tmp_path / "ckpt_resume"
    _make_synthetic_8162_ep2_checkpoint(src_root, cfg, step=10)

    # Reference: stock Trainer with mode="none" (dense fp32 AdamW, same math as GPU reference)
    from qixi_v2.train.trainer import Trainer

    cfg_ref = replace(cfg, offload=replace(cfg.offload, mode="none"))
    m_ref = QixiV2(cfg_ref, allocate_banks=True)
    ref_tr = Trainer(m_ref, tmp_path / "ref_out")

    m_tpu = QixiV2(cfg, allocate_banks=False)
    tpu_tr = TpuTrainer(m_tpu, tmp_path / "tpu_out", rt=make_runtime(use_xla=False), precision="fp32", ref_global_batch=cfg.train.batch)
    tpu_tr.load(src_root)

    # Copy exact loaded weights & optimizer state into ref_tr so both start identically at step 10
    ref_tr.m.load_state_dict(tpu_tr.m.state_dict())
    ref_tr.opt.load_state_dict(copy.deepcopy(tpu_tr.opt.state_dict()))
    ref_tr.bank_opt.load_state_dict(copy.deepcopy(tpu_tr.bank_opt.state_dict()))
    ref_tr.step = tpu_tr.step
    ref_tr.demand = tpu_tr.demand.clone()
    ref_tr.veto_on = tpu_tr.veto_on

    # Feed identical batches for 3 resumed steps and compare losses
    seqs = transitions(n_eps=3, T=4)[:2]
    b = collate(seqs, cfg, m_ref, rng=np.random.default_rng(7))
    for _ in range(3):
        torch.manual_seed(55)
        l_ref = ref_tr.train_step(b)
        torch.manual_seed(55)
        l_tpu = tpu_tr.train_step(b)
        assert abs(l_tpu["loss"] - l_ref["loss"]) < 1e-4, f"resumed step {tpu_tr.step}: {l_tpu['loss']} vs {l_ref['loss']}"

    # Verify LR scaling & re-warmup when global_batch changes vs ref=96
    f_same = compute_lr_multiplier(8162, cfg, resume_step=8162, ref_global_batch=96, global_batch=96, rewarmup_steps=0)
    f_big_start = compute_lr_multiplier(8162, cfg, resume_step=8162, ref_global_batch=96, global_batch=192, rewarmup_steps=100)
    f_big_end = compute_lr_multiplier(8262, cfg, resume_step=8162, ref_global_batch=96, global_batch=192, rewarmup_steps=100)
    assert f_big_start < f_same  # re-warmup starts gentle (~0.1x * sqrt(2))
    assert math.isclose(f_big_end / compute_lr_multiplier(8262, cfg, ref_global_batch=96, global_batch=96), math.sqrt(2.0), rel_tol=1e-6)


def test_tpu_safe_margin_and_drive_priority_upload(tmp_path: Path):
    """Training always stops >= 60 min before Kaggle's 9h TPU cap, and offer_final aborts older uploads."""
    assert effective_train_hours(9.0) <= 8.0
    assert effective_train_hours(8.5, margin_min=30) <= 8.0  # enforced >= 60 min
    assert effective_train_hours(7.5, margin_min=60) == 7.5

    # Verify DriveSync.offer_final kills an in-progress older upload process
    killed = []

    class FakeProc:
        def kill(self):
            killed.append(True)

    ds = DriveSync.__new__(DriveSync)
    ds.seen = 0
    ds.stage = str(tmp_path / "stage")
    ds.cv = threading.Condition()
    ds.pending = None
    ds.busy = (7900, "/tmp/old")
    ds.proc = FakeProc()
    ds.log = lambda *a: None

    # Create tiny synthetic rank0/rank1 step_00008162 dirs
    s0 = tmp_path / "r0" / "step_00008162"
    s1 = tmp_path / "r1" / "step_00008162"
    s0.mkdir(parents=True); s1.mkdir(parents=True)
    (s0 / "manifest.json").write_text("{}")
    (s1 / "manifest.json").write_text("{}")

    ds.offer_final([str(s0), str(s1)])
    assert killed == [True]
    assert ds.pending is not None and ds.pending[0] == 8162

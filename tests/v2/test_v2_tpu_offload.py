"""CPU parity and streaming checkpoint tests for single-chip TPU host-offload trainer."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import torch

from qixi_v2.config import tiny_config
from qixi_v2.lifecycle.replay import collate
from qixi_v2.model.brain import QixiV2
from qixi_v2.train.tpu import TpuTrainer, make_runtime
from qixi_v2.train.tpu_offload import TpuOffloadTrainer, backup_to_mounted_drive


def _make_fixed_batches(cfg, model, n_steps: int = 3):
    from qixi_v2.lifecycle.replay import ReplayBuffer
    from qixi_v2.train.collect import Collector
    buf = ReplayBuffer(500)
    col = Collector(model, buf, seed=cfg.seed)
    while not buf.can_sample(cfg.train.seq_len):
        col.collect(cfg.train.seq_len, "p1", 0.0)
    rng = np.random.default_rng(cfg.seed + 99)
    batches = []
    for _ in range(n_steps):
        seqs, w = buf.sample_seqs(cfg.train.batch, cfg.train.seq_len, rng, cfg.policy.actor_replay)
        batches.append(collate(seqs, cfg, model, w, rng=rng))
    return batches


def test_offload_fp32_exact_parity_under_1e5(tmp_path):
    """Host-offloaded fp32 bank AdamW must match reference TpuTrainer to < 1e-5."""
    cfg = tiny_config()
    cfg = replace(cfg, train=replace(cfg.train, batch=4, grad_accum=1))

    torch.manual_seed(cfg.seed)
    m_ref = QixiV2(cfg, allocate_banks=False)
    ref = TpuTrainer(m_ref, tmp_path / "ref", rt=make_runtime(use_xla=False), precision="fp32", ref_global_batch=4)

    torch.manual_seed(cfg.seed)
    m_off = QixiV2(cfg, allocate_banks=False)
    off = TpuOffloadTrainer(
        m_off, tmp_path / "off", rt=make_runtime(use_xla=False), precision="fp32",
        ref_global_batch=4, active_only=False, chunk_banks=2,
    )

    batches = _make_fixed_batches(cfg, m_ref, n_steps=3)

    for s, b in enumerate(batches):
        torch.manual_seed(1000 + s)
        l_ref = ref.train_step(b, sync_logs=True)
        torch.manual_seed(1000 + s)
        l_off = off.train_step(b, sync_logs=True)
        diff_loss = abs(l_ref["loss"] - l_off["loss"])
        diff_gn = abs(l_ref["grad_norm"] - l_off["grad_norm"])
        assert diff_loss < 1e-5, f"step {s}: loss diff {diff_loss} ({l_ref['loss']} vs {l_off['loss']})"
        assert diff_gn < 1e-5, f"step {s}: grad_norm diff {diff_gn}"

    for bs_r, bs_o in zip(m_ref.bank_sets(), m_off.bank_sets()):
        assert (bs_r.w1 - bs_o.w1).abs().max().item() < 1e-5
        assert (bs_r.w2 - bs_o.w2).abs().max().item() < 1e-5
        assert (bs_r.gain - bs_o.gain).abs().max().item() < 1e-5


def test_offload_bf16_compute_keeps_fp32_masters_and_streaming_ckpt(tmp_path):
    """bf16 device weights + fp32 host masters/AdamW + streaming ep2 save/load + Drive backup."""
    cfg = tiny_config()
    cfg = replace(cfg, train=replace(cfg.train, batch=4, grad_accum=2))

    torch.manual_seed(cfg.seed)
    m = QixiV2(cfg, allocate_banks=False)
    tr = TpuOffloadTrainer(
        m, tmp_path / "work", rt=make_runtime(use_xla=False), precision="bf16",
        ref_global_batch=8, active_only=True, chunk_banks=2,
    )
    assert tr.m.bank_sets()[0].w1.dtype == torch.bfloat16
    assert tr.bank_opt.master[0].dtype == torch.float32
    assert tr.bank_opt.exp_avg[0].dtype == torch.float32
    assert tr.bank_opt.exp_avg_sq[0].dtype == torch.float32

    batches = _make_fixed_batches(cfg, m, n_steps=4)
    l1 = tr.train_step([batches[0], batches[1]], sync_logs=True)
    assert np.isfinite(l1["loss"]) and tr.step == 1

    saved = tr.save(keep=1)
    assert len(saved) == 2

    drive_dir = tmp_path / "drive_colab"
    b1 = backup_to_mounted_drive(saved, tr.step, drive_dir, keep=2)
    assert (b1 / "drive_index.json").is_file()

    torch.manual_seed(cfg.seed + 7)
    m2 = QixiV2(cfg, allocate_banks=False)
    tr2 = TpuOffloadTrainer(
        m2, tmp_path / "work2", rt=make_runtime(use_xla=False), precision="bf16",
        ref_global_batch=8, active_only=True, chunk_banks=2,
    )
    st = tr2.load(b1)
    assert st["step"] == 1
    assert tr2.step == 1
    assert (tr.bank_opt.master[0] - tr2.bank_opt.master[0]).abs().max().item() < 1e-6

    torch.manual_seed(2026)
    n1 = tr.train_step([batches[2], batches[3]], sync_logs=True)
    torch.manual_seed(2026)
    n2 = tr2.train_step([batches[2], batches[3]], sync_logs=True)
    assert abs(n1["loss"] - n2["loss"]) < 1e-4, f"resumed loss mismatch: {n1['loss']} vs {n2['loss']}"

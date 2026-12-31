"""Probe: run tiny QIXI-v2 train steps on native Colab TPU with CPU fallback for missing ops."""
import os
import sys
import time
import traceback
from dataclasses import replace
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, "/content/qixi_repo")
REPO = "/content/qixi_repo" if os.path.isdir("/content/qixi_repo") else os.environ.get("QIXI_REPO", "/workspace/qixi-hbi")
sys.path.insert(0, REPO)

import numpy as np
import torch

from qixi_v2.train import tpu_cpu_fallback as fb

T0 = time.time()


def log(*a):
    print(f"[probe {time.time()-T0:6.1f}s]", *a, flush=True)


def build_cfg():
    from qixi_v2.config import tiny_config
    cfg = tiny_config(encoder={"n_materials": 32})
    cur = getattr(cfg.train, "curriculum", None)
    train_kw = dict(batch=2, grad_accum=1, replay_size=2000,
                    phases=replace(cfg.train.phases, p1=0))  # phase != p1 -> actor_on=True
    if cur is not None:
        train_kw["curriculum"] = replace(cur, p1_physics=False)
    cfg = replace(cfg, train=replace(cfg.train, **train_kw), offload=replace(cfg.offload, mode="none"))
    return cfg


def make_batches(trainer, n=2):
    from qixi_v2.train import fast_data as FD
    from qixi_v2.train.tpu import phase_of
    cfg = trainer.cfg
    c = trainer.collector
    c.B = cfg.train.batch
    phase, prog = phase_of(trainer.step, cfg)
    # Same producer as the Colab run for p1; for later phases the prefetcher hands off to
    # the synchronous collector, which runs the model policy.
    try:
        eps = FD.collect_p1(c, max(cfg.train.seq_len * 3, 12), prog)
    except Exception:
        traceback.print_exc()
        eps = []
    if phase != "p1":
        try:
            eps2 = c.collect(max(cfg.train.seq_len * 3, 12), phase=phase, progress=prog)
            eps = list(eps) + list(eps2)
        except Exception:
            log("collector.collect failed in phase", phase)
            traceback.print_exc()
    fresh = [ep for ep in eps if len(ep) >= cfg.train.seq_len]
    guard = 0
    while not trainer.buf.can_sample(cfg.train.seq_len) and not fresh and guard < 20:
        eps = FD.collect_p1(c, cfg.train.seq_len * 2, prog)
        fresh = [ep for ep in eps if len(ep) >= cfg.train.seq_len]
        guard += 1
    out = []
    for _ in range(n):
        seqs, w = FD.draw(trainer, cfg.train.batch, fresh)
        out.append(FD.collate(seqs, cfg, trainer.m, w, trainer.rng, pin=False))
    return phase, out


def main():
    from qixi_v2.model.brain import QixiV2
    from qixi_v2.train.tpu_offload import TpuOffloadTrainer, make_colab_tpu_runtime
    from qixi_v2.train.tpu import phase_of

    force_cpu = os.environ.get("QIXI_PROBE_CPU") == "1"
    if force_cpu:
        from qixi_v2.train.tpu import make_runtime
        rt = make_runtime(use_xla=False)
    else:
        rt = make_colab_tpu_runtime(require_tpu=True)
    log("device", rt.device, "torch", torch.__version__)

    cfg = build_cfg()
    log("cfg tiny: d_model", cfg.model.d_model, "moe layers", cfg.moe.layers, "banks", cfg.moe.n_banks,
        "seq_len", cfg.train.seq_len, "phases", cfg.train.phases)
    model = QixiV2(cfg, allocate_banks=False)
    trainer = TpuOffloadTrainer(model, "/tmp/qixi_probe_run", rt=rt, precision="bf16")
    n_params = sum(p.numel() for p in model.parameters())
    log("trainer ready, params(incl banks on device)", n_params)

    fb.enable()
    losses = []
    for i in range(2):
        phase, batches = make_batches(trainer, n=1)
        ph, _ = phase_of(trainer.step, cfg)
        log(f"step#{i} trainer.step={trainer.step} phase={ph} actor_on={ph != 'p1'}")
        logs = trainer.train_step(batches, sync_logs=True)
        losses.append(logs.get("loss"))
        log(f"step#{i} done loss={logs.get('loss')} gn={logs.get('grad_norm')} skipped={logs.get('skipped', 0)} step={trainer.step}")
    print("LOSSES", losses, flush=True)
    print("FALLBACK OPS:", flush=True)
    ops = fb.report()
    print("FALLBACK SET:", sorted(ops), flush=True)
    print("PROBE DONE", flush=True)


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        traceback.print_exc()
        print("PROBE CRASHED; ops collected so far:", flush=True)
        fb.report()
        print("FALLBACK SET:", sorted(fb.FALLBACK_OPS), flush=True)
        sys.exit(1)

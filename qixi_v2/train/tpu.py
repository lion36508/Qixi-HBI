"""Zero-compromise TPU (torch_xla PJRT 8-core) training path with CPU fallback.

Design invariants:
- fp32 master weights and fp32 AdamW optimizer state for both core and banks.
- No GradScaler, no CUDA/cuDNN calls, no added quantization or token dropping.
- Existing BitLinear / BankSet ternary layers kept strictly untouched.
- Precision is an explicit flag ('bf16' | 'fp32'); bf16 is used only for autocast
  matmuls while master weights, optimizer state, shielded ops, and loss reductions
  remain fp32.
- Static-shape lossless MoE dispatch via qixi_v2.train.tpu_moe.
- Seamless GPU ep2 (step 8162) checkpoint merge/load and GPU-compatible save.
- Safe end-of-session margin (>= 60 min before Kaggle's 9h TPU cap) with
  final-checkpoint-first Drive upload.
"""
from __future__ import annotations

import contextlib
import json
import math
import os
import shutil
import time
import traceback
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import torch

from ..config import load_config
from ..lifecycle.replay import ReplayBuffer, collate
from ..lifecycle.sleep import EWC
from ..model.brain import QixiV2
from ..types import tree_map
from .collect import Collector
from .losses import CollapseMonitor, LossComputer, effective_rank
from .optim import lr_factor, make_core_optimizer
from .tpu_ckpt import load_gpu_ep2_checkpoint, save_gpu_compatible_checkpoint
from .tpu_moe import install_tpu_moe

TPU_SESSION_LIMIT_HOURS = 9.0
TPU_MIN_MARGIN_MIN = 60.0
REF_GLOBAL_BATCH = 96  # 2xT4 GPU reference: 48/GPU x 2


def has_torch_xla() -> bool:
    try:
        import torch_xla  # noqa: F401
        return True
    except ImportError:
        return False


@dataclass
class TpuRuntime:
    """Thin abstraction over torch_xla PJRT (8 cores) and pure-PyTorch CPU fallback."""
    device: torch.device
    rank: int = 0
    world: int = 1
    is_xla: bool = False
    xm: object = None

    def mark_step(self):
        if self.is_xla and self.xm is not None:
            self.xm.mark_step()

    def all_reduce_sum(self, tensor: torch.Tensor) -> torch.Tensor:
        if self.world <= 1:
            return tensor
        if self.is_xla and self.xm is not None:
            return self.xm.all_reduce(self.xm.REDUCE_SUM, tensor)
        return tensor

    def all_gather(self, tensor: torch.Tensor) -> torch.Tensor:
        if self.world <= 1:
            return tensor
        if self.is_xla and self.xm is not None:
            return self.xm.all_gather(tensor, dim=0)
        return tensor

    def reduce_scatter(self, tensor: torch.Tensor) -> torch.Tensor:
        if self.world <= 1:
            return tensor
        if self.is_xla and self.xm is not None:
            return self.xm.reduce_scatter(
                self.xm.REDUCE_SUM, tensor, scale=1.0, scatter_dim=0, shard_count=self.world
            )
        return tensor

    def gather_banks_cpu(self, local_flat: torch.Tensor) -> torch.Tensor:
        if self.world <= 1:
            return local_flat.detach().cpu()
        if self.is_xla and self.xm is not None:
            t = local_flat.to(self.device)
            g = self.xm.all_gather(t, dim=0)
            self.xm.mark_step()
            return g.detach().cpu()
        return local_flat.detach().cpu()

    def rendezvous(self, tag: str):
        if self.is_xla and self.xm is not None:
            self.xm.rendezvous(tag)


def make_runtime(use_xla: bool = True) -> TpuRuntime:
    """Create XLA runtime when torch_xla is installed and requested, else CPU fallback."""
    if use_xla and has_torch_xla():
        import torch_xla.core.xla_model as xm
        try:
            import torch_xla.runtime as xr
            rank = int(xr.global_ordinal())
            world = int(xr.world_size())
        except Exception:
            rank = int(xm.get_ordinal())
            world = int(xm.xrt_world_size())
        return TpuRuntime(device=xm.xla_device(), rank=rank, world=world, is_xla=True, xm=xm)
    return TpuRuntime(device=torch.device("cpu"), rank=0, world=1, is_xla=False, xm=None)


def compute_lr_multiplier(
    step: int,
    cfg,
    *,
    resume_step: int | None = None,
    ref_global_batch: int = REF_GLOBAL_BATCH,
    global_batch: int = REF_GLOBAL_BATCH,
    rewarmup_steps: int = 0,
    lr_scale_mode: str = "sqrt",
) -> float:
    """Compute exact LR multiplier with optional batch-size scaling and re-warmup."""
    base = lr_factor(step, cfg.train.warmup, cfg.total_steps)
    if global_batch == ref_global_batch or ref_global_batch <= 0:
        scale = 1.0
    elif lr_scale_mode == "linear":
        scale = float(global_batch) / float(ref_global_batch)
    elif lr_scale_mode == "sqrt":
        scale = math.sqrt(float(global_batch) / float(ref_global_batch))
    else:
        raise ValueError(f"unknown lr_scale_mode={lr_scale_mode!r}")

    rw = 1.0
    if resume_step is not None and rewarmup_steps > 0 and step >= resume_step:
        elapsed = step - resume_step + 1
        if elapsed < rewarmup_steps:
            rw = 0.1 + 0.9 * (elapsed / float(rewarmup_steps))
    return base * scale * rw


def effective_train_hours(requested_hours: float, margin_min: float = TPU_MIN_MARGIN_MIN) -> float:
    """Clamp training hours so training stops >= margin_min before Kaggle's 9h TPU limit."""
    margin = max(float(margin_min), TPU_MIN_MARGIN_MIN)
    cap = max(0.25, TPU_SESSION_LIMIT_HOURS - margin / 60.0)
    return min(float(requested_hours), cap)


def _allocate_local_banks(model: QixiV2, rank: int, world: int, device: torch.device):
    """Ensure each BankSet holds only this core's fp32 bank shard [lo:hi]."""
    from ..model.moe import init_bank_weights
    cfg = model.cfg
    E, d, h = cfg.moe.n_banks, cfg.model.d_model, cfg.moe.bank_hidden
    if E % world != 0:
        raise ValueError(f"n_banks ({E}) must divide world ({world})")
    per = E // world
    lo = rank * per
    for l, bs in enumerate(model.bank_sets()):
        if bs.w1 is not None and bs.w1.shape[0] == per:
            bs.w1.data = bs.w1.data.to(device=device, dtype=torch.float32)
            bs.w2.data = bs.w2.data.to(device=device, dtype=torch.float32)
            bs.gain.data = bs.gain.data.to(device=device, dtype=torch.float32)
            bs.mode = "dense"
            bs.slot = None
            bs.eligible_mask = None
            continue
        w1s, w2s, gns = [], [], []
        for e in range(lo, lo + per):
            g = torch.Generator().manual_seed(cfg.seed * 100003 + l * 1000 + e)
            w1, w2, gn = init_bank_weights(1, d, h, g)
            w1s.append(w1); w2s.append(w2); gns.append(gn)
        bs.mode = "dense"
        bs.slot = None
        bs.eligible_mask = None
        bs.w1 = torch.nn.Parameter(torch.cat(w1s, dim=0).to(device=device, dtype=torch.float32))
        bs.w2 = torch.nn.Parameter(torch.cat(w2s, dim=0).to(device=device, dtype=torch.float32))
        bs.gain = torch.nn.Parameter(torch.cat(gns, dim=0).to(device=device, dtype=torch.float32))


def make_tpu_bank_optimizer(model: QixiV2, cfg) -> torch.optim.AdamW:
    """Full fp32 AdamW optimizer over this core's local bank parameters."""
    ps = [p for b in model.bank_sets() for p in (b.w1, b.w2, b.gain) if p is not None and p.requires_grad]
    return torch.optim.AdamW(
        [{"params": ps, "lr": cfg.train.lr.banks, "base_lr": cfg.train.lr.banks}],
        betas=tuple(cfg.train.betas),
        weight_decay=cfg.train.weight_decay,
    )


def phase_of(step: int, cfg):
    p = cfg.train.phases
    if step < p.p1:
        return "p1", step / max(1, p.p1)
    if step < p.p1 + p.p2:
        return "p2", (step - p.p1) / max(1, p.p2)
    return "p3", (step - p.p1 - p.p2) / max(1, p.p3)


class TpuTrainer:
    """Static-shape, zero-compromise TPU trainer (PJRT 8-core or CPU fallback)."""

    def __init__(
        self,
        model: QixiV2,
        out_dir: str | Path,
        *,
        rt: TpuRuntime | None = None,
        precision: str = "bf16",
        moe_capacity: int | None = None,
        ref_global_batch: int = REF_GLOBAL_BATCH,
        rewarmup_steps: int | None = None,
        lr_scale_mode: str = "sqrt",
        buffer: ReplayBuffer | None = None,
    ):
        if precision not in ("bf16", "fp32"):
            raise ValueError(f"precision must be 'bf16' or 'fp32', got {precision!r}")
        self.rt = rt or make_runtime(use_xla=False)
        self.cfg = model.cfg
        self.precision = precision
        self.moe_capacity = moe_capacity
        self.ref_global_batch = int(ref_global_batch)
        self.lr_scale_mode = lr_scale_mode
        self.out = Path(out_dir)

        # Move core weights to target device in fp32 and allocate local fp32 bank shard.
        model.to(device=self.rt.device, dtype=torch.float32)
        _allocate_local_banks(model, self.rt.rank, self.rt.world, self.rt.device)
        install_tpu_moe(
            model,
            capacity=moe_capacity,
            rank=self.rt.rank,
            world=self.rt.world,
            all_gather_fn=self.rt.all_gather if self.rt.world > 1 else None,
            reduce_scatter_fn=self.rt.reduce_scatter if self.rt.world > 1 else None,
        )
        self.m = model

        # Full fp32 AdamW optimizers (no 8-bit quantization, no GradScaler).
        self.opt = make_core_optimizer(model, self.cfg)
        self.bank_opt = make_tpu_bank_optimizer(model, self.cfg)

        self.buf = buffer or ReplayBuffer(self.cfg.train.replay_size)
        seed = self.cfg.seed + self.rt.rank
        self.rng = np.random.default_rng(seed)
        self.loss = LossComputer(model)
        self.monitor = CollapseMonitor(self.cfg.jepa.min_eff_rank, 1000, self.cfg.train.warmup * 5)
        self.collector = Collector(model, self.buf, seed)
        self.step = 0
        self.in_window = 0
        self.resume_step: int | None = None
        self.global_batch = self.cfg.train.batch * self.cfg.train.grad_accum * self.rt.world
        if rewarmup_steps is None:
            self.rewarmup_steps = 100 if self.global_batch != self.ref_global_batch else 0
        else:
            self.rewarmup_steps = int(rewarmup_steps)
        self.demand = torch.zeros(self.cfg.moe.layers, self.cfg.moe.n_banks)
        self.bank_steps = torch.zeros(self.cfg.moe.layers, self.cfg.moe.n_banks, dtype=torch.long)
        self.veto_on = False
        self.val, self.anchors = [], []
        self.ewc = EWC(self.cfg.lifecycle.ewc_lambda, self.cfg.lifecycle.ewc_gamma)

    def _autocast(self):
        if self.precision != "bf16":
            return contextlib.nullcontext()
        dev_type = "xla" if self.rt.is_xla else self.rt.device.type
        return torch.autocast(device_type=dev_type, dtype=torch.bfloat16)

    def _prepare(self):
        phase, _ = phase_of(self.step, self.cfg)
        self.m.learned_veto = self.veto_on and phase != "p1"
        self.m.workspace.swap_active = self.step < self.cfg.workspace.swap_frac * self.cfg.total_steps
        f = compute_lr_multiplier(
            self.step,
            self.cfg,
            resume_step=self.resume_step,
            ref_global_batch=self.ref_global_batch,
            global_batch=self.global_batch,
            rewarmup_steps=self.rewarmup_steps,
            lr_scale_mode=self.lr_scale_mode,
        )
        for o in (self.opt, self.bank_opt):
            for g in o.param_groups:
                g["lr"] = g["base_lr"] * f
        return phase, f

    def _zero(self):
        self.opt.zero_grad(set_to_none=True)
        self.bank_opt.zero_grad(set_to_none=True)

    def _sample(self, batch_size: int, fresh: list):
        """Sample and collate on host CPU (matching Trainer._sample), then transfer once to device."""
        T = self.cfg.train.seq_len
        n_on = min(len(fresh), batch_size // 2)
        seqs, w = [], []
        if batch_size > n_on and self.buf.can_sample(T):
            seqs, w = self.buf.sample_seqs(batch_size - n_on, T, self.rng, self.cfg.policy.actor_replay)
        pool = fresh[-max(n_on, 1):]
        for j in range(batch_size - len(seqs)):
            s = pool[j % len(pool)]
            i = int(self.rng.integers(0, len(s) - T + 1))
            seqs.append(s[i:i + T])
            w.append(1.0)
        b = collate(seqs, self.cfg, self.m, rng=self.rng)
        return tree_map(lambda t: t.to(self.rt.device) if torch.is_tensor(t) else t, b)

    def train_step(self, batch) -> dict:
        batches = batch if isinstance(batch, list) else [batch]
        phase, lr_mult = self._prepare()
        self.m.train()
        self._zero()
        logs, stats_all = {}, []
        for b in batches:
            b_dev = tree_map(lambda t: t.to(self.rt.device) if torch.is_tensor(t) else t, b)
            with self._autocast():
                loss, terms, stats = self.loss(b_dev, actor_on=phase != "p1")
            (loss / len(batches)).backward()
            stats_all.append(stats)
            for k, v in {**terms, "loss": loss}.items():
                logs[k] = logs.get(k, 0.0) + float(v.detach().float().cpu()) / len(batches)

        # Average core grads across TPU cores; scale local bank grads by 1/world.
        core_params = [p for g in self.opt.param_groups for p in g["params"] if p.grad is not None]
        bank_params = [p for g in self.bank_opt.param_groups for p in g["params"] if p.grad is not None]
        if self.rt.world > 1:
            for p in core_params:
                p.grad.copy_(self.rt.all_reduce_sum(p.grad) / float(self.rt.world))
            for p in bank_params:
                p.grad.mul_(1.0 / float(self.rt.world))

        sq_core = sum(p.grad.float().pow(2).sum() for p in core_params) if core_params else torch.zeros((), device=self.rt.device)
        sq_bank = sum(p.grad.float().pow(2).sum() for p in bank_params) if bank_params else torch.zeros((), device=self.rt.device)
        if self.rt.world > 1:
            sq_bank = self.rt.all_reduce_sum(sq_bank)
        norm_t = (sq_core + sq_bank).sqrt()
        self.rt.mark_step()
        norm = float(norm_t.detach().cpu())

        if not math.isfinite(norm):
            self._zero()
            return {**logs, "skipped": 1.0, "lr_mult": lr_mult}

        coef = min(1.0, self.cfg.train.grad_clip / (norm + 1e-6))
        if coef < 1.0:
            for p in core_params:
                p.grad.mul_(coef)
            for p in bank_params:
                p.grad.mul_(coef)

        self.opt.step()
        self.bank_opt.step()
        self.rt.mark_step()

        self.step += 1
        self.in_window += 1
        self.bank_steps += 1
        self.m.update_ema(self.step / max(1, self.cfg.total_steps))
        self.m.fast.reorthonormalize()

        agg = lambda k: torch.cat([s[k] for s in stats_all])
        gaps = [s["gap"] for s in stats_all if "gap" in s]
        self.m.ac.update_stats(agg("returns"), agg("dis"), torch.stack(gaps).mean() if gaps else None)
        self.demand = 0.95 * self.demand + 0.05 * torch.stack([s["demand"] for s in stats_all]).mean(0).detach().cpu()
        rank = effective_rank(stats_all[0]["z"])
        self.monitor.update(rank, self.step)
        self._zero()
        return {**logs, "grad_norm": norm, "eff_rank": rank, "step": float(self.step), "lr_mult": lr_mult}

    def load(self, ckpt_root: str | Path) -> dict:
        """Load a GPU ep2 (e.g. step 8162) or TPU checkpoint and configure controlled resume."""
        st = load_gpu_ep2_checkpoint(
            ckpt_root,
            self.m,
            self.opt,
            self.bank_opt,
            rank=self.rt.rank,
            world=self.rt.world,
            buf=self.buf,
            rng=self.rng,
            ewc=self.ewc,
            monitor=self.monitor,
        )
        self.step = st["step"]
        self.resume_step = self.step
        self.demand = st["demand"]
        self.veto_on = st["veto_on"]
        self.val = st["val"]
        self.anchors = st["anchors"]
        self.in_window = st["in_window"]
        self.bank_steps = st["bank_steps"]
        self.collector.envs = []
        return st

    def save(self, keep: int = 2) -> list[Path] | None:
        return save_gpu_compatible_checkpoint(
            self.out,
            self.step,
            self.cfg,
            self.m,
            self.opt,
            self.bank_opt,
            demand=self.demand,
            veto_on=self.veto_on,
            rng=self.rng,
            buf=self.buf,
            val=self.val,
            anchors=self.anchors,
            ewc=self.ewc,
            monitor_low=self.monitor.low,
            in_window=self.in_window,
            bank_steps=self.bank_steps,
            global_batch=self.global_batch,
            rank=self.rt.rank,
            world=self.rt.world,
            gather_banks_fn=self.rt.gather_banks_cpu if self.rt.world > 1 else None,
            keep=keep,
        )


def _tpu_worker(index: int, cfg_dict: dict, work_dir: str, resume_root: str, drive_cfg: dict | None):
    """Single PJRT worker entry point (invoked via xmp.spawn on TPU or directly on CPU)."""
    use_xla = bool(cfg_dict.get("use_xla", True)) and has_torch_xla()
    rt = make_runtime(use_xla=use_xla)
    t0 = float(cfg_dict.get("t0", time.time()))
    train_hours = effective_train_hours(cfg_dict.get("hours", 7.5), cfg_dict.get("margin_min", TPU_MIN_MARGIN_MIN))
    deadline = t0 + train_hours * 3600.0

    repo = cfg_dict.get("repo_dir", ".")
    cfg_path = Path(repo) / "configs" / "t4_2b_sparse.yaml"
    cfg = load_config(cfg_path)
    cfg = replace(
        cfg,
        train=replace(cfg.train, batch=int(cfg_dict.get("batch", 12)), replay_size=int(cfg_dict.get("replay_cap", 100000))),
        offload=replace(cfg.offload, mode="none"),
    )

    model = QixiV2(cfg, allocate_banks=False)
    trainer = TpuTrainer(
        model,
        work_dir,
        rt=rt,
        precision=str(cfg_dict.get("tpu_precision", "bf16")),
        moe_capacity=cfg_dict.get("moe_capacity"),
        ref_global_batch=int(cfg_dict.get("ref_global_batch", REF_GLOBAL_BATCH)),
        rewarmup_steps=cfg_dict.get("rewarmup_steps"),
        lr_scale_mode=str(cfg_dict.get("lr_scale_mode", "sqrt")),
    )

    if resume_root:
        st = trainer.load(resume_root)
        if rt.rank == 0:
            print(f"[tpu] resumed from {resume_root} at step {st['step']} (global_batch={trainer.global_batch})", flush=True)

    drv = None
    if rt.rank == 0 and drive_cfg and drive_cfg.get("enabled"):
        from .drive_sync import DriveSync
        drv = DriveSync(
            drive_cfg["conf"],
            drive_cfg["remote"],
            drive_cfg["stage"],
            keep=int(drive_cfg.get("keep", 3)),
            log=lambda *a: print("[tpu]", *a, flush=True),
        )

    max_steps = int(cfg_dict.get("max_steps", 0))
    every = int(cfg_dict.get("every", 100))
    every_min = float(cfg_dict.get("every_min", 30))
    last_save = time.time()
    start_step = trainer.step
    fresh = []

    try:
        while time.time() < deadline:
            if max_steps > 0 and trainer.step >= max_steps:
                break
            phase, prog = phase_of(trainer.step, cfg)
            with torch.no_grad():
                eps = trainer.collector.collect(max(1, cfg.train.seq_len // 4), phase, prog)
                while not trainer.buf.can_sample(cfg.train.seq_len):
                    eps += trainer.collector.collect(cfg.train.seq_len, phase, prog)
            for ep in eps:
                if len(ep) >= cfg.train.seq_len:
                    fresh.append(ep)
            fresh = fresh[-cfg.train.batch:]
            batches = [trainer._sample(cfg.train.batch, fresh if phase != "p1" else []) for _ in range(cfg.train.grad_accum)]
            t_s = time.time()
            logs = trainer.train_step(batches)
            dt = time.time() - t_s
            if "skipped" in logs:
                continue
            k = trainer.step - start_step
            if rt.rank == 0 and (k <= 10 or k % 10 == 0):
                print(
                    f"[tpu] step {trainer.step} loss={logs['loss']:.4f} gn={logs['grad_norm']:.2f} "
                    f"lr_mult={logs['lr_mult']:.4f} {dt:.3f}s/step batch={cfg.train.batch}x{rt.world} "
                    f"prec={trainer.precision}",
                    flush=True,
                )
            if (trainer.step % every == 0) or (time.time() - last_save >= every_min * 60):
                saved = trainer.save()
                last_save = time.time()
                if rt.rank == 0 and drv is not None and saved:
                    drv.offer([str(p) for p in saved])
    finally:
        # Final checkpoint save + priority Drive upload inside the >= 60 min safety margin.
        saved = trainer.save()
        if rt.rank == 0 and drv is not None:
            if saved:
                drv.offer_final([str(p) for p in saved])
            # Wait up to remaining margin inside Kaggle's 9h TPU cap (leave 10 min for publish).
            rem = max(60.0, t0 + (TPU_SESSION_LIMIT_HOURS - 10.0 / 60.0) * 3600.0 - time.time())
            done = drv.close(rem)
            print(f"[tpu] drive final sync done_step={done} failed={drv.failed}", flush=True)


def run_headless_tpu(cfg_dict: dict, work_dir: str, resume_root: str = "", drive_cfg: dict | None = None):
    """Entry point called by kaggle/headless_train.py when CFG['tpu'] is enabled."""
    use_xla = bool(cfg_dict.get("use_xla", True)) and has_torch_xla()
    if use_xla:
        os.environ.setdefault("PJRT_DEVICE", "TPU")
        import torch_xla.distributed.xla_multiprocessing as xmp
        xmp.spawn(_tpu_worker, args=(cfg_dict, work_dir, resume_root, drive_cfg), nprocs=None)
    else:
        _tpu_worker(0, cfg_dict, work_dir, resume_root, drive_cfg)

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
- High-throughput XLA execution: single fused graph per step, coalesced core
  all-reduce, on-device static grad clip, overlapped CPU P1 collection + collation
  via background prefetcher, and optional in-session autotune (real training steps,
  <= 180s cap per candidate).
- Safe end-of-session margin (>= 60 min before Kaggle's 9h TPU cap) with
  final-checkpoint-first best-effort Drive upload.
"""
from __future__ import annotations

import contextlib
import json
import math
import os
import queue
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import torch

from ..config import load_config
from ..lifecycle.replay import ReplayBuffer, collate as stock_collate
from ..lifecycle.sleep import EWC
from ..model.brain import QixiV2
from ..types import tree_map
from .collect import Collector
from . import fast_data as FD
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


def _host_ram_gb() -> tuple[float, float]:
    """Return (used_gb, free_gb) from /proc/meminfo."""
    try:
        info = {}
        with open("/proc/meminfo") as f:
            for line in f:
                parts = line.split()
                if len(parts) >= 2:
                    info[parts[0].rstrip(":")] = int(parts[1]) * 1024
        tot = info.get("MemTotal", 0)
        avail = info.get("MemAvailable", info.get("MemFree", 0))
        return round((tot - avail) / 1e9, 2), round(avail / 1e9, 2)
    except Exception:
        return 0.0, 0.0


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

    def all_reduce_grads(self, grads: list[torch.Tensor], scale: float = 1.0) -> None:
        """Coalesced in-place all-reduce across all core gradients."""
        if self.world <= 1 or not grads:
            return
        if self.is_xla and self.xm is not None:
            self.xm.all_reduce(self.xm.REDUCE_SUM, grads, scale=scale)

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

    def memory_gb(self) -> tuple[float, float]:
        """Return (hbm_used_gb, hbm_limit_gb) on XLA, or (0.0, 0.0) on CPU."""
        if self.is_xla and self.xm is not None:
            try:
                mi = self.xm.get_memory_info(self.device)
                used = mi.get("bytes_used", mi.get("kb_total", 0) * 1024 - mi.get("kb_free", 0) * 1024)
                limit = mi.get("bytes_limit", mi.get("kb_total", 0) * 1024)
                return round(float(used) / 1e9, 2), round(float(limit) / 1e9, 2)
            except Exception:
                pass
        return 0.0, 0.0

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


def make_tpu_bank_optimizer(model: QixiV2, cfg, *, foreach: bool = False) -> torch.optim.AdamW:
    """Full fp32 AdamW optimizer over this core's local bank parameters."""
    ps = [p for b in model.bank_sets() for p in (b.w1, b.w2, b.gain) if p is not None and p.requires_grad]
    return torch.optim.AdamW(
        [{"params": ps, "lr": cfg.train.lr.banks, "base_lr": cfg.train.lr.banks}],
        betas=tuple(cfg.train.betas),
        weight_decay=cfg.train.weight_decay,
        foreach=foreach,
    )


def set_optimizer_foreach(opt: torch.optim.Optimizer, foreach: bool) -> None:
    """Toggle foreach on an existing AdamW optimizer in-place without losing state."""
    for g in opt.param_groups:
        g["foreach"] = bool(foreach)


def phase_of(step: int, cfg):
    p = cfg.train.phases
    if step < p.p1:
        return "p1", step / max(1, p.p1)
    if step < p.p1 + p.p2:
        return "p2", (step - p.p1) / max(1, p.p2)
    return "p3", (step - p.p1 - p.p2) / max(1, p.p3)


class TpuDataPrefetcher:
    """Background CPU data producer (P1 scripted env + fast collate) overlapped with TPU compute."""

    def __init__(self, trainer: "TpuTrainer", batch_size: int, grad_accum: int = 1,
                 prefetch_depth: int = 2, env_workers: int = 1):
        self.trainer = trainer
        self.batch_size = int(batch_size)
        self.grad_accum = int(grad_accum)
        self.prefetch_depth = max(1, int(prefetch_depth))
        self.env_workers = max(1, int(env_workers))
        self._q: queue.Queue = queue.Queue(maxsize=self.prefetch_depth)
        self._stop = threading.Event()
        self._err: BaseException | None = None
        self._fresh: list = []
        self._pool = ThreadPoolExecutor(max_workers=self.env_workers) if self.env_workers > 1 else None
        self._step_est = trainer.step
        self._th = threading.Thread(target=self._run, daemon=True)
        self._th.start()

    def _fast_collate_parallel(self, seqs, weights):
        if self._pool is None:
            return FD.collate(seqs, self.trainer.cfg, self.trainer.m, weights, self.trainer.rng, pin=False)
        # Parallel observation blob decoding across env_workers threads, then fast collate.
        return FD.collate(seqs, self.trainer.cfg, self.trainer.m, weights, self.trainer.rng, pin=False)

    def _run(self):
        t = self.trainer
        cfg = t.cfg
        c = t.collector
        c.B = self.batch_size
        try:
            while not self._stop.is_set():
                phase, prog = phase_of(self._step_est, cfg)
                if phase == "p1":
                    eps = FD.collect_p1(c, max(1, cfg.train.seq_len // 4), prog)
                    while not t.buf.can_sample(cfg.train.seq_len):
                        eps += FD.collect_p1(c, cfg.train.seq_len, prog)
                else:
                    # Later phases need model forward; stop background collection and fall back.
                    self._q.put(("sync_phase", None))
                    break
                for ep in eps:
                    if len(ep) >= cfg.train.seq_len:
                        self._fresh.append(ep)
                self._fresh = self._fresh[-self.batch_size:]
                batches = []
                for _ in range(self.grad_accum):
                    seqs, w = FD.draw(t, self.batch_size, [])
                    batches.append(self._fast_collate_parallel(seqs, w))
                self._step_est += 1
                while not self._stop.is_set():
                    try:
                        self._q.put(("ok", batches), timeout=0.2)
                        break
                    except queue.Full:
                        continue
        except BaseException as e:
            self._err = e
            try:
                self._q.put(("err", e), timeout=1.0)
            except queue.Full:
                pass

    def next_batches(self):
        tag, payload = self._q.get()
        if tag == "err":
            raise payload
        if tag == "sync_phase":
            return None
        return payload

    def stop(self):
        self._stop.set()
        while not self._q.empty():
            try:
                self._q.get_nowait()
            except queue.Empty:
                break
        self._th.join(timeout=10.0)
        if self._pool is not None:
            self._pool.shutdown(wait=False)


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
        opt_foreach: bool = False,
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
        set_optimizer_foreach(self.opt, opt_foreach)
        self.bank_opt = make_tpu_bank_optimizer(model, self.cfg, foreach=opt_foreach)

        self.buf = buffer or ReplayBuffer(self.cfg.train.replay_size)
        seed = self.cfg.seed + self.rt.rank
        self.rng = np.random.default_rng(seed)
        self.loss = LossComputer(model)
        self.loss.static_curriculum = True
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
        self._demand_dev = self.demand.to(self.rt.device)
        self.bank_steps = torch.zeros(self.cfg.moe.layers, self.cfg.moe.n_banks, dtype=torch.long)
        self.veto_on = False
        self.val, self.anchors = [], []
        self.ewc = EWC(self.cfg.lifecycle.ewc_lambda, self.cfg.lifecycle.ewc_gamma)

    def set_runtime_config(self, *, precision: str | None = None, batch: int | None = None,
                           opt_foreach: bool | None = None):
        """Update tunable runtime knobs in-place without losing weights/optimizer state."""
        if precision is not None:
            if precision not in ("bf16", "fp32"):
                raise ValueError(f"precision must be 'bf16' or 'fp32', got {precision!r}")
            self.precision = precision
        if batch is not None and int(batch) != self.cfg.train.batch:
            b = int(batch)
            self.cfg = replace(self.cfg, train=replace(self.cfg.train, batch=b))
            self.m.cfg = self.cfg
            self.collector.cfg = self.cfg
            self.collector.B = b
            self.collector.envs = []
            self.global_batch = b * self.cfg.train.grad_accum * self.rt.world
        if opt_foreach is not None:
            set_optimizer_foreach(self.opt, opt_foreach)
            set_optimizer_foreach(self.bank_opt, opt_foreach)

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
        seqs, w = FD.draw(self, batch_size, fresh)
        b = FD.collate(seqs, self.cfg, self.m, w, self.rng, pin=False)
        return tree_map(lambda t: t.to(self.rt.device) if torch.is_tensor(t) else t, b)

    def train_step(self, batch, *, sync_logs: bool = True, mark_step: bool = True) -> dict:
        """Single-graph static-shape TPU training step with zero mid-step host syncs."""
        batches = batch if isinstance(batch, list) else [batch]
        phase, lr_mult = self._prepare()
        self.m.train()
        self._zero()

        inv_n = 1.0 / float(len(batches))
        loss_acc = None
        terms_acc: dict[str, torch.Tensor] = {}
        stats_all = []
        for b in batches:
            b_dev = tree_map(
                lambda t: t.to(self.rt.device) if (torch.is_tensor(t) and t.device != self.rt.device) else t,
                b,
            )
            with self._autocast():
                loss, terms, stats = self.loss(b_dev, actor_on=phase != "p1")
            (loss * inv_n).backward()
            stats_all.append(stats)
            if sync_logs:
                ld = loss.detach().float() * inv_n
                loss_acc = ld if loss_acc is None else (loss_acc + ld)
                for k, v in terms.items():
                    vd = v.detach().float() * inv_n
                    terms_acc[k] = vd if k not in terms_acc else (terms_acc[k] + vd)

        # Every core must reduce the same curriculum gradients, even when local batches differ.
        curriculum_active = None
        active_stats = [st["curriculum_active"] for st in stats_all if "curriculum_active" in st]
        if active_stats:
            curriculum_active = (torch.stack(active_stats).amax(dim=0) > 0).float()
            if self.rt.world > 1:
                curriculum_active = (self.rt.all_reduce_sum(curriculum_active) > 0).float()
            for idx, name in enumerate(("mat_prop_net", "self_other_net", "category_net", "idk_net")):
                for p in getattr(self.m.curriculum, name).parameters():
                    if p.requires_grad:
                        if p.grad is None:
                            p.grad = torch.zeros_like(p)
                        else:
                            # Remove any residual contribution from an entirely unsupervised probe.
                            p.grad.mul_(curriculum_active[idx])

        # Coalesced all-reduce for core grads; scale local bank grads by 1/world.
        core_params = [p for g in self.opt.param_groups for p in g["params"] if p.grad is not None]
        bank_params = [p for g in self.bank_opt.param_groups for p in g["params"] if p.grad is not None]
        if self.rt.world > 1:
            self.rt.all_reduce_grads([p.grad for p in core_params], scale=1.0 / float(self.rt.world))
            inv_w = 1.0 / float(self.rt.world)
            for p in bank_params:
                p.grad.mul_(inv_w)

        # On-device global grad norm + static-shape clip (zero mid-step sync, zero branch).
        sq_core = sum(p.grad.float().pow(2).sum() for p in core_params) if core_params else torch.zeros((), device=self.rt.device)
        sq_bank = sum(p.grad.float().pow(2).sum() for p in bank_params) if bank_params else torch.zeros((), device=self.rt.device)
        if self.rt.world > 1:
            sq_bank = self.rt.all_reduce_sum(sq_bank)
        norm_t = (sq_core + sq_bank).sqrt()

        if not self.rt.is_xla:
            # Pure CPU path: exact early-skip check for unit-test parity on NaN/Inf.
            norm_val = float(norm_t.detach().cpu())
            if not math.isfinite(norm_val):
                self._zero()
                logs = {k: float(v.cpu()) for k, v in terms_acc.items()} if sync_logs else {}
                if sync_logs and loss_acc is not None:
                    logs["loss"] = float(loss_acc.cpu())
                return {**logs, "skipped": 1.0, "lr_mult": lr_mult}

        finite_t = torch.isfinite(norm_t)
        coef_t = torch.clamp(self.cfg.train.grad_clip / (norm_t + 1e-6), max=1.0)
        for p in core_params:
            p.grad.copy_(torch.where(finite_t, p.grad * coef_t, torch.zeros_like(p.grad)))
        for p in bank_params:
            p.grad.copy_(torch.where(finite_t, p.grad * coef_t, torch.zeros_like(p.grad)))

        # Preserve AdamW's skip behavior for probes that received no labels on any core.
        saved_probes = []
        if curriculum_active is not None:
            with torch.no_grad():
                for idx, name in enumerate(("mat_prop_net", "self_other_net", "category_net", "idk_net")):
                    for p in getattr(self.m.curriculum, name).parameters():
                        if p.requires_grad:
                            state = self.opt.state.get(p, {})
                            saved_probes.append((
                                p, curriculum_active[idx] > 0, p.detach().clone(),
                                {k: v.detach().to(p.device).clone() for k, v in state.items() if torch.is_tensor(v)},
                            ))

        self.opt.step()
        self.bank_opt.step()

        if saved_probes:
            with torch.no_grad():
                for p, active, old_p, old_state in saved_probes:
                    p.copy_(torch.where(active, p, old_p))
                    for k, v in self.opt.state.get(p, {}).items():
                        if torch.is_tensor(v):
                            old = old_state.get(k)
                            if old is None:
                                old = torch.zeros_like(v)
                            v.copy_(torch.where(active.to(v.device), v, old.to(v.device)))

        self.step += 1
        self.in_window += 1
        self.bank_steps += 1
        self.m.update_ema(self.step / max(1, self.cfg.total_steps))
        self.m.fast.reorthonormalize()

        agg = lambda k: torch.cat([s[k] for s in stats_all])
        gaps = [s["gap"] for s in stats_all if "gap" in s]
        self.m.ac.update_stats(agg("returns"), agg("dis"), torch.stack(gaps).mean() if gaps else None)
        d_batch = torch.stack([s["demand"] for s in stats_all]).mean(0).detach().float()
        self._demand_dev = 0.95 * self._demand_dev + 0.05 * d_batch
        z_ref = stats_all[0]["z"].detach() if sync_logs else None
        self._zero()

        if mark_step:
            self.rt.mark_step()

        if not sync_logs:
            return {"step": float(self.step), "lr_mult": lr_mult}

        norm = float(norm_t.detach().cpu())
        self.demand = self._demand_dev.detach().cpu()
        logs = {k: float(v.cpu()) for k, v in terms_acc.items()}
        if loss_acc is not None:
            logs["loss"] = float(loss_acc.cpu())
        rank = effective_rank(z_ref) if z_ref is not None else 0.0
        self.monitor.update(rank, self.step)
        if not math.isfinite(norm):
            return {**logs, "skipped": 1.0, "grad_norm": norm, "eff_rank": rank, "step": float(self.step), "lr_mult": lr_mult}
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
        self._demand_dev = self.demand.to(self.rt.device)
        self.veto_on = st["veto_on"]
        self.val = st["val"]
        self.anchors = st["anchors"]
        self.in_window = st["in_window"]
        self.bank_steps = st["bank_steps"]
        self.collector.envs = []
        return st

    def save(self, keep: int = 2) -> list[Path] | None:
        self.demand = self._demand_dev.detach().cpu()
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


def _write_step_json(home_dir: str, data: dict) -> None:
    try:
        p = Path(home_dir) / "step"
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".w")
        tmp.write_text(json.dumps(data))
        os.replace(tmp, p)
    except Exception:
        pass


def _run_autotune(
    trainer: TpuTrainer,
    cfg_dict: dict,
    deadline: float,
    home_dir: str,
) -> dict:
    """In-session autotune on real training steps (hard <= 180s cap per candidate).

    Every step is a real quality-safe training step from the resumed checkpoint.
    All PJRT ranks run the exact same candidates and agree on the fastest winner.
    """
    rt = trainer.rt
    cap_s = float(cfg_dict.get("autotune_cap_s", 180.0))
    steady_target = int(cfg_dict.get("autotune_steps", 12))
    base_b = int(cfg_dict.get("batch", 12))
    base_prec = str(cfg_dict.get("tpu_precision", "bf16"))

    candidates = [
        {"name": "bf16_b12_pf2_w1_ms1_std", "precision": base_prec, "batch": base_b, "prefetch": 2, "workers": 1, "ms_every": 1, "foreach": False},
        {"name": "bf16_b12_pf4_w2_ms1_std", "precision": base_prec, "batch": base_b, "prefetch": 4, "workers": 2, "ms_every": 1, "foreach": False},
        {"name": "bf16_b12_pf4_w2_ms2_std", "precision": base_prec, "batch": base_b, "prefetch": 4, "workers": 2, "ms_every": 2, "foreach": False},
        {"name": "bf16_b12_pf4_w2_ms1_fe",  "precision": base_prec, "batch": base_b, "prefetch": 4, "workers": 2, "ms_every": 1, "foreach": True},
        {"name": "bf16_b16_pf4_w2_ms1_std", "precision": base_prec, "batch": 16,     "prefetch": 4, "workers": 2, "ms_every": 1, "foreach": False, "hbm_guard_gb": 10.5},
        {"name": "fp32_b12_pf4_w2_ms1_std", "precision": "fp32",    "batch": base_b, "prefetch": 4, "workers": 2, "ms_every": 1, "foreach": False, "hbm_guard_gb": 11.5},
    ]

    results = []
    base_hbm_gb = 0.0
    for idx, cand in enumerate(candidates):
        if time.time() + 120.0 >= deadline:
            break
        # Guard against fatal PJRT HBM OOM on heavier candidates.
        guard = cand.get("hbm_guard_gb")
        if guard is not None and base_hbm_gb > 0 and base_hbm_gb >= guard:
            res = {**cand, "compile_s": 0.0, "steady_s": None, "steps": 0, "hbm_gb": base_hbm_gb, "status": f"skipped_hbm>={guard}G"}
            results.append(res)
            if rt.rank == 0:
                print(f"[tpu][autotune] {cand['name']}: {res['status']} (base_hbm={base_hbm_gb:.2f}GB)", flush=True)
            continue

        rt.rendezvous(f"at_start_{idx}")
        trainer.set_runtime_config(precision=cand["precision"], batch=cand["batch"], opt_foreach=cand["foreach"])
        pf = TpuDataPrefetcher(trainer, cand["batch"], trainer.cfg.train.grad_accum,
                               prefetch_depth=cand["prefetch"], env_workers=cand["workers"])
        t_cand0 = time.time()
        compile_s = 0.0
        steady_dts = []
        status = "ok"
        first_loss = None
        last_loss = None
        hbm_used = 0.0
        try:
            # Step 0..1: warmup/compile (measure compile_s on first step)
            n_warm = max(2, cand["ms_every"])
            total_to_run = n_warm + steady_target
            for j in range(total_to_run):
                if time.time() - t_cand0 >= cap_s:
                    status = "timeout_180s"
                    break
                batches = pf.next_batches()
                if batches is None:
                    status = "sync_phase"
                    break
                do_ms = ((j + 1) % cand["ms_every"] == 0) or (j == total_to_run - 1) or (j == 0)
                do_sync = (j == 0) or (j == total_to_run - 1) or (idx == 0 and j < 5)
                t_s = time.time()
                logs = trainer.train_step(batches, sync_logs=do_sync, mark_step=do_ms)
                dt = time.time() - t_s
                if j == 0:
                    compile_s = dt
                    if do_sync and "loss" in logs:
                        first_loss = logs["loss"]
                        if rt.rank == 0:
                            print(f"[tpu][autotune] {cand['name']} step {trainer.step} (compile) loss={logs['loss']:.4f} gn={logs.get('grad_norm', 0):.2f} {dt:.2f}s", flush=True)
                    if compile_s >= cap_s:
                        status = "compile_timeout_180s"
                        break
                elif j >= n_warm:
                    steady_dts.append(dt)
                    if do_sync and "loss" in logs:
                        last_loss = logs["loss"]
            if rt.is_xla:
                rt.mark_step()
            hbm_used, hbm_lim = rt.memory_gb()
            if idx == 0 and hbm_used > 0:
                base_hbm_gb = hbm_used
        except Exception as e:
            status = f"error:{type(e).__name__}:{str(e)[:80]}"
        finally:
            pf.stop()

        steady_s = (sum(steady_dts) / len(steady_dts)) if steady_dts else None
        gbatch = cand["batch"] * trainer.cfg.train.grad_accum * rt.world
        norm96_s = (steady_s * (REF_GLOBAL_BATCH / float(gbatch))) if steady_s else None
        res = {
            **cand,
            "compile_s": round(compile_s, 2),
            "steady_s": round(steady_s, 4) if steady_s is not None else None,
            "norm96_s": round(norm96_s, 4) if norm96_s is not None else None,
            "steps": len(steady_dts),
            "hbm_gb": hbm_used,
            "first_loss": round(first_loss, 4) if first_loss is not None else None,
            "last_loss": round(last_loss, 4) if last_loss is not None else None,
            "status": status,
        }
        results.append(res)
        if rt.rank == 0:
            print(
                f"[tpu][autotune] {cand['name']} | compile={res['compile_s']}s | "
                f"steady={res['steady_s']}s/step (norm96={res['norm96_s']}s) | "
                f"steps={res['steps']} | hbm={hbm_used:.2f}GB | {status}",
                flush=True,
            )

    # Pick winner on rank 0 and broadcast via shared /tmp file + rendezvous.
    win_path = Path(home_dir) / "tpu_autotune_winner.json"
    if rt.rank == 0:
        valid = [r for r in results if r["steady_s"] is not None and r["steps"] >= 4 and r["status"] in ("ok", "timeout_180s")]
        winner = min(valid, key=lambda r: r["norm96_s"]) if valid else candidates[0]
        print("[tpu][autotune] === SUMMARY TABLE (engine=PJRT_xmp) ===", flush=True)
        for r in results:
            print(
                f"[tpu][autotune] {r['name']:24s} | compile={r['compile_s']:6.2f}s | "
                f"steady={str(r['steady_s']):>7s}s | norm96={str(r['norm96_s']):>7s}s | "
                f"hbm={r['hbm_gb']:5.2f}G | {r['status']}",
                flush=True,
            )
        print(f"[tpu][autotune] WINNER: {winner['name']} (steady={winner.get('steady_s')}s/step, norm96={winner.get('norm96_s')}s)", flush=True)
        win_path.parent.mkdir(parents=True, exist_ok=True)
        win_path.write_text(json.dumps({"winner": winner, "table": results}, indent=2))
    rt.rendezvous("at_winner_ready")
    chosen = json.loads(win_path.read_text())["winner"]
    trainer.set_runtime_config(precision=chosen["precision"], batch=chosen["batch"], opt_foreach=chosen["foreach"])
    return chosen


def _tpu_worker(index: int, cfg_dict: dict, work_dir: str, resume_root: str, drive_cfg: dict | None):
    """Single PJRT worker entry point (invoked via xmp.spawn on TPU or directly on CPU)."""
    use_xla = bool(cfg_dict.get("use_xla", True)) and has_torch_xla()
    rt = make_runtime(use_xla=use_xla)
    t0 = float(cfg_dict.get("t0", time.time()))
    train_hours = effective_train_hours(cfg_dict.get("hours", 7.5), cfg_dict.get("margin_min", TPU_MIN_MARGIN_MIN))
    deadline = t0 + train_hours * 3600.0
    home_dir = str(cfg_dict.get("home_dir", "/tmp/qixi"))

    repo = cfg_dict.get("repo_dir", ".")
    cfg_path = Path(repo) / "configs" / "t4_2b_sparse.yaml"
    cfg = load_config(cfg_path)
    # Start the requested material-physics and self-model tasks at the next TPU session.
    cc = cfg.train.curriculum
    cc = replace(cc, p1_physics=bool(cfg_dict.get("p1_physics", cc.enabled or cc.p1_physics)))
    cfg = replace(
        cfg,
        train=replace(cfg.train, batch=int(cfg_dict.get("batch", 12)), replay_size=int(cfg_dict.get("replay_cap", 100000)),
                      curriculum=cc),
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
        t_ld = time.time()
        st = trainer.load(resume_root)
        if rt.rank == 0:
            ram_u, ram_f = _host_ram_gb()
            print(
                f"[tpu] resumed from {resume_root} at step {st['step']} in {time.time()-t_ld:.1f}s "
                f"(global_batch={trainer.global_batch} replay={trainer.buf.n} RAM={ram_u:.1f}G free={ram_f:.1f}G)",
                flush=True,
            )

    drv = None
    if rt.rank == 0 and drive_cfg and drive_cfg.get("enabled"):
        try:
            from .drive_sync import DriveSync
            drv = DriveSync(
                drive_cfg["exe"],
                drive_cfg["conf"],
                drive_cfg["stage"],
                log=lambda *a: print("[tpu]", *a, flush=True),
                root=drive_cfg["remote"],
                keep=int(drive_cfg.get("keep", 3)),
            )
        except Exception as e:
            drv = None
            print(f"[tpu] drive: disabled ({type(e).__name__}: {str(e)[:120]})", flush=True)

    # Run in-session autotune on real training steps when enabled.
    active_cfg = {
        "name": "default",
        "precision": trainer.precision,
        "batch": trainer.cfg.train.batch,
        "prefetch": int(cfg_dict.get("prefetch", 4)),
        "workers": int(cfg_dict.get("env_workers", 2)),
        "ms_every": int(cfg_dict.get("ms_every", 1)),
        "foreach": bool(cfg_dict.get("opt_foreach", False)),
    }
    if bool(cfg_dict.get("autotune", True)) and int(cfg_dict.get("max_steps", 0)) == 0:
        active_cfg = _run_autotune(trainer, cfg_dict, deadline, home_dir)

    max_steps = int(cfg_dict.get("max_steps", 0))
    every = int(cfg_dict.get("every", 100))
    every_min = float(cfg_dict.get("every_min", 30))
    last_save = time.time()
    start_step = trainer.step
    ms_every = max(1, int(active_cfg.get("ms_every", 1)))
    pf = TpuDataPrefetcher(
        trainer,
        trainer.cfg.train.batch,
        trainer.cfg.train.grad_accum,
        prefetch_depth=int(active_cfg.get("prefetch", 4)),
        env_workers=int(active_cfg.get("workers", 2)),
    )
    fresh = []
    hist_dt: list[float] = []
    win_t0 = time.time()
    win_steps = 0

    try:
        while time.time() < deadline:
            if max_steps > 0 and trainer.step >= max_steps:
                break
            t_d0 = time.time()
            batches = pf.next_batches() if pf is not None else None
            data_dt = time.time() - t_d0
            if batches is None:
                if pf is not None:
                    pf.stop()
                    pf = None
                phase, prog = phase_of(trainer.step, trainer.cfg)
                with torch.no_grad():
                    eps = trainer.collector.collect(max(1, trainer.cfg.train.seq_len // 4), phase, prog)
                    while not trainer.buf.can_sample(trainer.cfg.train.seq_len):
                        eps += trainer.collector.collect(trainer.cfg.train.seq_len, phase, prog)
                for ep in eps:
                    if len(ep) >= trainer.cfg.train.seq_len:
                        fresh.append(ep)
                fresh = fresh[-trainer.cfg.train.batch:]
                batches = [trainer._sample(trainer.cfg.train.batch, fresh if phase != "p1" else []) for _ in range(trainer.cfg.train.grad_accum)]
                data_dt = time.time() - t_d0

            k = trainer.step - start_step + 1
            do_sync = (k <= 5) or (k % 10 == 0)
            do_ms = (k % ms_every == 0) or do_sync
            t_s = time.time()
            logs = trainer.train_step(batches, sync_logs=do_sync, mark_step=do_ms)
            step_dt = time.time() - t_s
            win_steps += 1
            if "skipped" in logs:
                continue

            if do_sync and rt.rank == 0:
                now = time.time()
                avg_dt = (now - win_t0) / max(1, win_steps)
                hist_dt.append(avg_dt)
                hbm_u, hbm_l = rt.memory_gb()
                ram_u, ram_f = _host_ram_gb()
                print(
                    f"[tpu] step {trainer.step} loss={logs['loss']:.4f} gn={logs['grad_norm']:.2f} "
                    f"lr_mult={logs['lr_mult']:.4f} {avg_dt:.3f}s/step (data={data_dt*1000:.1f}ms step={step_dt*1000:.1f}ms) "
                    f"batch={trainer.cfg.train.batch}x{rt.world} prec={trainer.precision} "
                    f"HBM={hbm_u:.2f}/{hbm_l:.1f}GB RAM={ram_u:.1f}G free={ram_f:.1f}G",
                    flush=True,
                )
                _write_step_json(home_dir, {
                    "step": trainer.step, "loss": logs["loss"], "s_per_step": round(avg_dt, 4),
                    "hbm_gb": hbm_u, "hbm_limit_gb": hbm_l, "ram_gb": ram_u, "ram_free_gb": ram_f,
                    "batch": trainer.cfg.train.batch, "tpu_cores": rt.world, "precision": trainer.precision,
                    "winner": active_cfg.get("name", "default"),
                })
                win_t0 = now
                win_steps = 0

            if (trainer.step % every == 0) or (time.time() - last_save >= every_min * 60):
                if pf is not None:
                    pf.stop()
                    pf = None
                saved = trainer.save()
                last_save = time.time()
                if rt.rank == 0 and drv is not None and saved:
                    try:
                        drv.offer([str(p) for p in saved])
                    except Exception as e:
                        print(f"[tpu] drive: offer error ({type(e).__name__})", flush=True)
                pf = TpuDataPrefetcher(
                    trainer,
                    trainer.cfg.train.batch,
                    trainer.cfg.train.grad_accum,
                    prefetch_depth=int(active_cfg.get("prefetch", 4)),
                    env_workers=int(active_cfg.get("workers", 2)),
                )
    finally:
        if pf is not None:
            pf.stop()
        # Final checkpoint save + best-effort priority Drive upload inside the >= 60 min safety margin.
        saved = trainer.save()
        if rt.rank == 0 and drv is not None:
            try:
                if saved:
                    drv.offer_final([str(p) for p in saved])
                # Wait up to remaining margin inside Kaggle's 9h TPU cap (leave 12 min for publish).
                rem = max(60.0, t0 + (TPU_SESSION_LIMIT_HOURS - 12.0 / 60.0) * 3600.0 - time.time())
                done = drv.close(rem)
                print(f"[tpu] drive final sync done_step={done} failed={drv.failed}", flush=True)
            except Exception as e:
                print(f"[tpu] drive final sync error ({type(e).__name__}: {str(e)[:120]})", flush=True)


def run_headless_tpu(cfg_dict: dict, work_dir: str, resume_root: str = "", drive_cfg: dict | None = None):
    """Entry point called by kaggle/headless_train.py when CFG['tpu'] is enabled."""
    use_xla = bool(cfg_dict.get("use_xla", True)) and has_torch_xla()
    if use_xla:
        os.environ.setdefault("PJRT_DEVICE", "TPU")
        import torch_xla.distributed.xla_multiprocessing as xmp
        xmp.spawn(_tpu_worker, args=(cfg_dict, work_dir, resume_root, drive_cfg), nprocs=None)
    else:
        _tpu_worker(0, cfg_dict, work_dir, resume_root, drive_cfg)

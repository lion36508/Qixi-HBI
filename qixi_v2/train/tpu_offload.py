"""Zero-compromise single-chip TPU (Colab TPU v5e-1, 16 GiB HBM / 47 GiB RAM) offload trainer.

Supports native PyTorch TorchTPU (torch_tpu 0.2.0+, device='tpu') as primary backend,
with torch_xla as secondary and CPU only when explicitly allowed for local unit tests.

Design invariants:
- Core weights (~85.7M params) + core AdamW optimizer state remain full fp32 on TPU HBM (~1.37 GB).
- Bank compute weights (~1.880B params) live on TPU HBM in bf16 (~3.76 GB) for matmul compute.
- Bank fp32 master weights + fp32 AdamW m/v live in Host RAM (~22.56 GB total, zero duplication).
- Static-shape TPU<->CPU layer transfers (zero dynamic-shape recompiles on torch_tpu), with
  untouched banks skipped on CPU.
- Streaming ep2 checkpoint load & save: reads/writes one shard file (~1.41 GB) at a time.
- Distinct Drive backup directory (qixi_v2_runs/colab_v5e1/) keeping 2 newest checkpoints.
"""
from __future__ import annotations

import contextlib
import functools
import gc
import json
import math
import os
import shutil
import time
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import torch

from ..config import load_config
from ..lifecycle.replay import ReplayBuffer, _de, _ser
from ..lifecycle.sleep import EWC
from ..model.brain import QixiV2
from ..types import tree_map
from .checkpoint import (
    core_state,
    load_core,
    load_file,
    load_optimizer_compat,
    read_manifest,
    save_checkpoint,
    set_rng_state,
)
from .collect import Collector
from .losses import CollapseMonitor, LossComputer, effective_rank
from .optim import make_core_optimizer
from .tpu import (
    REF_GLOBAL_BATCH,
    TpuDataPrefetcher,
    TpuRuntime,
    _host_ram_gb,
    compute_lr_multiplier,
    has_torch_xla,
    make_runtime,
    phase_of,
)
from .tpu_ckpt import (
    _SHARD_RE,
    _dequant_moments,
    _join_bank_flat,
    _load_replay_into,
    _quant_moments,
    _split_bank_flat,
    resolve_ep2_dirs,
)
from .tpu_moe import install_tpu_moe

JST = timezone(timedelta(hours=9))


@dataclass
class NativeTpuRuntime:
    """Runtime adapter for native torch_tpu (PrivateUse1 -> 'tpu')."""
    device: torch.device
    rank: int = 0
    world: int = 1
    is_xla: bool = False
    is_native_tpu: bool = True
    xm: object = None

    def mark_step(self):
        try:
            torch.accelerator.synchronize()
        except Exception:
            pass

    def empty_cache(self):
        tpu_mod = getattr(torch, "tpu", None)
        if tpu_mod is not None and hasattr(tpu_mod, "empty_cache"):
            try:
                tpu_mod.empty_cache()
            except Exception:
                pass

    def memory_gb(self) -> tuple[float, float]:
        tpu_mod = getattr(torch, "tpu", None)
        if tpu_mod is not None:
            try:
                if hasattr(tpu_mod, "mem_get_info"):
                    free, total = tpu_mod.mem_get_info()
                    return round((total - free) / 1e9, 2), round(total / 1e9, 2)
            except Exception:
                pass
            try:
                if hasattr(tpu_mod, "memory_allocated"):
                    used = tpu_mod.memory_allocated()
                    return round(float(used) / 1e9, 2), 16.86
            except Exception:
                pass
        return 0.0, 16.86


def make_colab_tpu_runtime(*, require_tpu: bool = True):
    """Initialize native torch_tpu ('tpu') device; fail loudly if require_tpu and unavailable."""
    try:
        import torch_tpu  # noqa: F401
        dev = torch.device("tpu")
        probe = (torch.ones((2, 2), device=dev, dtype=torch.bfloat16) @ torch.ones((2, 2), device=dev, dtype=torch.bfloat16)).sum().item()
        if not math.isfinite(probe):
            raise RuntimeError(f"torch_tpu probe returned non-finite value: {probe}")
    except Exception as e:
        if has_torch_xla():
            rt = make_runtime(use_xla=True)
            if rt.is_xla:
                return rt
        if require_tpu:
            raise RuntimeError(
                f"TPU device initialization FAILED (refusing silent CPU fallback): {type(e).__name__}: {e}"
            ) from e
        return make_runtime(use_xla=False)

    from ..ops.tpu_compat import install_tpu_compat
    install_tpu_compat()
    return NativeTpuRuntime(device=dev)


class HostOffloadBankAdamW:
    """Lossless fp32 host-RAM master weights + fp32 AdamW moments for all MoE banks."""

    def __init__(self, cfg, *, betas=None, weight_decay: float | None = None, eps: float = 1e-8):
        self.cfg = cfg
        self.L = cfg.moe.layers
        self.E = cfg.moe.n_banks
        self.d = cfg.model.d_model
        self.h = cfg.moe.bank_hidden
        self.nb = 2 * self.d * self.h + self.h
        self.betas = tuple(cfg.train.betas if betas is None else betas)
        self.weight_decay = float(cfg.train.weight_decay if weight_decay is None else weight_decay)
        self.eps = float(eps)
        self.base_lr = float(cfg.train.lr.banks)
        self.lr = self.base_lr

        self.master = [torch.empty((self.E, self.nb), dtype=torch.float32) for _ in range(self.L)]
        self.exp_avg = [torch.zeros((self.E, self.nb), dtype=torch.float32) for _ in range(self.L)]
        self.exp_avg_sq = [torch.zeros((self.E, self.nb), dtype=torch.float32) for _ in range(self.L)]
        self.steps = torch.zeros((self.L, self.E), dtype=torch.long)

    def init_from_seed(self):
        from ..model.moe import init_bank_weights
        for l in range(self.L):
            for e in range(self.E):
                g = torch.Generator().manual_seed(self.cfg.seed * 100003 + l * 1000 + e)
                w1, w2, gn = init_bank_weights(1, self.d, self.h, g)
                self.master[l][e].copy_(_join_bank_flat(w1, w2, gn)[0])
            self.exp_avg[l].zero_()
            self.exp_avg_sq[l].zero_()
        self.steps.zero_()

    @torch.no_grad()
    def sync_to_device(self, model: QixiV2, device: torch.device, compute_dtype: torch.dtype):
        for l, bs in enumerate(model.bank_sets()):
            w1, w2, gn = _split_bank_flat(self.master[l], self.d, self.h)
            bs.mode = "dense"
            bs.slot = None
            bs.eligible_mask = None
            if bs.w1 is None or bs.w1.shape != w1.shape or bs.w1.dtype != compute_dtype or bs.w1.device != device:
                bs.w1 = torch.nn.Parameter(w1.to(device=device, dtype=compute_dtype))
                bs.w2 = torch.nn.Parameter(w2.to(device=device, dtype=compute_dtype))
                bs.gain = torch.nn.Parameter(gn.to(device=device, dtype=compute_dtype))
            else:
                bs.w1.data.copy_(w1.to(device=device, dtype=compute_dtype))
                bs.w2.data.copy_(w2.to(device=device, dtype=compute_dtype))
                bs.gain.data.copy_(gn.to(device=device, dtype=compute_dtype))

    @torch.no_grad()
    def step_layer(
        self,
        layer: int,
        bs,
        *,
        lr: float,
        grad_scale: float = 1.0,
        active_indices: list[int] | None = None,
        chunk_banks: int = 8,
        static_transfer: bool = True,
    ) -> int:
        """Stream one layer's bank grads TPU->CPU (static shape), run chunked fp32 AdamW, push back."""
        gw1, gw2, ggn = bs.w1.grad, bs.w2.grad, bs.gain.grad
        if gw1 is None and gw2 is None and ggn is None:
            return 0
        dev = bs.w1.device
        cdt = bs.w1.dtype
        b1, b2 = self.betas
        wd = self.weight_decay
        eps = self.eps

        # Always pull full layer with static shape on TPU to prevent XLA shape recompiles!
        if static_transfer or active_indices is None:
            c_gw1 = gw1.detach().cpu() if gw1 is not None else torch.zeros((self.E, self.h, self.d), dtype=cdt)
            c_gw2 = gw2.detach().cpu() if gw2 is not None else torch.zeros((self.E, self.d, self.h), dtype=cdt)
            c_ggn = ggn.detach().cpu() if ggn is not None else torch.zeros((self.E, self.h), dtype=cdt)
            idx = sorted(set(int(i) for i in active_indices if 0 <= int(i) < self.E)) if active_indices is not None else list(range(self.E))
            full_pull = True
        else:
            idx = sorted(set(int(i) for i in active_indices if 0 <= int(i) < self.E))
            if not idx:
                bs.w1.grad = bs.w2.grad = bs.gain.grad = None
                return 0
            idx_dev = torch.tensor(idx, dtype=torch.long, device=dev)
            c_gw1 = gw1.detach().index_select(0, idx_dev).cpu() if gw1 is not None else torch.zeros((len(idx), self.h, self.d), dtype=cdt)
            c_gw2 = gw2.detach().index_select(0, idx_dev).cpu() if gw2 is not None else torch.zeros((len(idx), self.d, self.h), dtype=cdt)
            c_ggn = ggn.detach().index_select(0, idx_dev).cpu() if ggn is not None else torch.zeros((len(idx), self.h), dtype=cdt)
            full_pull = False

        bs.w1.grad = bs.w2.grad = bs.gain.grad = None
        if not idx:
            del c_gw1, c_gw2, c_ggn
            return 0

        nw = self.d * self.h
        master_l = self.master[layer]
        m_l = self.exp_avg[layer]
        v_l = self.exp_avg_sq[layer]
        steps_l = self.steps[layer]

        updated = 0
        for c0 in range(0, len(idx), chunk_banks):
            sub = idx[c0:c0 + chunk_banks]
            sel = sub if full_pull else list(range(c0, c0 + len(sub)))
            g_flat = torch.cat(
                [
                    c_gw1[sel].reshape(len(sub), nw).float(),
                    c_gw2[sel].reshape(len(sub), nw).float(),
                    c_ggn[sel].reshape(len(sub), self.h).float(),
                ],
                dim=1,
            )
            if grad_scale != 1.0:
                g_flat.mul_(grad_scale)

            for j, e in enumerate(sub):
                steps_l[e] += 1
                st = int(steps_l[e].item())
                bc1 = 1.0 - (b1 ** st)
                bc2 = 1.0 - (b2 ** st)
                g_e = g_flat[j]
                w_e = master_l[e]
                m_e = m_l[e]
                v_e = v_l[e]
                if wd != 0.0:
                    w_e.mul_(1.0 - lr * wd)
                m_e.mul_(b1).add_(g_e, alpha=1.0 - b1)
                v_e.mul_(b2).addcmul_(g_e, g_e, value=1.0 - b2)
                denom = (v_e / bc2).sqrt_().add_(eps)
                w_e.addcdiv_(m_e, denom, value=-lr / bc1)
                updated += 1
            del g_flat

        del c_gw1, c_gw2, c_ggn

        # Static full-layer copy back to TPU (zero dynamic-shape recompile).
        w1_u, w2_u, gn_u = _split_bank_flat(master_l, self.d, self.h)
        bs.w1.data.copy_(w1_u.to(device=dev, dtype=cdt))
        bs.w2.data.copy_(w2_u.to(device=dev, dtype=cdt))
        bs.gain.data.copy_(gn_u.to(device=dev, dtype=cdt))
        return updated

    def load_ep2_streaming(self, rank_dirs: list[Path]):
        covered = torch.zeros((self.L, self.E), dtype=torch.bool)
        for rd in rank_dirs:
            man = read_manifest(rd)
            ex = load_file(rd, "extra")
            st_meta = ex.get("store")
            step_global = int(ex.get("step", 0))
            del ex
            for name in man["shards"]:
                m_re = _SHARD_RE.match(name)
                if not m_re:
                    continue
                layer, lo = int(m_re.group(1)), int(m_re.group(2))
                blob = load_file(rd, name)
                k = blob["master"].shape[0]
                hi = lo + k
                self.master[layer][lo:hi].copy_(blob["master"].float())
                m32, v32 = _dequant_moments(blob["mq"], blob["mmax"], blob["vq"], blob["vmax"])
                self.exp_avg[layer][lo:hi].copy_(m32)
                self.exp_avg_sq[layer][lo:hi].copy_(v32)
                del m32, v32, blob
                if st_meta is not None and "steps" in st_meta:
                    self.steps[layer, lo:hi].copy_(st_meta["steps"][layer])
                else:
                    self.steps[layer, lo:hi].fill_(step_global)
                covered[layer, lo:hi] = True
                gc.collect()
            del st_meta

        if not bool(covered.all()):
            missing = (~covered).nonzero(as_tuple=False)[:8].tolist()
            raise RuntimeError(f"incomplete bank merge across {rank_dirs}: missing (layer, bank)={missing}")


class TpuOffloadTrainer:
    """Single-chip TPU v5e-1 trainer with fp32 host-RAM bank masters + fp32 AdamW."""

    def __init__(
        self,
        model: QixiV2,
        out_dir: str | Path,
        *,
        rt=None,
        precision: str = "bf16",
        ref_global_batch: int = REF_GLOBAL_BATCH,
        rewarmup_steps: int | None = None,
        lr_scale_mode: str = "sqrt",
        buffer: ReplayBuffer | None = None,
        active_only: bool = True,
        chunk_banks: int = 8,
    ):
        if precision not in ("bf16", "fp32"):
            raise ValueError(f"precision must be 'bf16' or 'fp32', got {precision!r}")
        self.rt = rt or make_runtime(use_xla=False)
        self.cfg = model.cfg
        self.precision = precision
        self.compute_dtype = torch.bfloat16 if precision == "bf16" else torch.float32
        self.ref_global_batch = int(ref_global_batch)
        self.lr_scale_mode = lr_scale_mode
        self.active_only = bool(active_only)
        self.chunk_banks = int(chunk_banks)
        self.out = Path(out_dir)

        model.to(device=self.rt.device, dtype=torch.float32)

        self.bank_opt = HostOffloadBankAdamW(self.cfg)
        self.bank_opt.init_from_seed()
        self.bank_opt.sync_to_device(model, self.rt.device, self.compute_dtype)

        install_tpu_moe(model, capacity=None, rank=0, world=1)
        self.m = model

        self.opt = make_core_optimizer(model, self.cfg)

        self.buf = buffer or ReplayBuffer(self.cfg.train.replay_size)
        self.rng = np.random.default_rng(self.cfg.seed)
        self.loss = LossComputer(model)
        self.monitor = CollapseMonitor(self.cfg.jepa.min_eff_rank, 1000, self.cfg.train.warmup * 5)
        self.collector = Collector(model, self.buf, self.cfg.seed)
        self.step = 0
        self.in_window = 0
        self.resume_step: int | None = None
        self.global_batch = self.cfg.train.batch * self.cfg.train.grad_accum
        if rewarmup_steps is None:
            self.rewarmup_steps = 100 if self.global_batch != self.ref_global_batch else 0
        else:
            self.rewarmup_steps = int(rewarmup_steps)
        self.demand = torch.zeros(self.cfg.moe.layers, self.cfg.moe.n_banks)
        self.veto_on = False
        self.val, self.anchors = [], []
        self.ewc = EWC(self.cfg.lifecycle.ewc_lambda, self.cfg.lifecycle.ewc_gamma)

    def set_microbatch(self, batch: int, grad_accum: int):
        self.cfg = replace(self.cfg, train=replace(self.cfg.train, batch=int(batch), grad_accum=int(grad_accum)))
        self.m.cfg = self.cfg
        self.collector.cfg = self.cfg
        self.collector.B = int(batch)
        self.collector.envs = []
        self.global_batch = int(batch) * int(grad_accum)

    def _autocast(self):
        if self.precision != "bf16":
            return contextlib.nullcontext()
        dev_type = "xla" if getattr(self.rt, "is_xla", False) else self.rt.device.type
        return torch.autocast(device_type=dev_type, dtype=torch.bfloat16)

    def _prepare(self):
        phase, _ = phase_of(self.step, self.cfg)
        self.m.learned_veto = self.veto_on and phase != "p1"
        self.m.workspace.swap_active = self.step < self.cfg.workspace.swap_frac * self.cfg.total_steps
        f = compute_lr_multiplier(
            self.step, self.cfg, resume_step=self.resume_step,
            ref_global_batch=self.ref_global_batch, global_batch=self.global_batch,
            rewarmup_steps=self.rewarmup_steps, lr_scale_mode=self.lr_scale_mode,
        )
        for g in self.opt.param_groups:
            g["lr"] = g["base_lr"] * f
        self.bank_opt.lr = self.bank_opt.base_lr * f
        return phase, f

    def _zero(self):
        self.opt.zero_grad(set_to_none=True)
        for bs in self.m.bank_sets():
            bs.w1.grad = None
            bs.w2.grad = None
            bs.gain.grad = None

    def train_step(self, batch, *, sync_logs: bool = True) -> dict:
        batches = batch if isinstance(batch, list) else [batch]
        phase, lr_mult = self._prepare()
        self.m.train()
        self._zero()

        inv_n = 1.0 / float(len(batches))
        loss_acc = None
        terms_acc: dict[str, torch.Tensor] = {}
        stats_all = []
        for bi, b in enumerate(batches):
            b_dev = tree_map(
                lambda t: t.to(self.rt.device) if (torch.is_tensor(t) and t.device != self.rt.device) else t,
                b,
            )
            with self._autocast():
                loss, terms, stats = self.loss(b_dev, actor_on=phase != "p1")
            (loss * inv_n).backward()
            stats_all.append(stats)
            ld = loss.detach().float() * inv_n
            loss_acc = ld if loss_acc is None else (loss_acc + ld)
            if sync_logs:
                for k, v in terms.items():
                    vd = v.detach().float() * inv_n
                    terms_acc[k] = vd if k not in terms_acc else (terms_acc[k] + vd)
            if len(batches) > 1 and bi < len(batches) - 1:
                self.rt.mark_step()

        core_params = [p for g in self.opt.param_groups for p in g["params"] if p.grad is not None]
        bank_params = [
            p for bs in self.m.bank_sets() for p in (bs.w1, bs.w2, bs.gain) if p is not None and p.grad is not None
        ]

        sq_core = sum(p.grad.float().pow(2).sum() for p in core_params) if core_params else torch.zeros((), device=self.rt.device)
        sq_bank = sum(p.grad.float().pow(2).sum() for p in bank_params) if bank_params else torch.zeros((), device=self.rt.device)
        norm_t = (sq_core + sq_bank).sqrt()
        d_batch = torch.stack([s["demand"] for s in stats_all]).mean(0).detach().float()
        self.rt.mark_step()

        norm = float(norm_t.detach().cpu())
        loss_val = float(loss_acc.detach().cpu()) if loss_acc is not None else 0.0
        if not math.isfinite(norm) or not math.isfinite(loss_val):
            self._zero()
            return {"loss": loss_val, "grad_norm": norm, "skipped": 1.0, "lr_mult": lr_mult}

        coef = min(1.0, self.cfg.train.grad_clip / (norm + 1e-6))

        if coef < 1.0:
            for p in core_params:
                p.grad.mul_(coef)
        self.opt.step()
        self.opt.zero_grad(set_to_none=True)

        self.step += 1
        self.in_window += 1
        self.m.update_ema(self.step / max(1, self.cfg.total_steps))
        self.m.fast.reorthonormalize()

        agg = lambda k: torch.cat([s[k] for s in stats_all])
        gaps = [s["gap"] for s in stats_all if "gap" in s]
        self.m.ac.update_stats(agg("returns"), agg("dis"), torch.stack(gaps).mean() if gaps else None)
        d_cpu = d_batch.cpu()
        self.demand = 0.95 * self.demand + 0.05 * d_cpu
        z_ref = stats_all[0]["z"].detach() if sync_logs else None
        self.rt.mark_step()

        t_cpu0 = time.time()
        banks_updated = 0
        for l, bs in enumerate(self.m.bank_sets()):
            active = (d_cpu[l] > 0).nonzero(as_tuple=False).flatten().tolist() if self.active_only else None
            banks_updated += self.bank_opt.step_layer(
                l, bs, lr=self.bank_opt.lr, grad_scale=coef,
                active_indices=active, chunk_banks=self.chunk_banks, static_transfer=True,
            )
        self.rt.mark_step()
        cpu_opt_s = time.time() - t_cpu0

        out = {
            "loss": loss_val, "grad_norm": norm, "step": float(self.step),
            "lr_mult": lr_mult, "cpu_opt_s": cpu_opt_s, "banks_updated": float(banks_updated),
        }
        if sync_logs:
            for k, v in terms_acc.items():
                out[k] = float(v.cpu())
            rank = effective_rank(z_ref) if z_ref is not None else 0.0
            self.monitor.update(rank, self.step)
            out["eff_rank"] = rank
        return out

    def load(self, ckpt_root: str | Path) -> dict:
        rank_dirs = resolve_ep2_dirs(ckpt_root)
        primary = rank_dirs[0]
        dev = self.rt.device

        load_core(self.m, load_file(primary, "core"))
        ex = load_file(primary, "extra")
        load_optimizer_compat(self.opt, ex["opt"])
        for st in self.opt.state.values():
            for k, v in list(st.items()):
                if torch.is_tensor(v):
                    st[k] = v.to(device=dev, dtype=torch.float32 if v.is_floating_point() else v.dtype)

        if "replay" in ex:
            _load_replay_into(self.buf, ex["replay"])
        if "rng_np" in ex:
            self.rng.bit_generator.state = ex["rng_np"]
        if "ewc" in ex:
            self.ewc.fisher, self.ewc.anchor = ex["ewc"]["fisher"], ex["ewc"]["anchor"]
        if "low" in ex:
            self.monitor.low = ex["low"]
        if "rng" in ex:
            set_rng_state(ex["rng"])

        self.step = int(ex["step"])
        self.resume_step = self.step
        self.demand = ex["demand"].clone() if "demand" in ex else torch.zeros(self.cfg.moe.layers, self.cfg.moe.n_banks)
        self.veto_on = bool(ex.get("veto_on", False))
        self.val = [[_de(t) for t in s] for s in ex.get("val", [])]
        self.anchors = [_de(t) for t in ex.get("anchors", [])]
        self.in_window = int(ex.get("in_window", 0))
        self.collector.envs = []
        del ex
        gc.collect()

        self.bank_opt.load_ep2_streaming(rank_dirs)
        self.bank_opt.sync_to_device(self.m, dev, self.compute_dtype)
        self.rt.mark_step()
        gc.collect()
        return {"step": self.step}

    def save(self, keep: int = 2) -> list[Path]:
        L, E = self.cfg.moe.layers, self.cfg.moe.n_banks
        half = E // 2
        core = {k: v.detach().cpu() for k, v in core_state(self.m).items()}
        opt_sd = {
            "state": {
                k: {sk: (sv.detach().cpu() if torch.is_tensor(sv) else sv) for sk, sv in v.items()}
                for k, v in self.opt.state_dict()["state"].items()
            },
            "param_groups": self.opt.state_dict()["param_groups"],
        }
        base_extra = {
            "opt": opt_sd, "scaler": {}, "step": int(self.step),
            "demand": self.demand.detach().cpu(), "veto_on": bool(self.veto_on),
            "rng_np": self.rng.bit_generator.state, "in_window": int(self.in_window),
            "val": [[_ser(t) for t in s] for s in self.val],
            "anchors": [_ser(t) for t in self.anchors],
            "ewc": self.ewc.state_dict(), "replay": self.buf.state_dict(),
            "low": int(self.monitor.low), "tpu_global_batch": int(self.global_batch),
        }

        saved = []
        for r, (lo, hi) in ((0, (half, E)), (1, (0, half))):
            def _shard_gen(lo_=lo, hi_=hi):
                for l in range(L):
                    mq, mmax, vq, vmax = _quant_moments(
                        self.bank_opt.exp_avg[l][lo_:hi_],
                        self.bank_opt.exp_avg_sq[l][lo_:hi_],
                    )
                    yield (
                        f"banks_L{l}_{lo_}",
                        {
                            "master": self.bank_opt.master[l][lo_:hi_].contiguous(),
                            "mq": mq, "mmax": mmax, "vq": vq, "vmax": vmax,
                        },
                    )
                    del mq, mmax, vq, vmax
                    gc.collect()

            ex_r = {
                **base_extra,
                "store": {
                    "window": 0, "demand": self.demand.detach().cpu(), "cursor": [0] * L,
                    "steps": self.bank_opt.steps[:, lo:hi].clone(),
                    "seen": torch.full((L, E), -1, dtype=torch.long),
                    "resident": None, "lo": lo,
                },
            }
            p = save_checkpoint(self.out / f"rank{r}", self.step, self.cfg, core, ex_r, _shard_gen(), keep=keep)
            saved.append(p)
        gc.collect()
        return saved


def backup_to_mounted_drive(saved_dirs: list[Path], step: int, drive_root: Path, keep: int = 2) -> Path:
    drive_root = Path(drive_root)
    drive_root.mkdir(parents=True, exist_ok=True)
    final = drive_root / f"step_{step:08d}"
    tmp = drive_root / f".tmp_step_{step:08d}"
    if tmp.exists():
        shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)

    files = {}
    tot = 0
    for r, src in enumerate(saved_dirs):
        dst = tmp / f"rank{r}" / src.name
        dst.mkdir(parents=True, exist_ok=True)
        for f in sorted(src.iterdir()):
            if f.is_file():
                out_f = dst / f.name
                shutil.copy2(f, out_f)
                sz = out_f.stat().st_size
                if sz != f.stat().st_size:
                    raise RuntimeError(f"Drive copy size mismatch for {f.name}")
                files[f"rank{r}/{src.name}/{f.name}"] = sz
                tot += sz

    (tmp / "drive_index.json").write_text(
        json.dumps({"step": int(step), "bytes": tot, "files": files, "mode": "ep2", "time": time.time()})
    )
    if final.exists():
        shutil.rmtree(final, ignore_errors=True)
    tmp.rename(final)

    existing = sorted(p for p in drive_root.glob("step_*") if p.is_dir() and (p / "drive_index.json").exists())
    for old in existing[:-keep]:
        shutil.rmtree(old, ignore_errors=True)
    return final


def _parse_jst_target(hhmm: str, now_ts: float) -> float:
    """Parse 'HH:MM' in JST into an epoch timestamp (>= now_ts - 60)."""
    hh, mm = map(int, hhmm.strip().split(":"))
    now_dt = datetime.fromtimestamp(now_ts, JST)
    tgt = now_dt.replace(hour=hh, minute=mm, second=0, microsecond=0)
    if tgt.timestamp() < now_ts - 3600:
        tgt = tgt + timedelta(days=1)
    return tgt.timestamp()


def _cleanup_tpu_fallback(fn):
    @functools.wraps(fn)
    def wrapped(*args, **kwargs):
        from . import tpu_cpu_fallback as fb
        preexisting = fb._MODE is not None
        try:
            return fn(*args, **kwargs)
        finally:
            if not preexisting and fb._MODE is not None:
                fb.disable()
                fb.report()
    return wrapped


@_cleanup_tpu_fallback
def run_colab_tpu(
    *,
    repo_dir: str,
    work_dir: str,
    resume_root: str,
    drive_out: str,
    status_file: str = "/content/qixi_colab_status.json",
    batch: int = 16,
    grad_accum: int = 6,
    precision: str = "bf16",
    hours: float | None = None,
    every_min: float = 50.0,
    end_jst: str = "14:57",
    backup_jst: str = "14:48",
    keep_drive: int = 2,
    max_steps: int = 0,
    require_tpu: bool = True,
):
    """Run lossless single-chip TPU v5e-1 training via native torch_tpu (fails loudly if non-TPU)."""
    t0 = time.time()
    # Compute deadline from explicit hours or wall-clock JST target (env-configurable).
    env_h = os.environ.get("QIXI_HOURS", "").strip()
    env_end = os.environ.get("QIXI_END_JST", end_jst).strip()
    env_bk = os.environ.get("QIXI_BACKUP_JST", backup_jst).strip()
    env_every = os.environ.get("QIXI_EVERY_MIN", "").strip()
    if env_every:
        every_min = float(env_every)

    if env_h:
        deadline = t0 + float(env_h) * 3600.0
    elif hours is not None:
        deadline = t0 + float(hours) * 3600.0
    else:
        tgt = _parse_jst_target(env_end, t0)
        deadline = max(t0 + 180.0, tgt)

    first_backup_ts = _parse_jst_target(env_bk, t0) if env_bk else (t0 + float(every_min) * 60.0)
    next_backup_ts = min(t0 + float(every_min) * 60.0, first_backup_ts)
    if next_backup_ts <= t0 + 120.0:
        next_backup_ts = t0 + float(every_min) * 60.0

    # Fail loudly if TPU is not available — never silently fall back to CPU!
    rt = make_colab_tpu_runtime(require_tpu=require_tpu)
    if require_tpu and rt.device.type not in ("tpu", "xla"):
        raise RuntimeError(f"Expected TPU device, got {rt.device} — refusing CPU fallback")

    if rt.device.type == "tpu":
        from ..ops.tpu_compat import install_tpu_compat
        install_tpu_compat()
        if os.environ.get("QIXI_TPU_FALLBACK", "1").strip() != "0":
            from . import tpu_cpu_fallback
            tpu_cpu_fallback.enable()

    ncpu = os.cpu_count() or 4
    torch.set_num_threads(max(1, ncpu - 2))

    cfg = load_config(Path(repo_dir) / "configs" / "t4_2b_sparse.yaml")
    cur_cfg = getattr(cfg.train, "curriculum", None)
    train_kw = dict(batch=int(batch), grad_accum=int(grad_accum), replay_size=100000)
    if cur_cfg is not None:
        train_kw["curriculum"] = replace(cur_cfg, p1_physics=False)
    cfg = replace(cfg, train=replace(cfg.train, **train_kw), offload=replace(cfg.offload, mode="none"))

    ram_u, ram_f = _host_ram_gb()
    hbm_u, hbm_l = rt.memory_gb()
    end_str = datetime.fromtimestamp(deadline, JST).strftime("%H:%M JST")
    bk_str = datetime.fromtimestamp(next_backup_ts, JST).strftime("%H:%M JST")
    print(
        f"[colab-tpu] init device={rt.device} batch={batch}x{grad_accum}={batch*grad_accum} "
        f"prec={precision} threads={torch.get_num_threads()} backup_at={bk_str} stop_at={end_str} "
        f"HBM={hbm_u:.2f}/{hbm_l:.1f}GB RAM={ram_u:.1f}G free={ram_f:.1f}G",
        flush=True,
    )

    model = QixiV2(cfg, allocate_banks=False)
    trainer = TpuOffloadTrainer(model, work_dir, rt=rt, precision=precision)

    t_ld = time.time()
    st = trainer.load(resume_root)
    ram_u, ram_f = _host_ram_gb()
    hbm_u, hbm_l = rt.memory_gb()
    print(
        f"[colab-tpu] resumed from {resume_root} at step {st['step']} in {time.time()-t_ld:.1f}s "
        f"replay={trainer.buf.n} HBM={hbm_u:.2f}/{hbm_l:.1f}GB RAM={ram_u:.1f}G free={ram_f:.1f}G",
        flush=True,
    )

    def _write_status(extra: dict):
        try:
            p = Path(status_file)
            cur = json.loads(p.read_text()) if p.exists() else {}
            cur.update(extra)
            tmp = p.with_suffix(".tmp")
            tmp.write_text(json.dumps(cur, indent=2))
            os.replace(tmp, p)
        except Exception:
            pass

    _write_status({
        "resumed_from": st["step"], "status": "running", "device": str(rt.device),
        "batch": f"{batch}x{grad_accum}", "backup_at_jst": bk_str, "stop_at_jst": end_str,
    })

    # Microbatch ladder keeping global batch = 96 on HBM OOM
    ladder = [(batch, grad_accum)] + [p for p in ((12, 8), (8, 12), (6, 16)) if p[0] < batch]
    ladder_idx = 0
    cur_b, cur_ga = ladder[0]
    pf = TpuDataPrefetcher(trainer, cur_b, cur_ga, prefetch_depth=2, env_workers=2)
    start_step = trainer.step
    compile_s = None

    try:
        while time.time() < deadline:
            if max_steps > 0 and trainer.step >= max_steps:
                break
            batches = pf.next_batches()
            if batches is None:
                pf.stop()
                pf = None
                break
            k = trainer.step - start_step + 1
            do_sync = (k <= 5) or (k % 5 == 0)
            t_s = time.time()
            try:
                logs = trainer.train_step(batches, sync_logs=do_sync)
            except RuntimeError as e:
                msg = str(e).lower()
                is_oom = ("out of memory" in msg) or ("resource_exhausted" in msg) or ("hbm" in msg)
                if is_oom and ladder_idx + 1 < len(ladder):
                    pf.stop()
                    trainer._zero()
                    if hasattr(rt, "empty_cache"):
                        rt.empty_cache()
                    gc.collect()
                    ladder_idx += 1
                    cur_b, cur_ga = ladder[ladder_idx]
                    trainer.set_microbatch(cur_b, cur_ga)
                    print(f"[colab-tpu] HBM OOM -> reducing microbatch to {cur_b}x{cur_ga}=96", flush=True)
                    _write_status({"batch": f"{cur_b}x{cur_ga}"})
                    pf = TpuDataPrefetcher(trainer, cur_b, cur_ga, prefetch_depth=2, env_workers=2)
                    continue
                raise
            dt = time.time() - t_s
            if k == 1:
                compile_s = dt
                hbm_u, hbm_l = rt.memory_gb()
                ram_u, ram_f = _host_ram_gb()
                print(
                    f"[colab-tpu] FIRST STEP {trainer.step} loss={logs['loss']:.4f} gn={logs['grad_norm']:.2f} "
                    f"{dt:.2f}s/step (cpu_opt={logs['cpu_opt_s']:.2f}s) batch={cur_b}x{cur_ga} "
                    f"HBM={hbm_u:.2f}/{hbm_l:.1f}GB RAM={ram_u:.1f}G free={ram_f:.1f}G",
                    flush=True,
                )
            if "skipped" in logs:
                print(f"[colab-tpu] step {trainer.step} SKIPPED (non-finite norm={logs.get('grad_norm')})", flush=True)
                continue
            if do_sync:
                hbm_u, hbm_l = rt.memory_gb()
                ram_u, ram_f = _host_ram_gb()
                print(
                    f"[colab-tpu] step {trainer.step} loss={logs['loss']:.4f} gn={logs['grad_norm']:.2f} "
                    f"{dt:.2f}s/step (cpu_opt={logs['cpu_opt_s']:.2f}s banks={int(logs['banks_updated'])}/256) "
                    f"batch={cur_b}x{cur_ga} HBM={hbm_u:.2f}/{hbm_l:.1f}GB RAM={ram_u:.1f}G free={ram_f:.1f}G",
                    flush=True,
                )
                _write_status({
                    "step": trainer.step, "loss": round(logs["loss"], 4), "s_per_step": round(dt, 3),
                    "compile_s": round(compile_s, 2) if compile_s is not None else None,
                    "hbm_gb": hbm_u, "hbm_limit_gb": hbm_l, "ram_gb": ram_u, "ram_free_gb": ram_f,
                    "updated_at": time.time(),
                })

            if time.time() >= next_backup_ts:
                pf.stop()
                t_sv = time.time()
                saved = trainer.save(keep=1)
                print(f"[colab-tpu] saved local checkpoint {trainer.step} in {time.time()-t_sv:.1f}s", flush=True)
                if drive_out:
                    t_cp = time.time()
                    dst = backup_to_mounted_drive(saved, trainer.step, Path(drive_out), keep=keep_drive)
                    print(f"[colab-tpu] backed up checkpoint {trainer.step} -> {dst} in {time.time()-t_cp:.1f}s", flush=True)
                    _write_status({"last_drive_step": trainer.step, "last_drive_path": str(dst)})
                next_backup_ts = time.time() + float(every_min) * 60.0
                pf = TpuDataPrefetcher(trainer, cur_b, cur_ga, prefetch_depth=2, env_workers=2)
    finally:
        if pf is not None:
            pf.stop()
        if trainer.step > start_step:
            t_sv = time.time()
            saved = trainer.save(keep=1)
            print(f"[colab-tpu] final save checkpoint {trainer.step} in {time.time()-t_sv:.1f}s", flush=True)
            if drive_out:
                t_cp = time.time()
                dst = backup_to_mounted_drive(saved, trainer.step, Path(drive_out), keep=keep_drive)
                print(f"[colab-tpu] final backup checkpoint {trainer.step} -> {dst} in {time.time()-t_cp:.1f}s", flush=True)
                _write_status({"last_drive_step": trainer.step, "last_drive_path": str(dst), "status": "complete"})

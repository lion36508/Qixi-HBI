"""GPU ep2 <-> TPU checkpoint merge/save utilities.

Loads GPU ep2 checkpoints (rank0 holding banks 32..63, rank1 holding banks 0..31)
into a TPU model with full fp32 master weights and fp32 AdamW optimizer state,
and saves TPU checkpoints back in the exact GPU ep2 format so either backend
can resume seamlessly.
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

import numpy as np
import torch

from ..lifecycle.replay import _de, _ser
from .checkpoint import core_state, latest, load_core, load_file, load_optimizer_compat, read_manifest, save_checkpoint, set_rng_state
from .optim import BLOCK, M_BOOK, V_BOOK

_SHARD_RE = re.compile(r"^banks_L(\d+)_(\d+)$")


def resolve_ep2_dirs(root: str | Path) -> list[Path]:
    """Resolve [rank0_step_dir, rank1_step_dir] from a checkpoint root or pair of dirs."""
    p = Path(root)
    if (p / "rank0").is_dir() and (p / "rank1").is_dir():
        out = []
        for r in (0, 1):
            rd = p / f"rank{r}"
            if (rd / "manifest.json").exists():
                out.append(rd)
            else:
                lat = latest(rd)
                if lat is None:
                    raise FileNotFoundError(f"no step_* checkpoint inside {rd}")
                out.append(lat)
        return out
    if (p / "manifest.json").exists():
        return [p]
    lat = latest(p)
    if lat is not None:
        return [lat]
    raise FileNotFoundError(f"could not locate checkpoint under {p}")


def _split_bank_flat(flat: torch.Tensor, d: int, h: int):
    """Split [K, 2*d*h + h] -> (w1 [K,h,d], w2 [K,d,h], gain [K,h])."""
    nw = d * h
    k = flat.shape[0]
    return (
        flat[:, :nw].reshape(k, h, d).contiguous(),
        flat[:, nw:2 * nw].reshape(k, d, h).contiguous(),
        flat[:, 2 * nw:].reshape(k, h).contiguous(),
    )


def _join_bank_flat(w1: torch.Tensor, w2: torch.Tensor, gain: torch.Tensor) -> torch.Tensor:
    return torch.cat([w1.reshape(w1.shape[0], -1), w2.reshape(w2.shape[0], -1), gain.reshape(gain.shape[0], -1)], dim=1)


def _dequant_moments(mq: torch.Tensor, mmax: torch.Tensor, vq: torch.Tensor, vmax: torch.Tensor):
    """Dequantize 8-bit blockwise moments [K, nb] -> fp32 (m [K, nb], v [K, nb])."""
    K, nb = mq.shape
    m = torch.empty((K, nb), dtype=torch.float32)
    v = torch.empty((K, nb), dtype=torch.float32)
    for i in range(K):
        m[i] = M_BOOK.dequant(mq[i], mmax[i])
        v[i] = V_BOOK.dequant(vq[i], vmax[i])
    return m, v


def _quant_moments(m: torch.Tensor, v: torch.Tensor):
    """Quantize fp32 moments [K, nb] -> (mq, mmax, vq, vmax) in GPU BankStore format."""
    K, nb = m.shape
    nblk = math.ceil(nb / BLOCK)
    mq = torch.empty((K, nb), dtype=torch.uint8)
    mmax = torch.empty((K, nblk), dtype=torch.float32)
    vq = torch.empty((K, nb), dtype=torch.uint8)
    vmax = torch.empty((K, nblk), dtype=torch.float32)
    for i in range(K):
        mq[i], mmax[i] = M_BOOK.quant(m[i])
        vq[i], vmax[i] = V_BOOK.quant(v[i])
    return mq, mmax, vq, vmax


def merge_ep2_banks(rank_dirs: list[Path], cfg) -> dict:
    """Merge rank0/rank1 bank shards into full [L, E, nb] fp32 master + moments + steps."""
    L, E, h, d = cfg.moe.layers, cfg.moe.n_banks, cfg.moe.bank_hidden, cfg.model.d_model
    nb = 2 * d * h + h
    master = torch.zeros((L, E, nb), dtype=torch.float32)
    exp_avg = torch.zeros((L, E, nb), dtype=torch.float32)
    exp_avg_sq = torch.zeros((L, E, nb), dtype=torch.float32)
    steps = torch.zeros((L, E), dtype=torch.long)
    covered = torch.zeros((L, E), dtype=torch.bool)

    for rd in rank_dirs:
        man = read_manifest(rd)
        ex = load_file(rd, "extra")
        st_meta = ex.get("store")
        for name in man["shards"]:
            m_re = _SHARD_RE.match(name)
            if not m_re:
                continue
            layer, lo = int(m_re.group(1)), int(m_re.group(2))
            blob = load_file(rd, name)
            k = blob["master"].shape[0]
            hi = lo + k
            master[layer, lo:hi].copy_(blob["master"].float())
            m32, v32 = _dequant_moments(blob["mq"], blob["mmax"], blob["vq"], blob["vmax"])
            exp_avg[layer, lo:hi].copy_(m32)
            exp_avg_sq[layer, lo:hi].copy_(v32)
            if st_meta is not None and "steps" in st_meta:
                steps[layer, lo:hi].copy_(st_meta["steps"][layer])
            covered[layer, lo:hi] = True

    if not bool(covered.all()):
        missing = (~covered).nonzero(as_tuple=False)[:8].tolist()
        raise RuntimeError(f"incomplete bank merge across {rank_dirs}: missing (layer, bank)={missing}")

    return {
        "master": master,
        "exp_avg": exp_avg,
        "exp_avg_sq": exp_avg_sq,
        "steps": steps,
    }


def _load_replay_into(buf, replay_state):
    """Load either standard ReplayBuffer state_dict or compact blob state_dict."""
    if isinstance(replay_state, dict) and "blob" in replay_state:
        from . import hostmem as HM
        HM.load_replay(buf, replay_state, HM.Interner())
    else:
        buf.load_state_dict(replay_state)


def load_gpu_ep2_checkpoint(
    ckpt_root: str | Path,
    model,
    core_opt: torch.optim.Optimizer,
    bank_opt: torch.optim.Optimizer,
    *,
    rank: int = 0,
    world: int = 1,
    buf=None,
    rng: np.random.Generator | None = None,
    ewc=None,
    monitor=None,
) -> dict:
    """Load a GPU ep2 (or single-dir) checkpoint into a TPU model + fp32 AdamW optimizers.

    Each core receives its local bank shard [rank * E//world : (rank+1) * E//world]
    in fp32 master weights, with dequantized fp32 AdamW moments and exact step count.
    Returns restored trainer state dict (step, demand, veto_on, val, anchors, in_window,
    global_batch, rng_state).
    """
    rank_dirs = resolve_ep2_dirs(ckpt_root)
    primary = rank_dirs[0]
    cfg = model.cfg
    E, h, d = cfg.moe.n_banks, cfg.moe.bank_hidden, cfg.model.d_model
    if E % world != 0:
        raise ValueError(f"n_banks ({E}) must divide world ({world})")
    per = E // world
    lo, hi = rank * per, (rank + 1) * per
    dev = model.device

    # 1. Core weights
    load_core(model, load_file(primary, "core"))

    # 2. Extra state (core optimizer, step, RNG, replay, val, anchors, EWC)
    ex = load_file(primary, "extra")
    load_optimizer_compat(core_opt, ex["opt"])
    # Move core optimizer state tensors onto target device in fp32
    for st in core_opt.state.values():
        for k, v in list(st.items()):
            if torch.is_tensor(v):
                st[k] = v.to(device=dev, dtype=torch.float32 if v.is_floating_point() else v.dtype)

    if buf is not None and "replay" in ex:
        _load_replay_into(buf, ex["replay"])
    if rng is not None and "rng_np" in ex:
        rng.bit_generator.state = ex["rng_np"]
    if ewc is not None and "ewc" in ex:
        ewc.fisher, ewc.anchor = ex["ewc"]["fisher"], ex["ewc"]["anchor"]
    if monitor is not None and "low" in ex:
        monitor.low = ex["low"]

    # 3. Merge banks from rank0 + rank1 and slice this core's shard [lo:hi]
    merged = merge_ep2_banks(rank_dirs, cfg)
    bank_sets = model.bank_sets()
    for l, bs in enumerate(bank_sets):
        w1, w2, gn = _split_bank_flat(merged["master"][l, lo:hi], d, h)
        m_w1, m_w2, m_gn = _split_bank_flat(merged["exp_avg"][l, lo:hi], d, h)
        v_w1, v_w2, v_gn = _split_bank_flat(merged["exp_avg_sq"][l, lo:hi], d, h)
        # Re-allocate/copy fp32 master parameters for local shard
        bs.mode = "dense"
        bs.slot = None
        bs.eligible_mask = None
        if bs.w1 is None or bs.w1.shape != w1.shape:
            bs.w1 = torch.nn.Parameter(w1.to(device=dev, dtype=torch.float32))
            bs.w2 = torch.nn.Parameter(w2.to(device=dev, dtype=torch.float32))
            bs.gain = torch.nn.Parameter(gn.to(device=dev, dtype=torch.float32))
        else:
            with torch.no_grad():
                bs.w1.copy_(w1.to(device=dev, dtype=torch.float32))
                bs.w2.copy_(w2.to(device=dev, dtype=torch.float32))
                bs.gain.copy_(gn.to(device=dev, dtype=torch.float32))

        # Populate fp32 AdamW state for (w1, w2, gain).
        # Use max step across local banks (or global step if 0) for Adam bias correction.
        layer_steps = merged["steps"][l, lo:hi]
        step_val = int(layer_steps.max().item()) if layer_steps.numel() else int(ex["step"])
        if step_val == 0 and int(ex["step"]) > 0:
            step_val = int(ex["step"])
        for p, mo, vo in ((bs.w1, m_w1, v_w1), (bs.w2, m_w2, v_w2), (bs.gain, m_gn, v_gn)):
            bank_opt.state[p] = {
                "step": torch.tensor(float(step_val), dtype=torch.float32),
                "exp_avg": mo.to(device=dev, dtype=torch.float32),
                "exp_avg_sq": vo.to(device=dev, dtype=torch.float32),
            }

    if "rng" in ex:
        set_rng_state(ex["rng"])

    return {
        "step": int(ex["step"]),
        "demand": ex["demand"].clone() if "demand" in ex else torch.zeros(cfg.moe.layers, E),
        "veto_on": bool(ex.get("veto_on", False)),
        "val": [[_de(t) for t in s] for s in ex.get("val", [])],
        "anchors": [_de(t) for t in ex.get("anchors", [])],
        "in_window": int(ex.get("in_window", 0)),
        "bank_steps": merged["steps"],
        "source_global_batch": int(ex.get("tpu_global_batch", 96)),
    }


@torch.no_grad()
def save_gpu_compatible_checkpoint(
    out_root: str | Path,
    step: int,
    cfg,
    model,
    core_opt: torch.optim.Optimizer,
    bank_opt: torch.optim.Optimizer,
    *,
    demand: torch.Tensor,
    veto_on: bool,
    rng: np.random.Generator,
    buf,
    val: list,
    anchors: list,
    ewc,
    monitor_low: int,
    in_window: int = 0,
    bank_steps: torch.Tensor | None = None,
    global_batch: int = 96,
    rank: int = 0,
    world: int = 1,
    gather_banks_fn=None,
    keep: int = 2,
) -> list[Path] | None:
    """Save TPU state in the exact GPU ep2 format: rank0 (banks E//2..E-1) & rank1 (banks 0..E//2-1).

    When world > 1, gather_banks_fn(local_tensor) must gather across ranks along dim=0
    (and only rank 0 writes files to disk). Returns [rank0_dir, rank1_dir] on rank 0,
    or None on non-zero ranks.
    """
    L, E, h, d = cfg.moe.layers, cfg.moe.n_banks, cfg.moe.bank_hidden, cfg.model.d_model
    half = E // 2
    bank_sets = model.bank_sets()

    full_layers = []
    for l, bs in enumerate(bank_sets):
        w1 = bs.w1.detach().float().cpu()
        w2 = bs.w2.detach().float().cpu()
        gn = bs.gain.detach().float().cpu()
        flat_w = _join_bank_flat(w1, w2, gn)

        def _mom(p, key):
            st = bank_opt.state.get(p)
            if st is not None and key in st:
                return st[key].detach().float().cpu()
            return torch.zeros_like(p, dtype=torch.float32, device="cpu")

        flat_m = _join_bank_flat(_mom(bs.w1, "exp_avg"), _mom(bs.w2, "exp_avg"), _mom(bs.gain, "exp_avg"))
        flat_v = _join_bank_flat(_mom(bs.w1, "exp_avg_sq"), _mom(bs.w2, "exp_avg_sq"), _mom(bs.gain, "exp_avg_sq"))

        if world > 1:
            if gather_banks_fn is None:
                raise ValueError("gather_banks_fn required when world > 1")
            flat_w = gather_banks_fn(flat_w)
            flat_m = gather_banks_fn(flat_m)
            flat_v = gather_banks_fn(flat_v)
        full_layers.append((flat_w, flat_m, flat_v))

    if rank != 0:
        return None

    out_root = Path(out_root)
    core = {k: v.detach().cpu() for k, v in core_state(model).items()}
    opt_sd = {
        "state": {
            k: {sk: (sv.detach().cpu() if torch.is_tensor(sv) else sv) for sk, sv in v.items()}
            for k, v in core_opt.state_dict()["state"].items()
        },
        "param_groups": core_opt.state_dict()["param_groups"],
    }
    base_extra = {
        "opt": opt_sd,
        "scaler": {},
        "step": int(step),
        "demand": demand.detach().cpu(),
        "veto_on": bool(veto_on),
        "rng_np": rng.bit_generator.state,
        "in_window": int(in_window),
        "val": [[_ser(t) for t in s] for s in val],
        "anchors": [_ser(t) for t in anchors],
        "ewc": ewc.state_dict(),
        "replay": buf.state_dict(),
        "low": int(monitor_low),
        "tpu_global_batch": int(global_batch),
    }

    if bank_steps is None:
        bank_steps = torch.full((L, E), int(step), dtype=torch.long)

    # GPU ep2 layout matches step 8162: rank0 holds banks [half:E], rank1 holds banks [0:half].
    saved = []
    for r, (lo, hi) in ((0, (half, E)), (1, (0, half))):
        shards = []
        for l in range(L):
            fw, fm, fv = full_layers[l]
            mq, mmax, vq, vmax = _quant_moments(fm[lo:hi], fv[lo:hi])
            shards.append((f"banks_L{l}_{lo}", {
                "master": fw[lo:hi].contiguous(),
                "mq": mq,
                "mmax": mmax,
                "vq": vq,
                "vmax": vmax,
            }))
        ex_r = {
            **base_extra,
            "store": {
                "window": 0,
                "demand": demand.detach().cpu(),
                "cursor": [0] * L,
                "steps": bank_steps[:, lo:hi].clone(),
                "seen": torch.full((L, E), -1, dtype=torch.long),
                "resident": None,
                "lo": lo,
            },
        }
        p = save_checkpoint(out_root / f"rank{r}", step, cfg, core, ex_r, shards, keep=keep)
        saved.append(p)
    return saved

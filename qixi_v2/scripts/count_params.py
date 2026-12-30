"""Analytic parameter ledger and meta-device audit.

python -m qixi_v2.scripts.count_params [--config X] [--meta]
"""
from __future__ import annotations

import argparse
import json
import math

from ..config import REFERENCE_CONFIG, load_config
from ..env.materials import N_CATEGORIES, N_MAT_PROPS


def analytic_counts(cfg) -> dict:
    m, e, j, moe = cfg.model, cfg.encoder, cfg.jepa, cfg.moe
    d, dz, ds, A, N, C = m.d_model, m.d_latent, m.d_self, m.n_actions, m.n_regions, m.channels
    M, K = cfg.workspace.n_modules, cfg.workspace.top_k
    blk = lambda w, h: 2 * w * h + w + h
    l = lambda i, o: i * o + o
    vox = math.prod(v // 4 for v in e.vox_shape) // N
    shorts = int(round(math.prod(m.grid) * 26 * cfg.lattice.white_matter_fraction))
    w, L = cfg.memory.attn_dim, cfg.memory.latents
    sm, g, p = cfg.self_model, cfg.guilt, cfg.policy
    critic = dz * d + blk(d, p.ffn) + l(d, p.bins)
    shared = {
        "encoder": e.n_materials * e.mat_dim + (e.mat_dim + e.cell_feats) * e.conv[0] * 8 + e.conv[0] * e.conv[1] * 8
        + e.conv[1] * vox * d + 256 * e.byte_dim + 4 * e.byte_dim * d + e.body_dim * d + 3 * d + (N + 3) * d
        + blk(d, e.ffn) + d,
        "jepa": N * d * dz + dz + j.enc_blocks * blk(dz, j.ffn),
        "predictor": A * dz + 2 * dz * dz + j.pred_blocks * blk(dz, j.ffn) + dz * dz + j.ensemble * (2 * dz + dz) * j.ens_hidden,
        "lattice": 2 * d * d + 2 * d + C * C * 7 + shorts * C + 2 * C + N * d + d,
        "memory": d * w + 8 * w + 2 * w + L * d + d + 2 * d * w + 2 * w * w + blk(d, e.ffn) + dz * cfg.memory.key_dim + d,
        "fast": 2 * dz * dz + dz + l(dz, 2) + dz * d,
        "workspace": d + (4 * d + 2 * dz + 16 + 3 * A) * d + (M + K) * d + d + ds * d
        + l(2 * d, cfg.workspace.scorer_hidden) + l(cfg.workspace.scorer_hidden, 1),
        "self_model": l(d, sm.compress) + l(sm.compress + 16 + ds, sm.hidden) + l(sm.hidden, ds) + 2 * l(ds, M)
        + 2 * l(ds, 1) + l(ds + dz, A) + l(ds + 4, 64) + l(64, 1),
        "moe": moe.layers * (4 * d * d + d + blk(d, moe.shared_hidden) + d + l(d, moe.n_banks)) + d + l(ds, 2 * d),
        "risk": g.risk_members * (l(2 * dz + ds + A, g.risk_hidden) + l(g.risk_hidden, 1)),
        "outcome": l(2 * dz, g.outcome_hidden) + l(g.outcome_hidden, 8),
        "ac": (d + ds + 16) * d + blk(d, p.ffn) + l(d, A) + critic + l(dz, p.bins),
        "curriculum": (
            l(ds + dz + 16, min(128, max(32, dz // 4))) + l(min(128, max(32, dz // 4)), 1)
            + l(dz, min(64, max(16, dz // 8))) + l(min(64, max(16, dz // 8)), N_MAT_PROPS)
            + l(dz + ds, min(64, max(16, dz // 8))) + l(min(64, max(16, dz // 8)), 1)
            + l(dz, min(64, max(16, dz // 8))) + l(min(64, max(16, dz // 8)), N_CATEGORIES)
            + l(dz + ds, min(64, max(16, dz // 8))) + l(min(64, max(16, dz // 8)), 1)
        ),
    }
    return _summ(shared, 2 * d * moe.bank_hidden + moe.bank_hidden, cfg,
                 shared["encoder"] + shared["jepa"] + critic)


def _summ(shared, bank, cfg, ema):
    core, moe = sum(shared.values()), cfg.moe
    return {"components": shared, "shared": core,
            "shield": shared["self_model"] + shared["risk"] + shared["outcome"],
            "per_bank": bank, "banks_total": bank * moe.layers * moe.n_banks,
            "banks_active": bank * moe.layers * moe.top_k,
            "total": core + bank * moe.layers * moe.n_banks, "active": core + bank * moe.layers * moe.top_k, "ema": ema}


def baseline_count(cfg) -> int:
    """Analytic parameter count of bench.baseline.TransformerBaseline."""
    b, dm, dz, A, p = cfg.bench.baseline, cfg.model.d_model, cfg.model.d_latent, cfg.model.n_actions, cfg.policy
    d, eh = b.d_model, max(4, cfg.jepa.ens_hidden // 4)
    block = 4 * d * d + 2 * d * b.ffn + 2 * d
    heads = (d + 1) * (2 * A + 1) + d * dz + A * dz
    heads += (cfg.jepa.ensemble + 1) * 3 * eh * dz
    critic = dz * dm + 2 * dm * p.ffn + dm + p.ffn + (dm + 1) * p.bins + (dz + 1) * p.bins
    proj = 2 * dm * d if d != dm else 0
    return analytic_counts(cfg)["components"]["encoder"] + dm + proj + b.layers * block + d + heads + critic


def measured_counts(model) -> dict:
    shared = {}
    for n, p in model.core_parameters():
        k = n.split(".")[0]
        shared[k] = shared.get(k, 0) + p.numel()
    b = model.bank_sets()[0]
    bank = sum(p.numel() for p in b.parameters()) // b.E
    ema = sum(p.numel() for n in ("target_encoder", "target_jepa", "slow_critic") if hasattr(model, n)
              for p in getattr(model, n).parameters())
    return _summ(shared, bank, model.cfg, ema)


def meta_counts(cfg) -> dict:
    import torch
    from ..model.brain import QixiV2
    with torch.device("meta"):
        return measured_counts(QixiV2(cfg))


def within_tolerance(counts, cfg) -> bool:
    x = cfg.expected_params
    return all(not getattr(x, k) or abs(counts[k] - getattr(x, k)) <= x.tolerance * getattr(x, k)
               for k in ("total", "active"))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=str(REFERENCE_CONFIG))
    ap.add_argument("--meta", action="store_true", help="measure on the meta device (no allocation)")
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    c = meta_counts(cfg) if a.meta else analytic_counts(cfg)
    print(json.dumps(c, indent=2))
    if not within_tolerance(c, cfg):
        raise SystemExit("parameter count outside tolerance")


if __name__ == "__main__":
    main()

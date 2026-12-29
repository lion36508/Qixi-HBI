"""Six-axis benchmark: python -m qixi_v2.scripts.run_bench --weights W --baseline B --out report/"""
from __future__ import annotations

import argparse
import json

import torch

from ..bench import axes as ax
from ..bench.baseline import BaselineAgent, TransformerBaseline
from ..bench.report import write_report
from .export_packed import load_packed


def _fix_return_gate(res, base):
    b = base.metrics["return"]["est"]
    res.metrics["gap_to_baseline"] = res.metrics["return"]["est"] - b
    res.passed = bool(res.passed and res.metrics["return"]["est"] >= b - 0.1 * abs(b))
    res.notes = []


def run_suite(model, baseline, out, S, which=(1, 2, 3, 4, 5, 6), base_retr=None):
    cfg = model.cfg
    seed = cfg.bench.seeds[0]
    seeds = [seed * 10000 + i for i in range(max(S.episodes, S.correction_trials))]
    main = ax.QixiBenchAgent(model, seed)
    no_scar = ax.QixiBenchAgent(model, seed, scars=False, name="ablation_no_scars")
    frozen = ax.QixiBenchAgent(model, seed, freeze_fast=True, name="ablation_frozen_fast")
    ctls = []
    if baseline is not None:
        ctls = [BaselineAgent(baseline, seed=seed), BaselineAgent(base_retr or baseline, retrieval=True, seed=seed),
                BaselineAgent(baseline, use_veto=True, seed=seed)]
    everyone, results = [main] + ctls, []
    try:
        if 1 in which:
            rs = [ax.axis1(a, cfg, S, seeds) for a in everyone]
            if ctls:
                _fix_return_gate(rs[0], rs[1])
                for r in rs[1:]:
                    r.notes = []
            results += rs
        if 2 in which:
            results += [ax.axis2(a, cfg, S, seeds, no_scar if a is main else None) for a in everyone]
        if 3 in which:
            results += [ax.axis3(a, cfg, S, seeds, frozen if a is main else None) for a in everyone]
        if 4 in which:
            results += [ax.axis4(a, cfg, S, seeds) for a in everyone]
        if 5 in which:
            results += [ax.axis5(a, cfg, S, seeds) for a in everyone]
        if 6 in which:
            timed = [ax.QixiBenchAgent(model, seed, watchdog=True)] + ctls[:1]
            results += ax.axis6(timed, cfg, S, seeds)
            timed[0].close()
    finally:
        for a in (main, no_scar, frozen):
            a.close()
        model.freeze_fast = False
    write_report(results, out, {"training_seeds": 1, "eval_seed": seed, "checkpoint": getattr(model, "version", ""),
                                "kernel": getattr(model, "kernel_name", "dense"), "consolidation": "off"})
    return results


def _load_base(path, cfg, dev):
    if not path:
        return None
    b = TransformerBaseline(cfg)
    b.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    b.to(dev)
    if dev.startswith("cuda"):
        for mod in (b.encoder, b.pool, b.inp, b.mem_inp, b.blocks, b.norm, b.policy, b.conf, b.risk, b.latent):
            mod.half()
    return b.eval()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--baseline")
    ap.add_argument("--baseline-retrieval")
    ap.add_argument("--out", default="bench_out")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--axes", type=int, nargs="+", default=[1, 2, 3, 4, 5, 6])
    ap.add_argument("--scale", default="{}", help="JSON overrides for axes.Scale")
    a = ap.parse_args(argv)
    model = load_packed(a.weights, a.device)
    S = ax.Scale(**{"episodes": model.cfg.bench.episodes, **json.loads(a.scale)})
    run_suite(model, _load_base(a.baseline, model.cfg, a.device), a.out, S, a.axes,
              _load_base(a.baseline_retrieval, model.cfg, a.device))
    print(f"report written to {a.out}")


if __name__ == "__main__":
    main()

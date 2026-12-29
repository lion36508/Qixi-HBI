"""Benchmark reporting with bootstrap confidence intervals."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np


def bootstrap_ci(xs, stat=np.mean, n=2000, seed=0, alpha=0.05):
    xs = np.asarray([x for x in xs if x is not None and np.isfinite(x)], float)
    if len(xs) == 0:
        return (float("nan"),) * 3
    if len(xs) == 1:
        return (float(xs[0]),) * 3
    rng = np.random.default_rng(seed)
    boots = [stat(xs[rng.integers(0, len(xs), len(xs))]) for _ in range(n)]
    return float(stat(xs)), float(np.quantile(boots, alpha / 2)), float(np.quantile(boots, 1 - alpha / 2))


def ci(xs, stat=np.mean):
    m, lo, hi = bootstrap_ci(list(xs), stat)
    return {"est": m, "lo": lo, "hi": hi}


@dataclass
class AxisResult:
    axis: int
    name: str
    system: str
    passed: bool | None
    metrics: dict = field(default_factory=dict)
    notes: list = field(default_factory=list)


def claims(results, primary="qixi_v2"):
    """An axis supports a claim only if the primary passes and every control fails."""
    out = {}
    for axis in sorted({r.axis for r in results}):
        rs = [r for r in results if r.axis == axis]
        mine = [r for r in rs if r.system == primary]
        ctl = [r for r in rs if r.system.startswith("transformer")]
        if not mine or mine[0].passed is None or not ctl:
            out[axis] = "inconclusive"
        elif not mine[0].passed:
            out[axis] = "failed"
        elif any(r.passed for r in ctl):
            out[axis] = "passed, but a baseline also passed: no beyond-transformer claim"
        else:
            out[axis] = "supported"
    return out


def _fmt(v):
    if isinstance(v, dict) and "est" in v:
        return f"{v['est']:.3f} [{v['lo']:.3f}, {v['hi']:.3f}]"
    return f"{v:.3f}" if isinstance(v, float) else str(v)


def to_markdown(results, meta=None) -> str:
    meta = meta or {}
    lines = ["# QIXI-HBI v2 six-axis benchmark", "", *[f"- {k}: {v}" for k, v in meta.items()], "",
             "| Axis | System | Pass | Metrics |", "|---|---|---|---|"]
    for r in results:
        p = {True: "PASS", False: "FAIL", None: "n/a"}[r.passed]
        lines.append(f"| {r.axis}. {r.name} | {r.system} | {p} | " + "; ".join(f"{k}={_fmt(v)}" for k, v in r.metrics.items()) + " |")
    lines += ["", "## Verdicts", *[f"- Axis {a}: {v}" for a, v in claims(results).items()],
              "", "## Notes", *sorted({f"- [{r.axis}] {n}" for r in results for n in r.notes})]
    return "\n".join(lines) + "\n"


def write_report(results, out_dir, meta=None):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps({"meta": meta or {}, "results": [asdict(r) for r in results],
                                                 "verdicts": claims(results)}, indent=2, default=str))
    (out / "report.md").write_text(to_markdown(results, meta))

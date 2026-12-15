---
license: other
---

# QIXI-HBI — Experimental Cognitive Architecture

## Summary

QIXI-HBI is a research prototype of a ten-part, non-transformer architecture.
A portable Python runtime explores bounded memory, online action-conditioned
prediction, ternary and event-driven primitives, external knowledge, planning,
computational affect, action filtering and wake/idle/sleep consolidation.

It is not a pretrained foundation model and does not claim AGI, consciousness,
human-equivalent cognition or biological equivalence.

## Intended use

Educational demonstrations and reproducible software experiments in a synthetic
2D environment. Not for medical, financial, security-critical, physical-robotics
or unsupervised real-world control.

## Evaluation

Run:

~~~bash
python benchmark_qixi.py
~~~

The program writes actual measurements to artifacts/BENCHMARK_REPORT.md and
artifacts/benchmark_results.json. No measurements are pre-filled in this card.

The unified suite covers A–H:
- A: 10,000-step bounded-store exercise and Python allocation tracing.
- B: online predictor adaptation after a hidden simulated rule changes.
- C: SQLite fact-store swap while preserving the reasoning-core object.
- D: silent-neuron ratio and ternary operation-count proxy.
- E: spatial route planning, proposal verification and exact rational arithmetic.
- F: guilt appraisal, auto-repair, negative action/context lock, partner trust,
  sadness/amusement signals and hard action filtering.
- G: grounded retrieval from stored facts and abstention for unknown facts.
- H: 3D cortical lattice vs a dense 2D column-graph baseline, ternary parameter/storage counts, shortcut path hops, LIF spike activity, SQLite 3D-neighbourhood queries and rule-flip adaptation in SpatialLifeWorld.

These are software tests, not scientific evidence of cognition or battery efficiency.

## Limitations

- The world is deterministic and synthetic.
- The predictor is an online EMA state-delta model, not V-JEPA or JEPA training.
- The default 3D cortical backend uses NumPy; an optional PyTorch backend uses Conv3d and a straight-through ternary estimator, but is not enabled by default.
- Ternary accumulation is a software primitive, not a measured 1.58-bit accelerator.
- LIF activity and operation counts do not measure electrical energy; sparse firing does not establish that the CPU skipped proportional compute.
- The 3D cube is a software lattice; its connection and packed-weight figures do not imply a custom neuromorphic chip.
- Test H's graph-hop count is a shortest-path calculation on the connectivity graph, not measured LIF signal-transit latency. The 2-bit packed weight footprint is theoretical; the report also lists actual NumPy array/index and state-buffer bytes.
- Affect labels are computational variables, not felt emotions.
- The allowlist is not a sandbox for arbitrary code or external actions.
- Configured stores are bounded; total process RAM and artifact storage are not constant.
- Grounded language uses SQLite retrieval and lexical token overlap, not an LLM.
- No pretrained weights or datasets are included.

## Data and privacy

The built-in simulator uses synthetic data and does not call network services at
runtime. Public Space deployers should inspect their own hosting and logging setup.

## Research

See REFERENCES.md. No upstream model weights or source trees are redistributed.

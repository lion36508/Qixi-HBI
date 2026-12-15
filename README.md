---
title: QIXI-HBI
emoji: 🧠
colorFrom: blue
colorTo: purple
sdk: gradio
app_file: app.py
pinned: false
---

# QIXI-HBI — Unified Brain-First Prototype

QIXI-HBI is an experimental non-transformer cognitive-architecture prototype.
It connects spatial perception, online state-transition prediction, ternary and
event-driven primitives, bounded memory, external SQLite knowledge, deliberation,
2D planning, computational affect, hard action filtering and a wake/idle/sleep loop.

This is **not AGI**, not a biological brain model and not evidence of consciousness.
Its world is synthetic and its predictor is a small online EMA, not V-JEPA 2.

## One-command runs

Use Python 3.10 or newer.

### Full integrated simulation
~~~bash
python run_full_brain.py
~~~
Writes a snapshot, experience log and SQLite store under artifacts/qixi_brain_v1/. Restore it in Python with QixiBrain.load_snapshot("artifacts/qixi_brain_v1").

### All seven benchmarks
~~~bash
python benchmark_qixi.py
~~~
Writes artifacts/BENCHMARK_REPORT.md and artifacts/benchmark_results.json.

### Same A–G suite through pytest
~~~bash
pip install -r requirements-dev.txt
pytest -q
~~~

The cognitive core and CLI/benchmark use only the Python standard library.
requirements.txt installs Gradio for the Hugging Face demo. Optional Torch,
NumPy, NetworkX and SymPy integrations are listed in requirements-research.txt
and are not needed for the portable core.

## Supported setup profile

- **PC / Colab:** Python 3.10+, requirements-dev.txt for tests.
- **Termux:** Python 3.10+; no PyTorch/native graph stack is required for core.
- **Hugging Face Spaces:** Gradio SDK, requirements.txt, app_file app.py.

The demo uses a synthetic simulator. It does not access a camera, microphone,
robot, external service or physical device.

## Ten connected parts

| Part | Runtime component | Function |
|---|---|---|
| 1 | SensorimotorPerception | 2D positions and object reference frames |
| 2 | AbstractWorldModel | Online action-conditioned state-delta predictor |
| 3 | LowPowerEngine | Ternary accumulation and LIF event activity |
| 4 | WorkingMemory | Fixed seven-slot scratchpad |
| 5 | EpisodicMemory | Surprise-gated bounded events and decay |
| 6 | MemoryController | SQLite facts/rules with SHA-256 integrity |
| 7 | FluidThoughtCore | Bounded proposal/critic/verifier and exact ALU |
| 8 | ActivePlanner | Grid navigation, subgoals, lookahead and EFE-inspired score |
| 9 | DriveAffectSystem + HardSafetyShield | Numeric affect, repair lock and immutable allowlist |
| 10 | LifeCycle + QixiBrain | Wake/idle/sleep, consolidation and grounded answers |

All parts are orchestrated by src/qixi/brain.py. The environment lives in
src/qixi/world.py.

## Research

See REFERENCES.md. Those projects are inspiration and citations, not integrated
dependencies. No upstream code, datasets or model checkpoints are bundled.

## Limits and safety

Configured working, episodic and SQLite record capacities are bounded; total
process RAM, output artifacts and disk usage are not mathematically constant.
The benchmark reports traced Python allocations, not total RSS.

Low-power metrics count simulated neuron activity and operations. No watts,
battery drain, accelerator utilization or physical latency measurements are
claimed. Affect variables are software state, not felt emotions. HardSafetyShield
filters only calls routed through this prototype; it is not an OS sandbox or a
security boundary for external systems.

The benchmark is synthetic and should be read with MODEL_CARD.md.

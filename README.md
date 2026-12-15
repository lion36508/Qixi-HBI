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
2D planning, computational affect, hard action filtering, a wake/idle/sleep loop, a 3D cortical lattice and 3D semantic memory.

This is **not AGI**, not a biological brain model and not evidence of consciousness.
Its world is synthetic and its predictor is a small online EMA, not V-JEPA 2.

## One-command runs

Use Python 3.10 or newer.

### Full integrated simulation
~~~bash
python run_full_brain.py
~~~
Writes a snapshot, experience log and SQLite store under artifacts/qixi_brain_v1/. Restore it in Python with QixiBrain.load_snapshot("artifacts/qixi_brain_v1").

### All eight A–H benchmarks
~~~bash
python benchmark_qixi.py
~~~
Writes artifacts/BENCHMARK_REPORT.md and artifacts/benchmark_results.json. The suite includes Tests A–G and Test H for the 3D cortical cube, sparse shortcuts, LIF activity, semantic 3D retrieval and SpatialLifeWorld adaptation.

### Unified A–H suite through pytest
~~~bash
pip install -r requirements-dev.txt
pytest -q
~~~

The cognitive core and CLI/benchmark use only the Python standard library.
requirements.txt installs Gradio, NumPy, NetworkX and Plotly for the live demo and 3D inspector. PyTorch and SymPy remain optional research dependencies in requirements-research.txt; the default cortical backend is NumPy, while an optional PyTorch Conv3d/STE backend is available when Torch is installed.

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
| 3 | LowPowerEngine + CorticalCube3D | Ternary primitives, 3D LIF lattice and sparse shortcuts |
| 4 | WorkingMemory | Fixed seven-slot scratchpad |
| 5 | EpisodicMemory | Surprise-gated bounded events and decay |
| 6 | MemoryController | SQLite facts/rules, SHA-256 and indexed 3D semantic coordinates |
| 7 | FluidThoughtCore + CorticalCube3D | Bounded proposal/critic/verifier, exact ALU and reasoning-zone ticks |
| 8 | ActivePlanner | Grid navigation, subgoals, lookahead and EFE-inspired score |
| 9 | DriveAffectSystem + HardSafetyShield | Numeric affect, repair lock and immutable allowlist |
| 10 | LifeCycle + QixiBrain | Wake/idle/sleep, consolidation and grounded answers |

All parts are orchestrated by src/qixi/brain.py. The environment lives in
src/qixi/world.py; the 3D lattice is in src/qixi/cortical_cube_3d.py. The optional
PyTorch backend uses Conv3d with straight-through ternary weights; the default
NumPy backend keeps the core free of a Torch installation.

## Research

See REFERENCES.md. Those projects are inspiration and citations, not integrated
dependencies. No upstream code, datasets or model checkpoints are bundled.

## Limits and safety

Configured working, episodic and SQLite record capacities are bounded; total
process RAM, output artifacts and disk usage are not mathematically constant.
The benchmark reports traced Python allocations, not total RSS.

Test H reports 3D connection/parameter counts, packed ternary storage, graph hop counts, spike activity and semantic lookup results. These are software model measurements, not silicon measurements. Low-power metrics count simulated neuron activity and operations. No watts,
battery drain, accelerator utilization or physical latency measurements are
claimed. Affect variables are software state, not felt emotions. HardSafetyShield
filters only calls routed through this prototype; it is not an OS sandbox or a
security boundary for external systems.

The benchmark is synthetic and should be read with MODEL_CARD.md.

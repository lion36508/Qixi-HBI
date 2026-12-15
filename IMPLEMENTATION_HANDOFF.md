# QIXI-2B implementation handoff

**Repository:** `lion36508/Qixi-HBI`  
**Reviewed base:** `main` at `840a20878cc3e3541a4eeaf292a4924a14fe9b36`  
**Updated:** 2026-12-15

This document is an index of the QIXI-2B work already committed to `main`. It is deliberately explicit about what is implemented, what CI has exercised, and what has **not** been run on accelerator hardware.

## 1. Model assembly and parameter audit

The unified model is assembled by `src/qixi2b/brain.py` as `QixiNet2B`, with `d_model=2048` and five configured parameter budgets:

| Component | Declared parameters |
|---|---:|
| Byte perception | 60,000,000 |
| World JEPA | 240,000,000 |
| Three-layer memory | 430,000,000 |
| Thought core | 1,150,000,000 |
| Planner / affect | 120,000,000 |
| **Total** | **2,000,000,000** |

Run `python verify_2b.py` to construct the model on PyTorch's `meta` device and enumerate parameter shapes/counts without allocating model weight storage. The exact count is a **shape/budget audit**, not evidence of a trained or materialized 2B checkpoint.

## 2. Implemented model subsystems

- **Byte perception and world prediction:** `src/qixi2b/perception_io.py` encodes UTF-8 observations as byte patches. `src/qixi2b/world_jepa.py` contains the online/EMA target path; the target encoder is initialized from the online encoder.
- **3D thought core:** `src/qixi2b/thought_core.py` defines 24 cortical stages over a (4\times8\times8\times8) latent volume, leaky integrate-and-fire surrogate spikes, local 3D convolution, and deterministic long-range white-matter shortcut links. Explicit masks describe sensory, reasoning, planner/affect and memory-interface regions. The tested shortcut count is 666 per stage.
- **Budgeted ternary projections:** `src/qixi2b/ops_3d_lowbit.py` implements straight-through ternary weight values and the exact-budget residual projection stages. The current training operators are still dense PyTorch operators; no custom sparse zero-multiply kernel is included.
- **Working and fast memory:** `src/qixi2b/memory_3layer.py` contains bounded working slots, fast-state writes gated by surprise, continuous forgetting and the learned memory projections.
- **Permanent semantic memory:** `src/qixi2b/permanent_memory.py` stores JSON facts/rules in SQLite with SHA-256 integrity digests and 3D coordinates `(mx,my,mz)`. The optional NetworkX mirror is bounded (4,096 nodes by default); SQLite remains the lossless store. Stage 2 retrieves records on the host before a model forward and supplies byte/frame context through the cortical memory-interface face. The database query is not inside a compiled TPU graph, and each worker currently uses its own SQLite file.
- **Safety/planning:** `src/qixi2b/planner_affect.py` contains the planner/affect head and hard action allowlist shield.
- **Sleep consolidation:** `src/qixi2b/sleep_cycle.py` implements CPU-offloaded BF16 anchors and a per-tensor Fisher importance approximation. This is not a full per-weight diagonal Fisher implementation.

## 3. Training and data pipeline

### Stage 1

- `src/qixi2b/dataset.py` reads JSONL transitions through a byte-offset index; examples are loaded lazily rather than loading the entire file into RAM.
- Each record provides `text`, `next_text`, `frame`, `next_frame` and an action (one of the eight declared action IDs).
- `train_stage1.py` supports a distributed sampler, JEPA next-state objective, EMA target update, DCP checkpoints, AdamW-state resume and configurable checkpoint intervals.
- The sample file `datasets/qixi2b_transitions.sample.jsonl` is **synthetic format documentation only**, not a research-quality training corpus.

### Stage 2

- `train_stage2.py` runs the model in the `SpatialLifeWorld` simulator and learns from observed state changes and bounded reward signals (energy, stability, partner trust, harm/obstruction and inspection events).
- The policy samples actions from the model distribution; transitions are logged as JSONL.
- Stage 2 retrieves local semantic records before each action, injects the retrieved byte/frame context, and records the new transition separately from neural weights.
- Model/optimizer checkpoints use PyTorch Distributed Checkpoint (DCP). Versioned world-state sidecars preserve the simulator state and reward baseline for matched resume points.

## 4. Distributed execution, checkpoints and export

- `train_stage1.py` and `train_stage2.py` share the FSDP2 wrapping path for TPU and multi-GPU CUDA. The large residual projection is split into independently shardable child stages.
- `src/qixi2b/train_utils.py` uses canonical model/optimizer state-dict APIs with DCP so sharded model tensors and AdamW moments can be saved and restored.
- `scripts/torchrun_tpu.py` calls `torch.tpu.distributed.set_tpu_launch_env()` before invoking `torch.distributed.run`; the shell launchers use it for TPU worker startup.
- `export_full_state.py` gathers a CPU-offloaded full state for the current packer.
- `pack_lowbit.py` writes four ternary symbols per byte (2 bits/symbol), per-tensor scales and metadata. `unpack_lowbit.py` reconstructs an approximate FP32/BF16 state dict. This is **not** entropy-coded 1.585-bit quantization.

## 5. Main source and test map

| Area | Key files |
|---|---|
| Model / parameter audit | `src/qixi2b/brain.py`, `2b.yaml`, `verify_2b.py` |
| Perception / JEPA | `src/qixi2b/perception_io.py`, `src/qixi2b/world_jepa.py` |
| Cortex / operators | `src/qixi2b/thought_core.py`, `src/qixi2b/ops_3d_lowbit.py` |
| Memory / safety / sleep | `src/qixi2b/memory_3layer.py`, `src/qixi2b/permanent_memory.py`, `src/qixi2b/planner_affect.py`, `src/qixi2b/sleep_cycle.py` |
| Data / training | `src/qixi2b/dataset.py`, `train_stage1.py`, `train_stage2.py` |
| Distributed / export | `src/qixi2b/train_utils.py`, `scripts/torchrun_tpu.py`, `scripts/launch_tpu_stage1.sh`, `scripts/launch_tpu_stage2.sh`, `export_full_state.py` |
| Packing | `pack_lowbit.py`, `unpack_lowbit.py` |
| CPU tests | `tests/test_qixi2b_*.py` |

The test suite includes meta-budget/shape checks, component forward/gradient checks, data-loader tests, SQLite integrity and bounded-mirror tests, DCP round-trip checks, world-resume tests, stage-two adapters, sleep consolidation and 2-bit pack/unpack tests.

## 6. Reproduction entrypoints

Install the dependencies first:

```bash
pip install -r requirements-2b.txt
```

Meta-only parameter audit (does not allocate the 2B parameters):

```bash
python verify_2b.py
```

On a provisioned eight-chip TPU v5e-8 with TorchTPU installed and a curated dataset:

```bash
bash scripts/launch_tpu_stage1.sh --dataset datasets/qixi2b_transitions.jsonl --steps 1000 --checkpoint-every 100
bash scripts/launch_tpu_stage2.sh artifacts/qixi_2b/stage1 --steps 200 --checkpoint-every 100
python scripts/torchrun_tpu.py --nproc_per_node=8 export_full_state.py --backend tpu --checkpoint artifacts/qixi_2b/stage2 --output artifacts/qixi_2b/qixi2b-full-state.pt
python pack_lowbit.py --checkpoint artifacts/qixi_2b/qixi2b-full-state.pt --output qixi2b-ternary-2bit.pt --verify-roundtrip
python unpack_lowbit.py --input qixi2b-ternary-2bit.pt --output qixi2b-dequantized-state.pt --dtype fp32
```

Keep each DCP checkpoint together with its matching Stage-2 world-state sidecar. Stage 1 `--resume` continues to a target global step; Stage 2 `--steps` is the number of additional world steps from the supplied checkpoint.

## 7. Verification status and boundaries

- The latest `main` CI run before this handoff (run `49467694579`, commit `840a20878cc3e3541a4eeaf292a4924a14fe9b36`) completed successfully, including exact meta-budget verification, Python compile check, existing HBI simulation/benchmark and `pytest`.
- The repository tests exercise CPU-sized components and a one-rank Gloo DCP round-trip. CI does not allocate a full materialized 2B model or launch TPU workers.
- **No real QIXI-2B TPU training run, convergence result, measured throughput/HBM result, packed mobile inference run or downstream task evaluation is claimed.**
- The 31.04 GB persistent-state estimate is aggregate arithmetic across shards; activation/all-gather/runtime overhead is unmeasured. Eight TPU devices have separate HBM, not one shared address space.
- The thought-core parameter budget includes a large dense refiner. Sparse connectivity does not mean the whole thought core is 95% sparse. Ternary STE does not itself provide sparse hardware acceleration.
- Rank-local SQLite stores are not automatically merged between workers.

This handoff is a review index, not a claim that hardware training or deployment is complete.

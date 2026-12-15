# QIXI-2B blueprint implementation audit

**Audited branch:** `main`  
**Audited head:** `a7ae60d1876d53fc4d2099978c7990563f6c817a`  
**Date:** 2026-12-15  
**Purpose:** Map the proposed zero-to-2B blueprint to the code that exists today and distinguish implemented software from research/hardware claims.

## Already present in the repository

| Blueprint item | Current implementation | Status / qualification |
|---|---|---|
| Common latent width 2048 and 256-byte input | `2b.yaml`, `perception_io.py` | Implemented as a byte-patch prototype; not a complete language tokenizer/decoder |
| Exact 2,000,000,000 parameter budget | `brain.py`, `verify_2b.py` | Meta-device count/shape audit; does not allocate or train all weights |
| Ternary STE projections and surrogate LIF | `ops_3d_lowbit.py`, `thought_core.py` | Implemented with dense PyTorch kernels; no zero-multiply or speedup claim |
| 24 cortical stages, 8×8×8 voxels, 4 channels | `thought_core.py` | Shape and recurrent lattice implemented; stages process sequence positions as ticks |
| 666 shortcut links per voxel stage | `thought_core.py` | Deterministic fixed routing; sparse routing does not make the residual refiner sparse |
| Online/EMA JEPA-style predictor | `world_jepa.py` | Online and frozen target plus EMA updater exist; training loop must call updater at the intended cadence |
| Working, fast and controller memory | `memory_3layer.py` | Working buffer and FP32 fast-state write API exist; surprise-triggered writes are not automatically driven by the root forward |
| SQLite facts/rules and 3D query | `permanent_memory.py`, `brain.py` | External store and retrieval API exist; neural query/controller is not yet a fully closed retrieval-and-write loop |
| Planner and affect outputs | `planner_affect.py` | Current policy head scores a fixed action set and emits a small affect vector; not yet a full expected-free-energy rollout planner or all named OCC/OU affect channels |
| Sleep consolidation | `sleep_cycle.py` | Prototype consolidation exists; documented Fisher protection is a per-tensor approximation, not a full per-weight diagonal Fisher |
| Stage 1/2 training, checkpointing, resume | `train_stage1.py`, `train_stage2.py`, `train_utils.py` | Software paths and CPU tests exist; no accelerator run or convergence evidence yet |
| Ternary export | `pack_lowbit.py`, `unpack_lowbit.py` | 2-bit symbol packing for {-1,0,+1}; not entropy-coded 1.585-bit packing and not a validated standalone mobile runtime |

## Important corrections to the blueprint's estimates

1. **HBM budget is an estimate, not a verified fit.** BF16 weights, FP32 master weights, AdamW moments and gradients are only part of the memory footprint. FSDP sharding, target encoder copies, optimizer implementation, collective buffers, activations, sequence length, internal thought ticks and checkpointing all change peak HBM. Measure peak memory on the exact runtime before promising that a job fits.
2. **TPU v5e-8 memory is distributed per chip.** The aggregate 128 GB is not a single addressable memory pool. A model fits only if the chosen sharding and per-chip partitioning work within each chip's limits.
3. **A meta audit is not a real initialization/training smoke test.** It checks shapes/counts without allocating initialized weights, running gradients, updating AdamW, or measuring NaNs and memory.
4. **2-bit packing is 500,000,000 bytes raw for two billion ternary symbols**, before metadata. The 396,250,000-byte figure corresponds to an ideal 1.585-bit entropy representation and is not what the current packer emits.
5. **The dense refiner dominates compute.** 5% fixed white-matter edges and ternary values do not eliminate dense matrix multiplies in the large residual MLP and cortical-bank operations.

## Next engineering work (ordered)

1. Add an explicit root-level recurrent `step()`/interaction API: current observation → JEPA prediction/surprise → gated fast-weight write → memory retrieval/context → cortical ticks → planner action → environment feedback.
2. Implement planner mental rollouts and a documented expected-free-energy objective; keep the hard safety action mask outside learned policy control.
3. Add complete affect state dynamics and explicit named channels, with unit tests for decay, coupling, guilt/repair and action modulation.
4. Add JEPA EMA update cadence to both training stages and tests proving target parameters remain gradient-free and change only through EMA.
5. Add a true allocated small-model distributed smoke test, then a hardware-gated full-budget TPU/GPU smoke job. Report device, versions, peak HBM, step time, loss/NaN checks and checkpoint restore.
6. Add corpus provenance/split validation and held-out evaluation before interpreting losses as model quality.
7. Only after training, benchmark packed inference on target hardware and implement/measure a C++/Rust runtime or custom Triton/Pallas kernel.

## Verification boundary

This audit is based on source inspection at the recorded main head. It does not claim the listed next steps are implemented, that a TPU is provisioned, that training has run, or that the architecture has learned useful behavior.

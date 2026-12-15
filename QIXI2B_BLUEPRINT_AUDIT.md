# QIXI-2B blueprint implementation audit

**Audited branch:** `main`  
**Initial audit head:** `a7ae60d1876d53fc4d2099978c7990563f6c817a`  \n**Cognition additions:** adaptive ticks, surprise memory, EFE/affect and action rollouts committed on 2026-12-15  
**Date:** 2026-12-15  
**Purpose:** Map the proposed zero-to-2B blueprint to the code that exists today and distinguish implemented software from research/hardware claims.

## Already present in the repository

| Blueprint item | Current implementation | Status / qualification |
|---|---|---|
| Common latent width 2048 and 256-byte input | `model_profiles.yaml`, `perception_io.py` | Implemented as a byte-patch prototype; not a complete language tokenizer/decoder |
| Exact 2,000,000,000 parameter budget | `brain.py`, `verify_2b.py` | Meta-device count/shape audit; does not allocate or train all weights |
| Scale-preserving ternary STE projections and surrogate LIF | `ops_3d_lowbit.py`, `thought_core.py` | Per-tensor scaled {-s,0,+s} forward values with identity STE gradient; dense PyTorch kernels, no zero-multiply or speedup claim |
| 24 cortical stages, 8×8×8 voxels, 4 channels | `thought_core.py` | Shape and recurrent lattice implemented; stages process sequence positions as ticks |
| 666 shortcut links per voxel stage | `thought_core.py` | Deterministic fixed routing; sparse routing does not make the residual refiner sparse |
| Online/EMA JEPA-style predictor | `world_jepa.py`, `train_stage1.py`, `train_stage2.py`, tests | Online/frozen target and EMA updater exist; both optimizer loops call it each step, with a regression test for gradient-free target and exact EMA update |
| Working, fast and controller memory | `memory_3layer.py`, `brain.py` | Surprise-normalized one-shot writes are now driven from the root forward during training; working slots, FP32 fast state and write cursor are persistent checkpoint buffers. The neural query controller still does not automatically invoke SQLite retrieval from every root forward |
| SQLite facts/rules and 3D query | `permanent_memory.py`, `brain.py` | External store and retrieval API exist; neural query/controller is not yet a fully closed retrieval-and-write loop |
| Thought halting | `thought_core.py`, `2b.yaml` | Recurrent sparse-bank feedback adds 1–16 adaptive ticks with per-sample certainty halting after the 24-stage cortical pass; it is not 1–16 additional full 24-stage passes |\n| Candidate-action planning | `world_jepa.py`, `planner_affect.py`, `brain.py`, `train_stage2.py` | JEPA now rolls out 8 fixed-action candidates for a configurable 1–5 horizon; Stage-2 action selection defaults to 3 imagined steps and EFE scores terminal latent states. EFE calibration against environment outcomes remains outstanding |\n| Planner and affect outputs | `planner_affect.py`, `brain.py`, `train_stage2.py` | Learned preference/risk/ambiguity/epistemic components form EFE-style scores over 8 candidate action rollouts. Stage-2 now supervises the selected action's preference from observed reward, risk from harm/obstruction, ambiguity from detached JEPA surprise and epistemic value from successful inspection. Seven affect channels use deterministic decay and bounded harm/prosocial coupling with sidecar persistence. Held-out EFE calibration and broader OCC appraisal remain outstanding |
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

1. Run `evaluate_efe.py` on a trained exported checkpoint with seeds disjoint from training; inspect selected-policy and paired one-step counterfactual risk/epistemic Brier/ECE and preference MAE/RMSE, then add multi-seed confidence intervals and delayed/multi-step outcome coverage.
2. Extend the bounded computational affect channels with additional validated appraisals and temporal dynamics. Harm/prosocial cross-channel coupling now exists, but this is not a complete OCC/OU model or a claim of felt emotion.
3. Add a genuinely allocated multi-device compact-profile smoke test, then a hardware-gated full-budget TPU/GPU run with device versions, peak HBM, step time, loss/NaN checks and checkpoint restore.
4. Run a true allocated small-model distributed smoke test, then a hardware-gated full-budget TPU/GPU smoke job. Report device, versions, peak HBM, step time, loss/NaN checks and checkpoint restore.
5. Add corpus provenance/split validation and held-out evaluation before interpreting losses as model quality.
6. Only after training, benchmark packed inference on target hardware and implement/measure a C++/Rust runtime or custom Triton/Pallas kernel.

## Verification boundary

This audit was updated after the first direct-main cognition wiring commits on 2026-12-15. The audit is source-level only: it does not claim a TPU is provisioned, real training has run, the EFE heads are calibrated, or the architecture has learned useful behavior.

### Activation-checkpointing qualification (2026-12-15)

The profile-level switch covers the 3D voxel stages and their paired dense
residual-refiner stages only. It is active during gradient-enabled training
and bypassed during inference. JEPA, memory and planner activations are not
checkpointed by this flag; no measured TPU memory reduction is claimed.

### Event-grounded affect qualification (2026-12-15)

Affect feedback now uses a shared event projection for harm, prosocial help,
success and obstruction, with bounded cross-channel updates to the existing
seven-channel state. This remains a small deterministic appraisal mechanism,
not a full OCC model or evidence of felt emotion.


## Canonical configuration

The single source of truth for all model sizes and architecture controls is
`model_profiles.yaml` (profiles: 15m, 50m, 2b). `2b.yaml` is now a
compatibility pointer only; `verify_2b.py` follows it to the canonical 2B
profile. The meta audit constructs QixiNet2B from the same kwargs returned by
`load_profile("2b")`, so training and verification no longer carry separate
parameter, stage, gating or memory-budget declarations.

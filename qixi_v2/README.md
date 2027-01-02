# QIXI-HBI v2

Implementation of [the v2 specification](../QIXI_HBI_V2_TECHNICAL_SPEC.md). It sits alongside the v1 code and leaves v1 unchanged. No trained weights exist, and no training has been run.

## Parameters

Total trainable parameters: **1,965,419,023**. Active per step: **144,202,255**. Shared core 85,453,327 (3,005,734 in the FP32 shield); 4 layers × 64 banks × 7,343,616 = 1,879,965,696 bank parameters, of which 58,748,928 are active (top-k = 2). This is 14,336 above the spec ledger and well inside its ±2% tolerance.

## Layout

| Module | Contents |
|---|---|
| `config.py`, `types.py` | Frozen config tree generated from `configs/t4_2b_sparse.yaml`; shared tensor dataclasses |
| `ops/` | BitNet b1.58 BitLinear with STE, LIF spikes, symlog/two-hot, grouped execution of selected banks, 2-bit packing, kernel dispatch (dequant fallback, optional Triton/CUDA/CPU kernels) |
| `model/` | Sensor encoder, JEPA with EMA target and VICReg, 3D cortical lattice, top-K Global Workspace, Self-Model with adaptive ticks, sparse cortical MoE, delta-rule fast weights, `QixiV2` |
| `cognition/` | Homeostatic free energy and neuromodulators, risk ensemble and counterfactual guilt, hard veto with sealed `SafeAction`, max-entropy actor-critic with curiosity and planner |
| `memory/` | Perceiver pooling, SQLite store over v1's vault, `episodic_scars`, grounded responder, asynchronous retriever |
| `lifecycle/` | Wake/idle/sleep controller, prioritized replay, sleep consolidation with distillation, EWC and rollback |
| `train/` | Losses, 8-bit Adam, bank residency/offload store, collector, checkpoints, optional 2-GPU modes, trainer |
| `env/`, `runtime/`, `bench/`, `scripts/` | Voxel tasks and Minecraft socket adapter; live agent and NVML telemetry; six-axis benchmark and Transformer baseline; CLIs |

## Commands

Run these from the repository root.

```bash
python -m qixi_v2.scripts.count_params
python -m pytest tests/v2 -q
python -m qixi_v2.scripts.train --out runs/t4 --confirm-training
python -m qixi_v2.scripts.export_packed runs/t4/<checkpoint> -o model.packed.pt
python -m qixi_v2.scripts.run_live --weights model.packed.pt --steps 500
python -m qixi_v2.scripts.run_bench --weights model.packed.pt --baseline baseline.pt --out bench_out
```

## Deviations from the spec

- Tests live in `tests/v2/` instead of `tests_v2/`, so the existing CI command (`pytest tests/`) runs them.
- The fixture in §11.5 is inconsistent (4 regions × 32 ≠ 8 channels × 64 cells), so it uses `channels=2`. Packing tests use a second fixture with `d_model=64`, because packed rows must be a multiple of 64.
- `test_param_count_meta` builds only small configs on the meta device. The 2B config is checked analytically by `test_analytic_2b_param_count`, to respect the constraint that the full 2B model is not instantiated.
- Residual blocks follow the §8.1 formula `2wh+w+h`. The ledger table counted only one of the two norm gains, so the totals are 14,336 parameters (0.0007%) higher. The YAML keeps the spec's expected values.
- `QixiV2.step` returns per-action forecasts, and a new `commit(st, action)` records the action actually taken. Dataclasses and signatures gained a few optional fields and arguments (`BrainState` extras, `assess(obs=)`, `HardVeto.apply(learned=)`, `allowed` on `VetoOut`).
- The lattice's second RMSNorm gain (counted in the ledger but not placed in the text) is applied to the lattice input. Running error statistics are seeded from the first valid observation.
- §5.3 gives the scar `encoder_version` both as a checkpoint hash and as depending only on the fixed key function. The hash comes from the fixed projection, so scars survive weight updates. Scar feature blocks are mean-centered and normalized, and latents narrower than 512 are zero-padded.
- An extra `v2_record_revisions` table makes A→B→A edits resolve correctly, because v1 de-duplicates identical content. If the newest record is corrupted, the responder abstains.
- Retrieval supplements v1's `retrieve_verified_memory`. Prohibitions are evaluated over all in-scope rules (up to 4096), not only those retrieved. Only SQLite work runs in the background thread, record encoding stays on the caller's thread, and the first lookup is synchronous so that rules apply from step 0.
- The reward loss includes a small auxiliary term (weight 0.1) supervising the fast-weight reward readout.
- Residency selection takes the stalest banks first and can displace hot banks, which keeps every bank covered within 5 windows.
- Unscaling and gradient clipping are done manually around `GradScaler`. Both `ep2` and `fsdp2` average core gradients manually instead of using DDP hooks. A new `offload.mode: none` keeps small models dense on device. The train CLI refuses to start without `--confirm-training`.
- All `VoxelEnvV2` tasks except `explore` use an open arena with one-cell moves, so that hazards and rule flips have unambiguous effects.
- The baseline uses RoPE and the same critic as v2. Its outcome predictors work in latent space with a quarter of `ens_hidden`, which brings it to 150.9M parameters (+4.6%, inside the ±5% budget).
- CUDA graphs are not implemented: `inference.cuda_graphs` is accepted by the config and otherwise ignored. Live consolidation needs a dense FP32 checkpoint.
- The resume, writeback and sleep tests stub out optimizer updates. The only real optimizer updates in the suite are two steps on a synthetic vector in `test_adam8bit_close_to_adamw`.

## Before training

- Validate on a real T4: run the CUDA-marked test, measure peak VRAM, host RAM and per-step latency, and compare the FP16 path with FP32.
- With the owner's go-ahead, do a short smoke-training run. The full training loops (`Trainer.fit`, `train_baseline`) have not been executed, and all hyperparameters are the spec's initial values.
- Compile and benchmark the optional Triton, CUDA and C++ kernels. The `ep2` and `fsdp2` distributed paths also remain untested.
- Check the spec's open risk that windowed residency during training differs from full routing at inference.
- Optionally add CUDA-graph capture. Live Minecraft use needs a separate client bridge that speaks the protocol in `qixi_v2/env/minecraft.py`.
- Provision about 19 GB of host RAM (the spec's estimate) or set `offload.master_store=mmap`.

## Accelerated headless training

`qixi_v2/train/fast.py` (with `fast_ops`, `fast_moe`, `fast_optim`, `fast_data`) is an opt-in path used by `kaggle/headless_train.py`. It fuses the ternary blocks, batches MoE banks, defers bank weight gradients and batches time-independent work over the sequence. The math and the checkpoint layout are unchanged. In P1 the scripted collector skips the unused model forward. `drive_sync.py` uploads checkpoints to Drive in the background. `fast_data.Pipeline` prepares the next batch on a background thread while the GPU trains, and the headless trainer probes batches 64 and 96, keeping a larger one only if throughput rises at least 15%.

`hostmem.py` limits host RAM in the headless trainer. Replay records share identical feedback tensors, the replay blob is written and read in chunks (still one pickle stream that older trainers can load), and bank shards are saved without a temporary copy. The trainer logs host RAM, shrinks the replay when memory runs low, and retries the fast path once in a lean mode after a SIGKILL before falling back.

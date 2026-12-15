# QIXI-HBI / QIXI-2B implementation handoff

**Repository:** `lion36508/Qixi-HBI`  
**Default branch:** `main`  
**Updated:** 2026-12-15

This document records the implemented software, the remaining engineering work, and the verification boundaries. It does not claim that a trained 2B checkpoint or accelerator deployment exists.

## Current implementation

QIXI-HBI remains the lightweight synthetic cognitive-architecture prototype. QIXI-2B is a separate PyTorch research assembly with an exact declared parameter budget of 2,000,000,000 parameters, checked on PyTorch's `meta` device by `python verify_2b.py`. The meta audit creates tensor metadata only; it does not allocate a trained model.

The QIXI-2B subsystem includes:

- Byte/3D-frame perception, an action-conditioned online/EMA world predictor, three-layer working/fast memory, a 24-stage 3D cortical thought core, and planner/affect modules.
- Ternary straight-through-estimator projections, 3D functional-zone masks, LIF surrogate activity and 666 shortcut links per voxel stage. The bulk residual refiner remains dense.
- External SQLite facts/rules with SHA-256 integrity digests and 3D coordinates; the optional NetworkX graph is a bounded cache, not the source of truth.
- Streaming-indexed JSONL Stage-1 data input; Stage-2 `SpatialLifeWorld` closed-loop reward training.
- FSDP2 TPU/CUDA wrapping, Distributed Checkpoint model/AdamW save and resume, versioned Stage-2 world-state sidecars, state export and 2-bit ternary pack/unpack.
- CPU component, data, memory, checkpoint, world-resume, sleep and packing tests.

## Semantic-memory consolidation

Stage-2 creates one file per worker:
`semantic_memory_rank_00.sqlite3`, `semantic_memory_rank_01.sqlite3`, and so on.

After every training worker has stopped, consolidate the stores with:

```bash
python merge_semantic_memory.py --output artifacts/qixi_2b/semantic_memory_merged.sqlite3 \
  artifacts/qixi_2b/stage2/semantic_memory_rank_00.sqlite3 \
  artifacts/qixi_2b/stage2/semantic_memory_rank_01.sqlite3
```

The merger opens sources read-only, verifies each row's canonical SHA-256 digest, deduplicates identical payloads, commits each source import atomically, and can be rerun safely. If a source contains a corrupt row, that source import is rolled back. Run only after workers stop writing. The consolidated SQLite file stays external to the neural state dict.

## Reproduction entrypoints

Install `requirements-2b.txt`, then run the metadata-only audit:

```bash
pip install -r requirements-2b.txt
python verify_2b.py
```

For training, supply a curated transition corpus and a provisioned supported multi-device host. The included sample JSONL is schema documentation only:

```bash
bash scripts/launch_tpu_stage1.sh --dataset datasets/qixi2b_transitions.jsonl --steps 1000 --sequence-length 8
bash scripts/launch_tpu_stage2.sh artifacts/qixi_2b/stage1 --steps 200
```

The launch flow expects an eight-chip Cloud TPU v5e-8 with TorchTPU and shared checkpoint storage, or a supported multi-GPU CUDA/FSDP2 environment. The repository cannot provision that hardware or create a quality training corpus by itself.

## Verification status

The last baseline `main` CI run before the follow-on semantic-memory changes was run `49467694579` on commit `840a20878cc3e3541a4eeaf292a4924a14fe9b36`, and it succeeded.

The semantic-memory consolidation change is now directly committed to `main` in these commits:

- `07653da64e6d1bf93802f0fa33fac00c19d62c68` — verified, idempotent SQLite merge method and digest index.
- `cf800fed83f27aa53034d95877e326fab6b92ed8` — rank-local merge CLI.
- `54efad6c27072d76866aebbffb46f6ced0feb491` — regression tests for deduplication, repeatability, corruption rollback and self-merge rejection.
- `6b6088b00b72ea77194d4084777fd953c8e2274d` — documented workflow.

CI run `49472350553` was triggered by the latest semantic-memory documentation commit. Its result must be checked before treating the new tests as passing.

## Remaining work and boundaries

The next hardware/data-dependent milestones are:

1. Acquire and validate a research-quality JSONL transition corpus with provenance, train/validation splits and documented licensing.
2. Run a provisioned multi-chip TPU or supported multi-GPU training job; record actual device/runtime versions, per-device HBM peaks, throughput, step time, loss curves and checkpoint recovery.
3. Evaluate the learned model on held-out tasks and compare against declared baselines. No convergence or task-quality claim exists yet.
4. Build and benchmark a custom sparse/ternary kernel if low-bit speed or energy savings are a goal. Current ternary STE uses dense PyTorch operators; no sparse hardware speedup is claimed.
5. Measure packed checkpoint load, inference latency and memory on a real target device before making mobile-deployment claims.
6. Decide whether a full per-weight diagonal Fisher method is worth its additional host-memory and compute cost; current sleep consolidation uses BF16 anchors and one Fisher scalar per tensor.
7. If multi-worker semantic memory is used in a future run, use the merger above after workers stop. The merger is a file-consolidation tool, not live concurrent SQLite federation.

The existing CI checks syntax, the meta parameter budget, the HBI simulation/benchmark and CPU tests. It does not allocate the full 2B parameter values, start TPU workers, measure accelerator HBM/throughput, train a model to convergence or validate mobile inference.

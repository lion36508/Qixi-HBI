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


## QIXI-2B assembly status

QIXI-2B is a separately budgeted architecture assembly with five declared
parameter groups summing to 1,999,922,562 (under a 2,000,000,000 budget ceiling; no padding tensors). Run python verify_2b.py after
installing requirements-2b.txt to audit the declared shapes and counts on the
PyTorch meta device.

A successful meta audit is not a materialized checkpoint, functional forward
benchmark, convergence result or trained model. No 2B training run, accelerator
smoke test, packed mobile inference test or downstream task evaluation is
claimed in this repository release.

The optional stage-1 script accepts a streaming-indexed JSONL transition corpus; synthetic sequence batches are blocked unless `--allow-synthetic-data` is explicitly supplied. The included sample file is synthetic schema documentation, not a research-quality training corpus. Real training requires a separately curated corpus, a provisioned multi-chip accelerator, validated FSDP2/TorchTPU configuration, checkpoint recovery, and measured memory/throughput experiments. The training memory budget in README.md is arithmetic plus an explicit activation-overhead assumption; it is not measured HBM usage.

The 2-bit packer stores four ternary symbols per byte, and unpack_lowbit.py
can reconstruct an approximate FP32/BF16 state dict. It is not entropy-coded
1.585-bit quantization and does not imply a 620 MB deployed runtime.


## 3D cortex, ternary math and external memory limitations

The thought-core budget contains a large dense residual refiner MLP in addition
to the 24 small 3D cortical stages. The lattice's local and long-range edges
are sparse, but the overall 1.15B thought-core parameter set is not 95% sparse.
Ternary STE quantization constrains forward weight values to per-tensor-scaled
{-s,0,+s}; the scale is retained to preserve initialization magnitude while
using an identity straight-through gradient. Ordinary dense PyTorch operators
are still used in training; no zero-multiply hardware speedup or measured
battery saving is claimed.

The optional SQLite semantic memory stores external records with SHA-256
checks and 3D coordinates. Stage 2 queries the database in host Python on each
world step and injects retrieved records through byte/frame inputs. Each worker
stores its own SQLite file; records are not automatically merged between
workers. Retrieval is not part of a compiled TPU graph. The store is decoupled
from the neural state dict and the in-memory NetworkX mirror is bounded.

The sleep helper uses CPU-offloaded BF16 anchors and one Fisher scalar per
parameter tensor. It is an approximate, memory-bounded EWC mechanism rather
than a full per-weight diagonal Fisher implementation.


## Compact PyTorch profiles

The configurable PyTorch family now also declares 15M and 50M parameter
profiles in model_profiles.yaml. Their latent widths and 3D cortical lattice
sizes are smaller than the 2B configuration. `python verify_profiles.py`
checks exact parameter counts and shapes on the PyTorch meta device. These are
separately parameterized research models, not quantized 2B checkpoints.

The profile audits allocate metadata only. They do not establish numerical
forward quality, accelerator fit, convergence, throughput, energy efficiency
or suitability for mobile deployment. Stage-2 checkpoints must be resumed with
the same profile used to create them.


## Accelerator notebook boundary

The Colab T4 notebook is configured for single-GPU Stage-2 training with the
15M/50M profiles only. The Kaggle notebook is configured for 2B Stage-2 FSDP2
training with eight TorchTPU devices on TPU v5e-8. Both require the user to
provide private-repository and optional Hugging Face secrets. Notebook JSON
and embedded Python cells are checked by CI, but neither notebook has been
executed against a live T4 or Kaggle TPU v5e-8 session. Hardware fit, FSDP2
collective compatibility, training stability, convergence and backup uploads
remain unverified until users run them on their allocated accelerators.

## Reusable inference adapter

`QixiAgentRuntime` wraps a loaded model for observation-to-action inference.
It performs host-side byte/frame encoding and optional SQLite retrieval,
applies verified episode/revision-scoped harmful-rule masks and keeps affect
state between calls. It returns a proposed action; the caller remains
responsible for environment execution and external safety. Tests use a stub
model and do not establish task performance or a trained model deployment.

The CPU CI suite includes a one-step forward/backward/AdamW/EMA smoke on the
15M profile using synthetic transitions. It checks finite loss and gradients
only; it does not demonstrate distributed training, convergence or task
quality. The runtime adapter persists/restores affect, rollout horizon and
temperature, while the action vocabulary is shared by training, planner and
inference code.

The seven numeric affect channels include bounded deterministic cross-channel
coupling for observed self-harm and prosocial partner-help outcomes. The values
are engineered computational state, not felt emotion or evidence of
consciousness. Stage-2 sidecars persist the last public event summary and affect
state, and the training loop applies each transition's event feedback once.

## Exported inference checkpoints

The inference loader accepts only a consolidated exported tensor state file,
not a distributed DCP directory. It uses PyTorch weights_only=True loading,
checks the recorded profile when available, and requires strict state key and
shape equality. A real trained full-state export is not currently included in
the repository; the loader's stub tests do not prove 2B checkpoint deployment.

The inference adapter serializes a whitelist of public observation fields only.
Unknown nested object/partner/event keys are omitted before byte-patch encoding,
and non-finite numeric observations are rejected. Current object-feature
whitelist is shape, brightness, color and mass class. The live action-policy
observation uses a fixed 32-byte typed 3D sensor record rather than truncating
a serialized JSON string; UTF-8 patches remain for secondary memory/language
inputs.


## Activation checkpointing

The profile-level `gradient_checkpointing` option applies to cortical voxel
stages and their paired residual-refiner stages only. It uses non-reentrant
PyTorch activation checkpointing during gradient-enabled training and is
disabled in evaluation/inference. It does not checkpoint JEPA, memory or
planner activations; no measured TPU HBM reduction is claimed.


## Environment-grounded EFE training

Stage-2 adds selected-action supervision for the planner decomposition:
observed harm/obstruction supervises risk logits, bounded transition reward
supervises preference, detached JEPA prediction surprise supervises ambiguity,
and successful inspection supervises epistemic value. This uses observed
synthetic-world outcomes; it is not evidence that EFE is calibrated on unseen
environments. Held-out reliability/calibration evaluation remains required.

## EFE evaluation harness

`evaluate_efe.py` loads a consolidated exported checkpoint and scores selected
policy actions plus paired one-step counterfactual branches for all eight
candidate actions from identical pre-action states. It reports risk and
epistemic Brier/ECE reliability diagnostics and preference MAE/RMSE. The
branches do not measure delayed or multi-step effects. The ambiguity head
uses JEPA surprise as a training target and is not calibrated by this
inference-only outcome evaluator. No trained checkpoint or evaluation result
is bundled in the repository.

The evaluator accepts an optional external SQLite database through `--memory-db`.
That file is separate from the neural exported checkpoint and is attached for
read/retrieval during evaluation; it is not merged into model weights.

## Event-grounded affect

The seven computational affect channels now respond to four bounded
environment-feedback classes: self-caused harm, prosocial help, successful
inspection/safe test and obstruction/out-of-range attempts. Success and
obstruction have limited cross-channel effects on stress, fear, anger, sadness
and benign-humor channels. The affect state remains computational and does not
represent felt emotion or a validated biological/OCC model.


## Grounded language port

The QIXI-2B inference adapter includes a lexical question-to-memory port over
the external SQLite semantic archive. FTS5 is used when supported, with a
bounded SQL LIKE fallback. Only SHA-256 verified records are returned;
unknown questions and corrupt records cause explicit abstention. This is
retrieval and serialization of stored experience, not free-form language
generation or evidence of general language understanding.


Structured world JSONL records are parsed by the Stage-1 dataset loader and
converted through the same fixed-width 3D world sensor as online Stage-2 and
inference. Legacy plain-text JSONL records retain UTF-8 byte encoding as a
compatibility path. A structured world observation requires at least eight
sensor patches; the loader rejects smaller budgets instead of silently
truncating observation fields.

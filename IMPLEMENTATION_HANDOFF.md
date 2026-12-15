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

The follow-on software work is directly committed to `main` (no additional PR was opened):

- `07653da64e6d1bf93802f0fa33fac00c19d62c68` — verified, idempotent SQLite merge method and digest index.
- `cf800fed83f27aa53034d95877e326fab6b92ed8` — rank-local merge CLI.
- `54efad6c27072d76866aebbffb46f6ced0feb491` — regression tests for deduplication, repeatability, corruption rollback and self-merge rejection.
- `6b6088b00b72ea77194d4084777fd953c8e2274d` — documented semantic-memory consolidation.
- `5e480153d1ad98715172d0e8625fb4047fa976da`, `b9c19e70710b26d939961bfc620c803ad4e67b55`, `de91014f042f4fcca0a70a770996e0fb6feaadc3`, `0fd3fe7a1b4ab9ad290595c880c0a5a23277c9ac`, `11f655e782747af7b29175e47e5477b4d785aa80` — strict JSONL validation, SHA-256 corpus report, regression tests and docs.
- `ea2d11e7c55a45dbda7f8f190c7c9e876f017e5a`, `065fa7851a18714a8a65f659e15e7b075629b6f7`, `e17b6e3778612591a5480d67a1c327b7634a0e5c`, `b82526198f0086e7e4799a0eee20fc11ce24867d` — block implicit synthetic optimizer runs and validate Stage-1 arguments before model allocation.

The semantic-memory and corpus-validation CI runs `49472350553` and `49472636528` completed successfully. The Stage-1 data-source guard is being checked by CI run `49472760922`; the latest pre-allocation argument-validation commit is checked by run `49472856226`. Verify those latest runs before declaring the current head fully green.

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


## Cognition wiring follow-up (2026-12-15)

The following follow-up changes were committed directly to `main`; no additional pull request was opened:

- `ea6e5941da5c16142b7ebcb44e85a066c653db1b` — adaptive 1–16 recurrent cortical-bank thought ticks with per-sample certainty halting.
- `43967cf3dfb751d9e1fbc1e15d895c04c5bee575` — persist working slots, FP32 fast state and write cursor in model checkpoints.
- `bc588f2382821d5d49ca961c2c0bd1c120e36239` — connect normalized JEPA prediction surprise to one-shot fast-memory writes and expose cognition diagnostics.
- `3897d7301e406aa8e13c2dec7b67d96035a817ec` — add learned latent EFE components, safety-masked action scores, seven named affect channels and deterministic OU-like decay with a harm-to-guilt/repair signal.
- `d9df459a415341e2e468c6593e45658faf16ecba` — configure thought-tick and planner/affect defaults in `2b.yaml`.
- `702af3008bb04db19c36dd2f0d0f446cc651c905` — extend the meta audit to report cortical lattice, 666 shortcut count, thought tick range and FP32 fast-state shapes.
- `62df583ecaf997ba3964e9dac8396dddb61a1ba2`, `b65166a09be0707adf68f49ea49f2e750b83c7ea`, `e74be95f0ba0166cd31ccc239785c3a7c4adcecb`, `b356399f29aeeab0047c725348a7e46c07e79ede`, `99fa8220830b231f2263c628f4dd47461c18972a` — tests for checkpointed memory buffers, adaptive thought ticks, EFE/affect behavior and EMA target updates.
- `c5835a008661ab8703231dfa108b7719ea341bb0` — refresh the blueprint audit.

These additions keep the declared trainable parameter budget at exactly 2,000,000,000; runtime memory tensors are buffers rather than added trainable parameters. The thought-tick loop is a recurrent sparse-bank feedback loop following the 24-stage cortical pass, not 1–16 extra full 24-stage passes. EFE components remain learned latent estimates, not calibrated risk or preference probabilities, and multi-step candidate-action world rollouts are still pending.

The new CI run must be checked against the latest `main` head before marking these changes green. This CI is CPU/meta validation only; it does not start TPU training or measure accelerator HBM.


- `1f4a408729949920a4e527f3697391d8a1c08f4d` — add parallel action-conditioned JEPA latent rollouts (1–5 steps).
- `e839476d23694bfaedb82c5d69a66a32a7423417`, `63b6c61029e058b2045c3fe416b5d799d7172d99` — evaluate terminal imagined states with EFE-style candidate scoring and expose optional root forward rollouts.
- `6081c36a555615b7b4217204fa692560555bd768`, `5cf75208a2886090dfdb0b9cc8ebe75111da112f`, `f88aee2b6d0c697bfd55eb97d7e1683bebf1b73e` — Stage-2 defaults to a three-step planner rollout with a configurable 1–5 horizon; config records the default.
- `f8bdc1489821bda4bad823a6d655a105a984133c`, `06f92567f530971ee0d330775e985e0542e26663` — test EFE scoring over candidate trajectories and JEPA rollout shapes.
- `6e6e76a2ab5a6d632fec3b57c4130f55a68cb6f7` — refresh blueprint audit for candidate-action rollouts.



- `4a0de6efb152d193d8c42a8a68f551dba651a08e` and `ae16600e4aae417f4e18debb6ffc8c40f5d3e5ec` — carry seven-channel affect through Stage-2 world steps, persist it in the JSON sidecar, restore it on resume, and cover current/legacy sidecar behavior with tests.

Stage-2 still uses an environment-specific loop rather than a reusable root-level `QixiNet2B.step()` API. Cross-channel affect coupling and EFE head calibration remain research/evaluation work.

## 2026-12-15 — Dynamic episodes and causal Sleep consolidation

- Added `src/qixi2b/episode_engine.py`: deterministic per-seed episode generation with changing object IDs, positions, object features, visible task goals and alternating hidden interaction laws. Hidden laws remain inside the world and are not emitted in observations.
- Stage 2 now cycles through independently generated episodes (`--episode-length 32`, `--episode-seed 1729` by default), persists episode identity/object metadata in world sidecars, and resumes episode numbering.
- SQLite now stores intervention observations in a separate durable table. Sleep consolidates only repeated, context-matched observations (minimum support 2 and confidence 0.8 by default) into external semantic rules.
- Rule records are digest-verified before retrieval. Harmful rules can mask only the matching action in their global or episode/object scope; rules from another episode are filtered out.
- Added tests for deterministic episode generation, sidecar round-trip, rule promotion/retrieval, insufficient/conflicting evidence, persistence, and action shielding.

This is an initial world-learning improvement, not completion of the full target. The generated environment is still a small synthetic 2D grid; repeated observed interventions are empirical evidence rather than formal causal identification. Stage 1 still accepts static JSONL transitions, the two source trees are not yet unified, 15M/50M model budgets are not implemented, and runtime-verified Colab/Kaggle training notebooks are still outstanding.


- Added a direct Stage-2 `--init-from-scratch` path so online world interaction can be the first training objective; no offline JSONL corpus is required for this path. Fresh scratch runs refuse non-empty output directories to avoid inheriting stale memories/checkpoints.
- Stage-1 static JSONL JEPA warm-up remains optional and separate. This does not yet deliver 15M/50M model profiles or runtime-verified Colab/Kaggle notebooks.

## Configurable model-size profiles (2026-12-15)

- Generalized the QIXI PyTorch assembly so latent width, cortex lattice/channel count, cortical stage count and sparse-bank count are configurable while preserving the existing 2B defaults.
- Added 15M and 50M parameter-budget profiles with exact declared module totals and a metadata-only audit. These are smaller parameterizations, not quantized versions of the 2B model.
- Stage-2 accepts `--profile 15m|50m|2b`; new scratch runs can select a compact profile without a Stage-1 corpus. Checkpoint resumes must use the same profile as the checkpoint.
- Meta checks verify counts and tensor shapes only. No TPU memory-fit, numerical convergence, speed or benchmark-quality claim follows from these profiles.

## Reusable inference runtime (2026-12-15)

- Added `QixiAgentRuntime` and exported it from `src.qixi2b`. The host adapter accepts public observation dictionaries, encodes byte/frame input, retrieves optional verified SQLite context, filters episode/revision-scoped rules, selects an action and carries seven-channel affect state.
- The runtime returns a decision plus diagnostics. It never calls the environment's `step()` and does not claim a trained checkpoint exists.
- The host can persist/recover affect with `get_state()` / `load_state()` and reset affect per episode with `reset_episode()`.
- Runtime tests use a small deterministic stub model to validate the API, memory shielding, allowlists and recurrent state; they do not validate trained task performance.
- Corrected the ternary STE to use per-tensor-scaled `{-s,0,+s}` forward values. The scale is retained so small initialized weights are not replaced by unit-magnitude matrices; the straight-through gradient remains identity. Added exact forward-level/gradient and finite residual-MLP tests.

## Synthetic transition corpus tooling (2026-12-15)

- Added `generate_qixi2b_transitions.py` to emit deterministic synthetic JSONL from the dynamic world, with public current/next observations, actions, six-float frames and visible outcomes.
- The generator does not serialize hidden interaction rules; it refuses accidental overwrite, writes atomically and reports SHA-256/action counts.
- Its output is explicitly synthetic wiring/pretraining data, not research-quality evidence or learned world knowledge. Validate it with `validate_qixi2b_dataset.py` before use.

## Runtime state and compact optimizer smoke (2026-12-15)

- `QixiAgentRuntime.load_state()` now restores affect, rollout horizon and temperature atomically after validating every field. Invalid settings leave the previous runtime state untouched.
- Added `src/qixi2b/actions.py` as the canonical action vocabulary/ID mapping shared by cortical planner, Stage-2 training and inference.
- Added a 15M CPU synthetic forward/backward/AdamW/EMA single-step test with finite loss, gradients, model parameters and fast-memory state checks. This remains a small-model wiring smoke test, not a distributed or convergence run.

- Centralized the eight action names/IDs in `src/qixi2b/actions.py`; the planner, runtime, Stage-2 loop, dataset loader and validator now use one ordering. Added an explicit cross-module order regression test.

## Bounded cross-channel computational affect (2026-12-15)

- Added a finite, bounded prosocial feedback signal alongside the existing harm signal.
- Self-harm appraisals couple stress, fear, anger, guilt/repair and sadness; partner-help appraisals increase coupled-bond and moderate stress/guilt. All seven channels remain bounded in [-1,1].
- Public observations now expose only a compact safe summary of the previous event (action/outcome flags, rule revision and risk), never the hidden rule. Stage-2 world sidecars persist this feedback summary for exact resume continuity.
- Standalone inference consumes the last public event once. Stage-2 training folds the new event into affect during the transition update; its next policy preview does not double-apply the same event.
- This is deterministic computational coupling, not felt emotion or a complete OCC appraisal model.

- Updated the two older notebooks to authenticate against the private repository through a Colab Secret or hidden Jupyter prompt, removing unauthenticated `!git clone` commands. The Zero-to-Build notebook is now an audit-only CPU/meta inspector and shows current launcher entrypoints. CI parses every notebook code cell as Python and checks for token leakage/stale commands.

## Activation checkpointing (2026-12-15)

- Wired non-reentrant activation checkpointing into each cortical voxel stage and each dense residual refiner stage.
- Checkpoint recomputation runs only when the model is training; evaluation/inference does not incur the extra recompute.
- The 15M CPU forward/backward/AdamW smoke uses this path. It checks finite gradients and updates, not activation-memory savings. No TPU or FSDP2 activation-memory measurement has been performed yet.

## Profile-aware exported inference loader (2026-12-15)

- Added load_exported_qixi_model() and load_qixi_agent_runtime() for rank-0 exported full-state tensor files.
- Loader uses torch.load(weights_only=True), strict state-dict key/shape matching and profile metadata validation. Profile-less legacy files are accepted only when the caller selects the correct architecture and strict loading succeeds.
- export_full_state.py now accepts --profile 15m|50m|2b, instantiates the matching architecture and records profile plus format version in the export payload.
- DCP directories remain a separate training-resume format and are rejected by the inference loader.
- Tests use a tiny stub module to cover exporter-wrapped/raw/wrapped states, profile mismatch, malformed payloads, shape mismatch, DCP rejection and runtime creation. CI does not load a real 2B checkpoint.
- Added an explicit gradient_checkpointing flag to all three model profile declarations, forwarded it through load_profile() and included it in meta audit reports.
- Updated the source-level blueprint's next-work list to reflect the shipped inference API and bounded harm/prosocial affect coupling.
- Hardened the shared public observation encoder with an explicit field whitelist, finite-number validation, bounded feature projection and safe last-event projection. Nested private/unknown fields are excluded before JSON byte-patch encoding; invalid non-finite observations fail before model execution.

- Wired profile-level `gradient_checkpointing` through the root model into the cortical core. Non-reentrant activation checkpointing recomputes each voxel/refiner pair during gradient-enabled training; evaluation bypasses it. JEPA, memory and planner activations remain outside this switch.
- Added forward/backward equivalence and finite-gradient tests for checkpointed and eager cortical passes.
- Made QixiAgentRuntime.step() reuse the sanitized public observation for byte encoding, SQLite retrieval, memory shielding and returned rule revision. Width/height are validated and preserved for frame normalization; optional null energy/trust values fall back to zero before downstream consumers.

## Environment-grounded EFE supervision (2026-12-15)

- Risk, ambiguity and epistemic heads now expose logits plus bounded sigmoid values; preference remains a scalar value estimate.
- Stage-2 trains only the selected action's heads from observed synthetic-world outcomes: harm/obstruction risk, clipped transition reward, detached JEPA surprise, and successful inspection.
- The 15M optimizer smoke includes the same EFE supervision helper; unit tests check each target, selected-action-only gradients and invalid-target rejection.
- This is grounded supervision, not held-out calibration. Reliability curves, held-out seeds/rules and predictive-quality evaluation are still required.

## EFE evaluation harness (2026-12-15)

- Added runtime return fields for preference, risk, ambiguity and epistemic-value vectors.
- Added `evaluate_efe.py` to load a consolidated exported checkpoint, run new dynamic synthetic episodes and report risk/epistemic Brier and ECE plus preference MAE/RMSE.
- The evaluator scores only actions chosen by the policy and documents selection bias. It cannot outcome-calibrate ambiguity without a JEPA surprise target and does not claim real-world calibration.
- The harness requires an exported checkpoint; it does not evaluate untrained random weights by default.

- The EFE evaluator can optionally attach an external semantic SQLite database with `--memory-db`; database contents remain separate from exported neural weights and are read through the same runtime retrieval path.

- Extended EFE evaluation with paired one-step counterfactual branches for every canonical action from the same copied pre-action state. The selected branch is checked against the actual live transition. This removes selected-action-only coverage for immediate synthetic outcomes, but does not model delayed consequences or multi-step action sequences.

## Event-grounded affect cross-coupling (2026-12-15)

- Added a shared event-to-appraisal projection used by Stage-2 training and standalone inference: harm, prosocial, success and obstruction.
- The seven-channel affect dynamics now couple success and obstruction to stress/fear/anger/sadness/benign-humor channels with bounded tanh updates; untouched channels preserve their previous values.
- The seven-channel shape and exact module parameter budgets are unchanged. These are deterministic computational appraisals, not felt emotions or a validated OCC implementation.


## 2026-12-15 — Episode-local fast-memory lifecycle

- Added an explicit transient-memory clear operation for FP32 fast weights, working slots and their cursor.
- Stage-2 now clears these buffers after each episode's SQLite Sleep consolidation and after loading any checkpoint, so a resumed run does not silently restore episode facts from a prior run.
- DCP saves a zeroed snapshot of the three transient buffers while leaving the live in-process buffers unchanged. Their state-dict keys remain present for checkpoint schema compatibility.
- Added regression coverage for clearing, snapshot isolation, FSDP-wrapped state keys and a one-rank DCP round-trip.
- Symbolic rule promotion remains based on repeated, context-matched observed interventions in SQLite; it is not a direct decoding of the FP32 fast-weight matrix and is not formal causal identification.


## 2026-12-15 — Confidence-gated cortical stage exit

- Added a normalized router-entropy halt check after each cortical voxel/refiner stage with a configurable minimum stage count (two in the 15M/50M/2B profiles).
- Inputs that reach the routing-certainty threshold can stop before the full cortical stack; uncertain inputs continue to the configured maximum.
- Distributed workers reduce the halt flag at each gate boundary, ensuring all FSDP ranks take the same number of sharded stage calls.
- Added stage-count/halt diagnostics to model outputs, runtime decisions and Stage-2 episode logs, plus easy/uncertain regression tests.
- The gate is an uncalibrated routing heuristic; no energy/latency savings are claimed without hardware measurements.


## 2026-12-15 — Persistent directed causal graph

- Added a durable SQLite causal_edges table with SHA-256 integrity digests, source/action nodes, outcome/effect nodes, context conditions, confidence and evidence support.
- Sleep now promotes each qualified repeated-intervention rule into a directed action-to-outcome edge. Edge writes are idempotent.
- Added a separately bounded optional NetworkX MultiDiGraph mirror; SQLite is the unbounded source of truth.
- Extended rank-local semantic-memory merge to verify, deduplicate and transactionally import causal edges as well as semantic records.
- Added tests for positive Sleep edge creation, persistence after reopen, and idempotent edge merging.


## 2026-12-15 — 3D height-field world and sensor grounding

- Extended SpatialLifeWorld with x/y/z positions for agent, object and partner; the default 2D constructor remains accepted and maps to z=0 for compatibility.
- DynamicEpisodeEngine now generates a deterministic, episode-specific terrain elevation map and places objects at the corresponding z elevation.
- Movement checks terrain step height, object contact and partner contact in 3D; inspection/test reach uses Euclidean 3D distance.
- Public observation validation and the six-float perception reference frame now include normalized z and nearest-object 3D distance.
- World-resume sidecars preserve terrain heights and all z coordinates. The legacy grid planner continues to consume the x/y projection.
- This is explicitly a 3D height-field simulator, not a fully volumetric rigid-body/force simulator; independent vertical movement and general multi-body dynamics remain open work.


## 2026-12-15 — Bounded Socratic action deliberation and exact ALU

- Added a host-side Proposer → Critic → Verifier for the QIXI-2B runtime, capped at three candidates.
- Deliberation only engages below the router-certainty threshold or above the critic-uncertainty threshold; high-certainty actions retain the normal fast path.
- The critic compares preference, expected free energy, risk, ambiguity and epistemic value. The verifier rejects zero-mass actions; verified SQLite rules and caller allowlists remain applied before deliberation.
- Added a bounded exact arithmetic utility using SymPy when installed and an exact Fraction fallback. It accepts only numeric AST expressions and rejects code execution, names, attributes, oversized inputs and large exponents.
- Added runtime integration and regression tests for low-certainty deliberation, high-certainty bypass, safety verification and exact arithmetic.


## 2026-12-15 — Compact single-GPU path and accelerator notebooks

- Allowed single-process CUDA training only when the assembled profile budget is exactly 15M or 50M parameters. The 2B profile remains blocked on one device and still requires multi-device FSDP2.
- Added regression tests for the compact CUDA allowance, the single-device 2B rejection and CPU training rejection.
- Added a Colab T4 notebook for 15M/50M online Stage-2 training with Drive-backed output and optional private Hugging Face backup.
- Added a Kaggle TPU v5e-8 notebook for eight-worker 2B FSDP2 training with TorchTPU device/API preflight and optional private Hugging Face backup, plus a Kaggle kernel metadata template.
- Added CI validation that parses notebook JSON and Python code cells. No live Colab T4 or Kaggle TPU session has been provisioned or executed from this repository task.


## 2026-12-15 — Verified grounded language port

- Added an indexed SQLite FTS5 search over the external semantic-record archive, with a bounded LIKE fallback for SQLite builds without FTS5.
- Added QixiAgentRuntime.answer_from_experience(question): it returns only records whose SHA-256 digest verifies and formats the stored fact/rule content without generative completion.
- Unknown queries, disconnected memory and matching records with failed integrity checks return explicit abstention.
- Added tests for a grounded stored answer, unknown-question abstention and corrupted-digest abstention.


## 2026-12-15 — Fixed-width structured 3D sensor input

- Replaced the live observation JSON-prefix byte encoding with an eight-patch, 32-byte typed world-sensor record.
- The record carries agent pose/energy, partner pose/trust, world dimensions/depth/step, goal/rule revision, nearest-object xyz/distance, shape/brightness/color/mass class and last-action/outcome/collision/risk signals.
- Added aligned six-float per-patch reference frames for agent, partner and object xyz plus relative 3D offsets.
- Added raw-byte patch packing for structured sensors; UTF-8 encoding remains available for secondary language and external-memory payloads.
- Made eight patches the minimum valid world sensor budget, preventing silent truncation of core observation fields.
- Added regression coverage for complete field preservation, xyz reference-frame alignment and episode/object identity independence.


## 2026-12-15 — Stage-1 world JSONL sensor unification

- JsonlTransitionDataset now detects wrapped public world observations in text/next_text and uses the same structured 3D sensor encoder as Stage-2 and inference.
- Legacy plain-text JSONL records retain their UTF-8 patch/frame fallback.
- The synthetic transition generator's fallback six-float frame now includes z and nearest-object 3D distance.
- Stage-1's default sequence length is eight patches, matching the complete world sensor; structured observations fail clearly when a smaller patch budget is explicitly requested.
- Added regression coverage for exact sensor parity between online encoding and JSONL loading, plus rejection of undersized world-sensor budgets.


## 2026-12-15 — Working-slot memory read-path completion

- Found that one-shot surprise writes updated working_slots but the memory forward path did not consume those slots.
- Added an explicit pooled working-slot context to ThreeLayerMemory.forward alongside the FP32 fast-state query, learned fast-weight network and permanent-query network.
- Added a regression test proving both fast_state and working_slots independently change the memory output.
- Sleep continues to clear fast_state, working_slots and write_cursor; DCP snapshots continue to serialize the three buffers as zeros.


## 2026-12-15 — Fast-memory write observability

- QixiNet2B exposes the exact count of per-sample FP32 fast-memory writes that pass the configured surprise threshold.
- Stage-2 episode JSONL logs record fast_memory_writes alongside the JEPA surprise score, making a measured one-shot write distinct from prediction surprise alone.


## 2026-12-15 — One canonical model-profile configuration

- Moved the top-level version into model_profiles.yaml and retained 15M/50M/2B architecture and parameter budgets there as the sole active source of truth.
- verify_2b.py now constructs QixiNet2B from load_profile("2b") kwargs, including cortical stage/gating, memory, white-matter and checkpointing settings, rather than using separate hard-coded constructor defaults.
- verify_2b.py defaults to model_profiles.yaml. The old 2b.yaml is a compatibility pointer and is followed automatically; explicit historical/custom legacy config mappings remain supported.
- Updated the legacy build-inspector notebook, README and blueprint audit to read the canonical 2B profile.


## 2026-12-15 — Single active QIXI package root

- Moved the trainable QIXI-2B model, Stage-1/Stage-2 dataset/runtime, JEPA, memory, planner/affect, reasoning/ALU and helper modules into the canonical src/qixi/ package.
- Removed the duplicate src/qixi2b/ source package and rewrote all Python/test/docs import paths to src.qixi.
- Moved the older portable ten-part HBI prototype to src/qixi_legacy/; the existing app and A–H compatibility benchmark import it explicitly.
- Kept one canonical 3D world implementation in src/spatial_world.py, re-exported by both active and legacy package paths.
- Added package-layout tests asserting src.qixi exports QixiNet2B/QixiAgentRuntime, src.qixi2b no longer exists, and the old demo is isolated.

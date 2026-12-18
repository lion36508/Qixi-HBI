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

## One-click Google Colab — single TPU master

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/lion36508/Qixi-HBI/blob/main/notebooks/QIXI_2B_Colab_TPU_Master.ipynb)

The master notebook mounts Drive and clones this public repository anonymously into
`MyDrive/QIXI_2B_Hub/repo`. When rerun, it first backs up local uncommitted changes
in a Git stash and preserves the previous checkout HEAD on a recovery branch,
then syncs to
the latest public `main`. Backup manifests are stored under
`MyDrive/QIXI_2B_Hub/repo_local_backups/`. It then verifies the ~2B
meta-architecture, builds a random Step-0 BF16 model bundle, and launches a
single-device TorchTPU (`torch_tpu`) runner with six rotating gradient windows.
No GitHub login, `GITHUB_TOKEN`, or Colab Secret is required. The notebook
installs the pinned TorchTPU backend; PyTorch/XLA is not required.

**Hardware caveat:** Cloud TPU v5e provides 16 GiB physical HBM per chip, but
the runtime reserves part of it. The notebook measures actual HBM usage and
does not guarantee a 10–13 GiB peak or that every Colab session will fit or
remain available. A Step-0 bundle is randomly initialized, not pretrained;
real training, compile stability and convergence require a live TPU run.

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

The portable HBI demo is orchestrated by src/qixi/brain.py. The shared world
implementation lives in src/spatial_world.py; src/qixi/world.py is a
backward-compatible re-export for the legacy simulator. The 3D lattice is in
src/qixi/cortical_cube_3d.py. The trainable QIXI-2B Stage-2 engine imports the
shared simulator directly and does not depend on the legacy HBI brain package.
The optional PyTorch backend uses Conv3d with straight-through ternary weights;
the default NumPy backend keeps the portable core free of a Torch installation.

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


## QIXI-2B — direct model assembly

The optional QIXI-2B package is a separate ~2B-parameter (1,999,922,562) PyTorch assembly.
It does not replace the lightweight QIXI-HBI simulator, and no pretrained
weights or trained checkpoint are included.

### Model budget (honest count, no padding)

Module budgets are ceilings (60M/240M/430M/1,150M/120M). Hidden widths are
floored to whole stages and there are no remainder/padding tensors, so the
real assembled count sits below the 2B ceiling:

| Module | Real parameters |
|---|---:|
| Byte / 3D-frame perception | 59,994,112 |
| Action-conditioned JEPA | 239,976,448 |
| Three-layer memory | 429,985,792 |
| 24-stage 3D cortical thought core | 1,149,977,672 |
| Planner / affect | 119,988,538 |
| **Total** | **1,999,922,562** |

Trainable: 1,919,935,874. Frozen EMA target: 79,986,688.

Install the optional assembly dependencies and verify on PyTorch's meta device:

~~~bash
pip install -r requirements-2b.txt
python verify_2b.py
~~~

The audit writes `artifacts/qixi_2b/meta_audit.json`, including a manifest of every parameter tensor and its shape/device. The meta audit creates parameter metadata and checks every module budget and
selected tensor shapes. It does not allocate the 2B parameter values, run a
forward pass, benchmark speed, or train the model.

### Validate a real training corpus

Before launching Stage 1, validate every JSONL record and save a reproducible
SHA-256/action-coverage report:

~~~bash
python validate_qixi2b_dataset.py datasets/qixi2b_transitions.jsonl \
  --max-patches 8 --output artifacts/qixi_2b/dataset_validation.json
~~~

The validator reports file bytes, digest, row count, text lengths and counts
for each of the eight action IDs. It checks schema and tensor encodability; it
does **not** certify research quality, licensing, label correctness, split
independence or suitability for a scientific claim. The two-row bundled sample
is only a format example.

### Compact QIXI model profiles

The configurable PyTorch assembly has three parameter-budget profiles. These are
different model sizes, not quantized versions of one another:

| Profile | Parameters | Latent width | 3D cortex | Cortical stages | Sparse banks |
|---|---:|---:|---|---:|---:|
| `15m` | 15,000,000 | 256 | 4×4×4 × 4 channels | 8 (confidence exit from 2) | 4 |
| `50m` | 50,000,000 | 512 | 4×8×8 × 2 channels | 12 (confidence exit from 2) | 4 |
| `2b` | 1,999,922,562 (2B budget) | 2048 | 8×8×8 × 4 channels | 24 (confidence exit from 2) | 8 |

Meta-only shape and within-budget parameter checks for the compact profiles:

~~~bash
python verify_profiles.py
~~~

Start a world-first Stage-2 run with a smaller profile on a provisioned
multi-device TPU/CUDA host. Use a new output folder for each run:

~~~bash
bash scripts/launch_tpu_stage2.sh --init-from-scratch --profile 15m \
  --steps 1000 --output artifacts/qixi_15m/run_01
~~~

Use `--profile 50m` to select the 50M model. The default remains `2b`.
Always resume a checkpoint with the same profile used to create it. The compact
profiles reduce parameter count; they do not imply measured TPU fit, inference
speed, convergence or task quality. CI audits their exact meta-device shapes
without allocating weights or running accelerator training.

### Colab TPU workflow

The single-chip Colab workflow is
`notebooks/QIXI_2B_Colab_TPU_Master.ipynb`. It uses the native TorchTPU
(`torch_tpu`) device API, not the eight-chip distributed launcher. The CPU hosts a
Minecraft-inspired 3D voxel world with gravity, friction, block interaction,
resources/hazards and an episodic partner; the TPU runs the BF16 QIXI model.
Each optimizer step runs a fixed batch of parallel voxel episodes
(`--batch-size`, default 8, constant for the run so XLA shapes stay static;
500 steps = 4,000 transitions). Six parameter windows rotate gradient
updates while factored Adafactor state is kept on CPU. At episode
boundaries the loop is Wake -> Idle -> Sleep: idle replays the
highest-surprise unresolved transitions with no external input (surprise is
re-measured and logged, not assumed to fall), then sleep consolidates
causal rules and Fisher anchors. A bounded SQLite writer persists facts and intervention
evidence off the optimizer thread, then drains before Sleep and checkpoints.
Checkpoints and a seed-reconstructable world sidecar are saved to the Drive hub,
alongside the external SQLite memory vault.

The Step-0 build and ~2B meta audit are separate from real training. The
runner reports runtime HBM limit/usage, TorchTPU compile samples (not exposed by stable public API), loss, prior
signals, active cortical spike fraction, digest-verified executable SQLite
rule count, causal graph-edge count and throughput.
During TorchTPU training, all 24 cortical stages and four recurrent thought ticks
use fixed-shape unrolls with differentiable sigmoid continuation masks. The
ordinary non-XLA inference path keeps adaptive early-exit; high-urgency
inference can bypass the cortex through the reflex head, still behind the
hard action shield. These runtime figures are not CI-verified; a single-chip
2B training run may still exceed the memory/time available in a particular
Colab session. The master notebook has not been executed on a live Colab TPU
by CI.

### Single-device Colab TPU TorchTPU runner

After creating the Step-0 bundle with `scripts/build_xla_step0.py`, launch
training on one TPU device with:

~~~bash
python train_stage2_xla.py --hub-dir /content/drive/MyDrive/QIXI_2B_Hub \
  --profile 2b --steps 500 --checkpoint-minutes 15 \
  --checkpoint-every-steps 100 --resume
~~~

This path keeps BF16 model weights resident on the TPU device and rotates
gradient updates among Sensory/JEPA, Memory/Priors, three cortical stage
windows, and Planner/Affect. It uses CPU-offloaded factored optimizer state;
it does not load or swap raw model weights from Drive per step. Use the
reported HBM `bytes_limit` and `bytes_used` as the source of truth for the
allocated runtime. Do not treat a planned memory estimate as a fit guarantee.

### Build and training entrypoints

~~~bash
# Install the CPU PyTorch wheel, YAML and NumPy needed by model assembly/packing.
pip install -r requirements-2b.txt

# Audit only; no parameter storage is allocated.
python train_stage1.py

# Preferred world-first path: start online learning directly from random weights.
# No static JSONL text corpus or Stage-1 checkpoint is required.
# Use a fresh/empty output directory for each independent random-weight run.
pip install torch_tpu
bash scripts/launch_tpu_stage2.sh --init-from-scratch --steps 1000 --episode-length 32 \
  --episode-seed 1729 --output artifacts/qixi_2b/world_first_run_01

# Optional alternative: Stage-1 JEPA warm-up from a curated transition corpus.
# The included 2-row sample is synthetic format data, not a training corpus.
bash scripts/launch_tpu_stage1.sh --profile 50m --dataset datasets/qixi2b_transitions.jsonl \
  --steps 1000 --sequence-length 8

# To continue a saved DCP training run, pass the existing checkpoint directory.
bash scripts/launch_tpu_stage2.sh artifacts/qixi_2b/stage1 --steps 100

# Export a full CPU-offloaded model state from the sharded DCP checkpoint.
torchrun --nproc_per_node=8 export_full_state.py --backend tpu \
  --checkpoint artifacts/qixi_2b/stage2 --output artifacts/qixi_2b/qixi2b-full-state.pt

# Pack the exported full state dict into 2-bit ternary symbols and measure error.
python pack_lowbit.py --checkpoint artifacts/qixi_2b/qixi2b-full-state.pt \
  --output qixi2b-ternary-2bit.pt --verify-roundtrip

# Reconstruct an approximate FP32 state dict (not the original full-precision weights).
python unpack_lowbit.py --input qixi2b-ternary-2bit.pt \
  --output qixi2b-dequantized-state.pt --dtype fp32
~~~

Stage 1 and stage 2 save sharded weights with PyTorch Distributed Checkpoint (DCP); `export_full_state.py` gathers a CPU-offloaded full state on rank 0 for the current packer. The `train_stage1.py` command without `--train` is an audit-only dry run. Stage 1 remains an optional curated-JSONL JEPA warm-up, not the required entrypoint for online learning. Both Stage 1 and Stage 2 support the `15m`, `50m` and `2b` profiles; their checkpoint output folders default to profile-specific `artifacts/qixi_<profile>/stageN` paths. Stage 2 now supports `--init-from-scratch`: it allocates random model weights and immediately learns from live generated world transitions, without a static JSONL corpus or Stage-1 checkpoint. A scratch run requires an empty `--output` directory to prevent accidental reuse of an old SQLite archive, sidecar or checkpoint; choose a new output path for each independent experiment. Alternatively, pass `--checkpoint PATH` to resume from a DCP checkpoint and restore its matching versioned world-state/reward-baseline JSON sidecar. Stage 2 `--steps` is the number of additional world steps. Keep the DCP checkpoint and its step-matched sidecar together; older sidecars are retained as earlier recovery points. The streaming-indexed Stage-1 dataset format and a tiny synthetic example are documented under datasets/. The launch scripts call the public torch.tpu.distributed.set_tpu_launch_env() API before invoking torchrun with one process per TPU chip. Real TPU training requires a provisioned eight-chip TPU slice, TorchTPU, a compatible distributed runtime, and shared checkpoint storage. The CUDA path uses NCCL/FSDP2 and also requires one process per GPU. The repository CI verifies meta assembly and CPU component tests only; it does not allocate 2B weights or run TPU training.

For new Cloud TPU work, the current PyTorch documentation recommends the
PyTorch-native TorchTPU backend (torch_tpu); PyTorch/XLA remains a legacy
compatibility path. A multi-chip v5e-8 contains eight separate 16 GiB HBM
devices, not one addressable 128 GiB memory pool, and some physical memory is
reserved by the runtime. Check the active runtime's usable HBM before launch.

### Memory and packed-size accounting

The current meta audit's FSDP2 storage estimate (decimal GB, summed across shards) is:
- FP32 parameter shards, including the frozen EMA target: 8.00 GB.
- FP32 Adam moments for 1.920B trainable parameters: 15.36 GB.
- FP32 gradient buffers for trainable parameters: 7.68 GB.
- **Persistent subtotal: 31.04 GB**, before activations, temporary all-gathers,
  communication, compiler workspaces and allocator overhead.

FSDP2 gathers BF16 parameters for compute while retaining FP32 shards for
optimizer updates. The earlier 35–50 GB activation allowance is an unverified
planning assumption, not a measurement for this architecture. Therefore
roughly 66–81 GB aggregate is only a budgeting scenario, not a fit guarantee.
Physical HBM on an eight-chip v5e-8 is distributed across eight devices; each
chip has 16 GiB before runtime reservations, not one shared 128 GiB memory pool.

Two-bit symbol packing uses 500 MB of raw payload for 2B ternary values,
before scales and container metadata. The theoretical entropy floor for a
perfectly balanced three-symbol alphabet is about 396.24 MB. The supplied
packer implements simple 2-bit packing, not entropy coding; it does not claim
a 620 MB measured mobile runtime or prove that the resulting model can run on
a phone.

See model_profiles.yaml, MODEL_CARD.md and REFERENCES.md for the canonical
model configuration, limitations and current TPU/PyTorch documentation.
The deprecated 2b.yaml file is retained as a pointer for older scripts.


### Reusable inference API

After loading a checkpoint into a `QixiNet2B` model, applications can use
`QixiAgentRuntime` to encode a public world observation, retrieve optional
verified SQLite memories, apply episode/revision-scoped harmful-rule masks,
carry seven-channel affect between calls and select an action:

~~~python
from src.qixi2b import QixiAgentRuntime

# model = QixiNet2B(...); load your trained checkpoint before creating the runtime.
agent = QixiAgentRuntime(
    model,
    rollout_horizon=3,
    deterministic=True,
)
decision = agent.step(world.observe())
print(decision["action"], decision["action_probabilities"])
~~~

`step()` returns a suggested action and diagnostics; it does not execute
`world.step()` or mutate the environment. Call `agent.reset_episode()` to
clear recurrent affect at an episode boundary. `agent.get_state()` and
`agent.load_state()` let the host application persist/recover affect state.
Stage-2 training uses the same observation encoder, verified memory retriever
and fail-closed action shield as this runtime. The model must contain trained
or otherwise intentionally initialized weights; a meta-device audit is not a
usable runtime checkpoint.

### External 3D semantic memory and honest prototype limits

QIXI-2B has a separate SQLite semantic store in src/qixi2b/permanent_memory.py.
It stores lossless JSON fact/rule records, SHA-256 integrity digests and
coordinates (mx,my,mz) for stakes, certainty and domain. Sleep also writes
verified directed action-to-outcome edges to the persistent SQLite
causal_edges table, including the supporting conditions, confidence and
evidence count. When NetworkX is installed, a separate bounded MultiDiGraph
mirrors the most recent causal edges; SQLite remains the lossless source of
truth for both records and edges. QixiNet2B exposes connect_permanent_memory, write_permanent_fact,
write_permanent_rule, retrieve_permanent_memory and encode_permanent_context.
Stage 2 queries the top local records before each action, removes episode/object
identifiers and record subjects from the neural-memory payload, then converts
the remaining semantic content into byte patches and reference frames. IDs stay
on the host for SQLite lookup and action shielding; they are not learner tokens.
Each worker has a separate SQLite file to avoid
concurrent local-file writes. The database is not included in the neural state_dict. FP32 fast weights,
working slots and their cursor are episode-local runtime memory: Sleep clears
them at each episode boundary. DCP checkpoints retain the buffer schema for
backwards compatibility but write zeros for these three fields; resuming a run
starts with empty transient memory rather than restoring episode facts. The
checkpoint writer zeroes a snapshot, not the live buffers, so an uninterrupted
episode can still use its fast memory until Sleep.

After all Stage-2 workers have stopped, merge their rank-local semantic stores
into one lossless SQLite database (the command verifies every source digest,
deduplicates identical payloads, and is safe to rerun):

~~~bash
python merge_semantic_memory.py --output artifacts/qixi_2b/semantic_memory_merged.sqlite3 \
  artifacts/qixi_2b/stage2/semantic_memory_rank_00.sqlite3 \
  artifacts/qixi_2b/stage2/semantic_memory_rank_01.sqlite3
~~~

The inputs are opened read-only. Each source is merged in one destination
transaction; semantic-record and causal-edge digests are both verified, and a
corrupt row aborts that source import without leaving a partial copy. Run this after workers exit so no source database is being
written during consolidation. Re-running the command skips records already
copied by their verified payload digest. The merged file remains external to
the neural state dict.

This is a research assembly, not an optimized neuromorphic implementation:
- The 1.15B thought-core budget includes about 1.116B parameters in a dense
  residual refiner MLP. The 24 cortical stages also have a small local 3D
  Conv3d/cross-mask path and 666 white-matter shortcuts per stage; most
  thought-core parameters are not sparse spatial edges.
- ternary_ste gives ternary forward weight values, but training still calls
  dense PyTorch linear/Conv3d operators. There is no custom zero-multiply
  kernel or measured sparse hardware speedup yet.
- The packer stores four ternary symbols per byte (2 bits/symbol). The claimed
  1.585-bit entropy floor is only a theoretical information bound; no
  entropy-coded runtime has been built. unpack_lowbit.py reconstructs an
  approximate dequantized FP32/BF16 state dict from this 2-bit archive.
- The external SQLite store is separate from the weights. Stage 2 performs the
  database query in host Python before the forward pass and passes the retrieved
  byte/frame context into the model. The SQLite query itself is not part of a
  compiled TPU graph.
- Episode-local FP32 fast weights and working slots are cleared after Sleep and
  serialized as zero-valued recovery buffers, not preserved as long-term facts.
- FisherConsolidator uses CPU BF16 anchors and a per-tensor Fisher scalar.
  This is a memory-bounded EWC approximation, not a full diagonal Fisher matrix.
  It is wired into the XLA trainer: Fisher is observed every wake step and
  the EWC penalty applies during idle replay (`--fisher-strength`, default
  1000, uncalibrated until a live run logs `fisher_penalty`). Anchors cost
  ~3.8 GB CPU RAM at 2B and reset on resume (not checkpointed).
- External memory interface: 8 retrieved records, one slot each, 128 content
  bytes per record (1,024 bytes total; previously all records shared one
  32-byte serialized prefix). Slots are pooled with a fixed positional
  modulation before the perception context MLP, so context compute stays at
  8 tokens; order information is preserved only linearly, not by attention.
  Encoding is static-shape (empty slots are zero) regardless of how many
  records were retrieved.


### Explicit 3D functional-zone wiring

Each cortical voxel stage carries non-trainable boolean masks for the sensory
face (Z=0..1), reasoning core (X=2..5, Z=2..5), planner/affect side lobes
(X=0..1 and X=6..7), and memory interface face (Z=6..7). The masks overlap
where the blueprint's side lobes and memory face intersect. Retrieved SQLite
context is injected through the memory-face mask on the first cortical stage;
it is not flattened into the ordinary latent working-state pathway.


TorchTPU launch note: the repository wrapper at scripts/torchrun_tpu.py calls
torch.tpu.distributed.set_tpu_launch_env() before delegating to
torch.distributed.run. Plain torchrun alone does not configure TPU slice
topology/worker environment. See the current PyTorch TorchTPU and Hugging Face
TPU launch documentation linked in REFERENCES.md.


### Ternary operator numerical note

The PyTorch STE quantizer uses ternary symbols multiplied by each tensor's
mean-absolute scale (`{-s,0,+s})), rather than replacing every quantized
non-zero weight with unit magnitude. This preserves initialization scale while
retaining an identity straight-through gradient. Operations remain dense
PyTorch kernels; this is not a sparse-kernel or speedup claim.


### Synthetic corpus generator

For a deterministic Stage-1 wiring experiment, generate a small synthetic
transition file and validate its SHA-256/schema report:

~~~bash
python generate_qixi2b_transitions.py --episodes 100 --episode-length 32 \
  --seed 1729 --output datasets/qixi2b_transitions.synthetic.jsonl
python validate_qixi2b_dataset.py datasets/qixi2b_transitions.synthetic.jsonl
~~~

This output is synthetic-only. It is not a research-quality corpus, and the
generator does not expose the world's hidden interaction rule to the model.


A CPU-only 15M profile smoke test also exercises one synthetic
forward/backward/AdamW/EMA update. This checks basic numerical wiring only; it
does not establish distributed training stability, convergence, or model
quality.


### Canonical action IDs

The eight sensorimotor action names and their integer IDs are defined once in
`src/qixi2b/actions.py`. The planner, Stage-2 policy loop, inference runtime,
JSONL training loader and corpus validator all import that mapping so action
indices do not silently drift between training and deployment.


### Environment-grounded EFE supervision

Stage 2 now trains the selected action's EFE components against observed
transition labels: bounded risk probability from harm/obstruction, preference
from clipped transition reward, ambiguity from detached JEPA surprise, and
epistemic value from successful inspection. The unselected action heads are
not given fabricated outcome labels. These are synthetic-world training
targets; held-out calibration, reliability curves and generalization across
unseen rules remain outstanding.

### Cross-channel computational affect

The seven numeric affect channels use bounded, deterministic feedback coupling:
observed self-harm raises stress/fear/anger/guilt/sadness; a partner-help
outcome raises the bond channel and moderates stress/guilt. Public world
observations carry a small last-event feedback summary, and world sidecars
preserve it across resume. Stage-2 folds the just-observed outcome into affect
once during its training update; the next policy preview does not apply that
same event again. These are engineered state variables, not felt emotions or
a complete OCC implementation.


### Private repository notebook access

QIXI-HBI is public. The current Colab master notebook clones it anonymously over HTTPS and needs no GitHub token or Colab Secret.


### Activation checkpointing

The QIXI-2B cortical core can recompute each voxel stage and dense residual
refiner stage during backward with PyTorch non-reentrant activation
checkpointing. It is enabled by default while the model is in training mode
and disabled automatically in evaluation/inference mode. The 15M CPU
forward/backward/AdamW smoke exercises this path. Activation-memory savings
have not yet been measured on a TPU or multi-GPU run, and distributed
FSDP2/TorchTPU compatibility still requires a provisioned hardware smoke test.


### Load an exported full-state checkpoint

After a DCP training run, export the consolidated state with the **same
profile** used for training. Launch export on the same provisioned distributed
TPU or multi-GPU host:

~~~bash
python scripts/torchrun_tpu.py --nproc_per_node=8 export_full_state.py \\
  --backend tpu --profile 15m --checkpoint artifacts/qixi_15m/stage2
~~~

Applications can then load the exported tensor-only file:

~~~python
from src.qixi2b import load_qixi_agent_runtime

agent = load_qixi_agent_runtime(
    "artifacts/qixi_15m/qixi15m-full-state.pt",
    profile="15m",
    device="cpu",
    rollout_horizon=3,
)
decision = agent.step(world.observe())
print(decision["action"])
~~~

The loader uses torch.load(weights_only=True), verifies the export profile
when present, and strictly validates tensor keys and shapes. It accepts the
rank-0 exported .pt file, not a distributed DCP directory. Inference requires
a real exported checkpoint; the repository does not include trained weights.


The three YAML model profiles explicitly set gradient checkpointing on. The
profile loader forwards the setting into the cortical core, and profile audits
report it alongside tensor shapes. Checkpointing recomputes the voxel and
refiner stages only during training; no hardware memory-saving measurement is
claimed.


### Held-out EFE evaluation

After training and exporting a profile checkpoint, evaluate selected-policy
predictions and all eight one-step candidate actions on new synthetic episodes:

~~~bash
python evaluate_efe.py --checkpoint artifacts/qixi_15m/qixi15m-full-state.pt \
  --profile 15m --episodes 32 --episode-length 32 --seed 90001 \
  --memory-db artifacts/qixi_15m/semantic-memory.sqlite \
  --output artifacts/efe_evaluation_heldout.json
~~~

An optional `--memory-db` attaches an external SQLite semantic-memory file.
The report includes selected-policy metrics and paired one-step counterfactual
branches for all eight actions from identical pre-action states: risk/epistemic
Brier score and ECE plus preference MAE/RMSE. Use episode seeds disjoint from
training. The branches do not model delayed or multi-step effects and do not
establish real-world calibration. The ambiguity head is trained against JEPA surprise and cannot
be outcome-calibrated by this inference-only evaluator.

### Public observation input boundary

The inference and Stage-2 encoder use a strict public-observation projection.
Only position, nearby object ID/position/distance, the three currently
observable object features (shape, brightness, color), energy/trust, episode
goal/ID, rule revision and a small safe last-event summary are serialized.
Arbitrary nested keys such as hidden rules, private partner state or unknown
feature fields are dropped. Non-finite numeric input, invalid world dimensions
and invalid rule revisions are rejected before model inference.


### Activation checkpointing scope

Each profile's `gradient_checkpointing` setting is wired into the cortical
voxel/refiner stages. In gradient-enabled training, each paired cortical
voxel and residual-refiner stage is recomputed during backward to trade compute
for lower saved-activation memory. Evaluation and inference bypass it. JEPA,
memory and planner activations are not covered by this flag; accelerator peak
memory still needs to be measured.


The runtime builds one sanitized public-observation view and reuses it for byte
encoding, semantic-memory retrieval and the harmful-rule action shield. World
dimensions are retained for frame normalization; unknown/private nested
fields do not enter retrieval or policy filtering.


### Event-grounded affect feedback

The seven-channel affect state receives bounded cross-channel feedback from
four visible event classes: self-caused harm, prosocial help, successful
inspection/safe test, and obstruction/out-of-range attempts. Success reduces
stress/fear/anger/sadness and lifts the benign-humor channel; obstruction raises
stress/fear/anger/sadness. The existing seven-channel tensor and parameter
budget are unchanged. These are computational appraisal signals, not evidence
of felt emotion or a validated OCC model.


### Confidence-gated cortical early exit

The cortical core evaluates a normalized router-entropy gate after each 3D
stage, with a minimum of two stages for all declared profiles. An input whose
routing certainty reaches the configured threshold can stop before the
remaining stages; uncertain inputs continue through the configured 8, 12 or 24
stages. The recurrent thought-tick loop (1–16) remains a separate second
halting layer. During distributed FSDP training, all workers synchronize each
halt decision so every rank executes the same number of sharded stage calls.
The gate is an uncalibrated routing heuristic, not calibrated epistemic
certainty; measured energy, latency or FLOP savings still require hardware
benchmarks.


### World-first 3D height-field experience loop

The online Stage-2 episode engine now creates a reproducible 3D height-field
world. Agent, partner and object observations carry x/y/z coordinates; objects
are positioned at their local terrain elevation plus a small physical height.
Four planar movement actions traverse that surface, while terrain steps,
object contact and partner contact are checked with 3D coordinates and
Euclidean distance. Inspection and testing range use 3D distance as well.
Every generated episode receives a different seeded elevation map, and the
world-resume sidecar preserves its terrain and z coordinates exactly.

This is a 3D height-field/terrain simulator, not a fully volumetric 3D rigid-body
engine: the current action vocabulary does not yet provide independent vertical
movement, continuous forces, rotation or general multi-body dynamics. The
perception path receives normalized z and nearest-object 3D distance in its
six-float reference frame; raw observations retain the complete public
coordinates.


### Bounded Proposer → Critic → Verifier and exact ALU

QIXI-2B inference keeps the neural action policy as the default. When router
certainty is below 0.55 or critic uncertainty exceeds 0.45, a host-side bounded
deliberator proposes at most three actions already present in the eight-action
vocabulary. Its critic compares model preference, expected free energy, risk,
ambiguity and epistemic value; the verifier only accepts actions whose
post-shield probability remains positive. The verified-memory shield and
caller allowlist are applied first and cannot be bypassed by deliberation.
High-certainty actions skip the extra loop.

The runtime also exposes `exact_calculation(expression)`. It evaluates a
bounded numeric AST exactly with SymPy when installed, with a Fraction fallback
for portable installations. Identifiers, function calls, attribute access,
oversized expressions and unbounded exponents are rejected. This is a host-side
arithmetic utility, not an unconstrained code-execution tool.


## Accelerator notebooks

The repository includes two hardware-specific launch notebooks:

- `notebooks/QIXI_Colab_T4_15M_50M.ipynb` — single NVIDIA T4 training for the compact 15M or 50M profile. It writes DCP checkpoints, world sidecars, SQLite memory and episode logs directly to mounted Google Drive, with optional private Hugging Face upload.
- `notebooks/kaggle/QIXI_Kaggle_TPUv5e8_2B.ipynb` — eight-worker 2B Stage-2 FSDP2 training on Kaggle TPU v5e-8. It checks the TorchTPU public launch API and all eight devices before starting, and supports optional private Hugging Face backup. `notebooks/kaggle/kernel-metadata.json` is a Kaggle CLI metadata template; replace the placeholder Kaggle username before pushing.

Both notebooks require a private-repository read-only `GITHUB_TOKEN` secret. The Colab notebook uses `HF_TOKEN` optionally; the Kaggle notebook uses Kaggle Secrets for both tokens. The notebook JSON and embedded Python cells are checked by CI. CI does not provision or run a live T4 or TPU v5e-8 session, so accelerator fit, training stability, convergence and checkpoint-upload behavior still require validation in the user's allocated hardware session.


### Grounded language / question port

A loaded QixiAgentRuntime exposes answer_from_experience(question). It
searches the external SQLite semantic archive through FTS5 (with a bounded
LIKE fallback when FTS5 is not available), verifies each matching record's
SHA-256 digest, and returns only the stored fact/rule content. It is not a
text-generating LLM and does not invent explanations. When the database is
disconnected, no record matches, or matching records fail integrity checks,
the method abstains explicitly.


### Shared simulator boundary

The legacy QIXI-HBI demonstrator and the trainable QIXI-2B pipeline now share
one canonical simulator module at `src/spatial_world.py`. The older
`src/qixi.world` path remains as a compatibility import, while the QIXI-2B
episode generator and Stage-2 trainer import the canonical module directly.
This removes a package-level dependency from the new training path without
breaking the existing app, benchmark and older simulator API.


### Structured world-sensor input (no JSON-prefix truncation)

The live world/inference path uses a fixed 32-byte typed sensor record packed
into eight four-byte patches. Its fields cover agent x/y/z and energy, partner
x/y/z and trust, world dimensions/depth/step, visible goal and rule revision,
nearest-object x/y/z and 3D range, inspectable shape/brightness/color/mass,
and previous action/outcome/collision/risk signals. Eight six-float reference
frames align with the same patch groups and carry agent, partner and object
coordinates plus relative 3D offsets. Host episode/object IDs and private
simulator fields have no slot in this record. Extra patches are zero-reserved
for later sensor modalities. UTF-8 encoding remains available for the secondary
grounded language and external-memory interfaces.


### Stage-1 dataset uses the same world sensor

When a JSONL text or next_text field wraps a public observation as
{"observation": ...}, JsonlTransitionDataset parses that object and routes it
through the same fixed 3D world-sensor encoder used by Stage-2 and inference.
It does not train on the first bytes of a long JSON string. Plain-text JSONL
records remain supported as a legacy compatibility format. The default
Stage-1 sequence length is eight patches, matching the complete world sensor.


The three-layer memory now has an actual read path for all episode-local
working state: the FP32 fast-weight matrix is queried by the current latent,
and the bounded working-slot ring is pooled into a working-context vector
that is read alongside the learned fast/permanent query networks. Both
episode-local buffers are cleared at Sleep and written as zeros in DCP
checkpoint snapshots.


Stage-2 episode logs include both the normalized JEPA surprise score and
fast_memory_writes, the exact number of samples whose surprise crossed the
one-shot write threshold on that training forward. This distinguishes high
prediction error from a write that actually occurred.


### One canonical QIXI engine package

The trainable non-Transformer model, world-first Stage-1/Stage-2 pipeline,
inference runtime, memory, JEPA, cortical stages, reasoning, ALU and profile
loader now live under one package root: src/qixi/. The former duplicate
src/qixi2b/ package has been removed. The portable pre-2B demonstration
remains isolated under src/qixi_legacy/ only for the existing HBI demo and
A–H compatibility benchmark. Both use the same canonical world implementation
in src/spatial_world.py; src/qixi/world.py is the active package import,
and the legacy package has its own compatibility re-export.

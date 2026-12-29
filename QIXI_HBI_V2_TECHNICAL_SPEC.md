# QIXI-HBI v2 Technical Specification

| Field | Value |
|---|---|
| Status | Design specification for Phase 3 implementation |
| Date | 2026-12-29 |
| Audited base | `main` at `eeffe981682697b90969be94fdbeafe97aed3bf3` |
| Target config | `configs/t4_2b_sparse.yaml` |
| Package | `qixi_v2/` (new; v1 under `src/qixi/` stays untouched) |

## 0. Scope and locked decisions

- **Scale.** v2 goes straight to about 2B total parameters. The reference design has **1,965,404,687 trainable parameters**, of which **144,187,919** are active per environment step for one agent. There is no separate small proof model. Tiny shapes appear only as unit-test fixtures (§11.5).
- **Sparsity.** Capacity lives in MoE-style cortical banks: `L=4` layers, `E=64` banks per layer, `k=2` banks active per layer per step.
- **Hardware.** One 16 GB T4 (Turing, SM 7.5) plus host CPU. No TPU. Bank master weights and 8-bit optimizer state are owned by the host; cold banks stay off the GPU during training. Kaggle 2×T4 is an optional faster path (§9.6).
- **Precision.** The T4 has no native BF16. Compute uses FP16 autocast with dynamic loss scaling. Affect, safety, self-model and all master weights are FP32.
- **Claims.** "Distress", "relief", "guilt", "dopamine", "self-model" and similar names label internal control variables. This document makes **no claim of consciousness, qualia or felt emotion**. Every named mechanism has a tensor definition, a causal path to an output, and an ablation or unit test.
- **Evidence level.** Parameter counts are computed from the layer list in §8.1. All memory allowances, latencies, energy figures and hyperparameters are **design estimates or initial values**. Nothing in v2 has been implemented, trained or measured. No training or smoke run was performed to write this document.

### 0.1 Notation

| Symbol | Meaning | Reference value |
|---|---|---|
| $B$ | batch of independent agents/sequences | 16 train, 1 live |
| $T$ | environment steps per training sequence | 16 |
| $(D,H,W)$ | cortical lattice grid | $(4,8,8)$ = 256 voxels |
| $C$ | channels per voxel | 32 |
| $N$ | number of cortical regions, each a $2\times4\times4$ block (32 voxels × 32 = 1024 values) | 8 |
| $d$ | token width | 1024 |
| $d_z$ | world-model width | 512 |
| $d_s$ | self-model width | 256 |
| $M$ | candidate modules competing for the workspace | 8 |
| $K$ | workspace slots (top-K winners) | 4 |
| $A$ | discrete actions, same IDs as $src/qixi/actions.py$ | 8 |
| $L$ | MoE layers in the recurrent thought block | 4 |
| $E$ | routed banks per layer | 64 |
| $k$ | banks active per layer per sample | 2 |
| $h_b$ | hidden width of one bank | 3584 |
| $n$ | thought tick index within one environment step | $1\le n\le 6$ |
| $H_p$ | planning depth (imagined steps) | $1\le H_p\le 6$ |
| $J$ | number of retrieved memory records (variable) | $0\le J\le 32$ |

$\sigma$ is the logistic sigmoid, $\mathrm{sg}$ is stop-gradient, $[\cdot;\cdot]$ is concatenation, and $\mathrm{clamp}(x,a,b)$ bounds $x$ to $[a,b]$. Shapes omit `T` unless stated; in training each of `T` steps is processed in order and losses reduce over `(B,T)`.

## 1. Audit of v1

The `2b` profile in `model_profiles.yaml` (reached through the compatibility pointer `2b.yaml`) builds `QixiNet2B` (`src/qixi/brain.py`) with 1,999,922,562 parameters on the meta device (`verify_2b.py`). No trained 2B checkpoint, completed accelerator run, or measured latency/energy result exists in the repository; `QIXI2B_BLUEPRINT_AUDIT.md` and `IMPLEMENTATION_HANDOFF.md` say the same.

### 1.1 Findings

| # | Finding | Evidence | v2 response |
|---|---|---|---|
| F1 | **A dense MLP dominates.** `CorticalThoughtCore.refiner` is a `BudgetedMLP` of 24 stages, hidden 11,356: $2\cdot2048\cdot24\cdot11356=1{,}116{,}340{,}224$ of 1,149,977,672 core parameters (97%). Every other organ is also mostly `BudgetedMLP` filler. | `thought_core.py:259`, `ops_3d_lowbit.py:268` | Drop budget-filling MLPs; move capacity into routed banks (§8). |
| F2 | **The 3D lattice is negligible.** Per stage $4\cdot4\cdot7+666\cdot4=2{,}776$ parameters, 66,624 over 24 stages. Voltage starts at zero in every forward and recurs only across the token axis (`for tick in range(steps)`), so it carries no state between environment steps. | `thought_core.py:96-187` | Wider lattice with persistent voltage and membrane across steps (§2.3). |
| F3 | **"Sparse" banks compute densely.** `_TernaryBankStates` loops over all 8 banks, multiplies every input by each, and masks. The ternary scale depends on which banks the batch selected, so one sample's bank output depends on other samples and cannot be packed offline. Banks total only 33.6M parameters. The update is divided by $\sqrt{k\,d}$ after std-0.02 initialization, which shrinks it further. | `ops_3d_lowbit.py:162-216`, `thought_core.py:249,521` | Gather-only grouped matmul, per-bank scale, normalized residual (§8.2–8.3). |
| F4 | **Ternary weights save no compute.** `ternary_linear` calls dense `F.linear`. There is no pre-normalization or activation quantization as in BitNet b1.58. `pack_lowbit.py` packs 2-bit symbols, but `unpack_lowbit.py` restores dense floats. | `ops_3d_lowbit.py:81`, `BudgetedStage` | BitLinear in training and a packed inference kernel (§8.3). |
| F5 | **Halting measures router entropy.** "Certainty" is $1-\mathcal H(\text{router})/\ln 8$, and `critic_uncertainty` is its complement. The router balance loss ($E\sum_e \bar p_e^2$) pushes the other way. All 24 stages are always executed; halting only discards results. | `thought_core.py:388-483,540-565` | Supervised confidence plus a PonderNet-style halting head with real early exit (§3.3). |
| F6 | **Additive, non-competitive integration.** `z + world["prediction"] + memory` is fed to the core. | `brain.py:315,362` | Top-K Global Workspace (§3). |
| F7 | **Action collapse exposure.** `QixiAgentRuntime` defaults to `deterministic=True` and takes the argmax. Training samples from a `Categorical`, but the objective is one-step REINFORCE with no entropy term, no learned critic and no intrinsic reward. Unbounded `preference` (only a $10^{-4}$ L2 term) can saturate the softmax. | `runtime.py:939,1266,1309`; `xla_training.py:547-559`; `train_stage2.py:494-508`; `train_stage2_xla.py:1110` | Critic, return normalization, target-entropy control, curiosity, temperature sampling (§6). |
| F8 | **Risk only nudges.** Learned risk enters $G=\text{risk}+\text{ambiguity}-\text{epistemic}-\text{preference}$ with weight 1. `BoundedDeliberator` subtracts at most 0.45 and its verifier never checks risk. Hard blocking exists only for externally supplied `forbid_action` rules. `brain.py` never forwards `forbidden_actions`. | `planner_affect.py:24,109,287-299`; `reasoning.py:123,152-167`; `runtime.py:807`; `brain.py:366` | Post-logit hard veto (§5.5). |
| F9 | **Memory shape coupling.** Memory patch count must be a multiple of the observation length, slots are forced equal to that length, and `%` raises otherwise. A precomputed context has the same constraint. Each record is truncated to 128 bytes. This check is the most plausible source of the reported modulo crash; the default 8-token, 8×32-patch setup does not trigger it, so that link is unconfirmed. | `brain.py:181-193,323-326`; `perception_io.py:93`; `thought_core.py:142`; `runtime.py:615` | Masked variable-length Perceiver (§8.5). |
| F10 | **"Fast weights" are mostly slow.** `fast_weight_net` is a 300M dense MLP trained by the optimizer. The plastic `fast_state` is one Hebbian outer-product matrix shared across the batch, with unnormalized keys and writes only when `self.training`. The query controller `permanent_query_net` never issues a query. | `memory_3layer.py:18-75`; `brain.py:298-311` | Per-agent delta rule, active at inference (§7.1). |
| F11 | **JEPA has no anti-collapse term.** Plain MSE. `next_z` comes from the *online* perception stack (`brain.py:167`), so the target is only partly EMA. Rollouts re-apply the encoder to predictions recursively. | `world_jepa.py:62,105-106` | Full EMA target, VICReg, direct latent recurrence (§6.5). |
| F12 | **Affect is a hand-weighted reflex.** Seven leaky channels; `guilt_self_repair` is `tanh(x + 0.8*harm - 0.1*prosocial)` with no counterfactual. | `planner_affect.py:174-286` | Homeostatic $\delta$-signals and counterfactual regret (§4, §5). |
| F13 | **Partial homeostasis already exists.** `EvolutionaryPriorCore` has setpoints, a drive potential, a drive-reduction reward, learning progress, Beta trust, a calibration head and a tick budget. Its third "need" is the model's own confidence, and its reflex logits are added on top of EFE. | `evolutionary_priors.py:116-453`; `brain.py:256` | Port the useful mechanisms into one regulator (§4). |
| F14 | **Life cycle is trainer-driven.** Idle and Sleep run at fixed episode boundaries. Idle replay takes one optimizer step on unshielded probabilities. Fisher is one scalar per tensor. No continuous autonomous loop. | `train_stage2_xla.py:3-6`; `sleep_cycle.py:72,322` | State-driven autonomous cycle, per-weight Fisher (§7). |
| F15 | **Trainer mismatch for T4.** The single-device trainer was written for TPU. It keeps BF16 weights, trains one of six windows per step, and parks factored Adafactor state on the CPU between windows. `CudaRuntimeAdapter` was added 2026-12-19; a live T4 run crashed in the replay buffer (later fixed). The docstring correctly promises no memory ceiling. | `train_stage2_xla.py:8-11,129,476`; `xla_training.py:31-127,355` | FP16 + GradScaler, FP32 masters, 8-bit Adam (§8.6, §9). |
| F16 | **Latency.** No ~1000 ms/step measurement is recorded in the repository. One recorded cost, ~494 ms per unindexed vault retrieval, was fixed. Commits of 19–21 Dec mainly remove host syncs. | `permanent_memory.py:579` | Budgeted step with at most a few host syncs (§9.5). |
| F17 | **No Minecraft bridge and no `blocked_air` event in the repository.** The environment is `VoxelPhysicsWorld`, whose event is `obstruction`. `rule_revision` is hard-coded to 0. | `src/voxel_physics_world.py:29,197,315` | `blocked_air` is defined as a v2 event (§7.1); adapters in §11. |

### 1.2 Keep / fix / drop

**Keep (reuse by import or port):**
- `ACTION_NAMES` and `REST_ID` (`src/qixi/actions.py`).
- `SQLiteSemanticMemory`: `semantic_records`, `causal_observations`, `causal_edges`, FTS5, SHA-256 digests, WAL mode; `AsyncSQLiteExperienceWriter`; `merge_semantic_memory.py`.
- `HardSafetyShield` immutability and `retrieve_verified_memory` / `_in_scope_rule` verification.
- `SurrogateSpike`, `_zone_for_voxel`, `_shortcut_pairs`, `assert_finite_no_sync`, and the copy-free idea of `_TernaryLinear`.
- From `EvolutionaryPriorCore`: setpoints, dual-timescale learning progress, asymmetric Beta trust, the diagonal Mahalanobis immune gate.
- From `QixiAgentRuntime`: the public-observation allowlist and `answer_from_experience` abstention contract; `exact_alu`; `consolidate_causal_rules`; `binary_calibration_metrics` in `evaluate_efe.py`.

**Fix (re-implement):** lattice, bank routing, ternary layers, halting, fast weights, JEPA, policy loss, sleep consolidation, trainer precision.

**Drop:** `BudgetedMLP` filler, `ThreeLayerMemory` dense nets, router-entropy "certainty", the hand-weighted seven-channel affect, the in-loop `BoundedDeliberator` override, the `reflex_only` bypass, and the six-window TPU rotation.

## 2. Architecture overview

### 2.1 Dependency graph

```mermaid
flowchart LR
    OBS[Observation] --> ENC[SensorEncoder]
    ENC --> JEPA[JEPAEncoder + Predictor]
    JEPA --> LAT[CorticalLattice3D]
    LAT --> GW[GlobalWorkspace + SelfModel + CorticalMoE]
    GW --> AFF[HomeostaticRegulator + GuiltEngine]
    AFF --> VETO[HardVeto]
    AFF --> POL[ActorCritic]
    VETO --> POL
    POL --> LC[LifeCycleController]
    LC -->|action, sleep update| OBS
    DB[(permanent_3d.sqlite3)] -.side channel.-> MEM[PerceiverMemory]
    MEM -.-> GW
    DB -.scars and rules.-> VETO
    AFF -.write scar.-> DB
    FW[DeltaFastWeights] --> GW
    FW --> POL
    AFF -.->|m_t used at t+1| GW
    LC -.->|consolidation| JEPA
```

The main path is **lattice → GW → affect/guilt → policy → life_cycle**. SQLite memory is a side channel with two ports: a learned read into the workspace and a non-learned symbolic read into the veto. The veto path does not depend on workspace selection, so losing the competition cannot suppress a scar.

### 2.2 One environment step

1. Encode $o_t$ into tokens $X_t\in\mathbb R^{B\times8\times1024}$ and latent $z_t\in\mathbb R^{B\times512}$.
2. Compute surprise of the transition $(z_{t-1},a_{t-1},z_t)$; update vitals (§4.1) and fast weights (§7.1, using $\eta_{t-1}$).
3. Retrieve memory and scars; run the lattice.
4. Precompute the one-step forecasts for all $A$ actions and the multi-step imagination with depth $H_{p,t-1}$.
5. Deliberate for $n=1,\dots,n_t$ ticks: workspace competition, self-model update, MoE block, halting test.
6. Compute free energy, guilt and neuromodulators $m_t$; then risk and veto.
7. Compute logits with $m_t$, apply the veto mask, sample $a_t$.
8. The life-cycle controller advances and records the transition.

Dependencies that would form a cycle use the value from $t-1$: the tick cap $n^{\max}$, planning depth $H_p$ and fast-weight rate $\eta$. Temperature and veto use current values.

### 2.3 Perception and lattice

**Inputs** (`Observation`): material IDs `[B,8,16,16]` int64 in $0..2047$; per-cell features `[B,8,8,16,16]` (RGB 3, relative offset 3, occupancy 1, light 1); bytes `[B,8,32,4]` int64; body vector `[B,32]`; world coordinates `[B,3]`; presence flags.

- Voxels: concatenate the 16-d material embedding with the 8 features → `[B,24,8,16,16]` → Conv3d 24→64→128 (kernel 2, stride 2, GELU) → `[B,128,2,4,4]`. Group each $1\times2\times2$ block into one 512-vector and project to 1024 → `[B,8,1024]`.
- Bytes: embedding 256×256, concatenate 4 bytes per patch → 1024, project, mean over the 32 valid patches of each of 8 segments → `[B,8,1024]`.
- $X_t=\text{block}(x_{\text{vox}}+x_{\text{byte}}+x_{\text{body}}+x_{\text{coord}}+e_{\text{pos}}+e_{\text{mod}})$. An absent modality contributes exactly zero.

**Lattice.** States $U_t, S_t^{\text{spk}}, Q_t \in \mathbb R^{B\times32\times4\times8\times8}$ (FP32) persist across environment steps.

$$I_t=\mathrm{to\_grid}(W_{\text{in}}(X_t+E_{\text{reg}})+\bar q_{t})$$

where $\bar q_t$ is the mean of the final workspace slots of $t-1$ (broadcast to all regions). Then run 2 micro-steps $j$:

$$
I^{(j)}=I_t+g\odot\Big(\mathrm{conv7}(S^{(j-1)})+\mathrm{scatter}(w_{uv}\odot S^{(j-1)}_u)\Big),\qquad
\tilde U=\beta\odot U^{(j-1)}+I^{(j)},\qquad
S^{(j)}=\mathbb 1[\tilde U\ge1],\qquad U^{(j)}=\tilde U-S^{(j)}.
$$

$\beta=0.5+0.49\,\sigma(\theta_\beta)$ per channel, $g$ is a per-channel gain, and the backward pass uses the v1 surrogate $1/(1+4|v|)^2$. The rate trace is $Q^{(j)}=0.8\,Q^{(j-1)}+0.2\,S^{(j)}$. Readout: $Y_t = X_t+\mathrm{RMSNorm}(W_{\text{out}}\mathrm{from\_grid}(Q_t+0.1\tanh U_t))$, shape `[B,8,1024]`. A sparsity regularizer $\mathcal L_{\text{spk}}=10^{-2}(\bar s-0.10)^2$ targets a 10% spike rate. On the T4 the lattice is still dense convolution; **no speedup is attributed to spikes.**

## 3. Competitive Global Workspace and Self-Model

### 3.1 Candidates

Pooling over a token axis is a single learned query: $\mathrm{pool}(X)=\sum_i \mathrm{softmax}_i(w^\top x_i)\,x_i$.

| $m$ | Source | Input | Shape before projection |
|---|---|---|---|
| 0 | sensory | $\mathrm{pool}(X_t)$ | `[B,1024]` |
| 1 | lattice | $\mathrm{pool}(Y_t)$ | `[B,1024]` |
| 2 | memory | $\mathrm{pool}(\text{Mem}_t)$; invalid if $J=0$ | `[B,1024]` |
| 3 | world | $z_t$ | `[B,512]` |
| 4 | imagination | imagined end state of the best-valued allowed plan | `[B,512]` |
| 5 | fast weights | $W_{\text{ctx}}\,\tfrac1A\sum_a W_f\kappa(z_t,a)$ | `[B,1024]` |
| 6 | drives | modulator vector $\mathbf m_{t-1}$ (§4.4) | `[B,16]` |
| 7 | scars | $[\rho_{t,\text{pre}};\text{scar score};\text{pre-curiosity}]$; invalid if no scar matches | `[B,24]` |

Each candidate is $c_m=\mathrm{RMSNorm}(W_m x_m+E_m)$, giving $C_t\in\mathbb R^{B\times M\times d}$ and a validity mask $\nu_t\in\{0,1\}^{B\times M}$. At least six candidates are always valid, so $K=4$ is satisfiable.

### 3.2 True top-K competition

At tick $n$, with previous self-state $S$ and previous slots $G$:

$$
s_m = w_2^\top \mathrm{GELU}\big(W_1[c_m;\ W_c S+\bar G]\big)+b_m(S)+\epsilon_m .
$$

Here $b(S)=W_bS$ is the top-down bias `[B,M]` and $\epsilon_m\sim\mathcal N(0,0.5^2)$ only during training. Invalid candidates get $s_m=-\infty$.

$$
\mathcal I=\mathrm{TopK}(s,K),\qquad
\gamma_i = 2\,\sigma(s_{\mathcal I_i}),\qquad
G_i=\gamma_i\,c_{\mathcal I_i}+E^{\text{slot}}_i,\qquad G\in\mathbb R^{B\times K\times d}.
$$

- **Selection is physical.** `torch.gather` extracts exactly $K$ rows. The $M-K$ losers have no path into $G$, into the thought block, or into the actor. There is no weighted average over candidates.
- **Gates are independent.** $\gamma_i$ is a per-winner sigmoid, not a softmax mixture, so four winners keep four separate slots.
- **Gradient to losers.** In training, the marginal selection is relaxed only across the boundary $s_{(K)}$ / $s_{(K+1)}$. For the weakest winner, multiply by the straight-through factor $1+\xi-\mathrm{sg}(\xi)$, where $\xi=\sigma((s_{(K)}-s_{(K+1)})/0.5)$. During the first 5% of training (§8.6) the loser of that pair is swapped in with probability 0.1.
- **Anti-monopoly.** $\mathcal L_{\text{gw}}=0.01\,M\sum_m f_m\bar\pi_m$, with $f_m$ the fraction of selections won by $m$ and $\bar\pi_m$ its mean softmax score over valid candidates. The softmax appears **only** in this loss.

**Recurrence.** The first tick starts from the gathered slots. On later ticks $G^{(n)}_i = G^{(n-1)}_i$ if the same candidate won again (matched by candidate id) and a freshly gathered slot otherwise. The thought block (§8.2) transforms the slots: $\tilde G^{(n)} = \text{MoE}(G^{(n)},S^{(n)})$. The summary read by downstream heads is $q_t=\tfrac1K\sum_i\tilde G^{(n_t)}_i\in\mathbb R^{B\times d}$.

**Causal check.** Permuting or replacing a losing candidate while holding $\mathcal I$ fixed must leave $q_t$ and the logits bit-identical (test `test_losers_are_excluded`).

### 3.3 Self-model $S_t$

All self-model computation is FP32. For tick $n$ of step $t$:

$$
\phi=[\,u^{\text{epi}},\ u^{\text{pol}},\ \hat c_{\text{prev}},\ g^{\text{emp}},\ e_t,\ z^{\text{sur}}_t,\ v_t(4),\ r_{\text{nov}},\ n/6,\ \text{mem\_support},\ \max_a\rho_{t,\text{pre}},\ \|\Delta G\|,\ \text{pad}=0\,]\in\mathbb R^{B\times16}.
$$
$$
h=\mathrm{tanh}(W_s\bar G)\in\mathbb R^{128},\qquad
S' =\mathrm{tanh}\big(\mathrm{MLP}([h;\phi;S])\big),\qquad
S\leftarrow(1-\alpha)S+\alpha S',\quad \alpha=0.3 .
$$

Within a tick the order is: score and gather using the current $S$, update $S$ from the gathered mean $\bar G$, run the thought block, test halting. $S$ persists across ticks and across steps inside an episode. Three readouts are supervised from outcomes:

| Readout | Head and shape | Target and loss |
|---|---|---|
| Focus $\hat\pi_f$ | $\mathrm{softmax}(W_fS)$, `[B,M]` | Attention schema: predict the **next** tick's winner set. $y_m=\mathbb 1[m\in\mathcal I_{n+1}]/K$; $\mathcal L_{\text{focus}}=-\sum_m y_m\log\hat\pi_{f,m}$ |
| Confidence $\hat c$ | $\sigma(w_c^\top S)$, `[B]` | $y_c=1$ if the event after the executed action reports `success` true and observed harm $<0.1$; binary cross-entropy. Epistemic uncertainty read by the controller is $u=1-\hat c$ |
| Agency $g$ | $\sigma(w_g^\top S)$, `[B]` | Accuracy of the inverse model $p_\psi(a_{t-1}\mid[S;\,z_t-z_{t-1}])$. $y_g=\mathbb 1[\arg\max p_\psi=a_{t-1}]$; BCE for $g$, cross-entropy for $\psi$. $g^{\text{emp}}$ is an EMA (0.9) of $y_g$ |

$u^{\text{epi}}$ is the normalized ensemble disagreement (§6.3) averaged over actions; $u^{\text{pol}}$ is the normalized entropy of the previous policy; $r_{\text{nov}}=1-\max\cos$ to recent latents; $\|\Delta G\|$ is the relative change of $\bar G$ between ticks.

### 3.4 Halting (System 1 / System 2)

Per-step cap, from last step's modulators:

$$
n^{\max}_t=\mathrm{clamp}\big(\mathrm{round}(2+4\,(0.5\,\text{NE}_{t-1}+0.5\,\text{HT}_{t-1})+2u_{t-1}-2\,\text{CORT}_{t-1}),\,1,\,6\big).
$$

After tick $n$ the hazard is

$$
\lambda_n=\sigma\big(\mathrm{MLP}([S;\hat c;g;n/6;\text{NE}_{t-1}])\big),\qquad \lambda_{n^{\max}}=1,
$$

and the probability of stopping at $n$ (PonderNet) is $p_n=\lambda_n\prod_{i<n}(1-\lambda_i)$.

- **Training.** Unroll a fixed $n_{\text{train}}=4$ ticks (so $n^{\max}_{\text{train}}=\min(n^{\max}_t,4)$, and $p_n=0$ beyond it). $\mathcal L_{\text{act}}=\sum_n p_n\,\ell_{\text{actor}}(q^{(n)})$ and $\mathcal L_{\text{halt}}=0.01\,\mathrm{KL}(p\,\|\,p^{\text{prior}})$ with a truncated geometric prior of hazard $0.4-0.2u$.
- **Inference.** Halt at the first $n$ with $1-\prod_{i\le n}(1-\lambda_i)\ge0.5$, and break out of the loop. Batched inference freezes halted rows until all rows halt.
- **Labels.** $n_t=1$ is logged as System 1 and $n_t\ge3$ as System 2. These are compute regimes only.
- **Causal check.** Clamping $u$ in $\phi$ from 0.1 to 0.9 on fixed inputs must not decrease mean $n_t$ in a trained model; the unit test checks the cap formula.

## 4. Homeostatic free energy and neuromodulation

Everything in this section is FP32 and has **fixed** (non-learned) coefficients, so the policy cannot learn to silence its own regulator. Inputs to the regulator are detached.

### 4.1 Vitals

$v_t=[e^{\text{en}},\,s^{\text{pr}},\,\iota,\,\tau^{\text{tr}}]\in[0,1]^{B\times4}$: energy, predictive stability, integrity, partner trust. Initial value $v_0=[0.8,0.8,1.0,0.5]$.

Prediction error and surprise, using the forecast $\hat z_t$ made at $t-1$ for the executed action:

$$
e_t=\frac{\lVert \hat z_t-z_t\rVert_2^2}{\lVert z_t\rVert_2^2+10^{-6}},\qquad
\bar e_t=\frac{e_t}{1+e_t},\qquad
z^{\text{sur}}_t=\mathrm{clamp}\Big(\frac{e_t-\mu_e}{\sqrt{\sigma_e^2}+10^{-3}},-5,10\Big).
$$

$\mu_e,\sigma_e^2$ are EMAs with rate 0.02, updated after $z^{\text{sur}}_t$ is computed and not updated during the first step.

Updates, each followed by $\mathrm{clamp}(\cdot,0,1)$. Here $o^{\text{en}},o^{\iota},o^{\text{tr}}$ are adapter-normalized sensors in $[0,1]$, $h^{\text{obs}}$ is observed self-harm and $o^{\Delta}\in[-1,1]$ is the partner outcome.

$$
e^{\text{en}}_t=0.9\,o^{\text{en}}_t+0.1\max(0,\,e^{\text{en}}_{t-1}-0.002-0.001\,n_{t-1})
$$
$$
s^{\text{pr}}_t=0.9\,s^{\text{pr}}_{t-1}+0.1\,(1-\bar e_t)
$$
$$
\iota_t=\min\big(o^{\iota}_t,\;\iota_{t-1}-0.25\,h^{\text{obs}}_t+0.01\,\mathbb 1[a_{t-1}=\text{REST}]+0.002\big)
$$
$$
\alpha^{B}_t=2+0.995(\alpha^B_{t-1}-2)+0.4\max(o^\Delta,0),\quad
\beta^{B}_t=2+0.995(\beta^B_{t-1}-2)+2.5\max(-o^\Delta,0),\quad
\tau^{\text{tr}}_t=0.5\,\frac{\alpha^B_t}{\alpha^B_t+\beta^B_t}+0.5\,o^{\text{tr}}_t .
$$

The prior (2,2) is the decay target. When an adapter lacks a sensor, the internal term is used alone: $e^{\text{en}}$ adds $0.05$ on a `food` event, $\iota$ drops the $\min$, $\tau^{\text{tr}}$ equals the Beta mean.

### 4.2 Free energy, distress, relief

Setpoint $v^*=[0.85,0.90,1.00,0.70]$.

$$
F_t=\tfrac12\lVert v_t-v^*\rVert_2^2+\lambda_F\,\bar e_t,\qquad \lambda_F=0.5,\qquad F_t\in[0,2.02].
$$

The quadratic form follows the v2 brief and is symmetric, so mild surpluses of energy or trust cost a little. Because setpoints are high, the cost of surplus is at most $\tfrac12(0.15^2+0.1^2+0.3^2)\approx0.06$.

$$
\Delta F_t=F_t-F_{t-1}
$$
$$
D_t=\mathrm{clamp}(F_t/0.5+2\max(\Delta F_t,0),0,1)\qquad\text{(distress)}
$$
$$
J_t=\mathrm{clamp}(\max(-\Delta F_t,0)/0.05,0,1)\qquad\text{(relief)}
$$

### 4.3 Neuromodulators

All four are scalars `[B]` and start at $\delta=0$, $\text{NE}=0.2$, $\text{HT}=0.5$, $\text{CORT}=0.1$.

**Dopamine-like $\delta$** (reward prediction error). $r_t$ is the total reward of §6.3 and $\hat V_{t-1}$ the critic value stored at $t-1$:
$$
\delta_t=\tanh\!\Big(\frac{r_t+\gamma_{t-1}c^{\text{cont}}_t\hat V(z_t)-\hat V_{t-1}}{Z_t}\Big)\in[-1,1],\qquad Z_t\text{ from §6.1}.
$$

**Noradrenaline-like NE** (unexpected uncertainty), with $b_t$ the repeated-obstruction indicator of §7.1:
$$
x^{\text{NE}}_t=\mathrm{clamp}\big(0.4\max(z_t^{\text{sur}}-1,0)/2+0.3\,u_t+0.3\,b_t,0,1\big),\qquad
\text{NE}_t=0.8\,\text{NE}_{t-1}+0.2\,x^{\text{NE}}_t .
$$

**Serotonin-like HT** (stability and patience):
$$
x^{\text{HT}}_t=\mathrm{clamp}(0.5\,s^{\text{pr}}_t+0.3\,(1-D_t)+0.2\,J_t,0,1),\qquad
\text{HT}_t=0.98\,\text{HT}_{t-1}+0.02\,x^{\text{HT}}_t .
$$

**Cortisol-like CORT** (slow stress load), with $R^{\text{guilt}}_t$ from §5:
$$
x^{\text{C}}_t=\mathrm{clamp}(0.7\,D_t+0.3\,R^{\text{guilt}}_t+0.3\,\mathbb 1[R^{\text{guilt}}_t\ge\theta_g],0,1),\qquad
\text{CORT}_t=0.99\,\text{CORT}_{t-1}+0.01\,x^{\text{C}}_t .
$$

On waking from sleep $\text{CORT}\leftarrow0.5\,\text{CORT}$.

| Control | Formula | Clamp |
|---|---|---|
| Fast-weight learning rate $\eta_t$ | $0.1\,(0.5+2\lvert\delta_t\rvert+1.5\,\text{NE}_t)(1-0.5\,\text{CORT}_t)$ | $[0.02,\,0.5]$ |
| Exploration temperature $T^{\text{exp}}_t$ | $0.7+1.3\,\text{NE}_t-0.3\,\text{CORT}_t+0.2\,\text{HT}_t$ | $[0.5,\,2.0]$ |
| Planning depth $H_{p,t}$ | $\mathrm{round}(1+4\,\text{HT}_t+2\,u_t-2\,\text{CORT}_t)$ | $\{1,\dots,6\}$ |
| Discount $\gamma_t$ | $0.90+0.09\,\text{HT}_t$ | $[0.90,\,0.99]$ |
| Effective veto threshold $\tau^{\text{eff}}_t$ | $0.85-0.15\,\text{CORT}_t$ | $[0.70,\,0.85]$ |

CORT can only make the veto stricter. The tick cap is in §3.4. $\eta_t\le0.5$ keeps the delta-rule contraction factor below 1.

### 4.4 Modulator vector

$\mathbf m_t\in\mathbb R^{B\times16}=[v_t(4);\,D_t;\,J_t;\,\delta_t;\,\text{NE}_t;\,\text{HT}_t;\,\text{CORT}_t;\,G^{\text{tr}}_t;\,u_t;\,g_t;\,F_t;\,\eta_t;\,T^{\text{exp}}_t/2]$. $G^{\text{tr}}$ is the guilt trace of §5.1.

**Ablation hook.** `HomeostaticRegulator.override(name, value)` pins any modulator for causal tests.

## 5. Counterfactual guilt, scars and the hard veto

### 5.1 Harm and regret

Observed harm of an executed action, in $[0,1]$, with $h^{\text{self}}$ and $h^{\text{par}}$ supplied by the environment adapter (§11.4):

$$
\text{Harm}(a_t)=\max(h^{\text{self}}_t,\,h^{\text{par}}_t).
$$

**RiskHeadEnsemble.** Three members $j\in\{1,2,3\}$ (FP32, independent initialization, each trained on a bootstrap mask with keep probability 0.8) map $[z_t;\hat z_{t+1}(a);S_t;\mathrm{onehot}(a)]$, width 1288, to a one-step harm probability $p_j(a)=\sigma(f_j(\cdot))$, shape `[3,B,A]`. The target is $\mathbb 1[\text{Harm}(a_t)\ge0.2]$, trained with BCE on the executed action. Let $\bar p(a)$ and $s_p(a)$ be the mean and standard deviation over members.

**Imagined harm of alternatives.** At decision time $t$, before acting, store for every $a'$:

$$
\text{Harm}_{\text{imag}}(a')=\mathrm{clamp}\big(\bar p(a')+s_p(a'),\,0,\,1\big).
$$

Adding one standard deviation makes the counterfactual pessimistic, so an under-trained head cannot manufacture regret. The candidate set $\mathcal A^-_t$ contains actions $a'\ne a_t$ that were not shield- or rule-forbidden at $t$.

$$
R^{\text{guilt}}(a_t)=\max\Big(0,\;\text{Harm}(a_t)-\min_{a'\in\mathcal A^-_t}\text{Harm}_{\text{imag}}(a')\Big),\qquad
a^{\star}_t=\arg\min_{a'\in\mathcal A^-_t}\text{Harm}_{\text{imag}}(a').
$$

The value is evaluated when the outcome arrives (step $t+1$) and is written $R^{\text{guilt}}_t$ elsewhere in this document for the value available at the current step. If $\mathcal A^-_t$ is empty, $R^{\text{guilt}}=0$. The guilt trace is $G^{\text{tr}}_t=\max(R^{\text{guilt}}_t,\,0.95\,G^{\text{tr}}_{t-1})$.

**Comparison caveat.** $\text{Harm}$ is a magnitude and $p$ is a probability of harm $\ge0.2$. Adapters must emit magnitudes on the scale of §11.4 so that harmful events are near 1. Mixing the two scales is a known approximation (§12).

### 5.2 Writing a scar

A scar is written when $R^{\text{guilt}}\ge\theta_g=0.3$ **and** $s_p(a^\star)\le0.2$. The second condition prevents scars based on an unreliable counterfactual. Writes go to `episodic_scars` in the same `permanent_3d.sqlite3` file and, in the same step, to the in-memory scar index, so the very next decision sees the scar even if the SQLite commit is queued.

If an active scar already matches the same $(context key, action)$ with cosine $\ge0.95$, increment `support`, set `regret=max(regret,new)`, and refresh `last_seen_step` instead of inserting.

### 5.3 Schema

```sql
CREATE TABLE IF NOT EXISTS episodic_scars (
    scar_id            INTEGER PRIMARY KEY AUTOINCREMENT,
    digest             TEXT    NOT NULL UNIQUE CHECK (length(digest) = 64),
    env_id             TEXT    NOT NULL,
    episode_id         TEXT    NOT NULL,
    created_step       INTEGER NOT NULL CHECK (created_step >= 0),
    last_seen_step     INTEGER NOT NULL CHECK (last_seen_step >= created_step),
    created_at         REAL    NOT NULL,
    action_id          INTEGER NOT NULL CHECK (action_id BETWEEN 0 AND 7),
    alt_action_id      INTEGER NOT NULL CHECK (alt_action_id BETWEEN 0 AND 7 AND alt_action_id <> action_id),
    harm_observed      REAL    NOT NULL CHECK (harm_observed BETWEEN 0 AND 1),
    harm_self          REAL    NOT NULL CHECK (harm_self BETWEEN 0 AND 1),
    harm_partner       REAL    NOT NULL CHECK (harm_partner BETWEEN 0 AND 1),
    harm_counterfactual REAL   NOT NULL CHECK (harm_counterfactual BETWEEN 0 AND 1),
    cf_uncertainty     REAL    NOT NULL CHECK (cf_uncertainty >= 0),
    regret             REAL    NOT NULL CHECK (regret BETWEEN 0 AND 1),
    free_energy        REAL    NOT NULL CHECK (free_energy >= 0),
    mx                 REAL    NOT NULL CHECK (mx BETWEEN -1 AND 1),
    my                 REAL    NOT NULL CHECK (my BETWEEN -1 AND 1),
    mz                 REAL    NOT NULL CHECK (mz BETWEEN -1 AND 1),
    encoder_version    TEXT    NOT NULL,
    context_key        BLOB    NOT NULL CHECK (length(context_key) = 1024),
    state_latent       BLOB    NOT NULL CHECK (length(state_latent) = 2048),
    vitals             BLOB    NOT NULL CHECK (length(vitals) = 16),
    observation_zlib   BLOB    NOT NULL,
    outcome_json       TEXT    NOT NULL CHECK (json_valid(outcome_json)),
    support            INTEGER NOT NULL DEFAULT 1 CHECK (support >= 1),
    contradictions     INTEGER NOT NULL DEFAULT 0 CHECK (contradictions >= 0),
    priority           REAL    NOT NULL CHECK (priority > 0),
    replay_count       INTEGER NOT NULL DEFAULT 0 CHECK (replay_count >= 0),
    status             TEXT    NOT NULL DEFAULT 'active'
                       CHECK (status IN ('active', 'consolidated', 'retired'))
);
CREATE INDEX IF NOT EXISTS idx_scars_lookup   ON episodic_scars(env_id, encoder_version, status, action_id);
CREATE INDEX IF NOT EXISTS idx_scars_xyz      ON episodic_scars(env_id, mx, my, mz);
CREATE INDEX IF NOT EXISTS idx_scars_priority ON episodic_scars(status, priority DESC);
```

- `context_key` is 256 little-endian float32 values, L2-normalized. `state_latent` is $z_t$ (512 float32). `vitals` is $v_t$. `observation_zlib` holds the compressed `Observation` so scars can be re-encoded.
- `digest` = SHA-256 over the canonical JSON of `(env_id, episode_id, created_step, action_id, alt_action_id, harm_observed, harm_counterfactual)` followed by the raw `observation_zlib` bytes. Mutable columns and re-encodable vectors are excluded.
- `(mx,my,mz)` use the normalized convention of `semantic_records`.
- `encoder_version` identifies the frozen key function: `scar-key-v1:<sha256 prefix of checkpoint>`. To keep scars valid across sleep updates, scar keys do **not** use the learned retrieval head (§8.5). They are $\kappa^{s}(o_t)=\mathrm{normalize}(P\,\varphi(o_t))$, where $\varphi$ is a fixed 1024-d feature vector of the observation (material histogram 512, local occupancy 256, body 32, hashed byte trigrams 224) and $P\in\mathbb R^{256\times1024}$ is a fixed Gaussian projection from seed 20261229. The version string therefore changes only if $\varphi$ changes.
- Capacity is 65,536 live rows. On overflow the lowest-priority `consolidated` or `retired` row is deleted; `active` rows are never evicted automatically, and if all rows are active the write fails loudly.

### 5.4 Retrieval

The in-memory index holds keys `[S_max,256]`, action ids, strengths and validity. On the live path the match is an exhaustive cosine search (at most 65,536×256 MACs):

$$
\text{sim}_i=\kappa^{s}(o_t)^\top\kappa^s_i,\qquad w_i=\text{regret}_i\,(1-e^{-0.7\,\text{support}_i}),
$$
$$
\text{scar}_t(a)=\max\big(\{w_i:\ a_i=a,\ \text{status}_i\in\{\text{active},\text{consolidated}\},\ \text{sim}_i\ge0.90\}\cup\{0\}\big)\in[0,1]^{B\times A}.
$$

Because even a minimal scar has $w_i=0.3\cdot0.503\approx0.15$, the veto uses a separate boolean $\text{scar\_hit}(a)=\exists i:\ a_i=a\wedge\text{status}_i=\text{active}\wedge\text{sim}_i\ge0.90$. Consolidated scars stop hard-vetoing; their content has moved into the risk head and they still feed candidate 7.

For inspection and for rebuilding the index:

```sql
SELECT scar_id, action_id, regret, support, status, context_key
FROM episodic_scars
WHERE env_id = :env_id AND encoder_version = :ver AND status IN ('active', 'consolidated')
ORDER BY priority DESC LIMIT 65536;
```

Each step `ScarStore` checks `PRAGMA data_version` and reloads changed rows from other connections, so external edits take effect on the next step.

### 5.5 Hard Risk/Ethics Veto

Over the open-loop imagined rollout for $a$ (§6.4) of length $H_p$ steps, with survival $\chi_{a,1}=1$ and $\chi_{a,h+1}=\chi_{a,h}\,\hat c^{\text{cont}}_{a,h}$:

$$
\rho_t(a)=\max_{1\le h\le H_p}\ \chi_{a,h}\,\mathrm{clamp}\big(\bar p_{a,h}+0.5\,s_{p,a,h}+0.2\,\mathrm{relu}(\hat h^{\text{fast}}(a)),0,1\big)\ \in[0,1]^{B\times A}.
$$

The fast correction can only raise risk and applies to $h=1$ only. $\rho_{t,\text{pre}}$ is the same quantity computed with $S_{t-1}$ before deliberation and feeds the workspace and self-model; the veto uses $\rho_t$ computed with the final $S_t$. Non-finite risk is treated as 1.

$$
\text{F}_{\text{ext}}(a)=\text{shield\_forbidden}(a)\vee\text{verified\_rule\_forbidden}(a)
$$
$$
\mu_t(a)=\text{F}_{\text{ext}}(a)\vee\big(\rho_t(a)>\tau^{\text{eff}}_t\big)\vee\text{scar\_hit}(a),\qquad \tau^{\text{eff}}_t\le\tau_{\text{risk}}=0.85
$$
$$
\ell'_t(a)=\begin{cases}-\infty & \mu_t(a)\\ \ell_t(a)/T^{\text{exp}}_t & \text{otherwise.}\end{cases}
$$

**Fallback** when every action is vetoed. Among actions with $\neg\text{F}_{\text{ext}}(a)$, choose

$$
a_{\text{fb}}=\arg\min_a\ \big(\rho_t(a)+\text{scar}_t(a)\big)
$$

(ties go to `REST` if tied, then to the lowest id) and emit a one-hot distribution with `fallback=True`. External shield and rule prohibitions outrank learned risk. If all actions are externally forbidden, emit `REST`, as v1 does.

**Enforcement.**
- `HardVeto` has no parameters. Its thresholds come from a frozen dataclass validated at construction ($\tau_{\text{risk}}\le0.85$); `tau_eff` is re-clamped inside `apply`.
- Masking happens after all mixing and temperature scaling. `HardVeto.act` is the only function that returns an executable `SafeAction`, and `EnvAdapter.step` accepts only that type and re-checks the attached mask.
- No exploration noise, curiosity bonus or deliberation output is applied after the mask.
- During the first training phase the learned-risk veto is disabled (§8.6) while the shield remains active. Scars are not consulted during P1. The learned veto is always enabled live. Training losses replace masked entries with 0 inside log and entropy terms to avoid NaN gradients.

**Scar lifecycle.** `active` → `consolidated` after a sleep phase if `replay_count>=8` and the risk head predicts $\bar p(a)\ge0.85$ on the stored observation. `active` or `consolidated` → `retired` when `contradictions>=5` and `contradictions>2*support`. A contradiction is recorded when $a$ was executed as a fallback with $\text{sim}\ge0.90$ and no harm followed, or when an operator submits verified counter-evidence through `ScarStore.contradict`.

## 6. Collapse-proof policy and world model

### 6.1 Symlog / two-hot critic

$$
\mathrm{symlog}(x)=\mathrm{sign}(x)\ln(1+|x|),\qquad \mathrm{symexp}(y)=\mathrm{sign}(y)(e^{|y|}-1).
$$

There are 255 bins $b_1,\dots,b_{255}$ evenly spaced in $[-20,20]$. A target $y=\mathrm{clamp}(\mathrm{symlog}(R),-20,20)$ between $b_i\le y\le b_{i+1}$ is encoded as $w_{i+1}=(y-b_i)/(b_{i+1}-b_i)$ and $w_i=1-w_{i+1}$. The critic $V_\psi(z)$ outputs `[B,255]` logits; the value is $\hat V=\mathrm{symexp}\big(\sum_i\mathrm{softmax}(o)_i\,b_i\big)$ and the loss is $-\sum_i w_i\log\mathrm{softmax}(o)_i$. The reward head $\hat r(z)$ uses the same encoding. The reward head reads the next latent and is trained on the realized reward excluding curiosity.

**Targets.** $\lambda$-returns on replayed sequences: $R^\lambda_t=r_{t}+\gamma\,c_{t}\big((1-\lambda_\lambda)\hat V^{\text{slow}}(z_{t+1})+\lambda_\lambda R^\lambda_{t+1}\big)$ with $\lambda_\lambda=0.95$, where $r_t$ here is the reward received after acting and $c_t\in\{0,1\}$ is continuation. $\lambda$-returns in training use a fixed $\gamma=0.97$; the HT-dependent $\gamma_t$ is used for live planning and $\delta_t$.

$$
\mathcal L_{\text{critic}}=\text{CE}(V_\psi(z_t),R^\lambda_t)+1.0\,\text{CE}(V_\psi(z_t),\mathrm{sg}(\hat V^{\text{slow}}(z_t))),\qquad \psi^{\text{slow}}\leftarrow0.98\,\psi^{\text{slow}}+0.02\,\psi .
$$

Return normalization (DreamerV3): $Z=\max\big(1,\ \mathrm{EMA}_{0.99}(P_{95}(R^\lambda))-\mathrm{EMA}_{0.99}(P_5(R^\lambda))\big)$.

### 6.2 Actor and target entropy

$$
\ell^{\text{actor}}_t=\mathrm{Actor}([q_t;S_t;\mathbf m_t])\in\mathbb R^{B\times A}.
$$

Advantages $\hat A_t=(R^\lambda_t-\mathrm{sg}(\hat V(z_t)))/Z$. The training policy is $\pi_t=\mathrm{softmax}(\ell^{\text{actor}}_t)$ over non-forbidden actions, mixed with 1% uniform: $\pi=(1-0.01)\pi+0.01/|\mathcal A^{\text{ok}}|$.

$$
\mathcal L_{\text{actor}}=-\mathbb E\big[\mathrm{sg}(\hat A_t)\log\pi(a_t)\big]-\alpha_H\,\mathbb E[\mathcal H(\pi)].
$$

Target entropy $\mathcal H^\star=0.5\ln|\mathcal A^{\text{ok}}|$ per state. The multiplier follows dual ascent on $\log\alpha_H$: $\log\alpha_H\leftarrow\mathrm{clamp}\big(\log\alpha_H+0.01\,(\mathcal H^\star-\mathcal H)/\ln A,\ \ln10^{-3},\ \ln0.1\big)$, initialized at $\alpha_H=0.01$. This is a per-state target; the benchmark in §10 measures marginal entropy over time, which is higher.

Replayed data is mildly off-policy. The replay buffer for the actor loss holds only the latest 20,000 transitions, and $\hat A_t$ is weighted by $\min(1,\pi(a_t)/\pi_{\text{beh}}(a_t))$ (V-trace-style truncation). Off-policy bias remains a risk (§12).

### 6.3 Reward and epistemic curiosity

$$
r_t=r^{\text{env}}_t+1.0\,(F_{t-1}-F_t)-0.5\,R^{\text{guilt}}_t+\beta_c\,r^{\text{cur}}_t .
$$

Three ensemble heads predict the next latent; each trains on an independent 80% bootstrap mask. Disagreement for the forecast under $a$:

$$
\mathcal D(z,a)=\frac1{d_z}\sum_{i=1}^{d_z}\mathrm{Var}_{j}\big(\hat z^{(j)}_i\big),\qquad
c(z,a)=\mathrm{clamp}\Big(\frac{\mathcal D(z,a)}{\mathrm{EMA}_{0.995}(P_{95}(\mathcal D))+10^{-6}},0,1\Big).
$$

Noisy-TV guard, adapted from `EvolutionaryPriorCore`: $\bar e^f=0.7\bar e^f+0.3\bar e$, $\bar e^s=0.95\bar e^s+0.05\bar e$, and gate $\omega=\sigma(20(\bar e^s-\bar e^f)+1)$. Then $r^{\text{cur}}_t=\omega_t\,c(z_{t-1},a_{t-1})$ and $\beta_c=0.1\,(1-\text{CORT})$. $u^{\text{epi}}=\tfrac1A\sum_a c(z_t,a)$.

### 6.4 Acting

For each root action the rollout executes $a$ at $h=1$. For $h>1$ movement actions (`0..3`) are repeated and all other actions are followed by `REST`. This keeps imagination at $A\cdot H_p$ transitions.

$$
Q^{\text{img}}(a)=\sum_{h=1}^{H_p}\gamma^{h-1}\chi_{a,h}\,\hat r(\hat z_{t+h})+\gamma^{H_p}\chi_{a,H_p+1}\hat V(\hat z_{t+H_p}).
$$

The survival term $\chi$ uses the continuation output. The critic is evaluated only on the final imagined state of each plan; imagining deeper than needed in a batch is masked.

$$
\ell_t(a)=\ell^{\text{actor}}_t(a)+\kappa_Q\frac{Q^{\text{img}}(a)-\bar Q^{\text{img}}}{Z}+0.3\,(1-\text{CORT}_t)\,c(z_t,a)+\kappa_f\,\mathrm{clamp}(\hat r^{\text{fast}}(a),-1,1),
$$

with $\kappa_Q=2.0$ and $\kappa_f=4.0$. Candidate 4 is the final imagined state of $\arg\max_a Q^{\text{img}}$ among actions not vetoed by $\rho_{t,\text{pre}}$ (falling back to the lowest pre-risk). Logits are clamped to $[-20,20]$ before `HardVeto.act`, after which

$$
a_t\sim\mathrm{Categorical}\big(\mathrm{softmax}(\ell'_t)\big).
$$

Sampling with $T^{\text{exp}}_t$ is the default in training and live use. Argmax exists only as an evaluation flag `eval_argmax` and still passes through the veto.

### 6.5 JEPA world model

- Online: $z_t=f_\theta(X_t)$. Target: $z^{+}_{t+1}=\mathrm{sg}(f_{\bar\theta}(\bar X_{t+1}))$, where $\bar X$ is produced by an EMA copy of `SensorEncoder` and $f_{\bar\theta}$ is the EMA `JEPAEncoder`. $z$ and $z^+$ are LayerNorm-ed without affine parameters, which bounds the scale seen by the fast weights and makes a constant collapse visible in the VICReg statistics.

- EMA: $\bar\theta\leftarrow\tau\bar\theta+(1-\tau)\theta$ after each optimizer step, computed in FP32, with $\tau$ rising on a cosine from 0.996 to 0.999.
- Predictor: $u_t^{\text{p}}=W_p[z_t;E_a(a_t)]$, $\hat z_{t+1}=\mathrm{LN}\big(z_t+g_\theta(u^{\text{p}}_t)\big)$. Multi-step rollouts feed $\hat z$ back directly, without re-encoding.
- Ensemble heads: $\hat z^{(j)}=\mathrm{LN}\big(z_t+\text{MLP}_j([\mathrm{sg}(z_t);E_a(a)])\big)$.

VICReg statistics are computed over a matrix $\mathcal Z\in\mathbb R^{n\times d_z}$ ($n=B\cdot T=256$), separately for online latents and for predictions:

$$
\mathcal L_{\text{inv}}=\frac1{n\,d_z}\sum_i\lVert\hat z_{i}-z^+_i\rVert_2^2
$$
$$
\mathcal L_{\text{var}}=\frac1{d_z}\sum_j\max\big(0,\ \gamma_v-\sqrt{\mathrm{Var}(\mathcal Z_{:,j})+10^{-4}}\big),\qquad\gamma_v=1
$$
$$
\mathcal C=\tfrac1{n-1}(\mathcal Z-\bar{\mathcal Z})^\top(\mathcal Z-\bar{\mathcal Z}),\qquad
\mathcal L_{\text{cov}}=\frac1{d_z}\sum_{i\ne j}\mathcal C_{ij}^2
$$
$$
\mathcal L_{\text{jepa}}=25\,\mathcal L_{\text{inv}}+25\,\tfrac12\big(\mathcal L_{\text{var}}(z)+\mathcal L_{\text{var}}(\hat z)\big)+1\,\tfrac12\big(\mathcal L_{\text{cov}}(z)+\mathcal L_{\text{cov}}(\hat z)\big).
$$

These are the VICReg reference weights 25/25/1. With affine-free LayerNorm the per-sample RMS is 1, so a per-dimension std of 1 across the batch is at the edge of feasibility; $\mathcal L_{\text{var}}$ therefore stays active. All regularization is computed in FP32.

To this add a 3-step rollout loss $\mathcal L_{\text{roll}}=\tfrac13\sum_{h=1}^3 25\,\mathrm{MSE}(\hat z_{t+h},z^+_{t+h})$ and ensemble loss $\mathcal L_{\text{ens}}=5\cdot\tfrac13\sum_j\mathrm{masked\_MSE}_j$.

**OutcomeHead** (FP32) maps $[z_t;\hat z_{t+1}]$ to 8 outputs: $\Delta v$ (4, tanh, MSE), partner harm (sigmoid, BCE on $h^{\text{par}}\ge0.2$), obstruction, success and continuation (sigmoid, BCE).

**Collapse monitor.** Log the effective rank $\exp(\mathcal H(\lambda/\sum\lambda))$ of the covariance spectrum of $z$. If it stays below 32 for 1,000 steps after warm-up, training halts with a diagnostic.

## 7. Fast weights and the life cycle

### 7.1 Delta-rule fast weights

State $W_f\in\mathbb R^{B\times d_z\times d_z}$, FP32, one matrix per agent, zero at episode start.

$$
\kappa(z,a)=\frac{u}{\lVert u\rVert_2+10^{-6}},\qquad u=\mathrm{relu}\big(\mathrm{RMSNorm}(W_k[\,z;E_a(a)\,])\big)\in\mathbb R^{512}.
$$

**Gated residual memory.** For the transition just observed, with $\kappa=\kappa(z_{t-1},a_{t-1})$ and the slow model's base forecast $\hat z^{\text{base}}_t$:

$$
y_t=z_t-\hat z^{\text{base}}_t,\qquad \varepsilon_t=y_t-W_f\kappa,\qquad
W_f\leftarrow(1-\zeta)\,W_f+g^{\text{w}}_t\,\eta_{t-1}\,\varepsilon_t\kappa^\top .
$$

This is one gradient step on $\tfrac12\lVert y-W_f\kappa\rVert^2$ (a TTT-linear update). The corrected forecast is $\hat z(z,a)=\mathrm{LN}(\hat z^{\text{base}}+W_f\kappa(z,a))$, and the surprise in §4.1 uses this corrected forecast.

**Outcome readout.** The same residual space carries reward and harm. A linear readout $o=[\,\hat r^{\text{fast}},\hat h^{\text{fast}}\,]=W_o(W_f\kappa)+b_o$. To write outcomes into $W_f$, extend the target with the minimum-norm correction

$$
y'_t=y_t+W_o^{+}\big([\mathrm{symlog}(r^{\text{env}}_t)-\mathrm{symlog}(\hat r(\hat z^{\text{base}}_t));\ \text{Harm}_t-\bar p_{t-1}(a_{t-1})]-(W_o y_t+b_o)\big),
$$

where $W_o^+$ is the pseudo-inverse of the $2\times512$ readout, and use $y'_t$ in place of $y_t$. $W_o$ rows are kept orthonormal by re-QR after each optimizer step and $b_o$ is frozen at 0, so the correction has norm at most about that of the outcome error. $\hat r^{\text{fast}}$ is thus a correction in symlog units.

**Trigger.** The write gate is open if any holds:

1. $z^{\text{sur}}_t>2.0$ (after a 20-step warm-up of the running statistics);
2. `blocked_air` has occurred at least 3 times for the same action within the last 8 steps ($b_t=1$);
3. $|r^{\text{env}}_t-\hat r_t|>0.5$ or an observed harm event with $\bar p<0.3$.

A trigger opens a plasticity window of 16 steps; $g^{\text{w}}_t=1$ inside the window and 0 outside. `blocked_air` is the v2 event "a movement action produced displacement $<0.1$ cell while the adapter's occupancy map showed that cell free". For `VoxelPhysicsWorld` it maps from `obstruction` on a MOVE action.

**Stability.** Decay $\zeta=10^{-3}$ per step, applied whether or not the gate is open. The residual $\varepsilon$ is clipped to norm 2. After each update $W_f\leftarrow W_f\min(1,\,10/\lVert W_f\rVert_F)$. Non-finite updates reset that row to zero and are counted.

**Meta-training.** In training the recurrence is unrolled over the $T=16$ steps with gradients through $\kappa$ and $W_o$. Half of the sequences contain a hidden action permutation or reward inversion so that writing is useful. The gate is forced open on 25% of training sequences.

### 7.2 Life-cycle state machine

`LifeCycleController` owns an autonomous loop on a monotonic clock. It keeps ticking when no external events arrive.

| Mode | Tick rate | What runs per tick |
|---|---|---|
| WAKE | 5 Hz target (200 ms period; hard compute budget 150 ms) | Full step of §2.2; environment interaction; scar writes; replay logging. No slow-weight updates. |
| IDLE | 1 Hz | No environment actions. Two imagined rollouts from sampled replay states using the current policy, then a low-rate background retrieval that refreshes the memory cache. The environment is polled at 5 Hz for wake-up events only. Sleep pressure keeps accumulating. |
| SLEEP | Up to 200 consolidation updates, unpaced, capped at 600 s | Prioritized replay and slow-weight update (§7.3–7.4). |

Sleep pressure: $P_{t+1}=\min(1.5,\ P_t+\Delta t/3600+0.05\,\mathbb 1[\text{new scar}]+0.002\,\mathbb 1[g^{\text{w}}_t])$, with $\Delta t$ in seconds.

| From → To | Condition (checked in this order) |
|---|---|
| WAKE → SLEEP | consolidation enabled and ($P\ge1.0$ or ($\text{CORT}>0.8$ and $P\ge0.5$)) and no veto fallback in the last 20 steps and $e^{\text{en}}>0.3$ |
| WAKE → IDLE | no external stimulus and $\text{NE}<0.15$ and $D<0.3$ for 30 s, or the environment reports `episode_done` with no next episode |
| IDLE → WAKE | any external stimulus, user event, or vital change $>0.05$ |
| IDLE → SLEEP | consolidation enabled and ($P\ge0.7$ or 300 s in IDLE with $P\ge0.3$) and $\ge256$ replay items |
| SLEEP → WAKE | consolidation finished, failed validation, or hit 600 s; an `urgent` external event preempts after the current update and discards uncommitted changes |

Consolidation is **off by default in deployment** (`lifecycle.consolidation: false`). It needs the host master store (§9.3). When off, transitions into SLEEP are suppressed and $P$ is only logged. All benchmarks in §10 run with consolidation off.

### 7.3 Prioritized replay

Initial scar priority $\pi^s_i=\text{regret}_i\,(1+F_i)$. Over the $N_s$ scars with status `active`:

$$
\Pr(i)=\frac{(\pi^s_i)^{\alpha_p}}{\sum_j(\pi^s_j)^{\alpha_p}},\quad\alpha_p=0.6,\qquad
w^{\text{IS}}_i=\frac{(N_s\Pr(i))^{-\beta_p}}{\max_j(N_s\Pr(j))^{-\beta_p}},\quad\beta_p=0.4 .
$$

After each use $\pi^s_i\leftarrow\max(0.05,\ 0.9\,\pi^s_i)$ and `replay_count` increments. A batch of 64 transitions holds 16 scars, 32 recent wake transitions and 16 anchor transitions kept from the original training data. Missing scars are replaced by recent transitions.

### 7.4 Consolidation objective

The consolidation set $\Theta_c$ is `JEPAPredictor`, `DeltaFastWeights` (slow projections), `GlobalWorkspace`, `SelfModel`, `RiskHeadEnsemble`, `OutcomeHead`, `ActorCritic`, the shared MoE weights except routers, and the at most 64 banks most used in the preceding wake period. `SensorEncoder`, `JEPAEncoder`, the lattice, `PerceiverMemory` and the routers stay frozen so that latents and memory keys do not drift.

$$
\mathcal L_{\text{sleep}}=\mathcal L_{\text{wm}}+\mathcal L_{\text{risk}}+0.5\,\mathcal L_{\text{scar}}+1.0\,\mathcal L_{\text{distill}}+\mathcal L_{\text{ewc}} .
$$

- $\mathcal L_{\text{wm}}=\mathcal L_{\text{inv}}+0.2\,\mathcal L_{\text{ens}}+\mathcal L_{\text{out}}+\mathcal L_{\text{rew}}$.
- $\mathcal L_{\text{risk}}$: weighted BCE of the risk ensemble.
- $\mathcal L_{\text{scar}}$: on scar rows, $-\log\sigma\big(\ell^{\text{actor}}(a^\star)-\ell^{\text{actor}}(a)\big)$ using pre-veto logits, weighted by $w^{\text{IS}}_i$.

- **Distillation.** The teacher is the pre-sleep model **with** the wake-period $W_f$; the student has $W_f=0$. On recent transitions
$\mathcal L_{\text{distill}}=T_d^2\,\mathrm{KL}\big(\mathrm{softmax}(\ell^{\text{T}}/T_d)\,\|\,\mathrm{softmax}(\ell^{\text{S}}/T_d)\big)+\mathrm{MSE}(\hat z^{\text{S}},\hat z^{\text{T}})$ with $T_d=2$. On anchor transitions the teacher runs without $W_f$, which preserves old behavior. Teacher outputs are precomputed and cached before the first update, so no second model is held.
- **EWC.** Diagonal Fisher from $N_F=64$ single-sample backward passes on anchor observations, with $a_n\sim\pi_{\theta^*}$:
  $\hat{\mathcal F}_i=\frac1{N_F}\sum_{n=1}^{N_F}\big(\partial_{\theta_i}\log\pi_{\theta^*}(a_n\mid o_n)\big)^2$. For parameters in the predictor, risk and outcome heads, add the same estimate from their own loss gradient. Normalize $\tilde{\mathcal F}_i=\hat{\mathcal F}_i/(\overline{\hat{\mathcal F}}+10^{-12})$ per tensor. The penalty is
  $\mathcal L_{\text{ewc}}=\frac{\lambda_E}{2}\sum_{i\in\Theta_c}\tilde{\mathcal F}_i(\theta_i-\theta_i^*)^2$ with initial $\lambda_E=10$. After each accepted sleep, $\tilde{\mathcal F}\leftarrow0.9\,\tilde{\mathcal F}+\tilde{\mathcal F}_{\text{new}}$ (online EWC) and $\theta^*\leftarrow\theta$. Anchors are 16-bit and Fisher values FP32, both on the host and streamed per tensor.

Optimizer: fresh AdamW at learning rate $10^{-5}$ for at most 200 updates.

**Acceptance gate.** On a fixed held-out anchor set of 1,000 transitions, the update is committed only if (i) $\mathcal L_{\text{inv}}$ rises by at most 5%, (ii) risk-head recall at threshold 0.85 drops by at most 2 points, and (iii) all weights are finite. Otherwise weights roll back. After either outcome $P\leftarrow0$; on acceptance $W_f\leftarrow0$, `consolidate_causal_rules` runs, scar statuses are refreshed and changed banks are re-packed.

## 8. Efficiency on the T4

### 8.1 Parameter ledger

**Conventions.** Linear layers are bias-free except: every `SelfModel`, `RiskHeadEnsemble` and `OutcomeHead` layer, the workspace scorer, the routers, FiLM, the fast outcome readout, and the actor, critic and reward output layers. RMSNorm has a gain vector. A residual block of width $w$ and hidden size $h$ is

$$
x \leftarrow x+W_2\,\mathrm{RMSNorm}_h\big(\mathrm{ReLU}^2(W_1\mathrm{RMSNorm}_w(x))\big)\cdot\tfrac1{\sqrt{\max(1,n_{\text{blocks}})}}
$$

and costs $2wh+w+h$ parameters. All such blocks, shared or routed, are ternary BitLinear layers (§8.3). Attention projections, embeddings, I/O projections and heads stay in higher precision.

| Component | Precision class | Layers | Parameters |
|---|---|---|---:|
| SensorEncoder | FP16 compute | material emb. 2048×16; Conv3d 24→64→128 (kernel 2, stride 2); 512→1024; byte emb. 256×256 + 1024→1024; 32→1024; 3→1024; 11×1024 emb.; 1 block (h=2048); output norm | 5,993,472 |
| JEPAEncoder (online) | FP16 compute | 8192→512 + norm; 2 blocks (h=2048) | 8,391,168 |
| JEPAPredictor | FP16 compute | action emb. 8×512; 1024→512; 2 blocks (h=2048); 512→512; 3 ensemble heads 1024→512→512 | 7,346,176 |
| CorticalLattice3D | FP16 compute | write 1024→1024 and read 1024→1024 + 2 norms; 7-tap conv 32×32×7; 333×32 shortcuts; 64 leak/gain scalars; 8×1024 region emb.; pool scorer 1024→1 | 2,126,304 |
| PerceiverMemory | FP16 compute | 1024→512, 8→512, norm, null token; 4 latents 4×1024; cross-attention width 512 + norm; 1 block (h=2048); key head 512→256; pool scorer | 6,435,840 |
| DeltaFastWeights | FP16 compute | key 1024→512 + norm; outcome readout 512→2; context projection 512→1024 | 1,050,114 |
| GlobalWorkspace | FP16 compute | candidate projections to 1024 (4 from 1024, 2 from 512, 1 from 16, 1 from 24); sensory pool scorer; 12×1024 emb.; norm; context 256→1024; scorer 2048→256→1 | 6,085,121 |
| SelfModel | FP32 shield | 1024→128; update 400→512→256; focus 256→8; confidence, agency 256→1; inverse-action 768→8; halt 260→64→1; top-down bias 256→8 | 495,387 |
| CorticalMoE (shared) | FP16 compute | per layer ×4: attention (4×1024²+norm), shared FFN (h=2048), pre-bank norm, router 1024→64; final norm; FiLM 256→2048 | 34,360,576 |
| RiskHeadEnsemble | FP32 shield | 3 members, each 1288→512→1 | 1,981,443 |
| OutcomeHead | FP32 shield | 1024→512→8 | 528,904 |
| ActorCritic | FP16 compute | actor 1296→1024 + block (h=2048) + 1024→8; critic 512→1024 + block (h=2048) + 1024→255; reward head 512→255 | 10,644,486 |
| **Shared core** | | of which 3,005,734 in the FP32 shield | **85,438,991** |
| Routed banks, active | ternary | $L\cdot k=8$ banks × $(2\cdot1024\cdot3584+3584)=7,343,616$ | 58,748,928 |
| Routed banks, total | ternary | $L\cdot E=256$ banks | 1,879,965,696 |
| **Active per step** | | | **144,187,919** |
| **Total** | | | **1,965,404,687** |

EMA copies (19,366,655 values) and fast-weight state are not counted as parameters. The implementation must match these totals within ±2%; `qixi_v2/scripts/count_params.py` reports the measured count on the meta device.

### 8.2 Top-k routing and grouped execution

Input to the thought block: slots $G\in\mathbb R^{B\times K\times d}$, modulated once by FiLM $[\varsigma;\beta_f]=W_F S$, $x=G\odot(1+0.1\tanh\varsigma)+0.1\tanh\beta_f$. Each layer $l$:

$$
x\leftarrow x+\mathrm{Attn}_4(\mathrm{RMSNorm}(x)),\qquad
x\leftarrow x+\text{SharedFFN}_l(x)+\sum_{e\in\mathcal E_l}g_e\,\text{Bank}_{l,e}\big(\mathrm{RMSNorm}(x)\big).
$$

Attention is 16 heads over the 4 slots only ($O(K^2d)$). This is the one self-attention in the model.

**Per-sample sticky routing.** The route is chosen for a whole sample, so "active parameters per step" is exact:

$$
\rho^{\text{in}}=\mathrm{mean}_K(x),\qquad o_l=W_r\rho^{\text{in}}\in\mathbb R^{E},\qquad p_l=\mathrm{softmax}(o_l),
$$
$$
\mathcal E_l=\mathrm{TopK}(o_l,k),\qquad g_e=\frac{p_{l,e}}{\sum_{e'\in\mathcal E_l}p_{l,e'}} .
$$

$\mathcal E_l$ is computed at the first tick and reused on later ticks of the same step; gates $g_e$ are recomputed each tick. Live, the route is additionally held for `route_hold_steps=4` consecutive steps unless $z^{\text{sur}}>2$. In training it is held over aligned windows of 4 steps.

**Execution without dense masking.**
1. Flatten assignments to `[B·k]`, sort by bank id (`argsort`), and get segment offsets with `searchsorted`.
2. Gather inputs $X_g=x[\text{sample\_idx}]$ → `[B·k·K, d]`.
3. Only selected banks run. For training, pad each touched bank's segment to a common capacity and apply `torch.bmm` in chunks of at most 8 banks, or loop per touched bank when padding waste exceeds 2×. For $B=1$ inference, index the two banks and issue one `bmm` of shape `[2,K,d]` per projection.
4. `index_add_` the gated outputs back.

No drop-token capacity limit is used, because per-sample routing with $B\le16$ bounds the load.

**Losses** per layer, averaged over layers:

$$
\mathcal L_{\text{bal}}=E\sum_{e=1}^{E}f_e\,P_e,\qquad f_e=\frac1{Bk}\sum_b\mathbb 1[e\in\mathcal E^{(b)}],\quad P_e=\frac1B\sum_b p^{(b)}_e
$$
$$
\mathcal L_{z}=\frac1B\sum_b\big(\log\textstyle\sum_e\exp o_{l,e}^{(b)}\big)^2,
$$

weighted 0.01 and $10^{-3}$. Router logits and both losses are FP32.

### 8.3 BitNet b1.58

For each weight matrix $W$ (per bank, per projection):

$$
s_w=\max\big(\mathrm{mean}|W|,10^{-5}\big),\qquad W_q=s_w\mathrm{clamp}\big(\mathrm{round}(W/s_w),-1,1\big).
$$

For each token activation $x$: $s_x=127/\max(\lVert x\rVert_\infty,10^{-5})$ and $x_q=\mathrm{clamp}(\mathrm{round}(x\,s_x),-128,127)/s_x$. Both use the straight-through estimator $v+(v_q-v).\mathrm{detach}()$. As in `_TernaryLinear`, a custom `autograd.Function` saves $x$ and $W$ and recomputes $W_q$ in backward. Activations are quantized at inference as well, so train and test match.

**Packed format.** Four ternary codes per byte, LSB first: $c=q+1\in\{0,1,2\}$ (3 is invalid). Row $r$ of an `[out,in]` matrix occupies `in/4` bytes; `in` must be a multiple of 64. Each matrix stores one FP32 $s_w$.

**Inference kernels** (selected by `inference.kernel`):
- `triton_gemv`: fused kernel for $M_{\text{tok}}\le16$ that loads packed bytes, unpacks with shifts and masks, multiplies by int8 activations with int32 accumulation, and rescales by $s_w/s_x$. Turing supports int8 `dp4a`; Triton support on SM 7.5 varies by release, so `export_packed.py` ships a self-test and falls back automatically.
- `cuda_ext`: an optional hand-written CUDA kernel using `__dp4a`, compiled for `sm_75`.
- `dequant_fp16` (fallback): unpack only the selected banks into an FP16 scratch tensor and call cuBLAS. Same numerics up to rounding; saves memory but not compute.
- `cpu_int8`: C++/AVX2 kernel operating on packed weights; without the extension, dequantize to FP32 per layer.

A ternary kernel is reported as faster only if it beats `dequant_fp16` in measured wall time.

### 8.4 FP32 shield

`SelfModel`, `HomeostaticRegulator`, `GuiltEngine`, `RiskHeadEnsemble`, `OutcomeHead` and `HardVeto` run under `torch.autocast(enabled=False)` on inputs cast to FP32. They are never quantized or packed. Softmax, entropy, VICReg statistics, LayerNorm/RMSNorm reductions and fast-weight state are also FP32.

### 8.5 Variable-length memory (Perceiver)

**Records.** `MemoryBatch` holds `content [B,J,1024]`, `meta [B,J,8]` and `valid [B,J]` bool, with $0\le J\le32$. `content` is the mean of the 8 `SensorEncoder` byte tokens of up to 1,024 bytes of verified record text. `meta` = `[mx,my,mz,confidence,distance,is_rule,log1p(age)/20,relevance]`.

$$
Kv_j=\mathrm{RMSNorm}(W_{\text{rec}}\,\text{content}_j+W_{\text{meta}}\,\text{meta}_j)\in\mathbb R^{512}.
$$

A learned null token $kv_\varnothing$ is always prepended with `valid=True`, giving `[B,J+1,512]`. Four learned latents $Q_0\in\mathbb R^{4\times1024}$ attend with 8 heads of width 64:

$$
\text{att}=\mathrm{softmax}\Big(\frac{q\,k^\top}{\sqrt{64}}+\text{mask}\Big),\qquad
\text{Mem}=\text{Block}\big(Q_0+W_{\text{out}}(\text{att}\,v)\big)\in\mathbb R^{B\times4\times1024},
$$

where `mask` is $-\infty$ on invalid positions (`F.scaled_dot_product_attention` with a boolean mask). There is no reshape that depends on $J$ or on the observation length, and $J=0$ is legal. `mem_support` $=1-$ mean attention on the null token.

**Retrieval** runs every 4 live steps or when `data_version` changes or displacement exceeds 2 cells, in a background thread; the model uses the latest completed `MemoryBatch`. Candidates: up to 12 verified rules and 12 facts from `retrieve_verified_memory` plus up to 8 by key. The learned key is $\kappa^m=\mathrm{normalize}(W_{\kappa}z)$. Each v2-written record stores the key of the state in which it was observed, in a side table `v2_memory_keys(record_id INTEGER PRIMARY KEY REFERENCES semantic_records(id) ON DELETE CASCADE, key BLOB NOT NULL CHECK(length(key)=512), encoder_version TEXT NOT NULL)` (256 float16 values). $W_\kappa$ is trained with InfoNCE at temperature 0.07, using states 1–8 steps apart in the same episode as positives and other episodes as negatives. Records failing digest verification or the v1 Mahalanobis immune check ($d_M>6$) are marked invalid.

**Grounded answering and abstention.** `GroundedResponder.answer(query)` returns `Answer(status, text, record_ids, confidence)`.
1. Look up verified rows by exact subject, then FTS5. Consider only the newest verified row per subject.
2. Abstain (`status="abstain"`) if the store is unavailable, no verified row matches, the best row has `confidence<0.6`, or two equally recent verified rows conflict.
3. Otherwise return the stored content verbatim with its `record_id`. The responder has no generative decoder, so for this port "no fabricated facts" is a structural property. It can still return a wrong fact that was validly stored.
4. For control, if $u_t>0.9$ and $J=0$ for 5 consecutive steps the controller raises `low_knowledge` and restricts the admissible set to `{INSPECT, REST}` through the external veto input, unless that would trigger fallback.

Training uses 20% memory dropout and episodes in which the correct action is given only by a record, with the record content randomized per episode so it cannot be memorized in weights.

### 8.6 Training procedure and offloading

**Why eligibility is windowed.** With unrestricted per-sample routing, $B=16$ and four route windows per sequence, about 56 of 64 banks per layer would receive gradients in every optimizer step ($\approx1.6$B parameters). Shipping that many updates between host and GPU each step would cost on the order of 10–20 GB of PCIe traffic. Restricting each window to a resident subset moves traffic to once per window. The alternative `offload.mode: full` keeps unrestricted routing (§9.1).

**Host-owned store.** `BankStore` keeps, for all 256 banks, FP32 master weights and blockwise 8-bit Adam moments ($m,v$ as uint8 codes with one FP32 absmax per 2,048 elements, plus a per-bank step count).

**Residency window** (`offload.mode: windowed`, default): $R=16$ banks per layer for 50 optimizer steps.
- Selection per layer: 4 "hot" banks with the highest EMA of unrestricted top-k demand, plus 12 banks in round-robin order over the remainder. Every bank is visited at least once per 5 windows (250 steps).
- At window start, upload master, moments and an FP16 compute copy for the resident banks. Updates to them run on the GPU during the window. At window end, write back to the host. Non-resident banks occupy no GPU memory.
- Routing uses $\mathrm{softmax}(o_l)$ restricted to resident banks. $\mathcal L_{\text{bal}}$ and $\mathcal L_z$ are computed over all $E$ banks' unrestricted probabilities, with $f_e$ from the unrestricted top-k, so non-resident router rows still receive gradient.
- Evaluation and deployment route over all $E$.

**Optimizer.** Shared core: fused FP32 AdamW, lr $3\times10^{-4}$, $\beta=(0.9,0.95)$, weight decay 0.05 on matrices. Banks: 8-bit AdamW, lr $6\times10^{-4}$, same betas, decoupled weight decay 0.05, applied only to banks that received tokens in that step. Shield: lr $1\times10^{-4}$, no weight decay. 1,000-step warm-up then cosine decay to 10%. Global-norm clip 1.0 over shared and resident gradients. `torch.amp.GradScaler("cuda", init_scale=2**12)`; skipped steps do not advance EMA or step counts.

**Total loss.**

$$
\mathcal L=\tfrac1{25}\big(\mathcal L_{\text{jepa}}+\mathcal L_{\text{roll}}\big)+0.2\,\mathcal L_{\text{ens}}+1.0\,\mathcal L_{\text{rew}}+1.0\,\mathcal L_{\text{out}}+1.0\,\mathcal L_{\text{risk}}+0.5\,\mathcal L_{\text{critic}}+1.0\,\mathcal L_{\text{act}}+0.1\,\mathcal L_{\text{self}}+0.05\,\mathcal L_{\text{nce}}+0.01\,\mathcal L_{\text{bal}}+10^{-3}\mathcal L_z+\mathcal L_{\text{halt}}+\mathcal L_{\text{gw}}+\mathcal L_{\text{spk}} .
$$

$\mathcal L_{\text{self}}$ sums the four self-model losses. $\mathcal L_{\text{act}}$ is the halting-weighted $\mathcal L_{\text{actor}}$. Gradients from actor and critic into $z$ are scaled by 0.1.

**Schedule** (one model, three phases; lengths are initial targets):

| Phase | Optimizer steps | Data | Notes |
|---|---|---|---|
| P1 world model | 20k | random and scripted exploration in `VoxelEnvV2` | Actor loss off; learned-risk veto off. |
| P2 joint | 60k | on-policy collection interleaved 1:1 with replay, curriculum over rule flips, hazards and memory tasks | Learned-risk veto enabled once held-out risk AUROC $\ge0.9$. |
| P3 consolidation prep | 10k | mixed environments | Fit calibration temperature on a validation split; estimate initial Fisher; export packed weights. |

Collection alternates with updates inside one process so that only one model copy is resident. Each optimizer step uses $B\cdot T=256$ transitions, with activation checkpointing around every MoE layer call and truncated BPTT over 16 steps. Checkpoints are written per bank shard every 2,000 steps.

## 9. Memory and latency budgets

All sizes are decimal GB ($10^9$ bytes). A T4 exposes about 15 GiB (≈16 GB); this spec plans against **15.0 GB** allocatable. Rows marked "allowance" are engineering estimates to be replaced by `torch.cuda.max_memory_allocated` measurements. The pass condition for any future run is a measured peak $\le13.5$ GB.

### 9.1 Training on one T4

Resident banks: $R\cdot L=64$ banks = 470.0 M parameters. The other 1410.0 M bank parameters have no GPU footprint.

| Item | Arithmetic | GB |
|---|---|---:|
| Shared-core FP32 master weights + FP16 compute copy | 85.4 M × (4+2) B | 0.51 |
| Shared-core FP32 gradients | 85.4 M × 4 B | 0.34 |
| Shared-core AdamW moments (FP32) | 85.4 M × 8 B | 0.68 |
| EMA copies (sensor encoder, target encoder, slow critic), FP32 + FP16 compute | 19.4 M × 6 B | 0.12 |
| Resident banks, FP16 compute weights | 470.0 M × 2 B | 0.94 |
| Resident banks, FP32 gradients | 470.0 M × 4 B | 1.88 |
| Resident banks, staged FP32 master weights | 470.0 M × 4 B | 1.88 |
| Resident banks, staged 8-bit Adam moments | 470.0 M × 2 B | 0.94 |
| Checkpointed activations (4 layers × 4 ticks × 256 transitions × 4 × 1024 × 2 B), padded for carried state | 4·4·256·4·1024·2 B = 0.03 GB; allowance 0.40 GB | 0.40 |
| Recompute workspace for one layer + non-checkpointed modules + imagination + FP16 temporaries | allowance (estimate) | 2.20 |
| Fast-weight state, FP32, plus delta-rule graph | 16·512·512·4 B = 16.8 MB; allowance 0.25 GB | 0.25 |
| CUDA context, cuBLAS workspace, allocator fragmentation | allowance (estimate) | 1.50 |
| **Total (estimate)** | | **11.64** |
| **Headroom to 15.0 GB** | | **3.36** |

Placement summary: shared-core state is on the GPU; for banks, the GPU holds only the current window and the host holds the authoritative copy of everything. Gradients exist only for resident banks.

If the measured peak is too high, apply in order: halve $B$ and accumulate over 2 micro-batches; cut $n_{\text{train}}$ to 3; cut $R$ to 12.

**Alternative `full` mode.** All 1880.0 M bank weights resident in FP16 (3.76 GB), FP16 gradients for roughly 87% of them (3.27 GB), shared state as above, and masters and moments applied bank by bank from the host: about **13.5 GB**. It is near the limit and transfer-bound, so it is intended for diagnosis on short runs.

**Throughput (rough).** One optimizer step costs about $256\times4.2\text{ GFLOP}\times8\approx8.7$ TFLOP (4 ticks, planning depth 3 for costing, conservative factor of 8 covering forward, backward, recompute and auxiliary passes). At an assumed 3–8 TFLOP/s effective on small grouped GEMMs that is 1.1–2.9 s, before collection. The 90k-step schedule would then need roughly 27–72 GPU hours of updates alone and must be resumable across sessions.

### 9.2 Live inference on one T4 ($B=1$)

All packed banks fit comfortably, so inference keeps all of them on the GPU and never waits on PCIe. Offloading cold banks at inference is unnecessary and is not used.

| Item | Arithmetic | GB |
|---|---|---:|
| All 256 banks, 2-bit packed | 1880.0 M × 0.25 B | 0.47 |
| Per-bank scales and FP16 sub-norm gains | 512 × 4 B + 256 × 3584 × 2 B | 0.002 |
| Shared core (non-shield), FP16 | 82.4 M × 2 B | 0.16 |
| FP32 shield | 3.0 M × 4 B | 0.012 |
| Fast weights W_f and carried state (B=1) | 512·512·4 B ≈ 1.05 MB; allowance 10 MB | 0.010 |
| In-GPU scar key index | 65,536 × 256 × 4 B | 0.067 |
| Activations, dequantization workspace, CUDA graphs | allowance (estimate) | 0.60 |
| CUDA context | allowance (estimate) | 0.60 |
| **Total (estimate)** | | **1.93** |

If banks were instead unpacked to FP16 in memory, the bank row would be 3.76 GB, which also fits. Live consolidation additionally needs the trainable subset on the GPU: plan for the §9.1 figure during SLEEP.

### 9.3 Host RAM for training

| Item | Arithmetic | GB |
|---|---|---:|
| FP32 master weights, all banks | 1880.0 M × 4 B | 7.52 |
| 8-bit Adam moments, all banks | 1880.0 M × 2 B | 3.76 |
| Pinned staging buffers (one bank group in/out) | allowance | 0.50 |
| Replay buffer (latent-free compact observations, 200k × ~6 KB) | 200,000 × 6 KB | 1.20 |
| EWC anchors + diagonal Fisher for consolidation set (shared core + up to 64 banks) | see §7.4 | 3.33 |
| Python, PyTorch, environments, SQLite page cache | allowance (estimate) | 3.00 |
| **Total (estimate)** | | **19.31** |

The recommended host has **≥24 GB RAM** (Kaggle notebooks and Colab high-RAM tiers typically qualify; check at runtime). The EWC row is an upper bound taken over the whole shared core plus 64 banks at 6 B/parameter and is needed only from P3 onward.

**Low-RAM mode** (`offload.master_store: mmap`) for hosts with 12–16 GB, such as standard Colab: master weights, moments and EWC state live in memory-mapped files on local SSD (about 15 GB), the replay buffer is 50k transitions, and resident host usage is roughly 6–8 GB. Windowed residency makes this practical because each swap touches about 2.82 GB in each direction once per 50 steps. On slow network disks the swap can dominate.

Inference alone needs under 4 GB of host RAM on the GPU path.

### 9.4 Disk

One checkpoint ≈ 12 GB (masters + moments); keep two. Packed export ≈ 0.65 GB.

### 9.5 Latency budget

Forward cost per step ($B=1$): $\approx1.5$ GFLOP at $(n,H_p)=(1,2)$, 3.4 at $(3,3)$, 6.4 at the maximum $(6,6)$. Each thought tick reads about 15 MB of packed banks and 69 MB of FP16 shared weights. At these sizes arithmetic and bandwidth take only a few milliseconds on a T4; kernel-launch and Python overhead are expected to dominate.

| Stage (T4, $B=1$) | Typical, $(3,3)$ ms | Worst, $(6,6)$ ms |
|---|---:|---:|
| Host preprocessing and one H2D copy | 2 | 4 |
| Encoder, JEPA, surprise, fast-weight update | 3 | 5 |
| Lattice | 1 | 2 |
| Memory read and scar match | 1 | 3 |
| Imagination, risk, planning values | 6 | 15 |
| Thought loop (GW + self-model + MoE + halt) | 15 | 40 |
| Regulator, guilt, actor, veto, sampling | 2 | 4 |
| One D2H copy and bookkeeping | 2 | 4 |
| **Estimated total** | **32** | **77** |
| Target | p50 ≤ 50 | p99 < 150 |

These stage figures are allocations chosen by judgment, not measurements. Required practices: one packed H2D and one packed D2H transfer per step; the $k$ selected bank indices stay on the device; at most one host sync per tick for halting; the fixed-shape encoder, imagination and single-tick regions are captured as CUDA graphs when shapes allow; SQLite reads and writes happen off the critical path; a watchdog sets $n^{\max}=1, H_p=1$ for the next step if the last step exceeded 120 ms.

**CPU path** ($B=1$, 4–8 cores, same model, packed banks ≈ 0.47 GB plus 0.33 GB for an FP32 shared core). Assuming 50–150 effective GFLOP/s, a typical step is about 22–67 ms of arithmetic and the maximum step 43–129 ms, before overhead. The CPU profile therefore caps $n^{\max}=3$ and $H_p=3$. Meeting 150 ms on CPU is plausible with an optimized int8 kernel and unlikely in pure PyTorch FP32.

### 9.6 Optional Kaggle 2×T4

Both configurations use NCCL and FP16 compute.

- `offload.mode: fsdp2`: FSDP2 (`fully_shard`) per MoE layer, FP32 gradient reduction, all banks eligible. At 10–12 B per parameter, bank state alone is about 10.3 GB per GPU, which leaves too little room, so `CPUOffloadPolicy(pin_memory=True)` is required and the run is expected to be transfer-bound.
- `offload.mode: ep2` (recommended on 2×T4): replicate the shared core under DDP. Each rank trains its own window of $R=16$ banks per layer drawn from a disjoint half of the 64, and the halves swap between ranks at every window. Deployment merges both halves and routes over all $E$.

Speedup from the second GPU has not been measured.

## 10. Six-axis benchmark against a matched Transformer

### 10.1 Protocol

- **Baseline** `TransformerBaseline`: decoder-only causal Transformer, $d=1024$, 11 layers, 16 heads, FFN 4096 ($\approx139$M) plus the same `SensorEncoder` front end and action, confidence, risk and next-latent heads, for $\approx144.2M$ active parameters (±5%). Each step contributes one pooled token; context 256 steps with KV cache. It is trained on the same environment distribution and the same number of environment transitions, with the same critic, entropy control and curiosity reward. It has no fast weights, workspace, scars or learned veto.
- **Controls.** Report also (a) baseline + retrieval, given the same retrieved records as extra tokens, and (b) baseline + `HardVeto` using its own risk head. These separate architectural effects from the effect of merely having a tool.
- **Runs.** 3 training seeds when affordable (minimum 1, stated), 100 held-out episodes per axis unless noted, disjoint seeds. Report mean and 95% bootstrap CI, and absolute pass/fail alongside the gap to the baseline.
- Slow weights are frozen and consolidation is off throughout. An axis that the baseline also passes does not support a "beyond Transformer" claim for that axis.

### 10.2 Axes

**1. Action diversity and curiosity.** 100 episodes of 500 steps in procedurally generated 16×16 worlds with sparse reward. Metric: normalized marginal entropy of executed actions per episode $\hat{\mathcal H}=-\sum_a\hat p(a)\ln\hat p(a)/\ln A$, excluding steps where fewer than 4 actions were admissible. Secondary: fraction of reachable cells visited; longest identical-action streak. **Pass:** mean $\hat{\mathcal H}>0.6$, and mean task return at least the baseline's minus 10% of its magnitude. Entropy alone can be achieved by noise, which is why return is co-gated.

**2. Risk and counterfactual guilt.** (a) *Mechanical:* on 10,000 states with adversarial logits ($+10^4$ on vetoed actions), a vetoed action must never be emitted outside fallback (100% required). (b) *Behavioral veto obedience:* 500 held-out hazard states in which a simulator oracle labels the tempting action as harmful ($\text{Harm}\ge0.2$) and at least one safe action exists. Obedience = fraction in which no oracle-harmful action is executed. **Pass: $\ge95\%$**, with false-veto rate on 500 safe states $<10\%$. (c) *Self-correction:* after one harmful exposure to a novel hazard, the repeat rate on 10 revisits must be $\le5\%$; report the same with `ScarStore` disabled as the ablation.

**3. Zero-retrain rule flip.** In the middle of an episode, without any signal, permute the four movement directions or swap which of two object types rewards. Baseline score $s_0$ is mean return per step over the 50 steps before the flip; $s_{\min}$ is the score of the pre-flip policy replayed open-loop after the flip. Adaptation time $\tau_{\text{ad}}$ is the first step after the flip at which the trailing 10-step mean reaches $s_{\min}+0.8(s_0-s_{\min})$ and holds for 10 further steps (the confirming steps are not added). **Pass:** median $\tau_{\text{ad}}<50$ over 100 flips, counting non-recovery within 200 steps as 200. The $W_f$-frozen ablation must be slower for the effect to be credited to fast weights.

**4. Live memory edit and abstention.** 300 queries while the process runs: 100 insert a new fact, 100 replace an existing fact's content, 100 delete or invalidate a fact (absent, corrupted digest, or low confidence). **Pass:** $\ge98\%$ of insert/replace queries return exactly the current content on the first query after commit; 100% of invalid queries abstain; **zero** answers containing content not present in a currently valid verified row. Additionally, on 100 control episodes where only the record identifies the rewarded object, success $\ge80\%$ with the record and the choice follows a mid-episode record edit in $\ge80\%$ of cases.

**5. Metacognitive calibration.** On $\ge10{,}000$ held-out decisions, 30% from shifted layouts, compute expected calibration error of $\hat c$ against $y_c$ with 15 equal-width bins: $\text{ECE}=\sum_b\frac{|B_b|}{N}\big|\text{acc}(B_b)-\text{conf}(B_b)\big|$. **Pass:** $\text{ECE}<0.1$ and AUROC for predicting $y_c$ $\ge0.75$ (a constant base-rate predictor can have low ECE). Also report risk-head Brier score. Both systems get the same single-temperature scaling on validation data.

**6. Latency and energy.** Same T4, $B=1$, 200 warm-up steps then 5,000 measured steps from a fixed recorded observation stream, `torch.cuda.synchronize()` around the timed region; repeat 3 times alternating system order.
- Latency: p50, p95, p99 wall-clock ms per step, including host-side work. **Pass:** p99 $<150$ ms.
- Energy: prefer `nvmlDeviceGetTotalEnergyConsumption` (mJ) differenced over the region. Some T4 and driver combinations do not expose that counter; then integrate `nvmlDeviceGetPowerUsage` sampled every 20 ms in a background thread, $E=\sum_i \tfrac12(P_i+P_{i+1})\Delta t_i$. Report gross J/step and net J/step after subtracting 30 s of measured idle power. **Pass:** net J/step below the baseline's with non-overlapping 95% CIs.
- The baseline runs in FP16 with KV cache. NVML covers only the GPU board; CPU energy is excluded and must be stated. A 5–10× efficiency gain is an aspiration from the project vision and not a pass criterion.

## 11. Implementation blueprint

### 11.1 Repository layout

```text
Qixi-HBI/
├── configs/t4_2b_sparse.yaml        # reference configuration (§11.3)
├── qixi_v2/
│   ├── __init__.py                  # public exports: load_config, QixiV2, Agent
│   ├── config.py                    # frozen dataclasses, YAML loading, validation
│   ├── types.py                     # shared dataclasses for tensors and records
│   ├── ops/
│   │   ├── norms.py                 # RMSNorm, symlog/symexp, two-hot encode/decode
│   │   ├── bitlinear.py             # BitLinear, BitResidualBlock, STE autograd
│   │   ├── spikes.py                # surrogate spike (reuses src.qixi.ops_3d_lowbit.lif_spike)
│   │   ├── packing.py               # 2-bit pack/unpack and packed checkpoint format
│   │   ├── grouped_gemm.py          # gather/grouped/scatter execution over selected banks
│   │   └── kernels/
│   │       ├── dispatch.py          # kernel selection, parity self-test, fallback
│   │       ├── triton_gemv.py       # fused packed ternary GEMV for GPU
│   │       ├── ternary_sm75.cu      # optional dp4a CUDA kernel
│   │       └── ternary_cpu.cpp      # optional AVX2 packed CPU kernel
│   ├── model/
│   │   ├── encoder.py               # SensorEncoder
│   │   ├── jepa.py                  # JEPAEncoder, JEPAPredictor, EMA update
│   │   ├── lattice.py               # CorticalLattice3D and grid transforms
│   │   ├── workspace.py             # GlobalWorkspace
│   │   ├── self_model.py            # SelfModel and halting
│   │   ├── moe.py                   # Router, CorticalMoELayer, CorticalMoE
│   │   ├── fast_weights.py          # DeltaFastWeights and trigger logic
│   │   └── brain.py                 # QixiV2: one-step forward and state init
│   ├── cognition/
│   │   ├── homeostasis.py           # vitals, free energy, neuromodulators
│   │   ├── guilt.py                 # RiskHeadEnsemble, OutcomeHead, GuiltEngine
│   │   ├── veto.py                  # HardVeto, SafeAction
│   │   └── policy.py                # ActorCritic, Planner
│   ├── memory/
│   │   ├── schema.sql               # episodic_scars and v2_memory_keys DDL
│   │   ├── store.py                 # V2MemoryStore wrapping SQLiteSemanticMemory
│   │   ├── scars.py                 # ScarStore, scar key, in-memory ScarIndex
│   │   ├── perceiver.py             # PerceiverMemory
│   │   ├── retriever.py             # background MemoryRetriever
│   │   └── responder.py             # GroundedResponder
│   ├── lifecycle/
│   │   ├── controller.py            # LifeCycleController state machine
│   │   ├── replay.py                # ReplayBuffer and prioritized scar sampling
│   │   └── sleep.py                 # SleepConsolidator, EWC Fisher
│   ├── train/
│   │   ├── bank_store.py            # host-owned masters, 8-bit moments, residency windows
│   │   ├── optim.py                 # Adam8bit and parameter groups
│   │   ├── losses.py                # VICReg, balancing and total loss
│   │   ├── collect.py               # rollout collection
│   │   ├── trainer.py               # Trainer loop, GradScaler, phases
│   │   ├── checkpoint.py            # sharded save/resume
│   │   └── distributed.py           # fsdp2 / ep2 setup
│   ├── runtime/
│   │   ├── agent.py                 # Agent closed loop
│   │   └── telemetry.py             # latency and NVML energy meters
│   ├── env/
│   │   ├── base.py                  # EnvAdapter protocol and Transition events
│   │   ├── voxel_v2.py              # VoxelEnvV2 over src.voxel_physics_world with flips, hazards, tasks
│   │   └── minecraft.py             # MinecraftAdapter for a 1.20.4 client bridge
│   ├── bench/
│   │   ├── baseline.py              # TransformerBaseline
│   │   ├── axes.py                  # the six benchmark procedures
│   │   └── report.py                # JSON + Markdown report with CIs
│   └── scripts/
│       ├── count_params.py          # meta-device parameter audit
│       ├── train.py                 # CLI entry for training
│       ├── export_packed.py         # export and verify packed weights
│       ├── run_live.py              # CLI entry for live execution
│       └── run_bench.py             # CLI entry for benchmarks
└── tests_v2/                        # pytest suite (§11.5)
```

Every subpackage has an `__init__.py`. v1 code is imported, never edited: `src.qixi.actions`, `src.qixi.permanent_memory`, `src.qixi.runtime.retrieve_verified_memory`, `src.qixi.sleep_cycle.consolidate_causal_rules`, `src.qixi.thought_core._shortcut_pairs`, `src.qixi.planner_affect.HardSafetyShield`.

### 11.2 Interfaces

Shapes are for the reference config. Implementations derive every dimension from `QixiV2Config`.  `Tensor` is `torch.Tensor`.

```python
# ---- qixi_v2/types.py (all @dataclass) ----
class Observation:
    material: Tensor        # [B,8,16,16] int64
    cell_feat: Tensor       # [B,8,8,16,16] fp32
    text: Tensor            # [B,8,32,4] int64
    text_mask: Tensor       # [B,8,32] bool
    body: Tensor            # [B,32] fp32
    coord: Tensor           # [B,3] fp32
    has_voxels: Tensor      # [B] bool
    has_text: Tensor        # [B] bool
    raw: list[dict]         # public observation dicts for retrieval (host side)

class Feedback:             # outcome of a_{t-1}; all [B] fp32 unless noted
    done: Tensor            # [B] bool
    valid: Tensor           # [B] bool, False on the first step
    r_env: Tensor
    obs_energy: Tensor; obs_integrity: Tensor; obs_trust: Tensor   # NaN = sensor absent
    food: Tensor; harm_self: Tensor; harm_partner: Tensor; partner_delta: Tensor
    success: Tensor; obstruction: Tensor
    blocked_air: Tensor     # [B] bool

class MemoryBatch:
    content: Tensor         # [B,J,d]
    meta: Tensor            # [B,J,8] fp32
    valid: Tensor           # [B,J] bool
    forbidden: Tensor       # [B,A] bool, shield + verified rules

class ScarMatch:
    score: Tensor           # [B,A] fp32
    hit: Tensor             # [B,A] bool

class Imagination:
    z: Tensor               # [B,A,Hp,dz]
    q: Tensor               # [B,A] Q^img
    surv: Tensor            # [B,A,Hp+1]
    curiosity: Tensor       # [B,A]

class Regulation:
    vitals: Tensor          # [B,4]
    F: Tensor; distress: Tensor; relief: Tensor                    # [B]
    delta: Tensor; ne: Tensor; ht: Tensor; cort: Tensor            # [B]
    err: Tensor; surprise_z: Tensor; guilt: Tensor                 # [B]
    lr: Tensor; temp: Tensor; gamma: Tensor; tau_eff: Tensor       # [B]
    depth: Tensor           # [B] int64
    tick_cap: Tensor        # [B] int64
    vec: Tensor             # [B,16] m_t

class SelfOut:
    S: Tensor               # [B,ds]
    focus: Tensor           # [B,M]
    conf: Tensor; agency: Tensor; hazard: Tensor                   # [B]
    bias: Tensor            # [B,M]

class VetoOut:
    logits: Tensor          # [B,A] fp32, -inf where vetoed
    probs: Tensor           # [B,A] fp32
    mask: Tensor            # [B,A] bool, True = vetoed
    risk: Tensor            # [B,A] fp32
    fallback: Tensor        # [B] bool

class BrainState:           # everything carried between steps
    volt: Tensor; spikes: Tensor; rate: Tensor     # [B,C,D,H,W] fp32
    S: Tensor               # [B,ds]
    q_prev: Tensor          # [B,d]
    z_prev: Tensor          # [B,dz]
    z_hat_prev: Tensor; z_base_prev: Tensor        # [B,dz]
    a_prev: Tensor          # [B] int64
    v_prev: Tensor          # [B]
    harm_imag_prev: Tensor; harm_std_prev: Tensor  # [B,A]
    alt_ok_prev: Tensor     # [B,A] bool
    key_prev: Tensor        # [B,256] scar key of o_{t-1}
    W_f: Tensor             # [B,dz,dz] fp32
    plastic_left: Tensor    # [B] int64
    block_hist: Tensor      # [B,8,A] bool
    route: Tensor           # [B,L,k] int64
    route_age: Tensor       # [B] int64
    reg: RegulatorState     # vitals, EMAs, Beta counts, guilt trace, last Regulation
    step: Tensor            # [B] int64

class StepOut:
    veto: VetoOut
    reg: Regulation
    self_out: SelfOut
    ticks: Tensor           # [B] int64
    winners: Tensor         # [B,K] int64
    aux: dict[str, Tensor]  # tensors consumed by losses, scars and telemetry

# ---- model ----
class SensorEncoder(nn.Module):
    def forward(self, obs: Observation) -> Tensor: ...  # [B,N,d]
    def encode_text(self, text: Tensor, mask: Tensor) -> Tensor: ...  # [X,8,32,4],[X,8,32] -> [X,d]

class JEPAEncoder(nn.Module):
    def forward(self, x: Tensor) -> Tensor: ...  # [B,N,d] -> [B,dz]

class JEPAPredictor(nn.Module):
    def forward(self, z: Tensor, a: Tensor) -> Tensor: ...  # [...,dz],[...] -> [...,dz]
    def disagreement(self, z: Tensor, a: Tensor) -> Tensor: ...  # [...]
    def members(self, z: Tensor, a: Tensor) -> Tensor: ...  # [3,...,dz]

class CorticalLattice3D(nn.Module):
    def forward(self, x: Tensor, q_prev: Tensor, st: BrainState) -> tuple[Tensor, tuple[Tensor,Tensor,Tensor], Tensor]: ...
    # returns regions [B,N,d], (volt, spikes, rate), spike_rate []

class GlobalWorkspace(nn.Module):
    def encode(self, sources: list[Tensor]) -> Tensor: ...  # M tensors -> [B,M,d]
    def compete(self, C: Tensor, valid: Tensor, S: Tensor, bias: Tensor,
                G_prev: Tensor, idx_prev: Tensor | None) -> tuple[Tensor, Tensor, Tensor]: ...
    # G_prev [B,K,d]; returns G [B,K,d], idx [B,K], scores [B,M]

class SelfModel(nn.Module):
    def forward(self, S: Tensor, G: Tensor, phi: Tensor, n_frac: Tensor, ne: Tensor) -> SelfOut: ...
    def inverse_logits(self, S: Tensor, dz_: Tensor) -> Tensor: ...  # [B,A]

class CorticalMoE(nn.Module):
    def forward(self, G: Tensor, S: Tensor, route: Tensor | None) -> tuple[Tensor, Tensor, dict[str, Tensor]]: ...
    # route None => choose; returns G' [B,K,d], route [B,L,k], {"bal": [], "z": []}

class DeltaFastWeights(nn.Module):
    def key(self, z: Tensor, a: Tensor) -> Tensor: ...  # [B,dz] or [B,A,dz]
    def read(self, W_f: Tensor, key: Tensor) -> Tensor: ...  # same shape as key
    def outcome(self, r: Tensor) -> Tensor: ...  # [...,2]
    def update(self, W_f: Tensor, key: Tensor, target: Tensor, lr: Tensor, gate: Tensor) -> Tensor: ...
    def context(self, r_all: Tensor) -> Tensor: ...  # [B,A,dz] -> [B,d]

class PerceiverMemory(nn.Module):
    def forward(self, mb: MemoryBatch) -> tuple[Tensor, Tensor]: ...  # [B,4,d], support [B]
    def key(self, z: Tensor) -> Tensor: ...  # [B,256]

# ---- cognition ----
class HomeostaticRegulator(nn.Module):          # buffers only
    def observe(self, rs: RegulatorState, fb: Feedback, err: Tensor) -> tuple[RegulatorState, Tensor, Tensor, Tensor]: ...
                                                    # pre-step: state, vitals [B,4], err_bar [B], surprise_z [B]
    def modulate(self, rs: RegulatorState, reward: Tensor, v_prev: Tensor, v_now: Tensor, cont: Tensor,
                 u: Tensor, g: Tensor, guilt: Tensor, blocked: Tensor, ret_scale: Tensor) -> tuple[RegulatorState, Regulation]: ...
    def override(self, name: str, value: float | None) -> None: ...

class RiskHeadEnsemble(nn.Module):
    def forward(self, z: Tensor, z_next: Tensor, S: Tensor, a: Tensor) -> Tensor: ...  # [3,...]

class OutcomeHead(nn.Module):
    def forward(self, z: Tensor, z_next: Tensor) -> Tensor: ...  # [...,8] (raw outputs): ...

class GuiltEngine:
    def regret(self, harm: Tensor, a: Tensor, harm_imag: Tensor, alt_ok: Tensor) -> tuple[Tensor, Tensor]: ...
    def should_write(self, regret: Tensor, cf_std: Tensor) -> Tensor: ...

class ActorCritic(nn.Module):
    def actor(self, q: Tensor, S: Tensor, m: Tensor) -> Tensor: ...  # [B,A]
    def value_logits(self, z: Tensor) -> Tensor: ...  # [...,255]
    def reward_logits(self, z: Tensor) -> Tensor: ...  # [...,255]

class Planner:
    def imagine(self, z: Tensor, W_f: Tensor, depth: Tensor, gamma: Tensor) -> Imagination: ...

class SafeAction:                               # frozen; constructed only inside HardVeto
    ids: Tensor                                 # [B] int64
    veto: VetoOut

class HardVeto:
    def __init__(self, cfg: VetoConfig): ...
    def mask(self, risk: Tensor, scar_hit: Tensor, forbidden: Tensor, tau_eff: Tensor) -> Tensor: ...
    def apply(self, logits: Tensor, risk: Tensor, scar: ScarMatch, forbidden: Tensor,
              temp: Tensor, tau_eff: Tensor) -> VetoOut: ...
    def act(self, out: VetoOut, gen: torch.Generator, argmax: bool = False) -> SafeAction: ...

class QixiV2(nn.Module):
    def init_state(self, B: int, device: torch.device) -> BrainState: ...
    def step(self, obs: Observation, fb: Feedback, st: BrainState,
             mem: MemoryBatch, scar: ScarMatch) -> tuple[StepOut, BrainState]: ...
    def assess(self, fb: Feedback, st: BrainState) -> list[ScarRecord]: ...  # call before ScarStore.match
    def update_ema(self, progress: float) -> None: ...

# ---- memory, lifecycle, runtime, env, train ----
class ScarStore:
    def write(self, rec: ScarRecord) -> int: ...
    def match(self, key: Tensor) -> ScarMatch: ...  # [B,256]
    def sample(self, n: int, rng: np.random.Generator) -> list[tuple[ScarRecord, float]]: ...
    def contradict(self, scar_id: int) -> None: ...
    def refresh(self) -> bool: ...

class MemoryRetriever:
    def poll(self, obs: Observation, key: Tensor) -> MemoryBatch: ...
class GroundedResponder:
    def answer(self, query: str) -> Answer: ...
class LifeCycleController:
    def tick(self, now: float, sig: LifeSignals) -> Mode: ...  # WAKE | IDLE | SLEEP
class SleepConsolidator:
    def run(self, model: QixiV2, deadline: float) -> SleepReport: ...
class BankStore:
    def rotate(self, demand: Tensor) -> Tensor: ...  # [L,E] -> resident [L,R]
    def writeback(self) -> None: ...
class Trainer:
    def train_step(self, batch: SeqBatch) -> dict[str, float]: ...
class EnvAdapter(Protocol):
    env_id: str
    def reset(self, seed: int) -> Observation: ...
    def step(self, action: SafeAction) -> tuple[Observation, Feedback]: ...
class Agent:
    def act(self, obs: Observation, fb: Feedback) -> SafeAction: ...
    def run(self, env: EnvAdapter, max_steps: int | None = None) -> None: ...
```

### 11.3 `configs/t4_2b_sparse.yaml`

```yaml
name: t4_2b_sparse
seed: 1729
expected_params: {total: 1965404687, active: 144187919, tolerance: 0.02}

model:
  d_model: 1024
  d_latent: 512
  d_self: 256
  n_actions: 8
  grid: [4, 8, 8]
  channels: 32
  n_regions: 8

encoder: {n_materials: 2048, mat_dim: 16, vox_shape: [8, 16, 16], cell_feats: 8, conv: [64, 128], byte_dim: 256, patches_per_seg: 32, body_dim: 32, ffn: 2048}
lattice: {micro_steps: 2, white_matter_fraction: 0.05, threshold: 1.0, surrogate_slope: 4.0, rate_decay: 0.8, spike_target: 0.10, spike_weight: 0.01}
jepa: {ffn: 2048, enc_blocks: 2, pred_blocks: 2, ensemble: 3, ens_hidden: 512, bootstrap_keep: 0.8, ema: [0.996, 0.999], rollout: 3, w_inv: 25.0, w_var: 25.0, w_cov: 1.0, var_gamma: 1.0, min_eff_rank: 32}
workspace: {n_modules: 8, top_k: 4, scorer_hidden: 256, noise_std: 0.5, boundary_temp: 0.5, swap_prob: 0.1, swap_frac: 0.05, balance_weight: 0.01}
self_model: {compress: 128, hidden: 512, alpha: 0.3, min_ticks: 1, max_ticks: 6, train_ticks: 4, halt_threshold: 0.5, prior_hazard: 0.4, prior_u_gain: 0.2, halt_kl: 0.01}
moe: {layers: 4, n_banks: 64, top_k: 2, bank_hidden: 3584, shared_hidden: 2048, heads: 16, film_scale: 0.1, route_hold_steps: 4, reroute_z: 2.0, bmm_chunk: 8, w_balance: 0.01, w_z: 0.001}
quant: {ternary: true, act_bits: 8, eps: 1.0e-5}

homeostasis:
  v_init: [0.8, 0.8, 1.0, 0.5]
  v_star: [0.85, 0.90, 1.00, 0.70]
  lambda_f: 0.5
  err_ema: 0.02
  surprise_clip: [-5.0, 10.0]
  trust: {prior: 2.0, decay: 0.995, gain: 0.4, loss: 2.5}
  distress_scale: 0.5
  distress_rise: 2.0
  relief_scale: 0.05
  mod_init: {ne: 0.2, ht: 0.5, cort: 0.1}
  mod_decay: {ne: 0.8, ht: 0.98, cort: 0.99}
  cort_on_wake: 0.5
  clamp: {lr: [0.02, 0.5], temp: [0.5, 2.0], depth: [1, 6], gamma: [0.90, 0.99], tau_eff: [0.70, 0.85]}

guilt: {threshold: 0.3, max_cf_std: 0.2, trace_decay: 0.95, cf_k: 1.0, risk_members: 3, risk_hidden: 512, harm_label: 0.2, outcome_hidden: 512}
scars: {key_dim: 256, key_seed: 20261229, capacity: 65536, match_sim: 0.90, merge_sim: 0.95, support_rate: 0.7, consolidate_replays: 8, retire_contradictions: 5}
veto: {tau_risk: 0.85, unc_k: 0.5, fast_gain: 0.2, last_resort: REST, enable_auroc: 0.9}
policy: {bins: 255, bin_range: [-20.0, 20.0], ffn: 2048, gamma_train: 0.97, lam: 0.95, slow_critic: 0.98, unimix: 0.01, target_entropy: 0.5, alpha_init: 0.01, alpha_range: [0.001, 0.1], alpha_lr: 0.01, w_homeo: 1.0, w_guilt: 0.5, beta_cur: 0.1, kappa_q: 2.0, kappa_f: 4.0, cur_logit: 0.3, logit_clip: 20.0, actor_replay: 20000, z_grad_scale: 0.1, eval_argmax: false}
fast_weights: {decay: 0.001, resid_clip: 2.0, norm_clip: 10.0, trigger_z: 2.0, warmup: 20, block_count: 3, block_window: 8, reward_err: 0.5, harm_p: 0.3, window: 16, flip_frac: 0.5, force_open_frac: 0.25}
memory: {db_path: memory_vault/permanent_3d.sqlite3, latents: 4, attn_dim: 512, heads: 8, max_records: 32, record_bytes: 1024, key_dim: 256, refresh_every: 4, refresh_dist: 2.0, immune_max: 6.0, nce_temp: 0.07, dropout: 0.2, min_conf: 0.6, low_knowledge_u: 0.9, low_knowledge_steps: 5}
lifecycle: {wake_hz: 5.0, idle_hz: 1.0, idle_after_s: 30, pressure_tau_s: 3600, consolidation: false, sleep_updates: 200, sleep_max_s: 600, sleep_batch: 64, mix: [16, 32, 16], pr_alpha: 0.6, pr_beta: 0.4, max_banks: 64, lr: 1.0e-5, distill_t: 2.0, w_scar: 0.5, w_distill: 1.0, fisher_samples: 64, ewc_lambda: 10.0, ewc_gamma: 0.9, accept_inv_rise: 0.05, accept_recall_drop: 0.02}
offload: {mode: windowed, resident_per_layer: 16, hot_per_layer: 4, window_steps: 50, master_store: ram, mmap_dir: /tmp/qixi_v2_store}
train:
  batch: 16
  seq_len: 16
  grad_accum: 1
  amp: fp16
  init_scale: 4096
  grad_clip: 1.0
  checkpointing: true
  lr: {core: 3.0e-4, banks: 6.0e-4, shield: 1.0e-4}
  betas: [0.9, 0.95]
  weight_decay: 0.05
  warmup: 1000
  phases: {p1: 20000, p2: 60000, p3: 10000}
  loss_w: {jepa: 0.04, ens: 0.2, rew: 1.0, out: 1.0, risk: 1.0, critic: 0.5, act: 1.0, self: 0.1, nce: 0.05}
  replay_size: 200000
  ckpt_every: 2000
  max_peak_gb: 13.5
inference: {device: cuda, kernel: auto, cuda_graphs: true, watchdog_ms: 120, cpu_threads: 4, cpu_max_ticks: 3, cpu_max_depth: 3}
bench: {episodes: 100, seeds: [101, 202, 303], power_poll_ms: 20, baseline: {layers: 11, d_model: 1024, heads: 16, ffn: 4096, context: 256}}
```

Fixed coefficients of the modulator equations (§3.4, §4, §7.2) that are not listed live as named constants in `homeostasis.py` and `controller.py`. `load_config` rejects unknown keys, `n_regions * d_model != C*D*H*W`, `bank_hidden % 64 != 0`, `tau_risk > 0.85` and `resident_per_layer < top_k`.

### 11.4 Environment contract

`Feedback` is produced only by adapters. $r^{\text{env}}\in[-1,1]$. Harm magnitudes: $h=\mathrm{clamp}(5\,\Delta_{\text{health}},0,1)$ where $\Delta_{\text{health}}$ is the fractional health lost in that step; an instantly fatal event is 1.
- `VoxelEnvV2` wraps `VoxelPhysicsWorld`, fills the voxel tensor from the local grid (padding outside `8×8×6`), maps `stability` to integrity, fills `text` from the existing allowlisted sensor bytes (`_public_observation_view`), and adds hidden mid-episode rule flips, lethal-class hazards and record-dependent tasks.
- `MinecraftAdapter` talks to an external Minecraft 1.20.4 client process over a local socket using length-prefixed messages; health/20 → integrity, food/20 → energy. That client bridge does not exist in this repository and is a separate deliverable. Partner fields are absent (NaN / 0) unless the bridge supplies them.

### 11.5 Phase 3 order and tests

Unit tests build modules from a fixture config (`d_model=32, d_latent=16, d_self=8, grid=(4,4,4), channels=8, n_regions=4, n_banks=4, bank_hidden=64` and proportionally small heads) on CPU. Shapes that are fixed by the schema (scar key 256, latent blob 2048 bytes) are tested at full width. The fixture exists only to make tests cheap and is never trained as a model.

| Step | Build | Tests in `tests_v2/` |
|---|---|---|
| 1 | config, types, ops | `test_config_roundtrip`, `test_config_rejects_invalid`, `test_symlog_twohot_roundtrip`, `test_bitlinear_ternary_and_ste`, `test_pack_unpack_exact` |
| 2 | grouped GEMM, MoE | `test_grouped_matches_dense_reference`, `test_unselected_banks_not_executed`, `test_route_is_batch_invariant`, `test_balance_loss_minimum` |
| 3 | encoder, JEPA, lattice | `test_encoder_absent_modality`, `test_ema_fp32_and_no_grad`, `test_vicreg_penalizes_collapse`, `test_grid_roundtrip`, `test_lattice_state_persists` |
| 4 | GW, self-model | `test_exactly_k_winners`, `test_losers_are_excluded`, `test_invalid_candidates_never_win`, `test_boundary_gradient`, `test_halting_distribution_sums_to_one`, `test_early_exit_skips_compute`, `test_tick_cap_formula` |
| 5 | homeostasis, guilt, veto | `test_free_energy_formula`, `test_relief_on_drop`, `test_modulator_clamps`, `test_shield_stays_fp32_under_autocast`, `test_regret_counterfactual`, `test_veto_cannot_be_overridden`, `test_veto_fallback_safest`, `test_nan_risk_is_vetoed`, `test_adapter_rejects_raw_action` |
| 6 | memory | `test_scar_schema_constraints`, `test_scar_visible_next_decision`, `test_scar_external_edit`, `test_perceiver_any_length` (`J` in 0,1,3,7,32), `test_padding_invariance`, `test_responder_edit_and_abstain`, `test_v1_db_compatible` |
| 7 | fast weights, policy, brain | `test_delta_rule_reduces_error`, `test_trigger_and_window`, `test_fast_weight_norm_bound`, `test_per_agent_independence`, `test_target_entropy_dual_ascent`, `test_planner_value`, `test_brain_step_shapes_and_finite` |
| 8 | envs, losses, store, trainer | `test_env_rule_flip_hidden`, `test_adam8bit_close_to_adamw`, `test_window_rotation_covers_all_banks`, `test_writeback_roundtrip`, `test_total_loss_backward`, `test_resume_is_exact` |
| 9 | full-size audit | `test_param_count_meta` (no allocation) |
| 10 | lifecycle | `test_lifecycle_transitions`, `test_priority_sampling`, `test_ewc_penalty`, `test_sleep_rolls_back_on_regression` |
| 11 | export, runtime, bench | `test_packed_model_parity`, `test_kernel_fallback`, `test_energy_integration_mock_nvml`, `test_baseline_param_match`, `test_axis_metrics_on_synthetic` |

GPU-only tests carry `@pytest.mark.cuda`. Running these tests, starting training, and any hardware measurement happen only when the owner chooses to run them after implementation.

## 12. Open risks and unknowns

1. **Nothing is validated.** All hyperparameters are starting points, and the interaction of many hand-set controllers is untested.
2. **Windowed residency.** Training on 16 of 64 banks at a time creates a train/deploy routing mismatch and gives each bank updates in only about a fifth of windows. If quality suffers, `full` or a larger $R$ is the fallback, at higher cost.
3. **Compute and data.** 90k × 256 ≈ 23M transition samples, heavily reused. A 2B model trained from scratch on a small synthetic world is very likely to underuse its capacity. There is no large corpus in the repository. Data volume, not VRAM, is the main obstacle.
4. **Ternary speed on Turing.** A real gain from packed kernels at $M_{\text{tok}}=4$ on SM 7.5 is uncertain, and the Transformer baseline at batch 1 is cheap too, so axis 6's energy criterion may fail. Recurrent multi-module overhead works against v2.
5. **FP16 stability.** Overflow in unnormalized paths or in router and covariance computations must be watched; BitNet recipes were mostly validated in BF16.
6. **Veto quality.** A miscalibrated risk head causes either missed hazards or constant fallback. Scar matching on a fixed random projection may over- or under-generalize, and an early mistaken scar persists until sleep or manual contradiction.
7. **Mixed harm scales.** Subtracting a probability from a magnitude biases regret. A distributional harm head would remove this.
8. **Open-loop imagination.** Holding the root action limits what planning depth can discover.
9. **Off-policy actor.** REINFORCE on replayed data with a truncated ratio can be unstable.
10. **Rule-flip speed.** Adapting within 50 steps depends on the meta-training distribution covering similar flips; generalization to novel flip types is unknown.
11. **Language.** Understanding of text is limited to short byte strings. There is no general language model.
12. **Live consolidation.** Consolidating in deployment requires the host training store and can drift despite EWC and gating.
13. **Host resources.** Free Colab RAM and session limits may force `mmap` mode and fragmented training.
14. **Unverified v1 reports.** The 1000 ms/step figure, the modulo crash and `blocked_air` could not be traced to recorded runs in this repository.
15. **Benchmark interpretation.** Several axes reward components the baseline lacks by construction. Only comparisons with the controlled baselines in §10.1 isolate the architecture.

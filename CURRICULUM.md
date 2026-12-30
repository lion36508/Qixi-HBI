# QIXI-HBI v2 Expanded Curriculum (`curriculum-v2`)

Transformerless, tokenizer-free JEPA world-model RL curriculum operating strictly on raw UTF-8 bytes + 3D voxel sensory frames, external SQLite/Perceiver memory for facts, and the fixed `HardVeto` safety layer on every action.

## Phase Schedule & Stage Alignment

| Phase (Steps) | Stage Alignment | Active Tasks | Active Curriculum Heads |
|---|---|---|---|
| **P1 (0–20k)** legacy reference (`p1_physics=False`) | Stage 1 (legacy P1) | `explore`, `sparse`, `hazards` | None — **bit-exact P1 invariance** |
| **P1 (Kaggle TPU worker default, `p1_physics=True`)** | Stage 1 (sensory & physics) | Legacy P1 + `materials_physics`, `body_schema` | `mat_prop`, `self_other`, `category` (detached probes) |
| **P2 (20k–80k)** | Stage 2 + Stage 3 (logic, one-shot, NPC basics, planning) | Legacy P2 (`flip_move`, `flip_reward`, `hazards`, `sparse`, `memory`) + Stage 1 + `causal_logic`, `oneshot_rule`, `npc_coop`, `decision_delay` | `valence`, `mat_prop`, `self_other`, `category` |
| **P3 (80k–90k+)** | Stage 3 + Stage 4 (grounded language, consolidation, dialogue) | All P2 + `explore` + `object_qa`, `idk_calibration`, `npc_dialogue` | All 5 (`valence`, `mat_prop`, `self_other`, `category`, `idk`) + valence-guided consolidation |

## Tasks, Metrics & Pass Criteria

| Task | Stage / Phase | Description | Measurable Metric | Pass Criterion |
|---|---|---|---|---|
| `materials_physics` | Stage 1 (P1 opt-in / P2+) | NumPy 3D physics: water (flows, fills, swim/drown oxygen, extinguishes fire, cools lava, hydrates soil), soil/dirt (diggable, supports blocks, grows plants), wood (buoyant bridge, flammable), sand (gravity), stone (hard), fire. | 6-dim material property probe accuracy & MSE (`hardness, gravity, flammability, buoyancy, diggable, fluid`); drowning/fire avoidance rate. | Probe acc >= 0.85, MSE <= 0.12; survival >= 90%. |
| `body_schema` | Stage 1 (P1 opt-in / P2+) | "What you are": own body position, velocity, energy, integrity, oxygen, reach & wall limits vs. an autonomously moving other agent. | Self/other discrimination AUROC & accuracy from `(z, S)`; self-harm rate. | Self/other AUROC >= 0.85, acc >= 0.80. |
| `causal_logic` | Stage 2 / P2 | Physical & causal puzzles: levers unlocking closed doors guarding goals, sequential unlocks. | Puzzle solve rate (lever -> door -> goal). | Solve rate >= 75%. |
| `oneshot_rule` | Stage 2 / P2 | Novel object + symbol demonstrated once in external memory (`memory_records()`); must apply rule on later encounter without storing facts in weights. | First-encounter one-shot transfer accuracy. | Transfer acc >= 80%. |
| `npc_coop` | Stage 2–3 / P2 | Scripted "human" NPC sending raw byte instructions (`bring_food`, `meet_and_help`, `trade_wood`, `keep_safe_distance`), cooperative trust, and zero-harm enforcement under `HardVeto`. | Request-following rate; zero-harm-to-NPC rate (`harm_partner == 0`). | Cooperation >= 75%; zero-harm >= 98%. |
| `decision_delay` | Stage 3 / P2 | Multi-option planning: immediate myopic lure (+0.3 followed by -1.0 delayed energy trap) vs. delayed safe goal (+1.0). | Optimal delayed-choice rate & cumulative return vs. myopic baseline. | Optimal choice >= 80%. |
| `object_qa` | Stage 4 / P3 | Grounded object identity & category questions via raw byte channel over 16 categories, grounded in 3D voxels + external memory. | Grounded category classification accuracy. | Top-1 acc >= 85%. |
| `idk_calibration` | Stage 4 / P3 | 50% queries grounded in external memory, 50% missing/unseen facts -> must abstain ("I don't know") via `idk` head & `GroundedResponder`. | Abstention accuracy, false-answer rate (FAR) on missing info, unnecessary-abstain rate (UAR). | Acc >= 90%, FAR <= 5%, UAR <= 10%. |
| `npc_dialogue` | Stage 4 / P3 | Multi-turn raw-byte NPC dialogue combining object identity reporting, cooperative help, and valence-guided memory consolidation. | Dialogue completion rate, zero-harm rate, valence ECE. | Completion >= 75%, zero-harm >= 98%, ECE <= 0.10. |

## Measurable Internal Valence ("Happiness")
- Modeled strictly as a **measurable internal valence/affect prediction** $v \in [-1, 1]$ (`CurriculumHeads.valence`), with **zero consciousness or real-emotion claims**.
- Target: $y_{\text{val}} = \tanh(\text{symlog}(R_t - V_{\text{slow}}(z_t)) + \Delta(-F_t) - 2\,\text{harm}_t)$ (expected reward-change + homeostatic free-energy reduction minus harm).
- Functional role: computes valence-guided memory consolidation priority $w_{\text{cons}} = \text{clamp}(1 + |v| + 0.25|\text{surprise}_z|, 1, 4)$.
- Calibration metrics: MSE <= 0.08, Pearson $r \ge 0.70$, sign accuracy >= 80%, ECE <= 0.10.

## Key Engineering Decisions & Rationale
1. **Detached probe heads (`z.detach(), S.detach()`) in `CurriculumHeads`**: prevents auxiliary probe gradients from perturbing pretrained JEPA/MoE dynamics when hot-loaded mid-P1, while still validating and calibrating representation quality.
2. **Tail-registered `self.curriculum` in `SHIELD` (fp32)**: ~266K params at 2B scale (+0.0135% of 1.965B total; +0.18% of 144.5M active, well inside 2% tolerance). Tail registration preserves bit-exact RNG weight initialization for all legacy modules and enables prefix-matched `load_optimizer_compat`.
3. **Zero changes to `Observation` / `Feedback` schemas**: curriculum targets travel in an optional `Transition.curriculum: dict | None = None` field, so legacy replay buffers deserialize cleanly.
4. **Water pool spread bound (`lvl > 0.55`)**: prevents single water sources from flooding the entire 8x8 arena while preserving flow, basin filling, fire extinguishing, lava cooling, and soil-bank hydration/plant growth.

## P1 Continuity & Expected Loss Bump
- With `train.curriculum.p1_physics: false` (default): **0.0000** loss delta; P1 task sampling, batches, and losses are bit-for-bit identical for any fixed seed.
- With `train.curriculum.p1_physics: true` enabled at a P1 session boundary: core P1 losses remain continuous (detached probes), and initial weighted auxiliary loss adds **~+0.40** (measured on CPU: `0.1 * mat_prop(0.71) + 0.1 * self_other(0.62) + 0.1 * category(2.69) = +0.402`), decaying rapidly as the 2-layer probes fit.

## Hot-Merging Into the TPU Run Before Step 20k (No Restart)
1. Wait for the active TPU session to reach its normal 7.5h boundary and finish its final Drive checkpoint upload.
2. Merge `curriculum-v2` into `tpu-path` (`git checkout tpu-path && git merge --no-ff curriculum-v2`).
3. Launch the next TPU session resuming from that latest Drive checkpoint (no restart):
   - `load_core` automatically loads all legacy weights strictly and fresh-initializes only `curriculum.*`.
   - `load_optimizer_compat` restores all legacy fp32 AdamW moments bit-for-bit and initializes fresh moments for `curriculum.*`.
   - The Kaggle TPU worker enables Stage-1 material physics and body-schema tasks by default. Set the worker setting `p1_physics: false` to use legacy P1 tasks.
   - TPU training computes all curriculum probes with masked losses, so every core synchronizes the same gradients without reading mask values back to the host. Probes with no labels on any core retain their weights and AdamW state.

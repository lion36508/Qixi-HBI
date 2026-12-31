# STATE — Qixi-HBI
## Structure
- v1 brain: src/, train_*.py, scripts/, tests/, configs in 2b.yaml, model_profiles.yaml
- v2 code: `v2-implementation` (GPU), `tpu-path` (TPU v5e-8), `curriculum-v2` (expanded Stages 1–4 curriculum + CURRICULUM.md)
## Completed
- GPU sessions: gpu-b v2 reached step 8162 (loss 3.31); GPU quota 0.53h/30h left (resets Jan 2 09:00 JST)
- TPU v5e-8 path on `tpu-path` (2f11e5b): PJRT 8-core, lossless static MoE, ep2 ckpt merge/save, fp32 masters/AdamW, 60m Drive margin; in-session autotune, prefetch
- TPU `lionebk1india/qixi-v2-tpu-a` v1 still QUEUED at 13:31 JST Dec 31; resumes 8162 from `qixi-v2-gpu-b`; do not re-push
- Expanded curriculum on `curriculum-v2` (/workspace/qixi-curriculum): NumPy material physics (water flow/swim/drown/extinguish, soil dig/hydrate/plant, wood/sand/stone/fire), 9 tasks across Stages 1–4 (materials_physics, body_schema, causal_logic, oneshot_rule, npc_coop, decision_delay, object_qa, idk_calibration, npc_dialogue), fp32-shielded measurable valence + probe heads (~266K params), P1 invariance, legacy ckpt/opt compat, `CURRICULUM.md`
- CPU tests: 159 passed, 1 skipped in `tests/v2` (19 new curriculum/compat/invariance tests)
- Drive `qixi_v2_runs/headless/gpu-b-final-step_00008162` complete (15 files, sizes verified)
- Integrated curriculum and fixed TPU curriculum synchronization on `tpu-path` (9743bdd): 163 passed, 1 skipped in `tests/v2`; TPU worker enables Stage-1 physics by default; queued TPU session remains pinned to 2f11e5b
- Colab TPU v5e-1 lossless host-offload path on  (c77c8b2): fp32 core on TPU, bf16 banks on TPU, fp32 bank masters+AdamW in host RAM (22.6 GB), streaming ep2 ckpt, Drive out 
## Next task
- Interactive alternative prepared, not started: `notebook90901ae792`, launcher `tpu-path` 00074d9 `kaggle/interactive_tpu.py`, training pinned to 2f11e5b from 8162; cancel queued tpu-a in UI first to avoid duplicate runs
- At the next TPU session boundary, launch the already-integrated `tpu-path` (9743bdd or later) and resume from latest checkpoint without restart; no further curriculum merge needed
## Known issues
- TPU speed unmeasured until active session logs steps; Drive uploads throttled by shared rclone client ID
- Enabling `p1_physics: true` mid-P1 adds ~+0.40 initial weighted aux probe loss (core P1 loss continuous via detached probes)

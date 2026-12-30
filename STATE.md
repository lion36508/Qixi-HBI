# STATE — Qixi-HBI
## Structure
- v1 brain: src/, train_*.py, scripts/, tests/, configs in 2b.yaml, model_profiles.yaml
- v2 code: `v2-implementation` (GPU), `tpu-path` (TPU v5e-8), `curriculum-v2` (expanded Stages 1–4 curriculum + CURRICULUM.md)
## Completed
- GPU sessions: gpu-b v2 reached step 8162 (loss 3.31); GPU quota 0.53h/30h left (resets Jan 2 09:00 JST)
- TPU v5e-8 path on `tpu-path` (e40fddc): PJRT 8-core, lossless static MoE, ep2 ckpt merge/save, fp32 masters/AdamW, 60m Drive margin
- Expanded curriculum on `curriculum-v2` (/workspace/qixi-curriculum): NumPy material physics (water flow/swim/drown/extinguish, soil dig/hydrate/plant, wood/sand/stone/fire), 9 tasks across Stages 1–4 (materials_physics, body_schema, causal_logic, oneshot_rule, npc_coop, decision_delay, object_qa, idk_calibration, npc_dialogue), fp32-shielded measurable valence + probe heads (~266K params), P1 invariance, legacy ckpt/opt compat, `CURRICULUM.md`
- CPU tests: 159 passed, 1 skipped in `tests/v2` (19 new curriculum/compat/invariance tests)
## Next task
- Merge `curriculum-v2` into `tpu-path` at the next TPU session boundary (before step 20k) and resume from latest checkpoint without restart; optionally enable `train.curriculum.p1_physics: true`
## Known issues
- TPU speed unmeasured until active session logs steps; Drive uploads throttled by shared rclone client ID
- Enabling `p1_physics: true` mid-P1 adds ~+0.40 initial weighted aux probe loss (core P1 loss continuous via detached probes)

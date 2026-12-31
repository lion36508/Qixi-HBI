# STATE — Qixi-HBI
## Structure
- v1 brain: src/, train_*.py, scripts/, tests/, configs in 2b.yaml, model_profiles.yaml
- v2 code: `v2-implementation` (GPU), `tpu-path` (TPU v5e-8 and Colab v5e-1), `curriculum-v2` (expanded Stages 1–4 curriculum + CURRICULUM.md)
## Completed
- GPU sessions: gpu-b v2 reached step 8162 (loss 3.31); GPU quota 0.53h/30h left (resets Jan 2 09:00 JST)
- TPU v5e-8 path on `tpu-path` (2f11e5b): PJRT 8-core, lossless static MoE, ep2 ckpt merge/save, fp32 masters/AdamW, 60m Drive margin; in-session autotune, prefetch
- TPU `lionebk1india/qixi-v2-tpu-a` v1 still QUEUED at 13:31 JST Dec 31; resumes 8162 from `qixi-v2-gpu-b`; do not re-push
- Expanded curriculum on `curriculum-v2` (/workspace/qixi-curriculum): NumPy material physics, 9 tasks across Stages 1–4, fp32-shielded valence + probe heads, P1 invariance, legacy ckpt/opt compat, `CURRICULUM.md`
- Integrated curriculum and fixed TPU curriculum synchronization on `tpu-path` (9743bdd): 163 passed, 1 skipped in `tests/v2`; TPU worker enables Stage-1 physics by default; queued TPU session remains pinned to 2f11e5b
- Drive `qixi_v2_runs/headless/gpu-b-final-step_00008162` complete (15 files, sizes verified)
- Colab TPU v5e-1 session 14:13–15:10 JST Dec 31 ran 3 launches; all crashed before step 8163 on unsupported ops (fixed in `tpu-path` 6dd379f)
- Probe on real TPU confirmed only logaddexp missing after loss shims; 6dd379f adds accelerator sync, exact op shims, default CPU-fallback safety net (QIXI_TPU_FALLBACK=0 disables), tools/tpu_op_probe.py; 77 CPU tests passed
- No new checkpoint; 8162 still latest
## Next task
- Relaunch from 8162 with `tpu-path` 6dd379f on next TPU session
- Interactive alternative prepared, not started: `notebook90901ae792`, launcher `tpu-path` 00074d9 `kaggle/interactive_tpu.py`, training pinned to 2f11e5b from 8162; cancel queued tpu-a in UI first to avoid duplicate runs
## Known issues
- TPU speed unmeasured until active session logs steps; Drive uploads throttled by shared rclone client ID
- Enabling `p1_physics: true` mid-P1 adds ~+0.40 initial weighted aux probe loss (core P1 loss continuous via detached probes)

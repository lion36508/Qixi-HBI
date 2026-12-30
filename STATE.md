# STATE — Qixi-HBI
## Structure
- v1 brain: src/, train_*.py, scripts/, tests/, configs in 2b.yaml, model_profiles.yaml
- v2 spec: QIXI_HBI_V2_TECHNICAL_SPEC.md (2B sparse MoE, ~144M active, T4)
- v2 code: branch `v2-implementation` (PR #29, to merge): qixi_v2/, configs/t4_2b_sparse.yaml, kaggle/
## Completed
- Headless trainer `kaggle/headless_train.py`: ep2 on T4 x2, batch 48/GPU, 11h sessions; lossless ckpt ~13-16 GB
- `scripts/auto_train_orchestrator.py`: alternates qixi-v2-gpu-a/-b, resumes from the newest of kernel_sources or Drive, pins latest v2-implementation commit
- gpu-a ended at 1868; gpu-b v1 cancelled (approved) after 3200; gpu-b v2 resumed from Drive 2900 at 11:49 JST Dec 30, 10.5 h
- v2 fast path (f14d14b): fused blocks, batched MoE, time-batched loss, async data prep, batch autotune; ~6 s/step on gpu-b
- Host RAM fix (abe2a2d): compact replay, streaming saves, RAM logging/guard, one lean retry; next session (46a6644) drops upload file cache and restores replay capacity after RAM recovers
- Checkpoints every 100 steps / 30 min, uploaded in background to gdrive:qixi_v2_runs/headless (newest 3 kept)
- rclone config reaches kernels via private dataset lionebk1india/qixi-rclone-conf; trainer 6116631 prefers a newer Drive checkpoint; --resume-drive FOLDER pins one
## Next task
- After gpu-b v2 ends (~22:20 JST Dec 30), run `python scripts/auto_train_orchestrator.py --no-wait`
- gpu-b v2 Drive backups through 4400 confirmed complete; verify next session runs 46a6644 at fast=2 with stable RAM
## Known issues
- gpu-b v1 hit a likely host OOM at 08:32 JST; v2 runs fast=2 at ~6.0 s/step, batch 48x2, RAM 24.3/32.2 GB during upload
- Supervisor `workers=[...]` RAM field shows only the launcher; per-step RAM(GB) is correct
- Drive uploads take 20-50 min per 14 GB checkpoint (shared rclone client, rate limits)
- Old step 38/58 checkpoints remain in Drive `qixi_v2_runs/t4` (unused, untouched)
- Kaggle CLI/API cannot cancel a run; protected copy resume-step_00002900 on Drive; stale partial step_00003000 left there
- Mid-session checkpoints live in /tmp and Drive; published to /kaggle/working/ckpt at session end
- Replay capped at 100k transitions per GPU; Minecraft client bridge not built

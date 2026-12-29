# STATE — Qixi-HBI
## Structure
- v1 brain: src/, train_*.py, scripts/, tests/, configs in 2b.yaml, model_profiles.yaml
- v2 spec: QIXI_HBI_V2_TECHNICAL_SPEC.md (2B sparse MoE, ~144M active, T4)
- v2 code: branch `v2-implementation` (PR #29): qixi_v2/, configs/t4_2b_sparse.yaml, kaggle/
## Completed
- Headless trainer `kaggle/headless_train.py`: ep2 on T4 x2, batch 48/GPU, 11h sessions; lossless ckpt ~13-16 GB
- `scripts/auto_train_orchestrator.py`: alternates qixi-v2-gpu-a/-b, resumes via kernel_sources, pins latest v2-implementation commit
- qixi-v2-gpu-a running since 2026-12-29 18:38 JST (~18 s/step, old code 610f441)
- v2 fast path (f14d14b): fused blocks, batched MoE, time-batched loss (~3.5x fewer ops), async pinned data prep, batch autotune 48-96; auto-fallback
- Checkpoints every 100 steps / 30 min, uploaded in background to gdrive:qixi_v2_runs/headless (newest 3 kept)
- rclone config reaches kernels via private dataset lionebk1india/qixi-rclone-conf; resume falls back to Drive
## Next task
- After gpu-a ends (~05:38 JST Dec 30), run `python scripts/auto_train_orchestrator.py --no-wait`
- Check gpu-b log for `fast=2`, s/step and `drive: uploaded`: `kaggle kernels logs -f lionebk1india/qixi-v2-gpu-b`
- Merge PR #29 (`v2-implementation`)
## Known issues
- v2 fast path verified on CPU only (no free Kaggle GPU while gpu-a ran)
- Old step 38/58 checkpoints remain in Drive `qixi_v2_runs/t4` (unused, untouched)
- Mid-session checkpoints live in /tmp and Drive; published to /kaggle/working/ckpt at session end
- Replay capped at 100k transitions per GPU; Minecraft client bridge not built

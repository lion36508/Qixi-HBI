# STATE — Qixi-HBI
## Structure
- v1 brain: src/, train_*.py, scripts/, tests/, configs in 2b.yaml, model_profiles.yaml
- v2 spec: QIXI_HBI_V2_TECHNICAL_SPEC.md (2B sparse MoE, ~144M active, T4)
- v2 code: branch `v2-implementation` (PR #29): qixi_v2/, configs/t4_2b_sparse.yaml, kaggle/
## Completed
- v2 spec on main (e2fc971); v2 code + tests + live cells in PR #29
- Headless trainer `kaggle/headless_train.py` (610f441): fast ep2 on T4 x2, batch 48/GPU, 11h sessions, no browser
- Fixed 4x checkpoint bloat (torch.save of views): lossless ckpt ~13-16 GB instead of 47 GB
- `scripts/auto_train_orchestrator.py`: alternates kernels qixi-v2-gpu-a/-b, auto-resumes from the other's output via kernel_sources (handoff verified on Kaggle CPU)
- Launched qixi-v2-gpu-a from step 0 on 2026-12-29 17:32 JST
## Next task
- After a session ends, run `python scripts/auto_train_orchestrator.py --no-wait` to resume in the next one (`--sessions N` chains them)
- Watch live: `kaggle kernels logs -f lionebk1india/qixi-v2-gpu-a`
- Merge PR #29 (`v2-implementation`)
## Known issues
- Old step 38/58 checkpoints remain in Drive `MyDrive/qixi_v2_runs/t4` (not used; Drive download tool limit 100 MB, no rclone OAuth)
- Mid-session checkpoints (every 200 steps / 60 min) live in /tmp and are published to /kaggle/working/ckpt at session end
- Replay capped at 100k transitions per GPU; checkpoints are not copied to Drive
- Minecraft client bridge not built

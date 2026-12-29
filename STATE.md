# STATE — Qixi-HBI
## Structure
- v1 brain: src/, train_*.py, scripts/, tests/, configs in 2b.yaml, model_profiles.yaml
- v2 spec: QIXI_HBI_V2_TECHNICAL_SPEC.md (2B sparse MoE, ~144M active, T4)
- v2 code: branch `v2-implementation` (PR #29, open, mergeable): qixi_v2/, configs/t4_2b_sparse.yaml, kaggle/
## Completed
- v2 spec on main (e2fc971); v2 code + 93 tests + fast live cells in PR #29
- Live fast v2 running on Kaggle 2xT4 (~30 s/step, batch 48/GPU, ~11.2 GB VRAM); checkpoints step 38 & 58 in Drive `MyDrive/qixi_v2_runs/t4`
- auto-train fixed: `train.py` (--smoke-test/--ckpt-dir/--resume) and `scripts/auto_train_orchestrator.py` (kaggle.json auth fallback, real rclone binary install, v2 branch checkout, --dry-run)
## Next task
- Merge PR #29 (`v2-implementation`) so `qixi_v2/` lives on `main`
- Monitor live Kaggle session (ends ~2:30 AM JST) and hand off to headless auto-train or resume from Drive
## Known issues
- Each ep2 checkpoint is ~47.4 GB; Drive has ~103 GB free (~2 copies fit)
- ep2/fsdp2 2-GPU paths and Triton/CUDA kernels not yet validated at scale
- Minecraft client bridge not built

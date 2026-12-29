# STATE — Qixi-HBI
## Structure
- v1 brain: src/, train_*.py, scripts/, tests/ (387 tests), configs in 2b.yaml, model_profiles.yaml
- v2 spec: QIXI_HBI_V2_TECHNICAL_SPEC.md (2B sparse MoE, ~144M active, T4)
- v2 code: branch `v2-implementation` (PR #29, open, not merged): qixi_v2/, configs/t4_2b_sparse.yaml
## Completed
- v2 spec on main (e2fc971)
- v2 code + tests in PR #29 (93 v2 tests pass, CI green)
- Live training on Kaggle 2xT4 (ep2, batch 64/GPU) via Cloudflare tunnel; Colab CPU bridges ckpts to Drive MyDrive/qixi_v2_runs/t4
## Next task
- Fix slow training (~35-44 s/step vs 1-3 s spec); likely CPU-side bank offload/optimizer, OMP_NUM_THREADS=1
- auto-train: scripts/auto_train_orchestrator.py added; repo has no train.py yet (needs --smoke-test/--ckpt-dir/--resume wrapper)
## Known issues
- ep2/fsdp2 2-GPU paths and Triton/CUDA kernels not yet validated at scale
- ~13-14 GB per checkpoint; Kaggle session state in /tmp is lost when session ends
- Minecraft client bridge not built

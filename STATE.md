# STATE — Qixi-HBI
## Structure
- v1 brain: src/, train_*.py, scripts/, tests/, configs in 2b.yaml, model_profiles.yaml
- v2 code: branch `v2-implementation` (GPU) and `tpu-path` (TPU v5e-8): qixi_v2/, configs/t4_2b_sparse.yaml, kaggle/
## Completed
- GPU sessions: gpu-a ended at 1868; gpu-b v2 reached step 8162 (loss 3.31); GPU quota 0.53h/30h left (resets Jan 2 09:00 JST)
- TPU v5e-8 path on `tpu-path` (e40fddc): PJRT 8-core + CPU fallback (`qixi_v2/train/tpu.py`), lossless static-shape MoE (`tpu_moe.py`), GPU ep2 merge/save (`tpu_ckpt.py`), fp32 masters/AdamW, `--tpu-precision bf16|fp32`, LR scale + re-warmup
- Safe Drive shutdown: `DriveSync.offer_final()` aborts older in-flight uploads; TPU stops >=60 min before 9h cap (7.5h default)
- Orchestrator `--tpu` mode (`scripts/auto_train_orchestrator.py`): targets `qixi-v2-tpu-a/-b` (`TpuV5E8`), checks TPU quota (20.0h/20.0h), `--dry-run` verified
- CPU tests: 131 passed, 1 skipped in `qixi-hbi/tests/v2`; 3 passed in `project/tests/test_auto_train.py`
## Next task
- Once step-8162 Drive backup (`gpu-b-final-step_00008162`) finishes and user approves launch, run:
  `python scripts/auto_train_orchestrator.py --tpu --resume-drive gpu-b-final-step_00008162 --no-wait`
## Known issues
- TPU speed is unmeasured (no Kaggle TPU session started per user rule); 0.2 s/step target needs a real run
- First XLA graph compile on TPU v5e-8 will add startup time; verify HBM headroom with batch 12/core (96 global)
- Drive uploads take 20-50 min per 14 GB checkpoint (shared rclone client rate limits); step-8162 backup still in progress
- Old step 38/58 checkpoints in Drive `qixi_v2_runs/t4` and partial `step_00008162` (4/15 files) untouched

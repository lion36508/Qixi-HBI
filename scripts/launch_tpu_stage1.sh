#!/usr/bin/env bash
set -euo pipefail

# The public set_tpu_launch_env() API configures slice topology and worker environment.
python scripts/torchrun_tpu.py --nproc_per_node=8 train_stage1.py --backend tpu --train "$@"

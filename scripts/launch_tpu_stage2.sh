#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 STAGE1_OR_STAGE2_DCP_CHECKPOINT_DIRECTORY [--steps 100]" >&2
  exit 2
fi
CHECKPOINT="$1"
shift

python scripts/torchrun_tpu.py --nproc_per_node=8 train_stage2.py \
  --checkpoint "$CHECKPOINT" --backend tpu --steps 100 "$@"

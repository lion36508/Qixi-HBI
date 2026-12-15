#!/usr/bin/env bash
set -euo pipefail

if [[ "${1:-}" == "--init-from-scratch" ]]; then
  shift
  BOOTSTRAP_ARGS=(--init-from-scratch)
else
  if [[ $# -lt 1 ]]; then
    echo "Usage: $0 STAGE1_OR_STAGE2_DCP_CHECKPOINT_DIRECTORY [--steps 100]" >&2
    echo "   or: $0 --init-from-scratch [--steps 100] [--episode-length 32]" >&2
    exit 2
  fi
  CHECKPOINT="$1"
  shift
  BOOTSTRAP_ARGS=(--checkpoint "$CHECKPOINT")
fi

python scripts/torchrun_tpu.py --nproc_per_node=8 train_stage2.py \
  "${BOOTSTRAP_ARGS[@]}" --backend tpu --steps 100 "$@"

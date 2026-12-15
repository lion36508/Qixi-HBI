#!/usr/bin/env bash
set -euo pipefail

# TorchTPU helper discovers slice topology, worker ports and WORLD_SIZE.
eval "$(python -m torch.tpu.distributed | sed 's/^/export /')"
if [[ -z "${WORLD_SIZE:-}" ]]; then
  echo "TorchTPU helper did not set WORLD_SIZE" >&2
  exit 2
fi
if [[ "$WORLD_SIZE" -ne 8 ]]; then
  echo "Expected an 8-chip v5e-8 slice; helper reported WORLD_SIZE=$WORLD_SIZE" >&2
  exit 2
fi

torchrun --nproc_per_node="$WORLD_SIZE" train_stage1.py --backend tpu --train "$@"

"""Export one consolidated full model state dict from a sharded DCP checkpoint."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from src.qixi2b.brain import QixiNet2B
from src.qixi2b.profiles import load_profile
from src.qixi2b.train_utils import load_dcp_model_checkpoint, move_runtime_buffers, resolve_device
from train_stage1 import _wrap_distributed


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True,
                        help="Stage-1 or stage-2 DCP checkpoint directory (or parent folder).")
    parser.add_argument("--backend", choices=["tpu", "cuda"], default="tpu")
    parser.add_argument("--profile", choices=["15m", "50m", "2b"], default="2b",
                        help="Must match the profile used to create the DCP checkpoint.")
    parser.add_argument("--output", default=None,
                        help="Defaults to a profile-specific artifacts/qixi_<profile>/ file.")
    args = parser.parse_args()
    args.output = args.output or (
        f"artifacts/qixi_{args.profile}/qixi{args.profile}-full-state.pt"
    )

    device = resolve_device(args.backend)
    selected_profile = load_profile(args.profile)
    model = QixiNet2B(**selected_profile["model_kwargs"])
    move_runtime_buffers(model, device)
    model = _wrap_distributed(model, device)
    step = load_dcp_model_checkpoint(model, args.checkpoint)

    from torch.distributed.checkpoint.state_dict import (
        StateDictOptions,
        get_model_state_dict,
    )
    full_state = get_model_state_dict(
        model,
        options=StateDictOptions(full_state_dict=True, cpu_offload=True),
    )
    rank = torch.distributed.get_rank()
    if rank == 0:
        destination = Path(args.output)
        destination.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model": full_state,
                "step": step,
                "profile": args.profile,
                "format_version": 1,
            },
            destination,
        )
        print(json.dumps({
            "output": str(destination),
            "step": step,
            "profile": args.profile,
            "parameter_tensors": len(full_state),
        }))
    torch.distributed.barrier()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

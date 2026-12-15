"""Reconstruct an approximate FP32 state dict from QIXI's 2-bit ternary archive."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from pack_lowbit import unpack_state_dict


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="qixi2b-ternary-2bit.pt archive")
    parser.add_argument("--output", default="qixi2b-dequantized-state.pt")
    parser.add_argument("--dtype", choices=["fp32", "bf16"], default="fp32")
    args = parser.parse_args()
    archive = torch.load(args.input, map_location="cpu", weights_only=False)
    dtype = torch.float32 if args.dtype == "fp32" else torch.bfloat16
    state = unpack_state_dict(archive, dtype=dtype)
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": state, "dequantized_from": str(args.input),
                "source_format": archive.get("format")}, destination)
    print(json.dumps({
        "output": str(destination),
        "tensor_count": len(state),
        "parameter_count": sum(t.numel() for t in state.values()),
        "dtype": args.dtype,
        "warning": "Approximate ternary reconstruction, not original trained weights.",
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

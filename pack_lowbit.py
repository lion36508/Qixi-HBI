"""Pack a trained QIXI-2B state dict into a 2-bit ternary archive.

This is a simple 2-bit symbol container (four symbols per byte), not a true
entropy-coded 1.585-bit file format. Scales and tensor metadata are stored too.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch


def pack_ternary(tensor: torch.Tensor) -> tuple[bytes, float, tuple[int, ...]]:
    values = tensor.detach().float().cpu().numpy()
    scale = float(np.mean(np.abs(values), dtype=np.float64))
    if scale < 1e-12:
        codes = np.zeros(values.size, dtype=np.uint8)
    else:
        quantized = np.clip(np.rint(values.reshape(-1) / scale), -1, 1).astype(np.int8)
        # 00=zero, 01=+1, 10=-1; 11 remains unused.
        codes = np.where(quantized > 0, 1, np.where(quantized < 0, 2, 0)).astype(np.uint8)
    padding = (-codes.size) % 4
    if padding:
        codes = np.pad(codes, (0, padding))
    packed = (codes[0::4] | (codes[1::4] << 2)
              | (codes[2::4] << 4) | (codes[3::4] << 6))
    return packed.tobytes(), scale, tuple(tensor.shape)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", default="qixi2b-ternary-2bit.pt")
    args = parser.parse_args()
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    state = checkpoint.get("model", checkpoint)
    packed_state = {}
    total_params = 0
    total_bytes = 0
    for name, tensor in state.items():
        if not isinstance(tensor, torch.Tensor) or not tensor.is_floating_point():
            continue
        payload, scale, shape = pack_ternary(tensor)
        packed_state[name] = {"payload": torch.from_numpy(np.frombuffer(payload, dtype=np.uint8).copy()),
                              "scale": scale, "shape": shape}
        total_params += tensor.numel()
        total_bytes += len(payload)
    result = {
        "format": "qixi2b-ternary-2bit-container-v1",
        "source_checkpoint": str(args.checkpoint),
        "parameter_count_packed": total_params,
        "packed_payload_bytes": total_bytes,
        "packed_payload_mb_decimal": total_bytes / 1_000_000,
        "theoretical_entropy_floor_bytes_at_log2_3": total_params * np.log2(3) / 8,
        "tensor_count": len(packed_state),
        "note": "2-bit packed payload only; archive metadata, scales and Python container overhead are additional.",
        "tensors": packed_state,
    }
    torch.save(result, args.output)
    print(json.dumps({k: v for k, v in result.items() if k != "tensors"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

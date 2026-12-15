"""Pack and unpack QIXI-2B ternary weights in a simple 2-bit container.

This is not entropy-coded 1.585-bit storage and not a compiled mobile runtime.
Four symbols are stored per byte: 00=zero, 01=+1, 10=-1, 11=reserved.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch


def pack_ternary(tensor: torch.Tensor) -> tuple[bytes, float, tuple[int, ...]]:
    values = tensor.detach().float().cpu().numpy()
    scale = float(np.mean(np.abs(values), dtype=np.float64)) if values.size else 0.0
    if scale < 1e-12:
        codes = np.zeros(values.size, dtype=np.uint8)
    else:
        quantized = np.clip(np.rint(values.reshape(-1) / scale), -1, 1).astype(np.int8)
        codes = np.where(quantized > 0, 1, np.where(quantized < 0, 2, 0)).astype(np.uint8)
    padding = (-codes.size) % 4
    if padding:
        codes = np.pad(codes, (0, padding))
    packed = (codes[0::4] | (codes[1::4] << 2)
              | (codes[2::4] << 4) | (codes[3::4] << 6))
    return packed.tobytes(), scale, tuple(int(d) for d in tensor.shape)


def unpack_ternary(payload: bytes | torch.Tensor, scale: float,
                   shape: tuple[int, ...], *,
                   dtype: torch.dtype = torch.float32) -> torch.Tensor:
    packed = (
        payload.detach().cpu().numpy().astype(np.uint8, copy=False)
        if isinstance(payload, torch.Tensor)
        else np.frombuffer(payload, dtype=np.uint8)
    )
    count = int(np.prod(shape, dtype=np.int64))
    codes = np.empty(packed.size * 4, dtype=np.uint8)
    codes[0::4] = packed & 0x03
    codes[1::4] = (packed >> 2) & 0x03
    codes[2::4] = (packed >> 4) & 0x03
    codes[3::4] = (packed >> 6) & 0x03
    codes = codes[:count]
    if np.any(codes == 3):
        raise ValueError("reserved 2-bit code 11 encountered in packed tensor")
    values = np.where(codes == 1, 1.0, np.where(codes == 2, -1.0, 0.0))
    result = torch.from_numpy(values.astype(np.float32, copy=False)).reshape(shape)
    return (result * float(scale)).to(dtype=dtype)


def pack_state_dict(state: dict[str, torch.Tensor], source: str = "") -> dict:
    packed_state = {}
    total_params = 0
    total_bytes = 0
    for name, tensor in state.items():
        if not isinstance(tensor, torch.Tensor) or not tensor.is_floating_point():
            continue
        payload, scale, shape = pack_ternary(tensor)
        packed_state[name] = {
            "payload": torch.from_numpy(np.frombuffer(payload, dtype=np.uint8).copy()),
            "scale": scale,
            "shape": shape,
        }
        total_params += tensor.numel()
        total_bytes += len(payload)
    return {
        "format": "qixi2b-ternary-2bit-container-v1",
        "source_checkpoint": str(source),
        "parameter_count_packed": int(total_params),
        "packed_payload_bytes": int(total_bytes),
        "packed_payload_mb_decimal": total_bytes / 1_000_000,
        "theoretical_entropy_floor_bytes_at_log2_3": total_params * np.log2(3) / 8,
        "tensor_count": len(packed_state),
        "note": "2-bit packed payload only; archive metadata, scales and container overhead are additional.",
        "tensors": packed_state,
    }


def unpack_state_dict(archive: dict, *, dtype: torch.dtype = torch.float32) -> dict[str, torch.Tensor]:
    if archive.get("format") != "qixi2b-ternary-2bit-container-v1":
        raise ValueError("unsupported QIXI packed archive format")
    output = {}
    for name, record in archive["tensors"].items():
        output[name] = unpack_ternary(
            record["payload"], float(record["scale"]), tuple(record["shape"]), dtype=dtype
        )
    return output


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", default="qixi2b-ternary-2bit.pt")
    parser.add_argument("--verify-roundtrip", action="store_true",
                        help="Unpack the new archive and report average reconstruction error.")
    args = parser.parse_args()
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    state = checkpoint.get("model", checkpoint)
    result = pack_state_dict(state, source=args.checkpoint)
    torch.save(result, args.output)
    report = {k: v for k, v in result.items() if k != "tensors"}
    if args.verify_roundtrip:
        restored = unpack_state_dict(result)
        total_error = 0.0
        total_elements = 0
        for name, original in state.items():
            if name in restored and isinstance(original, torch.Tensor) and original.is_floating_point():
                total_error += float((original.float() - restored[name]).abs().sum())
                total_elements += original.numel()
        report["mean_absolute_reconstruction_error"] = (
            total_error / max(1, total_elements)
        )
    torch.save(result, args.output)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

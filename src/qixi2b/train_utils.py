"""Shared accelerator, synthetic sequence and checkpoint helpers for QIXI-2B."""
from __future__ import annotations

import os
from pathlib import Path

import torch


def resolve_device(name: str) -> torch.device:
    if name == "tpu":
        try:
            import torch_tpu  # noqa: F401
        except ImportError as exc:
            raise RuntimeError(
                "TPU training requires the current TorchTPU package: pip install torch_tpu"
            ) from exc
        return torch.device("tpu")
    if name == "xla":
        try:
            import torch_xla.core.xla_model as xm
        except ImportError as exc:
            raise RuntimeError("Legacy XLA mode requires torch_xla[tpu]") from exc
        return xm.xla_device()
    if name == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but no CUDA device is available")
        return torch.device("cuda", int(os.environ.get("LOCAL_RANK", "0")))
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda", int(os.environ.get("LOCAL_RANK", "0")))
        try:
            import torch_tpu  # noqa: F401
            return torch.device("tpu")
        except ImportError:
            pass
        return torch.device("cpu")
    return torch.device(name)


def distributed_rank() -> tuple[int, int]:
    return int(os.environ.get("RANK", "0")), int(os.environ.get("WORLD_SIZE", "1"))


def make_synthetic_batch(device: torch.device, batch_size: int = 1,
                         sequence_length: int = 2):
    """A deterministic placeholder task batch; replace with curated research data."""
    patches = torch.randint(0, 256, (batch_size, sequence_length, 4), device=device)
    next_patches = torch.roll(patches, shifts=1, dims=1)
    frames = torch.rand(batch_size, sequence_length, 6, device=device) * 2.0 - 1.0
    next_frames = frames.clone()
    next_frames[..., :3] = (next_frames[..., :3] + 0.05).clamp(-1.0, 1.0)
    action_ids = torch.randint(0, 8, (batch_size,), device=device)
    return patches, frames, action_ids, next_patches, next_frames


def save_rank_checkpoint(model, optimizer, output: str | Path,
                         step: int, rank: int) -> Path:
    path = Path(output)
    path.mkdir(parents=True, exist_ok=True)
    destination = path / f"stage1-rank-{rank:02d}-step-{step:08d}.pt"
    torch.save({"step": int(step), "model": model.state_dict(),
                "optimizer": optimizer.state_dict()}, destination)
    return destination


def move_runtime_buffers(model, device: torch.device):
    """Move registered runtime buffers without materializing or moving FP32 parameters.

    FSDP2 shards parameters during wrapping, but ordinary registered buffers such
    as the cortical index lists and fast-memory state must be placed on the worker
    device explicitly.
    """
    for module in model.modules():
        for name, buffer in module.named_buffers(recurse=False):
            setattr(module, name, buffer.to(device=device))
    return model

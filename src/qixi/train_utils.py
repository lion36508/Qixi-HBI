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
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        torch.cuda.set_device(local_rank)
        return torch.device("cuda", local_rank)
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


def zero_transient_memory_snapshot(model_state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Return a checkpoint view with episode-local memory buffers erased.

    Keep the live in-process buffers untouched so they remain available until
    Sleep. Checkpoints and exported states must not become a durable fact store.
    """
    transient_suffixes = (
        "memory.working_slots",
        "memory.fast_state",
        "memory.write_cursor",
    )
    snapshot = dict(model_state)
    for name, value in model_state.items():
        canonical_name = str(name).replace("_fsdp_wrapped_module.", "")
        if canonical_name.endswith(transient_suffixes):
            snapshot[name] = torch.zeros_like(value)
    return snapshot


def save_dcp_model_checkpoint(model, output: str | Path, step: int,
                              optimizer: torch.optim.Optimizer | None = None) -> Path:
    """Save canonical FSDP2 model and optional optimizer state via PyTorch DCP."""
    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint.state_dict import (
        StateDictOptions,
        get_model_state_dict,
        get_optimizer_state_dict,
    )

    destination = Path(output)
    destination.mkdir(parents=True, exist_ok=True)
    checkpoint_path = destination / f"step-{int(step):08d}"
    options = StateDictOptions(full_state_dict=False, cpu_offload=False)
    model_state = get_model_state_dict(model, options=options)
    state = {
        "model": zero_transient_memory_snapshot(model_state),
        "step": torch.tensor(int(step), dtype=torch.int64),
    }
    if optimizer is not None:
        state["optimizer"] = get_optimizer_state_dict(
            model, optimizer, options=options
        )
    dcp.save(state_dict=state, checkpoint_id=str(checkpoint_path))
    return checkpoint_path


def load_dcp_model_checkpoint(model, checkpoint_path: str | Path,
                              optimizer: torch.optim.Optimizer | None = None) -> int:
    """Load canonical FSDP2 model and optional optimizer states from a DCP checkpoint."""
    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint import DefaultLoadPlanner
    from torch.distributed.checkpoint.state_dict import (
        StateDictOptions,
        get_model_state_dict,
        get_optimizer_state_dict,
        set_model_state_dict,
        set_optimizer_state_dict,
    )

    path = Path(checkpoint_path)
    if path.is_dir() and not (path / ".metadata").exists():
        candidates = sorted(
            child for child in path.glob("step-*")
            if child.is_dir() and (child / ".metadata").exists()
        )
        if not candidates:
            raise FileNotFoundError(f"No DCP step-* checkpoint found under {path}")
        path = candidates[-1]
    if not (path / ".metadata").exists():
        raise FileNotFoundError(f"DCP checkpoint metadata missing under {path}")

    options = StateDictOptions(full_state_dict=False, cpu_offload=False)
    state = {
        "model": get_model_state_dict(model, options=options),
        "step": torch.zeros((), dtype=torch.int64),
    }
    if optimizer is not None:
        state["optimizer"] = get_optimizer_state_dict(
            model, optimizer, options=options
        )
    # Exporters can request model-only from a checkpoint that also stores Adam moments.
    planner = DefaultLoadPlanner(allow_partial_load=optimizer is None)
    dcp.load(state_dict=state, checkpoint_id=str(path), planner=planner)
    set_model_state_dict(model, state["model"], options=options)
    if optimizer is not None and "optimizer" in state:
        set_optimizer_state_dict(
            model, optimizer, state["optimizer"], options=options
        )
    return int(state["step"].item())

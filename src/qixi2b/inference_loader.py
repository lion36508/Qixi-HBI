"""Strict, profile-aware loader for exported QIXI model state dictionaries."""
from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch

from .brain import QixiNet2B
from .profiles import load_profile
from .runtime import QixiAgentRuntime


_STATE_KEYS = ("state_dict", "model_state_dict", "model", "weights")


def _extract_tensor_state(payload: Any) -> Mapping[str, torch.Tensor]:
    """Accept a raw tensor mapping or a known state-dict wrapper."""
    candidates = [payload]
    if isinstance(payload, Mapping):
        candidates.extend(payload.get(key) for key in _STATE_KEYS)
    for candidate in candidates:
        if not isinstance(candidate, Mapping) or not candidate:
            continue
        if all(
            isinstance(key, str) and isinstance(value, torch.Tensor)
            for key, value in candidate.items()
        ):
            return candidate
    raise ValueError(
        "checkpoint must contain a raw tensor state_dict or one of: "
        + ", ".join(_STATE_KEYS)
    )


def load_exported_qixi_model(
    checkpoint: str | Path,
    *,
    profile: str = "2b",
    device: torch.device | str = "cpu",
) -> QixiNet2B:
    """Instantiate one profile and strictly load an exported full-state file.

    This accepts the rank-0 file produced by export_full_state.py, not a
    distributed checkpoint directory. The export payload records its profile;
    profile-less legacy files remain accepted only when the caller explicitly
    selects the matching architecture and all tensor keys/shapes match.
    weights_only=True prevents arbitrary pickle object reconstruction.
    """
    source = Path(checkpoint).expanduser()
    if source.is_dir():
        raise ValueError(
            "a DCP checkpoint directory is not an exported full-state file; "
            "use the distributed checkpoint loader for DCP"
        )
    if not source.is_file():
        raise FileNotFoundError(source)

    target = torch.device(device)
    if target.type == "meta":
        raise ValueError("inference model cannot be loaded onto the meta device")

    selected_profile = load_profile(profile)
    payload = torch.load(source, map_location="cpu", weights_only=True)
    if isinstance(payload, Mapping):
        declared_profile = payload.get("profile")
        if declared_profile is not None:
            if not isinstance(declared_profile, str):
                raise ValueError("checkpoint profile metadata must be a string")
            if declared_profile.lower() != selected_profile["name"]:
                raise ValueError(
                    f"checkpoint profile {declared_profile!r} does not match "
                    f"requested profile {selected_profile['name']!r}"
                )
        format_version = payload.get("format_version")
        if format_version is not None and (
            isinstance(format_version, bool)
            or not isinstance(format_version, int)
            or format_version != 1
        ):
            raise ValueError(
                f"unsupported exported checkpoint format_version {format_version!r}; expected 1"
            )
    state = _extract_tensor_state(payload)

    model = QixiNet2B(**selected_profile["model_kwargs"])
    model.load_state_dict(state, strict=True)
    model.to(target)
    model.eval()
    return model


def load_qixi_agent_runtime(
    checkpoint: str | Path,
    *,
    profile: str = "2b",
    device: torch.device | str = "cpu",
    **runtime_options: Any,
) -> QixiAgentRuntime:
    """Load an exported model and return a stateful observation-to-action API."""
    model = load_exported_qixi_model(
        checkpoint, profile=profile, device=device
    )
    return QixiAgentRuntime(model, device=device, **runtime_options)

"""Declarative parameter-budget profiles for the configurable QIXI model family."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


PROFILE_PATH = Path(__file__).resolve().parents[2] / "model_profiles.yaml"


def read_profiles(path: str | Path = PROFILE_PATH) -> dict[str, dict[str, Any]]:
    source = Path(path)
    data = yaml.safe_load(source.read_text(encoding="utf-8"))
    profiles = data.get("profiles") if isinstance(data, dict) else None
    if not isinstance(profiles, dict) or not profiles:
        raise ValueError(f"no model profiles found in {source}")
    return profiles


def load_profile(name: str, path: str | Path = PROFILE_PATH) -> dict[str, Any]:
    profiles = read_profiles(path)
    key = str(name).lower()
    if key not in profiles:
        raise ValueError(f"unknown model profile {name!r}; available: {', '.join(sorted(profiles))}")
    raw = profiles[key]
    budgets = {str(k): int(v) for k, v in raw["budgets"].items()}
    expected_total = int(raw["total_parameters"])
    if sum(budgets.values()) != expected_total:
        raise ValueError(
            f"profile {key!r} module budgets sum to {sum(budgets.values())}, "
            f"not declared total {expected_total}"
        )
    kwargs = {
        "d_model": int(raw["d_model"]),
        "budgets": budgets,
        "min_thought_ticks": int(raw.get("min_thought_ticks", 1)),
        "max_thought_ticks": int(raw.get("max_thought_ticks", 16)),
        "certainty_target": float(raw.get("certainty_target", 0.75)),
        "cortex_shape": tuple(int(v) for v in raw["cortex_shape"]),
        "cortex_channels": int(raw["cortex_channels"]),
        "thought_stages": int(raw["thought_stages"]),
        "min_cortical_stages": int(raw.get("min_cortical_stages", 2)),
        "sparse_banks": int(raw["sparse_banks"]),
        "top_k_banks": int(raw.get("top_k_banks", 2)),
        "fast_memory_budget": int(raw["fast_memory_budget"]),
        "white_matter_fraction": float(raw.get("white_matter_fraction", 0.05)),
        "gradient_checkpointing": bool(raw.get("gradient_checkpointing", True)),
    }
    return {
        "name": key,
        "description": str(raw.get("description", key)),
        "expected_parameters": expected_total,
        "model_kwargs": kwargs,
    }

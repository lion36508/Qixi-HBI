"""Meta-device verification for compact QIXI parameter-budget profiles."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from src.qixi2b.brain import QixiNet2B
from src.qixi2b.profiles import load_profile, read_profiles


def _product(values: list[int]) -> int:
    result = 1
    for value in values:
        result *= int(value)
    return result


def verify_profiles(
    names: list[str] | None = None,
    *,
    config_path: str = "model_profiles.yaml",
    output_path: str = "artifacts/qixi_2b/profile_audit.json",
) -> dict:
    available = read_profiles(config_path)
    selected = names or [name for name in ("15m", "50m") if name in available]
    reports = {}
    for name in selected:
        profile = load_profile(name, config_path)
        with torch.device("meta"):
            model = QixiNet2B(**profile["model_kwargs"])
        breakdown = model.parameter_breakdown()
        count = sum(breakdown.values())
        parameters = list(model.parameters())
        non_meta = [str(parameter.device) for parameter in parameters
                    if parameter.device.type != "meta"]
        first = model.thought_core.voxel_stages[0]
        shapes = {
            "d_model": model.d_model,
            "cortex_channels": first.channels,
            "cortex_shape": list(first.shape),
            "thought_stages": len(model.thought_core.voxel_stages),
            "sparse_banks": model.thought_core.sparse_banks,
            "white_matter_shortcuts_per_stage": first.white_matter_count,
            "byte_embedding": list(model.perception.byte_embedding.weight.shape),
            "action_embedding": list(model.world_model.action_embedding.weight.shape),
            "fast_weight_state": list(model.memory.fast_state.shape),
            "fast_weight_state_dtype": str(model.memory.fast_state.dtype),
            "gradient_checkpointing": model.thought_core.gradient_checkpointing,
        }
        if count != profile["expected_parameters"]:
            raise AssertionError(
                f"{name}: expected {profile['expected_parameters']:,}, built {count:,}"
            )
        if non_meta:
            raise AssertionError(f"{name}: allocated non-meta parameters {non_meta[:5]}")
        if _product(shapes["cortex_shape"]) * shapes["cortex_channels"] != shapes["d_model"]:
            raise AssertionError(f"{name}: cortex and latent widths disagree: {shapes}")
        reports[name] = {
            "description": profile["description"],
            "parameter_count": count,
            "expected_parameter_count": profile["expected_parameters"],
            "exact_parameter_budget_verified": True,
            "all_parameters_on_meta_device": True,
            "module_parameter_breakdown": breakdown,
            "tensor_shapes": shapes,
            "parameter_tensors": len(parameters),
        }
        del model

    result = {
        "audit_type": "meta_device_shape_and_parameter_count_only",
        "training_performed": False,
        "parameter_data_allocated": False,
        "profiles": reports,
        "warnings": [
            "Meta verification does not test numeric forward behavior, convergence, hardware fit, latency or energy.",
            "Each profile is a separately parameterized model; checkpoints must be resumed with the same profile."
        ],
    }
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", action="append", choices=["15m", "50m", "2b"])
    parser.add_argument("--config", default="model_profiles.yaml")
    args = parser.parse_args()
    result = verify_profiles(args.profile, config_path=args.config)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

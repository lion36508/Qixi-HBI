"""Exact 2.00B parameter and tensor-shape verification on PyTorch's meta device."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
import yaml

from src.qixi.brain import DEFAULT_BUDGETS, QixiNet2B
from src.qixi.profiles import load_profile


def load_2b_profile_spec(
    config_path: str | Path = "model_profiles.yaml",
) -> tuple[Path, dict[str, Any], dict[str, Any]]:
    """Resolve the canonical 2B profile, following a deprecated config pointer."""
    path = Path(config_path).resolve()
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError(f"configuration must be a YAML mapping: {path}")

    if config.get("deprecated") is True:
        canonical_name = config.get("canonical_config")
        if not isinstance(canonical_name, str) or not canonical_name.strip():
            raise ValueError("deprecated config pointer must name canonical_config")
        canonical_path = (path.parent / canonical_name).resolve()
        if canonical_path == path:
            raise ValueError("deprecated config pointer cannot target itself")
        return load_2b_profile_spec(canonical_path)

    if isinstance(config.get("profiles"), dict) and "2b" in config["profiles"]:
        profile = load_profile("2b", path)
        return path, config, profile

    # Continue to accept explicit historical/custom audit files. The repository's
    # deprecated 2b.yaml itself is now only a pointer to model_profiles.yaml.
    if "parameter_budget" in config and "model" in config:
        budgets = {
            str(key): int(value)
            for key, value in config["parameter_budget"].items()
            if key != "total"
        }
        total = int(config["parameter_budget"]["total"])
        model_config = config.get("model", {})
        cortex = model_config.get("cortex", {})
        thought = config.get("thought_control", {})
        memory = config.get("memory", {})
        training = config.get("training", {})
        kwargs = {
            "d_model": int(model_config["d_model"]),
            "budgets": budgets,
            "min_thought_ticks": int(thought.get("min_ticks", 1)),
            "max_thought_ticks": int(thought.get("max_ticks", 16)),
            "certainty_target": float(thought.get("certainty_target", 0.75)),
            "cortex_shape": tuple(int(v) for v in cortex.get("shape", (8, 8, 8))),
            "cortex_channels": int(cortex.get("channels", 4)),
            "thought_stages": int(model_config.get("thought_stages", 24)),
            "min_cortical_stages": int(thought.get("min_cortical_stages", 2)),
            "sparse_banks": int(cortex.get("sparse_banks", 8)),
            "top_k_banks": int(cortex.get("active_banks_per_tick", 2)),
            "fast_memory_budget": int(
                memory.get(
                    "fast_memory_budget",
                    min(300_000_000, int(budgets["memory_3layer"] * 0.70)),
                )
            ),
            "white_matter_fraction": float(cortex.get("white_matter_fraction", 0.05)),
            "gradient_checkpointing": bool(training.get("gradient_checkpointing", True)),
        }
        return path, config, {
            "name": "2b",
            "expected_parameters": total,
            "model_kwargs": kwargs,
        }

    raise ValueError(
        f"{path} must contain profiles.2b or a supported legacy model/parameter_budget mapping"
    )


def verify(
    config_path: str = "model_profiles.yaml",
    output_path: str = "artifacts/qixi_2b/meta_audit.json",
) -> dict:
    canonical_path, config, profile = load_2b_profile_spec(config_path)
    model_kwargs = dict(profile["model_kwargs"])
    budgets = {str(key): int(value) for key, value in model_kwargs["budgets"].items()}
    expected_total = int(profile["expected_parameters"])
    if budgets != DEFAULT_BUDGETS:
        raise AssertionError(
            f"YAML budget differs from code budget: {budgets} != {DEFAULT_BUDGETS}"
        )

    with torch.device("meta"):
        model = QixiNet2B(**model_kwargs)

    breakdown = model.parameter_breakdown()
    total = sum(breakdown.values())
    shapes = {
        "d_model": model.d_model,
        "thought_stages": model.thought_core.stages,
        "cortical_stages": len(model.thought_core.voxel_stages),
        "min_cortical_stages": model.thought_core.min_cortical_stages,
        "cortical_voxel_shape": [
            model.thought_core.voxel_stages[0].channels,
            *model.thought_core.voxel_stages[0].shape,
        ],
        "white_matter_shortcuts_per_stage": model.thought_core.voxel_stages[0].white_matter_count,
        "sparse_banks": model.thought_core.sparse_banks,
        "top_k_active_banks": model.thought_core.top_k,
        "thought_tick_range": [
            model.thought_core.min_thought_ticks,
            model.thought_core.max_thought_ticks,
        ],
        "certainty_target": model.thought_core.certainty_target,
        "working_buffer": list(model.memory.working_slots.shape),
        "fast_weight_state": list(model.memory.fast_state.shape),
        "fast_weight_state_dtype": str(model.memory.fast_state.dtype),
        "byte_embedding": list(model.perception.byte_embedding.weight.shape),
        "action_embedding": list(model.world_model.action_embedding.weight.shape),
        "bank_weight_shape": list(model.thought_core.bank_weights.shape),
        "thought_refiner_hidden": model.thought_core.refiner.hidden,
        "thought_refiner_depth": model.thought_core.refiner.depth,
    }
    parameters = list(model.parameters())
    named_parameters = list(model.named_parameters())
    non_meta = [str(parameter.device) for parameter in parameters if parameter.device.type != "meta"]
    parameter_manifest = [
        {
            "name": name,
            "shape": list(parameter.shape),
            "dtype": str(parameter.dtype),
            "numel": int(parameter.numel()),
            "device": str(parameter.device),
            "requires_grad": bool(parameter.requires_grad),
        }
        for name, parameter in named_parameters
    ]
    buffer_manifest = [
        {
            "name": name,
            "shape": list(buffer.shape),
            "dtype": str(buffer.dtype),
            "numel": int(buffer.numel()),
            "device": str(buffer.device),
        }
        for name, buffer in model.named_buffers()
    ]
    trainable_parameters = sum(parameter.numel() for parameter in parameters if parameter.requires_grad)
    frozen_parameters = sum(parameter.numel() for parameter in parameters if not parameter.requires_grad)
    result = {
        "model": "QIXI-2B",
        "profile": profile["name"],
        "configuration_source": str(canonical_path),
        "version": str(config.get("version", config.get("model", {}).get("version", "0.1.0"))),
        "parameter_count": total,
        "expected_parameter_count": expected_total,
        "within_2b_budget_verified": total <= expected_total,
        "exact_2b_verified": total == expected_total,
        "module_parameter_breakdown": breakdown,
        "tensor_shapes": shapes,
        "parameter_tensors": len(parameters),
        "all_parameters_on_meta_device": not non_meta,
        "parameter_data_allocated": False,
        "parameter_manifest": parameter_manifest,
        "buffer_manifest": buffer_manifest,
        "trainable_parameter_count": trainable_parameters,
        "frozen_parameter_count": frozen_parameters,
        "all_parameter_shapes_enumerated": len(parameter_manifest) == len(parameters),
        "memory_estimates_decimal_gb": {
            "fp32_parameter_shards_including_frozen_target": expected_total * 4 / 1e9,
            "fp32_adam_moments_for_trainable_parameters": trainable_parameters * 8 / 1e9,
            "fp32_gradient_buffers_for_trainable_parameters": trainable_parameters * 4 / 1e9,
            "fp32_persistent_state_before_activations": expected_total * 4 / 1e9 + trainable_parameters * 12 / 1e9,
            "bf16_full_unsharded_parameter_size_reference_only": expected_total * 2 / 1e9,
        },
        "warnings": [
            "Meta verification validates declared tensor shapes and parameter counts only.",
            "The target JEPA encoder is EMA-updated and excluded from gradient computation, but included in total parameter count.",
            "The assembled parameters are FP32 metadata; the training entrypoint requests BF16 FSDP compute with FP32 optimizer/master shards and FP32 gradient reduction.",
            "The memory arithmetic is a storage estimate, not a measured HBM peak; activation, all-gather, communication, compiler and allocator overhead are excluded.",
            "No training or accelerator execution is performed by this command.",
        ],
    }
    if total > expected_total:
        raise AssertionError(
            f"built {total:,} params, over the {expected_total:,} budget ceiling"
        )
    if not result["all_parameters_on_meta_device"]:
        raise AssertionError(f"non-meta parameters detected: {non_meta[:5]}")
    if (
        shapes["cortical_stages"] != 24
        or shapes["min_cortical_stages"] != 2
        or shapes["cortical_voxel_shape"] != [4, 8, 8, 8]
        or shapes["white_matter_shortcuts_per_stage"] != 666
        or shapes["working_buffer"] != [8, 2048]
        or shapes["fast_weight_state"] != [2048, 2048]
        or shapes["fast_weight_state_dtype"] != "torch.float32"
        or shapes["thought_tick_range"] != [1, 16]
    ):
        raise AssertionError(f"shape audit failed: {shapes}")
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="model_profiles.yaml")
    args = parser.parse_args()
    result = verify(args.config)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

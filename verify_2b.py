"""Exact 2.00B parameter and tensor-shape verification on PyTorch's meta device."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import yaml

from src.qixi2b.brain import DEFAULT_BUDGETS, QixiNet2B


def verify(config_path: str = "2b.yaml", output_path: str = "artifacts/qixi_2b/meta_audit.json") -> dict:
    config = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    budgets = {str(k): int(v) for k, v in config["parameter_budget"].items()
               if k != "total"}
    expected_total = int(config["parameter_budget"]["total"])
    thought_config = config.get("thought_control", {})
    min_ticks = int(thought_config.get("min_ticks", 1))
    max_ticks = int(thought_config.get("max_ticks", 16))
    certainty_target = float(thought_config.get("certainty_target", 0.75))
    if budgets != DEFAULT_BUDGETS:
        raise AssertionError(f"YAML budget differs from code budget: {budgets} != {DEFAULT_BUDGETS}")
    with torch.device("meta"):
        model = QixiNet2B(
            d_model=int(config["model"]["d_model"]),
            budgets=budgets,
            min_thought_ticks=min_ticks,
            max_thought_ticks=max_ticks,
            certainty_target=certainty_target,
        )

    breakdown = model.parameter_breakdown()
    total = sum(breakdown.values())
    shapes = {
        "d_model": model.d_model,
        "thought_stages": model.thought_core.stages,
        "cortical_stages": len(model.thought_core.voxel_stages),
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
    non_meta = [str(p.device) for p in parameters if p.device.type != "meta"]
    parameter_manifest = [
        {"name": name, "shape": list(parameter.shape), "dtype": str(parameter.dtype),
         "numel": int(parameter.numel()), "device": str(parameter.device),
         "requires_grad": bool(parameter.requires_grad)}
        for name, parameter in named_parameters
    ]
    buffer_manifest = [
        {"name": name, "shape": list(buffer.shape), "dtype": str(buffer.dtype),
         "numel": int(buffer.numel()), "device": str(buffer.device)}
        for name, buffer in model.named_buffers()
    ]
    result = {
        "model": "QIXI-2B",
        "version": config["model"]["version"],
        "parameter_count": total,
        "expected_parameter_count": expected_total,
        "exact_2b_verified": total == expected_total,
        "module_parameter_breakdown": breakdown,
        "tensor_shapes": shapes,
        "parameter_tensors": len(parameters),
        "all_parameters_on_meta_device": not non_meta,
        "parameter_data_allocated": False,
        "parameter_manifest": parameter_manifest,
        "buffer_manifest": buffer_manifest,
        "trainable_parameter_count": sum(p.numel() for p in parameters if p.requires_grad),
        "frozen_parameter_count": sum(p.numel() for p in parameters if not p.requires_grad),
        "all_parameter_shapes_enumerated": len(parameter_manifest) == len(parameters),
        "memory_estimates_decimal_gb": {
            "fp32_parameter_shards_including_frozen_target": expected_total * 4 / 1e9,
            "fp32_adam_moments_for_trainable_parameters": (
                sum(p.numel() for p in parameters if p.requires_grad) * 8 / 1e9
            ),
            "fp32_gradient_buffers_for_trainable_parameters": (
                sum(p.numel() for p in parameters if p.requires_grad) * 4 / 1e9
            ),
            "fp32_persistent_state_before_activations": (
                expected_total * 4 / 1e9
                + sum(p.numel() for p in parameters if p.requires_grad) * 12 / 1e9
            ),
            "bf16_full_unsharded_parameter_size_reference_only": expected_total * 2 / 1e9,
        },
        "warnings": [
            "Meta verification validates declared tensor shapes and parameter counts only.",
            "The target JEPA encoder is EMA-updated and excluded from gradient computation, but included in total parameter count.",
            "The assembled parameters are FP32 metadata; the training entrypoint requests BF16 FSDP compute with FP32 optimizer/master shards and FP32 gradient reduction.",
            "The memory arithmetic is a storage estimate, not a measured HBM peak; activation, all-gather, communication, compiler and allocator overhead are excluded.",
            "No training or accelerator execution is performed by this command."
        ]
    }
    if total != expected_total:
        raise AssertionError(f"expected {expected_total:,} params, built {total:,}")
    if not result["all_parameters_on_meta_device"]:
        raise AssertionError(f"non-meta parameters detected: {non_meta[:5]}")
    if (
        shapes["cortical_stages"] != 24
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
    parser.add_argument("--config", default="2b.yaml")
    args = parser.parse_args()
    result = verify(args.config)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

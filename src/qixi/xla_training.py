"""Single-device XLA training utilities for memory-bounded QIXI block rotation.

All model weights remain resident on the accelerator in BF16. Only one of six
parameter windows receives gradients at a time; factored Adafactor statistics
are checkpointed on CPU between rotations. This reduces optimizer/gradient
memory, but does not guarantee a particular TPU HBM peak: measure it on hardware.
"""
from __future__ import annotations

from collections import OrderedDict
from typing import Any, Iterable

import torch
from torch.optim import Optimizer


WINDOW_ORDER = (
    "sensory_jepa",
    "memory_priors",
    "cortex_0_7",
    "cortex_8_15",
    "cortex_16_23",
    "planner_affect",
)


def build_rotation_windows(model: torch.nn.Module) -> OrderedDict[str, list[tuple[str, torch.nn.Parameter]]]:
    """Partition every trainable parameter exactly once into six stable windows."""
    windows: OrderedDict[str, list[tuple[str, torch.nn.Parameter]]] = OrderedDict(
        (name, []) for name in WINDOW_ORDER
    )
    assigned: dict[int, str] = {}
    missing: list[str] = []

    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if name.startswith(("perception.", "world_model.")):
            window = "sensory_jepa"
        elif name.startswith(("memory.", "planner_affect.priors.")):
            window = "memory_priors"
        elif name.startswith("thought_core.voxel_stages.") or name.startswith(
            "thought_core.refiner.stages."
        ):
            parts = name.split(".")
            try:
                stage_index = int(parts[2] if parts[1] == "voxel_stages" else parts[3])
            except (IndexError, ValueError) as exc:
                raise RuntimeError(f"cannot resolve cortical stage for {name!r}") from exc
            window = (
                "cortex_0_7" if stage_index < 8 else
                "cortex_8_15" if stage_index < 16 else
                "cortex_16_23"
            )
        elif name.startswith(("thought_core.router.", "thought_core.bank_weights",
                              "planner_affect.policy.", "planner_affect.policy_head.")):
            window = "planner_affect"
        else:
            missing.append(name)
            continue
        if id(parameter) in assigned:
            raise RuntimeError(
                f"parameter {name!r} assigned twice to {assigned[id(parameter)]!r} "
                f"and {window!r}"
            )
        assigned[id(parameter)] = window
        windows[window].append((name, parameter))

    if missing:
        raise RuntimeError("unassigned trainable parameters: " + ", ".join(missing[:20]))
    all_trainable = {
        id(parameter)
        for parameter in model.parameters()
        if parameter.requires_grad
    }
    if set(assigned) != all_trainable:
        raise RuntimeError("rotation windows do not cover the exact trainable parameter set")
    return windows


def set_active_window(
    model: torch.nn.Module,
    windows: OrderedDict[str, list[tuple[str, torch.nn.Parameter]]],
    window_name: str,
) -> list[tuple[str, torch.nn.Parameter]]:
    """Enable gradients for one named window and clear stale gradients elsewhere."""
    if window_name not in windows:
        raise KeyError(f"unknown rotation window {window_name!r}")
    active_ids = {id(parameter) for _, parameter in windows[window_name]}
    for parameter in model.parameters():
        enabled = id(parameter) in active_ids
        parameter.requires_grad_(enabled)
        parameter.grad = None
    return windows[window_name]


def stochastic_round_bf16(values: torch.Tensor) -> torch.Tensor:
    """Round FP32 values to BF16 stochastically (unbiased).

    BF16 has ~3 decimal digits; a 1e-4-scale Adafactor update on a ~0.02
    weight is below BF16 spacing and deterministic rounding erases most
    updates (audit defect: no FP32 master weights). Stochastic rounding
    keeps E[rounded] = values, so small updates accumulate in expectation
    with zero extra HBM. It is not a substitute for FP32 master weights
    where those fit; it is the honest 16 GiB-compatible alternative.
    """
    if values.dtype != torch.float32:
        values = values.float()
    bits = values.view(torch.int32)
    noise = torch.randint(
        0, 1 << 16, bits.shape, device=bits.device, dtype=torch.int32
    )
    rounded = (bits + noise) & ~0xFFFF
    return rounded.view(torch.float32).to(torch.bfloat16)


class FactoredAdafactor(Optimizer):
    """Minimal factored second-moment optimizer for rotating large matrix blocks."""

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        *,
        lr: float = 1e-4,
        beta2_decay: float = 0.8,
        eps: float = 1e-30,
        clip_threshold: float = 1.0,
        weight_decay: float = 0.0,
    ) -> None:
        if lr <= 0 or not 0.0 < beta2_decay < 1.0 or eps <= 0:
            raise ValueError("invalid Adafactor hyperparameters")
        if clip_threshold <= 0 or weight_decay < 0:
            raise ValueError("clip_threshold must be positive and weight_decay non-negative")
        defaults = dict(
            lr=float(lr), beta2_decay=float(beta2_decay), eps=float(eps),
            clip_threshold=float(clip_threshold), weight_decay=float(weight_decay),
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            for parameter in group["params"]:
                gradient = parameter.grad
                if gradient is None:
                    continue
                if gradient.is_sparse:
                    raise RuntimeError("FactoredAdafactor does not support sparse gradients")
                grad = gradient.detach().float()
                state = self.state[parameter]
                if not state:
                    state["step"] = 0
                    if parameter.ndim >= 2:
                        matrix_shape = (parameter.numel() // parameter.shape[-1],
                                        parameter.shape[-1])
                        state["row_var"] = torch.zeros(
                            matrix_shape[0], device=parameter.device, dtype=torch.float32
                        )
                        state["col_var"] = torch.zeros(
                            matrix_shape[1], device=parameter.device, dtype=torch.float32
                        )
                        state["factored"] = True
                    else:
                        state["exp_avg_sq"] = torch.zeros_like(
                            parameter, device=parameter.device, dtype=torch.float32
                        )
                        state["factored"] = False
                state["step"] += 1
                beta2 = 1.0 - float(state["step"]) ** (-group["beta2_decay"])
                eps = group["eps"]
                if state["factored"]:
                    matrix_grad = grad.reshape(
                        parameter.numel() // parameter.shape[-1], parameter.shape[-1]
                    )
                    squared = matrix_grad.square().add_(eps)
                    row = squared.mean(dim=1)
                    col = squared.mean(dim=0)
                    state["row_var"].mul_(beta2).add_(row, alpha=1.0 - beta2)
                    state["col_var"].mul_(beta2).add_(col, alpha=1.0 - beta2)
                    normalizer = state["row_var"].mean().clamp_min(eps)
                    estimate = (
                        state["row_var"].unsqueeze(1)
                        * state["col_var"].unsqueeze(0)
                        / normalizer
                    ).clamp_min(eps)
                    update = matrix_grad / estimate.sqrt()
                    update = update.reshape_as(parameter)
                else:
                    squared = grad.square().add_(eps)
                    state["exp_avg_sq"].mul_(beta2).add_(
                        squared, alpha=1.0 - beta2
                    )
                    update = grad / state["exp_avg_sq"].clamp_min(eps).sqrt()

                update_rms = update.square().mean().sqrt().clamp_min(eps)
                update = update / (update_rms / group["clip_threshold"]).clamp_min(1.0)
                if group["weight_decay"]:
                    parameter.mul_(1.0 - group["lr"] * group["weight_decay"])
                if parameter.dtype == torch.bfloat16:
                    # FP32 update arithmetic + stochastic rounding back to
                    # BF16 so sub-spacing updates are not erased.
                    updated = parameter.float() - group["lr"] * update.float()
                    parameter.copy_(stochastic_round_bf16(updated))
                else:
                    parameter.add_(update.to(dtype=parameter.dtype), alpha=-group["lr"])
        return loss


def export_optimizer_state(
    optimizer: FactoredAdafactor,
    named_parameters: list[tuple[str, torch.nn.Parameter]],
) -> dict[str, dict[str, Any]]:
    """Detach one active optimizer window's small factored states to CPU RAM."""
    result: dict[str, dict[str, Any]] = {}
    for name, parameter in named_parameters:
        state = optimizer.state.get(parameter)
        if not state:
            continue
        result[name] = {
            key: value.detach().cpu().clone() if isinstance(value, torch.Tensor) else value
            for key, value in state.items()
        }
    return result


def import_optimizer_state(
    optimizer: FactoredAdafactor,
    named_parameters: list[tuple[str, torch.nn.Parameter]],
    saved: dict[str, dict[str, Any]] | None,
) -> None:
    """Restore CPU-offloaded factored state only for the active parameter window."""
    if not saved:
        return
    for name, parameter in named_parameters:
        state = saved.get(name)
        if state is None:
            continue
        optimizer.state[parameter] = {
            key: value.to(device=parameter.device) if isinstance(value, torch.Tensor) else value
            for key, value in state.items()
        }

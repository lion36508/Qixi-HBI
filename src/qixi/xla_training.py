"""Single-device XLA training utilities for memory-bounded QIXI block rotation.

All model weights remain resident on the accelerator in BF16. Only one of six
parameter windows receives gradients at a time; factored Adafactor statistics
are checkpointed on CPU between rotations. This reduces optimizer/gradient
memory, but does not guarantee a particular TPU HBM peak: measure it on hardware.
"""
from __future__ import annotations

import math
from collections import OrderedDict
from typing import Any, Iterable

import torch
from torch.nn import functional as F
from torch.optim import Optimizer

from .actions import ACTION_NAMES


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


# Elements per Adafactor workspace chunk. One FP32 chunk is 8 MiB; the
# step keeps only a few chunk tensors live at a time, so transient
# workspace is bounded independent of parameter size.
_ADAFACtor_CHUNK_ELEMENTS = 1 << 21


class FactoredAdafactor(Optimizer):
    """Minimal factored second-moment optimizer for rotating large matrix blocks.

    The update streams fixed-size chunks instead of materializing
    full-size FP32 copies (gradient, squared gradient, variance estimate,
    update, updated weights, rounding noise). At 2B scale the largest
    tensor has 37.5M elements, so each such copy was 143 MiB and the live
    transient set roughly 0.7-1 GiB of HBM per step against the 16 GB
    single-chip budget. Chunking keeps the exact same math -- factored
    row/col variance, RMS clipping, weight decay, stochastic BF16
    rounding -- with bounded workspace. Non-contiguous parameters (none
    in this model) keep the whole-tensor path for correctness.
    """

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
        # Non-finite gradient guard: a finite loss can still produce NaN/Inf
        # gradients (sqrt/log derivatives at 0, overflow in a window). One
        # such step would poison the weights AND the factored state for
        # every later step, so the whole step is skipped atomically and
        # reported here instead of being applied.
        self.skipped_nonfinite_steps = 0
        self.last_step_skipped_nonfinite = False

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        self.last_step_skipped_nonfinite = False
        # Finite check via scalar extrema, not isfinite(): the latter
        # materializes full-size abs/bool copies of every gradient
        # (71.5 MiB + 35.8 MiB for the largest 2B tensor) each step.
        # amax/amin propagate NaN, so both extrema are finite iff every
        # element is.
        flags = [
            ~(torch.isfinite(parameter.grad.amax())
              & torch.isfinite(parameter.grad.amin()))
            for group in self.param_groups
            for parameter in group["params"]
            if parameter.grad is not None and not parameter.grad.is_sparse
            and parameter.grad.numel() > 0
        ]
        if flags and bool(torch.stack(flags).any().cpu()):
            self.skipped_nonfinite_steps += 1
            self.last_step_skipped_nonfinite = True
            return loss
        for group in self.param_groups:
            for parameter in group["params"]:
                gradient = parameter.grad
                if gradient is None:
                    continue
                if gradient.is_sparse:
                    raise RuntimeError("FactoredAdafactor does not support sparse gradients")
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
                if parameter.is_contiguous() and gradient.is_contiguous():
                    self._step_parameter_chunked(
                        parameter, gradient.detach(), state, group, beta2)
                else:
                    self._step_parameter_whole(
                        parameter, gradient.detach(), state, group, beta2)
        return loss

    @staticmethod
    def _apply_update_chunk(param_chunk, update, group) -> None:
        if group["weight_decay"]:
            param_chunk.mul_(1.0 - group["lr"] * group["weight_decay"])
        if param_chunk.dtype == torch.bfloat16:
            # FP32 update arithmetic + stochastic rounding back to BF16
            # so sub-spacing updates are not erased.
            updated = param_chunk.float()
            updated.add_(update, alpha=-group["lr"])
            param_chunk.copy_(stochastic_round_bf16(updated))
        else:
            param_chunk.add_(
                update.to(dtype=param_chunk.dtype), alpha=-group["lr"])

    @staticmethod
    def _clip_divisor(squared_sum, numel, group):
        update_rms = (squared_sum / max(1, numel)).sqrt().clamp_min(group["eps"])
        return (update_rms / group["clip_threshold"]).clamp_min(1.0)

    def _step_parameter_chunked(self, parameter, gradient, state, group,
                                beta2) -> None:
        eps = group["eps"]
        if state["factored"]:
            cols = parameter.shape[-1]
            rows = parameter.numel() // cols
            param_matrix = parameter.detach().reshape(rows, cols)
            grad_matrix = gradient.reshape(rows, cols)
            rows_per_chunk = max(1, _ADAFACtor_CHUNK_ELEMENTS // cols)
            row_means = torch.empty(
                rows, device=parameter.device, dtype=torch.float32)
            col_sum = torch.zeros(
                cols, device=parameter.device, dtype=torch.float32)
            for start in range(0, rows, rows_per_chunk):
                stop = min(rows, start + rows_per_chunk)
                squared = grad_matrix[start:stop].float().square().add_(eps)
                row_means[start:stop] = squared.mean(dim=1)
                col_sum += squared.sum(dim=0)
            state["row_var"].mul_(beta2).add_(row_means, alpha=1.0 - beta2)
            state["col_var"].mul_(beta2).add_(
                col_sum / rows, alpha=1.0 - beta2)
            normalizer = state["row_var"].mean().clamp_min(eps)

            def update_chunk(start, stop):
                estimate = (
                    state["row_var"][start:stop].unsqueeze(1)
                    * state["col_var"].unsqueeze(0) / normalizer
                ).clamp_min(eps)
                return grad_matrix[start:stop].float() / estimate.sqrt()

            squared_sum = torch.zeros(
                (), device=parameter.device, dtype=torch.float32)
            for start in range(0, rows, rows_per_chunk):
                stop = min(rows, start + rows_per_chunk)
                squared_sum += update_chunk(start, stop).square().sum()
            divisor = self._clip_divisor(squared_sum, parameter.numel(), group)
            for start in range(0, rows, rows_per_chunk):
                stop = min(rows, start + rows_per_chunk)
                update = update_chunk(start, stop).div_(divisor)
                self._apply_update_chunk(
                    param_matrix[start:stop], update, group)
        else:
            param_flat = parameter.detach().reshape(-1)
            grad_flat = gradient.reshape(-1)
            exp_flat = state["exp_avg_sq"].reshape(-1)
            numel = parameter.numel()

            def update_chunk(start, stop):
                return grad_flat[start:stop].float() / (
                    exp_flat[start:stop].clamp_min(eps).sqrt())

            squared_sum = torch.zeros(
                (), device=parameter.device, dtype=torch.float32)
            for start in range(0, numel, _ADAFACtor_CHUNK_ELEMENTS):
                stop = min(numel, start + _ADAFACtor_CHUNK_ELEMENTS)
                squared = grad_flat[start:stop].float().square().add_(eps)
                exp_flat[start:stop].mul_(beta2).add_(
                    squared, alpha=1.0 - beta2)
                squared_sum += update_chunk(start, stop).square().sum()
            divisor = self._clip_divisor(squared_sum, numel, group)
            for start in range(0, numel, _ADAFACtor_CHUNK_ELEMENTS):
                stop = min(numel, start + _ADAFACtor_CHUNK_ELEMENTS)
                update = update_chunk(start, stop).div_(divisor)
                self._apply_update_chunk(param_flat[start:stop], update, group)

    def _step_parameter_whole(self, parameter, gradient, state, group,
                              beta2) -> None:
        """Whole-tensor path, only for non-contiguous parameters."""
        eps = group["eps"]
        grad = gradient.float()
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
            update = (matrix_grad / estimate.sqrt()).reshape_as(parameter)
        else:
            squared = grad.square().add_(eps)
            state["exp_avg_sq"].mul_(beta2).add_(squared, alpha=1.0 - beta2)
            update = grad / state["exp_avg_sq"].clamp_min(eps).sqrt()
        update_rms = update.square().mean().sqrt().clamp_min(eps)
        update = update / (update_rms / group["clip_threshold"]).clamp_min(1.0)
        self._apply_update_chunk(parameter.detach(), update, group)


def cpu_snapshot(value: torch.Tensor) -> torch.Tensor:
    """Detached CPU copy isolated from the live tensor, copied exactly once.

    ``.cpu()`` on a device tensor already allocates the CPU copy, so the
    old ``.cpu().clone()`` copied every tensor twice (peak extra RAM = the
    largest tensor, ~75 MiB BF16 / 143 MiB FP32 at 2B scale, plus a full
    extra pass over ~4 GB of weights per checkpoint). Only a tensor that
    is already on CPU needs the clone: there ``.cpu()`` is a no-op view
    sharing storage with the live weights.
    """
    detached = value.detach()
    return detached.clone() if detached.device.type == "cpu" else detached.cpu()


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
            key: cpu_snapshot(value) if isinstance(value, torch.Tensor) else value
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


# ---------------------------------------------------------------------------
# Batched episode training (Phase C)
#
# The trainer previously ran batch=1: two full forwards per single voxel
# transition. It now steps B parallel voxel episodes per optimizer step
# with B fixed for the whole run, so every tensor shape is static for XLA
# (no data-dependent shape changes; empty memory slots are zeros, episode
# rollover replaces a world in its slot without changing B).
# ---------------------------------------------------------------------------


DEFAULT_BATCH_SIZE = 8


def stack_static(items: list[torch.Tensor], batch_size: int) -> torch.Tensor:
    """Stack exactly ``batch_size`` equally-shaped [1,...] tensors to [B,...]."""
    if len(items) != int(batch_size):
        raise ValueError(
            f"static batch requires exactly {batch_size} items, got {len(items)}"
        )
    shapes = {tuple(item.shape) for item in items}
    if len(shapes) != 1 or next(iter(shapes))[0] != 1:
        raise ValueError(f"batch items must share one [1,...] shape, got {shapes}")
    return torch.cat(items, dim=0)


def grounded_efe_supervision_loss(outputs, action_id, reward, event):
    """Supervise selected actions' EFE heads from observed transitions.

    Batched: heads [B,8], one action/reward/event per batch item (scalars
    and a single event dict are accepted for B=1 callers). Targets:
    observed utility for preference, binary adverse-event occurrence for
    risk, detached JEPA surprise for ambiguity, successful inspection for
    epistemic value.
    """
    risk_logits = outputs.get("risk_logits")
    if not isinstance(risk_logits, torch.Tensor) or risk_logits.ndim != 2 \
            or risk_logits.shape[1] != len(ACTION_NAMES):
        raise ValueError("outputs['risk_logits'] must have shape [B,8]")
    batch = risk_logits.shape[0]
    if isinstance(action_id, int) and not isinstance(action_id, bool):
        action_id = [action_id]
    actions = torch.as_tensor(list(action_id), dtype=torch.long)
    if actions.shape != (batch,) or bool(((actions < 0) | (actions >= 8)).any()):
        raise ValueError("action_ids must be integers in [0,7], one per batch item")
    if isinstance(reward, (int, float)) and not isinstance(reward, bool):
        reward = [float(reward)]
    reward_values = [float(value) for value in reward]
    if len(reward_values) != batch or not all(
            math.isfinite(value) for value in reward_values):
        raise ValueError("reward targets must be finite, one per batch item")
    if isinstance(event, dict):
        event = [event]
    events = list(event)
    if len(events) != batch or not all(isinstance(e, dict) for e in events):
        raise ValueError("events must be dictionaries, one per batch item")

    risk_target, epistemic_target = [], []
    for event in events:
        raw_risk = event.get("risk", 0.0)
        if isinstance(raw_risk, bool):
            raise ValueError("event risk target must be finite and in [0,1]")
        risk_value = float(0.0 if raw_risk is None else raw_risk)
        if not math.isfinite(risk_value) or not 0.0 <= risk_value <= 1.0:
            raise ValueError("event risk target must be finite and in [0,1]")
        risk_target.append(1.0 if (
            event.get("self_caused_harm") is True
            or event.get("obstruction") is True
            or event.get("collision") is True
            or risk_value > 0.0
        ) else 0.0)
        epistemic_target.append(
            1.0 if event.get("inspected") not in (None, False, "") else 0.0
        )

    device = risk_logits.device
    index = actions.to(device).unsqueeze(1)

    def selected(name):
        value = outputs.get(name)
        if not isinstance(value, torch.Tensor) or value.shape != (batch, 8):
            raise ValueError(f"outputs[{name!r}] must have shape [{batch},8]")
        # Non-finite internal outputs flow into the loss on purpose:
        # every caller checks loss finiteness before stepping, so a
        # poisoned step is skipped there instead of crashing here.
        return value.gather(1, index).squeeze(1).float()

    surprise = outputs.get("surprise_score")
    if surprise is None:
        ambiguity_target = torch.zeros(batch, device=device)
    else:
        if not isinstance(surprise, torch.Tensor) or surprise.numel() != batch:
            raise ValueError("surprise_score must have one value per batch item")
        ambiguity_target = surprise.detach().to(
            device=device, dtype=torch.float32).reshape(batch).clamp(0.0, 1.0)

    risk_t = torch.tensor(risk_target, device=device)
    preference_t = torch.tensor(
        [max(-1.0, min(1.0, value)) for value in reward_values], device=device)
    epistemic_t = torch.tensor(epistemic_target, device=device)
    risk_loss = F.binary_cross_entropy_with_logits(selected("risk_logits"), risk_t)
    preference_loss = F.smooth_l1_loss(selected("preference"), preference_t)
    ambiguity_loss = F.binary_cross_entropy_with_logits(
        selected("ambiguity_logits"), ambiguity_target)
    epistemic_loss = F.binary_cross_entropy_with_logits(
        selected("epistemic_logits"), epistemic_t)
    return {
        "total_loss": (0.5 * risk_loss + 0.5 * preference_loss
                       + 0.25 * ambiguity_loss + 0.25 * epistemic_loss),
        "risk_loss": risk_loss,
        "preference_loss": preference_loss,
        "ambiguity_loss": ambiguity_loss,
        "epistemic_loss": epistemic_loss,
        "risk_target": risk_t.detach(),
        "preference_target": preference_t.detach(),
        "ambiguity_target": ambiguity_target.detach(),
        "epistemic_target": epistemic_t.detach(),
    }


def training_objective(outputs, *, action_ids, rewards, reward_baselines,
                       events, probabilities):
    """The one scalar objective for wake steps and idle replay alike.

    ``probabilities`` are the shielded action probabilities [B,8]; policy
    loss is mean REINFORCE with per-episode reward baselines. Keeping a
    single objective definition means idle deliberation optimizes exactly
    what wake training optimizes, on replayed transitions.
    """
    jepa_loss = outputs.get("jepa_loss")
    if jepa_loss is None:
        raise RuntimeError("training objective needs a next-state JEPA target")
    # action_ids / rewards / baselines arrive as host sequences; validate
    # them on the host. The old code moved them to the device and then
    # read them back -- bool(isfinite(advantage).all()) plus
    # actions.tolist() -- two host syncs per step for values the host
    # already knew, draining the TPU queue between forward and backward.
    host_actions = (
        action_ids.tolist() if isinstance(action_ids, torch.Tensor)
        else list(action_ids)
    )
    actions = torch.as_tensor(host_actions, dtype=torch.long,
                                device=probabilities.device)
    batch = probabilities.shape[0]
    if actions.shape != (batch,):
        raise ValueError("action_ids must have one value per batch item")
    reward_list = list(rewards)
    baseline_list = list(reward_baselines)
    advantages = [float(r) - float(b)
                  for r, b in zip(reward_list, baseline_list)]
    if len(advantages) != batch or len(reward_list) != batch \
            or len(baseline_list) != batch \
            or not all(math.isfinite(value) for value in advantages):
        raise ValueError("rewards/baselines must be finite, one per batch item")
    advantage = torch.tensor(
        advantages, device=probabilities.device, dtype=torch.float32)
    selected = probabilities.gather(1, actions.unsqueeze(1)).squeeze(1)
    policy_loss = -(selected.clamp_min(1e-8).log().float() * advantage).mean()
    efe = grounded_efe_supervision_loss(
        outputs, host_actions, reward_list, events)
    loss = (
        jepa_loss
        + 0.10 * policy_loss
        + 0.25 * efe["total_loss"]
        + 0.05 * outputs["calibration_loss"]
        + 0.05 * outputs["allostasis_loss"]
        + 0.05 * outputs["tom_loss"]
        + 1e-4 * outputs["action_scores"].float().square().mean()
        + 0.01 * outputs["router_aux_loss"]
    )
    return {"loss": loss, "policy_loss": policy_loss, "efe": efe}

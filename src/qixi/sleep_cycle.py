"""Sleep replay with CPU-offloaded, per-tensor Fisher protection."""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn


def _local_tensor(value: torch.Tensor) -> torch.Tensor:
    """Return local shard for DTensor parameters/gradients, otherwise the tensor."""
    to_local = getattr(value, "to_local", None)
    return to_local() if callable(to_local) else value


# Elements per Fisher-penalty chunk. The FP32 diff of one chunk is
# 64 MiB transient; nothing parameter-sized is retained for backward.
_FISHER_CHUNK_ELEMENTS = 1 << 24


class _FisherPenaltyTerm(torch.autograd.Function):
    """0.5 * strength * importance * mean((parameter - anchor) ** 2).

    The plain expression retains an FP32 copy of (parameter - anchor)
    for every gradient-active tensor until backward runs. At 2B scale
    the active rotation window is 153M-430M parameters, so idle replay
    held 0.57-1.60 GiB of FP32 diffs in HBM (plus a full FP32 anchor
    transfer per tensor) against the 16 GB single-chip budget. This
    term instead streams the CPU BF16 anchor in fixed-size chunks in
    both passes and recomputes the diff in backward from the resident
    parameter, so retained device memory is one chunk, independent of
    window size. Value and gradient are the same FP32 arithmetic as
    the plain expression; double backward is not supported (nothing
    in the trainer differentiates through the penalty twice).
    """

    @staticmethod
    def forward(ctx, parameter, anchor_cpu, importance, strength):
        ctx.save_for_backward(parameter)
        ctx.anchor_cpu = anchor_cpu
        ctx.importance = float(importance)
        ctx.strength = float(strength)
        flat = parameter.detach().reshape(-1)
        anchor = anchor_cpu.reshape(-1)
        total = torch.zeros((), dtype=torch.float32, device=parameter.device)
        for start in range(0, flat.numel(), _FISHER_CHUNK_ELEMENTS):
            stop = start + _FISHER_CHUNK_ELEMENTS
            diff = flat[start:stop].float() - anchor[start:stop].to(
                device=parameter.device, dtype=torch.float32)
            total = total + diff.square().sum()
        scale = 0.5 * ctx.strength * ctx.importance / max(1, flat.numel())
        return total * scale

    @staticmethod
    def backward(ctx, grad_output):
        (parameter,) = ctx.saved_tensors
        flat = parameter.detach().reshape(-1)
        anchor = ctx.anchor_cpu.reshape(-1)
        # d/dparameter = strength * importance * (parameter - anchor) / numel
        coefficient = grad_output.float() * (
            ctx.strength * ctx.importance / max(1, flat.numel()))
        gradient = torch.empty_like(flat)
        for start in range(0, flat.numel(), _FISHER_CHUNK_ELEMENTS):
            stop = start + _FISHER_CHUNK_ELEMENTS
            diff = flat[start:stop].float() - anchor[start:stop].to(
                device=parameter.device, dtype=torch.float32)
            gradient[start:stop] = (diff * coefficient).to(gradient.dtype)
        return gradient.reshape_as(parameter), None, None, None


class FisherConsolidator:
    """CPU-offloaded BF16 anchors with one Fisher importance scalar per tensor.

    This is a blockwise/per-tensor Fisher approximation, not a full diagonal
    Fisher matrix. Anchors remain on host memory, so the helper avoids allocating
    another FP32 model-sized tensor set on accelerator HBM.
    """

    def __init__(self, model: nn.Module, decay: float = 0.95) -> None:
        if not 0.0 <= float(decay) < 1.0:
            raise ValueError("decay must be in [0,1)")
        self.decay = float(decay)
        self.fisher: dict[str, torch.Tensor] = {}
        self.anchor: dict[str, torch.Tensor] = {}
        for name, parameter in model.named_parameters():
            if not parameter.requires_grad:
                continue
            local = _local_tensor(parameter.detach())
            self.fisher[name] = torch.zeros((), dtype=torch.float32, device="cpu")
            anchor = local.to(device="cpu", dtype=torch.bfloat16)
            # .to() already copied unless the parameter was CPU BF16;
            # cloning unconditionally doubled the ~3.8 GB anchor set in
            # host RAM at construction. Clone only when storage is shared.
            if anchor.data_ptr() == local.data_ptr():
                anchor = anchor.clone()
            self.anchor[name] = anchor

    @torch.no_grad()
    def observe_gradients(self, model: nn.Module) -> None:
        # One stacked device->host transfer for the whole active window.
        # The previous loop synced per tensor (13-32 host syncs per wake
        # step at 2B scale, each forcing the accelerator to drain) and
        # materialized FP32 + squared copies of every gradient. The norm
        # reduction needs no full-size copy either: mean(g^2) streams
        # fixed 2M-element chunks (8 MiB FP32) accumulating in FP32 even
        # for BF16 gradients. A plain vector_norm(dtype=float32) cast the
        # whole BF16 gradient to FP32 internally (~150 MiB transient for
        # the largest 37.5M-element tensor, profiler-proved; same pattern
        # PR #17 removed from the grad report), and reshape(-1) copied a
        # non-contiguous gradient whole before that.
        names: list[str] = []
        estimates: list[torch.Tensor] = []
        for name, parameter in model.named_parameters():
            if name not in self.fisher or parameter.grad is None:
                continue
            gradient = _local_tensor(parameter.grad.detach())
            values = gradient.coalesce().values() if gradient.is_sparse else gradient
            squared = torch.zeros(
                (), dtype=torch.float32, device=values.device)
            if values.ndim == 0:
                squared = values.float().square().reshape(())
            elif values.numel():
                # Slice along dim 0 (views, even when non-contiguous);
                # each chunk's FP32 cast is at most 8 MiB. NaN/Inf
                # propagate through square+sum exactly as through the
                # norm, so the non-finite skip below is unchanged.
                per_row = max(1, values.numel() // values.shape[0])
                rows_per_chunk = max(1, (1 << 21) // per_row)
                for start in range(0, values.shape[0], rows_per_chunk):
                    chunk = values[start:start + rows_per_chunk]
                    squared = squared + chunk.float().square().sum()
            names.append(name)
            estimates.append(squared / max(1, gradient.numel()))
        if not estimates:
            return
        observed = torch.stack(estimates).cpu().tolist()
        for name, estimate in zip(names, observed):
            if not math.isfinite(estimate):
                # A NaN/Inf gradient must not poison the Fisher scalar:
                # once NaN, every later penalty (and idle step) is NaN.
                continue
            self.fisher[name].mul_(self.decay).add_(
                estimate, alpha=1.0 - self.decay)

    def penalty(self, model: nn.Module, strength: float = 1.0) -> torch.Tensor:
        """EWC penalty over gradient-active tensors with observed Fisher.

        Frozen rotation windows contribute no gradient, so including them
        would only transfer every CPU anchor to the accelerator for a
        zero-gradient term (gigabytes at 2B scale). They are skipped.
        """
        terms = []
        for name, parameter in model.named_parameters():
            if name not in self.fisher or not parameter.requires_grad:
                continue
            importance = float(self.fisher[name])
            if importance <= 0.0:
                continue
            local = _local_tensor(parameter)
            # Per-tensor mean squared deviation keeps the penalty scale
            # bounded when layers have very different parameter counts.
            # The chunked term streams the CPU anchor and retains no
            # FP32 diff for backward (see _FisherPenaltyTerm).
            terms.append(_FisherPenaltyTerm.apply(
                local, self.anchor[name], importance, float(strength)))
        if not terms:
            parameter = next(model.parameters(), None)
            return torch.zeros((), device=parameter.device if parameter is not None else "cpu")
        # Each term already carries its 0.5 * strength * importance scale.
        return torch.stack(terms).sum()

    @torch.no_grad()
    def consolidate_anchor(self, model: nn.Module, minimum_fisher: float = 0.0,
                           names: set[str] | None = None) -> int:
        updated = 0
        for name, parameter in model.named_parameters():
            if name not in self.anchor:
                continue
            if names is not None and name not in names:
                continue
            if float(self.fisher[name]) > float(minimum_fisher):
                local = _local_tensor(parameter.detach())
                self.anchor[name].copy_(local.to(device="cpu", dtype=torch.bfloat16))
                updated += 1
        return updated


@dataclass(eq=False)
class ReplayTransition:
    """One observed transition kept for idle/sleep replay (CPU tensors).

    eq=False: identity equality only. The generated dataclass __eq__
    compares tensor fields and raises "Boolean value of Tensor with more
    than one value is ambiguous" (live T4 ignition crash, 2026-12-19).
    """
    patches: torch.Tensor
    frames: torch.Tensor
    next_patches: torch.Tensor
    next_frames: torch.Tensor
    memory_patches: torch.Tensor
    memory_frames: torch.Tensor
    action: int
    reward: float
    reward_baseline: float
    event: dict
    appraisal: dict
    partner_delta: float
    actual_ok: float
    surprise: float
    order: int = 0


class SurpriseReplayBuffer:
    """Bounded store of the highest-surprise (unresolved) transitions.

    Wake training adds every transition; when full, a new transition is
    kept only if its surprise exceeds the least surprising stored one.
    After idle replay the stored surprise is replaced by the re-measured
    value, so resolved transitions lose priority honestly and unresolved
    ones are replayed again at the next idle phase.
    """

    def __init__(self, capacity: int = 256) -> None:
        if int(capacity) < 1:
            raise ValueError("replay capacity must be positive")
        self.capacity = int(capacity)
        self._items: list[ReplayTransition] = []
        self._counter = 0

    def __len__(self) -> int:
        return len(self._items)

    def add(self, transition: ReplayTransition) -> bool:
        if not math.isfinite(float(transition.surprise)):
            # NaN surprise corrupts every later sort/eviction comparison.
            return False
        transition.order = self._counter
        self._counter += 1
        if len(self._items) < self.capacity:
            self._items.append(transition)
            return True
        weakest_index = min(
            range(len(self._items)),
            key=lambda i: (self._items[i].surprise, -self._items[i].order))
        if transition.surprise <= self._items[weakest_index].surprise:
            return False
        # Identity eviction by index: list.remove() would invoke __eq__
        # on tensor-holding transitions.
        del self._items[weakest_index]
        self._items.append(transition)
        return True

    def top(self, batch_size: int) -> list[ReplayTransition]:
        """Highest-surprise transitions, deterministic tie-break by age."""
        ranked = sorted(self._items, key=lambda item: (-item.surprise, item.order))
        return ranked[:int(batch_size)]


_REPLAY_TENSOR_FIELDS = (
    "patches", "frames", "next_patches", "next_frames",
    "memory_patches", "memory_frames",
)
_APPRAISAL_KEYS = (
    "harm_signal", "prosocial_signal", "success_signal",
    "obstruction_signal",
)


def _idle_input_tensors(items, batch_size: int, device):
    """Idle-replay inputs: one transfer per tensor, not per item/signal.

    Measured on the old construction (meta device, batch 8): 58
    host->device creations/transfers per idle_deliberation call -- each
    of the six replay tensor fields moved every item separately before
    the on-device cat (6 x 8), the four appraisal signals were built
    with torch.tensor(..., device=device), and forward() rebuilt the
    action / partner_delta / actual_ok tensors on both the training
    and the re-measure pass (3 x 2). Replay transitions are host (CPU)
    tensors, so each field is cat'ed on its own device first and
    transferred once; the six float signals stack into one host
    float32 tensor transferred once (contiguous row views go to the
    model); the long actions are the eighth and last transfer. The
    same tensors serve both forwards, exactly as the batched replay
    fields already did -- nothing downstream mutates them in place.
    Values, dtypes and [B,...] / [B] shapes are bit-identical to the
    per-item construction, and stack_static's count/shape validation
    (and its error messages) is preserved. Items stored across mixed
    devices keep the old per-item move for that field.
    """
    if len(items) != int(batch_size):
        raise ValueError(
            f"static batch requires exactly {batch_size} items, "
            f"got {len(items)}")
    batch = {}
    for field in _REPLAY_TENSOR_FIELDS:
        tensors = [getattr(item, field) for item in items]
        shapes = {tuple(tensor.shape) for tensor in tensors}
        if len(shapes) != 1 or next(iter(shapes))[0] != 1:
            raise ValueError(
                f"batch items must share one [1,...] shape, got {shapes}")
        if len({tensor.device for tensor in tensors}) == 1:
            batch[field] = torch.cat(tensors, dim=0).to(device)
        else:
            batch[field] = torch.cat(
                [tensor.to(device) for tensor in tensors], dim=0)
    floats = torch.tensor(
        [[float(item.appraisal[key]) for item in items]
         for key in _APPRAISAL_KEYS]
        + [[float(item.partner_delta) for item in items],
           [float(item.actual_ok) for item in items]],
        dtype=torch.float32,
    ).to(device=device)
    actions = torch.tensor(
        [item.action for item in items], dtype=torch.long).to(device=device)
    signals = {key: floats[row] for row, key in enumerate(_APPRAISAL_KEYS)}
    signals["partner_delta"] = floats[len(_APPRAISAL_KEYS)]
    signals["actual_ok"] = floats[len(_APPRAISAL_KEYS) + 1]
    return batch, actions, signals


def idle_deliberation(model, optimizer, buffer: SurpriseReplayBuffer, *,
                      batch_size: int, prior_state, affect_state,
                      fisher: FisherConsolidator | None = None,
                      fisher_strength: float = 1.0) -> dict:
    """Wake->Idle: replay unresolved high-surprise transitions, no new input.

    One optimizer step on the same objective as wake training plus the
    Fisher/EWC penalty (sleep consolidation), with prior state updated
    from the replayed JEPA error. Surprise is re-measured after the step
    and written back to the buffer; whether it fell is reported, never
    assumed. Shapes are the fixed training batch shape. Replay uses
    unshielded action probabilities (the causal shield applied at wake
    time to the then-current records; it is not stored per transition).
    """
    from .xla_training import training_objective

    if len(buffer) < int(batch_size):
        return {"ran": False, "reason": "insufficient_replay_transitions",
                "buffered": len(buffer)}
    items = buffer.top(batch_size)
    device = affect_state.device
    # Built once, reused by both forwards: 8 transfers total at any
    # batch size (see _idle_input_tensors), not 58 at batch 8.
    batch, actions, signals = _idle_input_tensors(items, batch_size, device)

    def forward(update_prior_state: bool):
        return model(
            batch["patches"], batch["frames"], actions,
            batch["next_patches"], batch["next_frames"],
            external_memory_byte_patches=batch["memory_patches"],
            external_memory_frames=batch["memory_frames"],
            previous_affect=affect_state, affect_dt=1.0, rollout_horizon=0,
            prior_state=prior_state, update_prior_state=update_prior_state,
            **signals,
        )

    was_training = model.training
    model.train()
    try:
        optimizer.zero_grad(set_to_none=True)
        outputs = forward(update_prior_state=True)
        objective = training_objective(
            outputs,
            action_ids=[item.action for item in items],
            rewards=[item.reward for item in items],
            reward_baselines=[item.reward_baseline for item in items],
            events=[item.event for item in items],
            probabilities=outputs["action_probabilities"],
        )
        penalty = (fisher.penalty(model, strength=fisher_strength)
                   if fisher is not None else torch.zeros((), device=device))
        loss = objective["loss"] + penalty
        # One stacked device->host transfer for both report values.
        # The finite guard and every return path below reuse these
        # floats; reading loss and penalty separately at report time
        # synced twice more (four host syncs per idle step in total,
        # each draining the TPU async queue). Stack promotion widens
        # to the wider float dtype, so both values convert to Python
        # float bit-exactly as float(loss)/float(penalty) did, for
        # BF16/FP32/FP64 loss against the FP32 Fisher penalty (or the
        # FP32 zero when fisher is None).
        loss_value, penalty_value = torch.stack(
            [loss.detach(), penalty.detach()]).cpu().tolist()
        if not math.isfinite(loss_value):
            # Report and skip instead of crashing the trainer: no update
            # has been applied yet, and Sleep consolidation / episode
            # rollover must still run. The caller logs the reason.
            optimizer.zero_grad(set_to_none=True)
            return {"ran": False, "reason": "non_finite_loss",
                    "buffered": len(buffer)}
        loss.backward()
        if fisher is not None:
            fisher.observe_gradients(model)
        optimizer.step()
        if getattr(optimizer, "last_step_skipped_nonfinite", False):
            optimizer.zero_grad(set_to_none=True)
            return {"ran": False, "reason": "non_finite_gradients",
                    "loss": loss_value,
                    "buffered": len(buffer)}
        world_model = getattr(model, "world_model", None)
        if world_model is not None and hasattr(world_model, "update_target"):
            # Idle replay rotates windows too: EMA only if this replay
            # actually trained the online encoder.
            world_model.update_target(only_if_online_trained=True)
        with torch.no_grad():
            remeasured = forward(update_prior_state=False)
        surprise_after = remeasured["surprise_score"].detach().cpu().tolist()
    finally:
        model.train(was_training)
    surprise_before = [item.surprise for item in items]
    for item, value in zip(items, surprise_after):
        # Never write a non-finite surprise back: it would corrupt the
        # buffer's ranking. Keep the previous (finite) value instead.
        if math.isfinite(float(value)):
            item.surprise = float(value)
    return {
        "ran": True,
        "loss": loss_value,
        "fisher_penalty": penalty_value,
        "surprise_before": sum(surprise_before) / len(items),
        # Mean of the stored (finite) surprises after writeback.
        "surprise_after": sum(item.surprise for item in items) / len(items),
        "next_prior_state": outputs["next_prior_state"],
        "affect": outputs["affect"].detach(),
        "buffered": len(buffer),
    }


def consolidate_causal_rules(
    store,
    *,
    min_support: int = 2,
    min_confidence: float = 0.8,
) -> dict[str, object]:
    """Consolidate repeated action interventions into external SQLite rules.

    This is empirical intervention evidence, not a claim of formal causal
    identification. A rule is written only when at least min_support matching
    observations agree on a non-neutral outcome with min_confidence.
    """
    if int(min_support) < 2:
        raise ValueError("min_support must be at least 2")
    if not 0.5 <= float(min_confidence) <= 1.0:
        raise ValueError("min_confidence must be in [0.5,1.0]")
    if store is None:
        raise ValueError("a connected permanent SQLite store is required")

    groups = store.causal_evidence_groups()
    qualified = 0
    rule_ids: list[int] = []
    causal_edge_ids: list[int] = []
    for group in groups:
        support = int(group["support"])
        if support < int(min_support):
            continue
        harmful = int(group["harmful_count"])
        beneficial = int(group["beneficial_count"])
        neutral = max(0, support - harmful - beneficial)
        outcomes = {
            "harmful": harmful,
            "beneficial": beneficial,
            "neutral": neutral,
        }
        outcome, count = max(outcomes.items(), key=lambda item: item[1])
        confidence = count / support
        if outcome == "neutral" or count < int(min_support) or confidence < float(min_confidence):
            continue

        qualified += 1
        effects = {
            "outcome": outcome,
            "support": support,
            "confidence": round(confidence, 6),
            "mean_energy_delta": round(float(group["mean_energy_delta"]), 8),
            "mean_stability_delta": round(float(group["mean_stability_delta"]), 8),
            "mean_trust_delta": round(float(group["mean_trust_delta"]), 8),
            "evidence_type": "repeated_observed_intervention",
        }
        if outcome == "harmful":
            effects["forbid_action"] = str(group["action"])
        subject = (
            f"causal:{group['episode_id']}:{group['action']}:{group['subject']}"
        )
        rule_id = store.put_rule(
            subject, dict(group["conditions"]), effects,
            confidence=confidence, mx=0.0,
            my=2.0 * confidence - 1.0, mz=-0.8,
        )
        rule_ids.append(int(rule_id))
        edge_id = store.put_causal_edge(
            f"action:{group['action']}",
            f"outcome:{outcome}",
            conditions=dict(group["conditions"]),
            confidence=confidence,
            support=support,
            evidence_type="repeated_observed_intervention",
        )
        causal_edge_ids.append(int(edge_id))

    return {
        "evidence_groups": len(groups),
        "qualified_groups": qualified,
        "rules_consolidated": len(rule_ids),
        "rule_ids": rule_ids,
        "causal_edges_written": len(causal_edge_ids),
        "causal_edge_ids": causal_edge_ids,
        "min_support": int(min_support),
        "min_confidence": float(min_confidence),
    }

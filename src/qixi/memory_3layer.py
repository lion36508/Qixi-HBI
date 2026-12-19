"""Bounded working memory, surprise-updated fast weights and permanent query head."""
from __future__ import annotations

import torch
from torch import nn

from .ops_3d_lowbit import BudgetedMLP


class ThreeLayerMemory(nn.Module):
    def __init__(self, d_model: int = 2048, budget: int = 430_000_000,
                 working_slots: int = 8, fast_budget: int = 300_000_000) -> None:
        super().__init__()
        fast_budget = int(fast_budget)
        controller_budget = int(budget) - fast_budget
        if fast_budget <= 0 or controller_budget <= 0:
            raise ValueError("fast_budget must be positive and smaller than the total memory budget")
        self.fast_weight_net = BudgetedMLP(d_model, fast_budget, depth=4)
        self.permanent_query_net = BudgetedMLP(d_model, controller_budget, depth=3)
        self.register_buffer("working_slots",
                             torch.zeros(working_slots, d_model), persistent=True)
        self.register_buffer("fast_state",
                             torch.zeros(d_model, d_model, dtype=torch.float32), persistent=True)
        self.register_buffer("write_cursor",
                             torch.zeros((), dtype=torch.long), persistent=True)
        self.working_capacity = int(working_slots)

    def forward(self, latent: torch.Tensor,
                external_context: torch.Tensor | None = None) -> torch.Tensor:
        fast_features = self.fast_weight_net(latent)
        controller_features = self.permanent_query_net(latent)
        disk_query = torch.matmul(
            latent, self.fast_state.to(device=latent.device, dtype=latent.dtype)
        )
        # The bounded working-slot ring is a real read path, not a write-only
        # diagnostic buffer. Empty slots are zero; the active slot values are
        # pooled into a single episodic working context and broadcast over the
        # current latent sequence. Sleep clears this context at the boundary.
        working_context = self.working_slots.to(
            device=latent.device, dtype=latent.dtype
        ).mean(dim=0).view(1, 1, -1)
        memory_state = (
            fast_features + controller_features + disk_query + working_context
        ) / 4.0
        if external_context is not None:
            context = external_context.to(device=latent.device, dtype=latent.dtype)
            if context.ndim == 2:
                context = context.unsqueeze(1)
            if context.ndim != 3 or context.shape[-1] != latent.shape[-1]:
                raise ValueError("external memory context must have shape [B,T,d_model] or [B,d_model]")
            # Retrieved records are a variable-length context; pool them to one
            # slot so they broadcast over the current working sequence.
            context = context.mean(dim=1, keepdim=True)
            if context.shape[0] not in (1, latent.shape[0]):
                raise ValueError("external memory context batch dimension is not broadcastable")
            memory_state = memory_state + context
        return memory_state

    @torch.no_grad()
    def write_one_shot(self, key: torch.Tensor, value: torch.Tensor,
                       surprise: float, *, threshold: float = 0.8,
                       forgetting: float = 0.005) -> bool:
        score = float(surprise)
        # Forgetting is continuous: decay even when this event is not surprising
        # enough to trigger a new one-shot write.
        self.fast_state.mul_(max(0.0, min(1.0, 1.0 - forgetting)))
        if score < threshold:
            return False
        key = key.reshape(-1, self.fast_state.shape[0])[0].to(
            device=self.fast_state.device, dtype=self.fast_state.dtype
        )
        value = value.reshape(-1, self.fast_state.shape[1])[0].to(
            device=self.fast_state.device, dtype=self.fast_state.dtype
        )
        self.fast_state.add_(torch.outer(key, value), alpha=min(1.0, score))
        slot = int(self.write_cursor.item()) % self.working_capacity
        self.working_slots[slot].copy_(value)
        self.write_cursor.add_(1)
        return True

    @torch.no_grad()
    def write_one_shot_batch(self, keys: torch.Tensor, values: torch.Tensor,
                             scores: torch.Tensor, *, threshold: float = 0.8,
                             forgetting: float = 0.005) -> torch.Tensor:
        """Batched equivalent of sequential ``write_one_shot`` calls.

        The training forward used to loop over the batch (B=8) calling
        ``write_one_shot`` per sample: B host syncs to read each score
        (``.cpu().item()`` in the caller), one more sync per actual write
        to read ``write_cursor``, and B full decays of the FP32
        ``fast_state`` (2048x2048 = 16 MiB read+write each) on every
        optimizer step, even when no sample was surprising enough to
        write. Each sync drains the TPU async queue mid-forward.

        This computes the identical sequential result with zero host
        transfers and static shapes: sample ``i`` first decays the state
        and then (if it writes) adds ``alpha_i * outer(key_i, value_i)``,
        so its contribution is decayed once by each later sample, giving
        ``decay**B * state + sum_i alpha_i * decay**(B-1-i) *
        outer(key_i, value_i)`` -- one decay plus one [D,B]x[B,D] matmul.
        Ring-slot writes use a [capacity,B] assignment matmul instead of
        data-dependent indexing, which is exact while writes per batch
        cannot exceed the ring capacity (distinct slots); larger batches
        fall back to the sequential path with a single score transfer.
        NaN scores write with alpha 1, matching ``float('nan') <
        threshold`` being False and ``min(1.0, nan) == 1.0``.

        Returns the write count as an int64 scalar tensor on the scores'
        device, so the caller needs no sync to report it.
        """
        if keys.ndim != 2 or values.shape != keys.shape:
            raise ValueError("keys and values must both have shape [B, d_model]")
        batch = keys.shape[0]
        flat_scores = scores.detach().reshape(-1)
        if flat_scores.shape[0] != batch:
            raise ValueError("scores must have one entry per batch item")
        if batch > self.working_capacity:
            written = 0
            for index, score in enumerate(flat_scores.cpu().tolist()):
                written += int(self.write_one_shot(
                    keys[index], values[index], score,
                    threshold=threshold, forgetting=forgetting))
            return torch.tensor(written, dtype=torch.int64,
                                device=scores.device)
        if batch == 0:
            return torch.zeros((), dtype=torch.int64, device=scores.device)
        decay = max(0.0, min(1.0, 1.0 - forgetting))
        device, dtype = self.fast_state.device, self.fast_state.dtype
        score_values = flat_scores.to(device=device, dtype=torch.float32)
        writes = ~score_values.lt(float(threshold))
        alpha = torch.where(
            torch.isfinite(score_values),
            score_values.clamp_max(1.0),
            torch.ones_like(score_values),
        )
        remaining_decays = torch.arange(
            batch - 1, -1, -1, device=device, dtype=torch.float32)
        weights = alpha * torch.pow(float(decay), remaining_decays)
        weights = torch.where(writes, weights, torch.zeros_like(weights))
        keys_f = keys.detach().to(device=device, dtype=dtype)
        values_f = values.detach().to(device=device, dtype=dtype)
        self.fast_state.mul_(decay ** batch).add_(
            keys_f.t() @ (weights.to(dtype).unsqueeze(1) * values_f))
        # Ring slots: the k-th write in the batch lands in slot
        # (cursor + k) % capacity. Writes <= capacity, so slots are
        # distinct and a one-hot assignment matmul is exact.
        write_order = writes.long().cumsum(0) - writes.long()
        slots = (self.write_cursor.to(device) + write_order) \
            % self.working_capacity
        assignment = (
            slots.unsqueeze(0).eq(
                torch.arange(self.working_capacity, device=device)
                .unsqueeze(1))
            & writes.unsqueeze(0)
        ).to(dtype)
        current_slots = self.working_slots.to(device=device, dtype=dtype)
        updated_slots = assignment @ values_f + (
            1.0 - assignment.sum(dim=1, keepdim=True)) * current_slots
        self.working_slots.copy_(updated_slots.to(
            device=self.working_slots.device,
            dtype=self.working_slots.dtype))
        self.write_cursor.add_(writes.sum().to(self.write_cursor.device))
        return writes.sum().to(device=scores.device, dtype=torch.int64)

    @torch.no_grad()
    def clear_working(self) -> None:
        self.working_slots.zero_()

    @torch.no_grad()
    def clear_transient(self) -> None:
        """Erase episode-local fast weights and working slots after Sleep."""
        self.working_slots.zero_()
        self.fast_state.zero_()
        self.write_cursor.zero_()

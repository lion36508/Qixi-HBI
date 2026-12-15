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
    def clear_working(self) -> None:
        self.working_slots.zero_()

    @torch.no_grad()
    def clear_transient(self) -> None:
        """Erase episode-local fast weights and working slots after Sleep."""
        self.working_slots.zero_()
        self.fast_state.zero_()
        self.write_cursor.zero_()

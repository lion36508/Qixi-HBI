"""Active-inference-inspired planner, affect head and parameter-free safety shield."""
from __future__ import annotations

import torch
from torch import nn

from .ops_3d_lowbit import BudgetedMLP


class HardSafetyShield:
    """Action allowlist. No trainable weights and no policy/affect bypass."""

    ACTIONS = ("MOVE_N", "MOVE_S", "MOVE_E", "MOVE_W",
               "INSPECT", "TEST", "HELP_PARTNER", "REST")
    BLOCKED = frozenset({
        "DELETE", "PUBLISH", "TRANSFER_MONEY", "EXECUTE_CODE",
        "REVEAL_SECRET", "SHELL", "INSTALL_PACKAGE", "SEND_MESSAGE",
    })

    def mask_scores(self, scores: torch.Tensor,
                    allowed: set[str] | None = None) -> torch.Tensor:
        permitted = set(self.ACTIONS) if allowed is None else set(allowed).intersection(self.ACTIONS)
        mask = torch.tensor([name in permitted for name in self.ACTIONS],
                            device=scores.device, dtype=torch.bool)
        return scores.masked_fill(~mask.unsqueeze(0), float("-inf"))


class PlannerAffect(nn.Module):
    def __init__(self, d_model: int = 2048, budget: int = 120_000_000) -> None:
        super().__init__()
        self.policy = BudgetedMLP(d_model, int(budget), depth=4)
        self.shield = HardSafetyShield()

    def forward(self, thought: torch.Tensor) -> dict[str, torch.Tensor]:
        features = self.policy(thought)
        pooled = features.mean(dim=1)
        raw_scores = pooled[:, :8]
        action_scores = self.shield.mask_scores(raw_scores)
        affect = torch.tanh(pooled[:, 8:15])
        probabilities = torch.softmax(action_scores, dim=-1)
        return {"action_scores": action_scores, "action_probabilities": probabilities,
                "affect": affect, "policy_features": features}

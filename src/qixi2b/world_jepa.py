"""Action-conditioned JEPA-style latent predictor with a stop-gradient EMA target."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .ops_3d_lowbit import BudgetedMLP


class WorldJEPA(nn.Module):
    def __init__(self, d_model: int = 2048, budget: int = 240_000_000,
                 ema_decay: float = 0.996) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.ema_decay = float(ema_decay)
        fixed = 64 * self.d_model
        mlp_budget = int(budget) - fixed
        first = mlp_budget // 3
        second = mlp_budget // 3
        third = mlp_budget - first - second
        self.online_encoder = BudgetedMLP(self.d_model, first, depth=2)
        self.target_encoder = BudgetedMLP(self.d_model, second, depth=2)
        self.predictor = BudgetedMLP(self.d_model, third, depth=2)
        self.action_embedding = nn.Embedding(64, self.d_model)
        # EMA target starts as an exact copy of the online encoder. Skip tensor
        # copies during meta-device shape audits, where no parameter data exists.
        with torch.no_grad():
            for online, target in zip(self.online_encoder.parameters(),
                                      self.target_encoder.parameters()):
                if online.device.type != "meta" and target.device.type != "meta":
                    target.copy_(online)
        for parameter in self.target_encoder.parameters():
            parameter.requires_grad_(False)

    def forward(self, latent: torch.Tensor, action_ids: torch.Tensor,
                next_latent: torch.Tensor | None = None) -> dict[str, torch.Tensor | None]:
        online = self.online_encoder(latent)
        action = self.action_embedding(action_ids.long().clamp(0, 63))
        if action.ndim == 2:
            action = action.unsqueeze(1)
        prediction = self.predictor(online + action)
        target, loss = None, None
        if next_latent is not None:
            with torch.no_grad():
                target = self.target_encoder(next_latent)
            loss = F.mse_loss(prediction.float(), target.float())
        return {"latent": online, "prediction": prediction, "target": target, "loss": loss}

    @torch.no_grad()
    def update_target(self) -> None:
        for online, target in zip(self.online_encoder.parameters(),
                                  self.target_encoder.parameters()):
            target.mul_(self.ema_decay).add_(online, alpha=1.0 - self.ema_decay)

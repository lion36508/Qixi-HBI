"""Sleep replay and diagonal Fisher/EWC consolidation helper."""
from __future__ import annotations

from collections.abc import Iterable

import torch
from torch import nn


class FisherConsolidator:
    """Tracks diagonal Fisher estimates and protects important parameters."""

    def __init__(self, model: nn.Module, decay: float = 0.95) -> None:
        self.decay = float(decay)
        self.fisher = {name: torch.zeros_like(parameter, memory_format=torch.preserve_format)
                       for name, parameter in model.named_parameters() if parameter.requires_grad}
        self.anchor = {name: parameter.detach().clone()
                       for name, parameter in model.named_parameters() if parameter.requires_grad}

    @torch.no_grad()
    def observe_gradients(self, model: nn.Module) -> None:
        for name, parameter in model.named_parameters():
            if name in self.fisher and parameter.grad is not None:
                estimate = parameter.grad.detach().square()
                self.fisher[name].mul_(self.decay).add_(estimate, alpha=1.0 - self.decay)

    def penalty(self, model: nn.Module, strength: float = 1.0) -> torch.Tensor:
        terms = []
        for name, parameter in model.named_parameters():
            if name in self.fisher:
                terms.append((self.fisher[name] * (parameter - self.anchor[name]).square()).sum())
        if not terms:
            return torch.zeros((), device=next(model.parameters()).device)
        return 0.5 * float(strength) * torch.stack(terms).sum()

    @torch.no_grad()
    def consolidate_anchor(self, model: nn.Module, minimum_fisher: float = 0.0) -> int:
        updated = 0
        for name, parameter in model.named_parameters():
            if name in self.anchor and float(self.fisher[name].mean()) >= minimum_fisher:
                self.anchor[name].copy_(parameter.detach())
                updated += 1
        return updated


def replay_sleep(model: nn.Module, optimizer: torch.optim.Optimizer,
                 batches: Iterable[tuple[torch.Tensor, ...]],
                 consolidator: FisherConsolidator, *, strength: float = 1.0) -> float:
    model.train()
    total = 0.0
    count = 0
    for batch in batches:
        optimizer.zero_grad(set_to_none=True)
        outputs = model(*batch)
        loss = outputs["jepa_loss"]
        if loss is None:
            raise ValueError("sleep replay batch must include next-state byte patches and frames")
        objective = loss + consolidator.penalty(model, strength=strength)
        objective.backward()
        consolidator.observe_gradients(model)
        optimizer.step()
        total += float(objective.detach().cpu())
        count += 1
    return total / max(1, count)

"""Unified QixiNet2B: one 2.00B-parameter non-transformer assembly."""
from __future__ import annotations

import torch
from torch import nn

from .memory_3layer import ThreeLayerMemory
from .perception_io import BytePatchPerception
from .planner_affect import PlannerAffect
from .thought_core import CorticalThoughtCore
from .world_jepa import WorldJEPA


DEFAULT_BUDGETS = {
    "perception_io": 60_000_000,
    "world_jepa": 240_000_000,
    "memory_3layer": 430_000_000,
    "thought_core": 1_150_000_000,
    "planner_affect": 120_000_000,
}


class QixiNet2B(nn.Module):
    """Unified d_model=2048 recurrent cognitive architecture; no self-attention."""

    def __init__(self, d_model: int = 2048,
                 budgets: dict[str, int] | None = None) -> None:
        super().__init__()
        if int(d_model) != 2048:
            raise ValueError("QIXI-2B v0.1 parameter budget is specified for d_model=2048")
        self.d_model = int(d_model)
        selected = dict(DEFAULT_BUDGETS if budgets is None else budgets)
        if sum(selected.values()) != 2_000_000_000:
            raise ValueError("module budget must sum to exactly 2,000,000,000 parameters")
        self.budgets = selected
        self.perception = BytePatchPerception(self.d_model, selected["perception_io"])
        self.world_model = WorldJEPA(self.d_model, selected["world_jepa"])
        self.memory = ThreeLayerMemory(self.d_model, selected["memory_3layer"])
        self.thought_core = CorticalThoughtCore(self.d_model, selected["thought_core"])
        self.planner_affect = PlannerAffect(self.d_model, selected["planner_affect"])

    def parameter_breakdown(self) -> dict[str, int]:
        modules = {
            "perception_io": self.perception,
            "world_jepa": self.world_model,
            "memory_3layer": self.memory,
            "thought_core": self.thought_core,
            "planner_affect": self.planner_affect,
        }
        return {name: sum(p.numel() for p in module.parameters())
                for name, module in modules.items()}

    def forward(self, byte_patches: torch.Tensor, frames: torch.Tensor,
                action_ids: torch.Tensor,
                next_byte_patches: torch.Tensor | None = None,
                next_frames: torch.Tensor | None = None) -> dict[str, torch.Tensor | None]:
        z = self.perception(byte_patches, frames)
        next_z = None
        if next_byte_patches is not None:
            if next_frames is None:
                raise ValueError("next_frames is required with next_byte_patches")
            next_z = self.perception(next_byte_patches, next_frames).detach()
        world = self.world_model(z, action_ids, next_z)
        memory = self.memory(z + world["prediction"])
        thought = self.thought_core(z + world["prediction"] + memory)
        policy = self.planner_affect(thought["thought"])
        return {
            "latent": z,
            "predicted_next_latent": world["prediction"],
            "jepa_loss": world["loss"],
            "thought": thought["thought"],
            "certainty": thought["certainty"],
            "selected_banks": thought["selected_banks"],
            "action_scores": policy["action_scores"],
            "action_probabilities": policy["action_probabilities"],
            "affect": policy["affect"],
        }

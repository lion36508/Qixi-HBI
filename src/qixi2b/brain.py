"""Unified configurable QIXI cognitive-model family, including the 2B assembly."""
from __future__ import annotations

import json
import math

import torch
from torch import nn

from .memory_3layer import ThreeLayerMemory
from .permanent_memory import SQLiteSemanticMemory
from .perception_io import BytePatchPerception
from .planner_affect import PlannerAffect
from .thought_core import CorticalThoughtCore
from .world_jepa import WorldJEPA
from .runtime import model_memory_payload


DEFAULT_BUDGETS = {
    "perception_io": 60_000_000,
    "world_jepa": 240_000_000,
    "memory_3layer": 430_000_000,
    "thought_core": 1_150_000_000,
    "planner_affect": 120_000_000,
}


class QixiNet2B(nn.Module):
    """Unified recurrent cognitive architecture with configurable latent/cortex sizes; no self-attention."""

    def __init__(self, d_model: int = 2048,
                 budgets: dict[str, int] | None = None,
                 min_thought_ticks: int = 1,
                 max_thought_ticks: int = 16,
                 certainty_target: float = 0.75,
                 cortex_shape: tuple[int, int, int] = (8, 8, 8),
                 cortex_channels: int = 4,
                 thought_stages: int = 24,
                 min_cortical_stages: int | None = None,
                 sparse_banks: int = 8,
                 top_k_banks: int = 2,
                 fast_memory_budget: int | None = None,
                 white_matter_fraction: float = 0.05,
                 gradient_checkpointing: bool = True) -> None:
        super().__init__()
        self.d_model = int(d_model)
        selected = dict(DEFAULT_BUDGETS if budgets is None else budgets)
        if set(selected) != set(DEFAULT_BUDGETS):
            raise ValueError(f"budgets must define exactly: {sorted(DEFAULT_BUDGETS)}")
        selected = {str(name): int(value) for name, value in selected.items()}
        if any(value <= 0 for value in selected.values()):
            raise ValueError("all module budgets must be positive")
        self.total_parameter_budget = sum(selected.values())
        self.budgets = selected
        if self.d_model < 39:
            raise ValueError("d_model must be at least 39 for the affect feature heads")
        if math.prod(cortex_shape) * int(cortex_channels) != self.d_model:
            raise ValueError("d_model must equal product(cortex_shape) * cortex_channels")
        self.perception = BytePatchPerception(self.d_model, selected["perception_io"])
        self.world_model = WorldJEPA(self.d_model, selected["world_jepa"])
        selected_fast_budget = (
            int(fast_memory_budget) if fast_memory_budget is not None
            else min(300_000_000, int(selected["memory_3layer"] * 0.70))
        )
        self.memory = ThreeLayerMemory(
            self.d_model, selected["memory_3layer"],
            fast_budget=selected_fast_budget,
        )
        self.thought_core = CorticalThoughtCore(
            self.d_model, selected["thought_core"],
            stages=thought_stages,
            min_cortical_stages=min_cortical_stages,
            sparse_banks=sparse_banks,
            top_k=top_k_banks,
            min_thought_ticks=min_thought_ticks,
            max_thought_ticks=max_thought_ticks,
            certainty_target=certainty_target,
            cortex_shape=cortex_shape,
            cortex_channels=cortex_channels,
            white_matter_fraction=white_matter_fraction,
            gradient_checkpointing=gradient_checkpointing,
        )
        self.planner_affect = PlannerAffect(self.d_model, selected["planner_affect"])
        # External data is deliberately not an nn.Module and never enters state_dict().
        self.permanent_store: SQLiteSemanticMemory | None = None

    def connect_permanent_memory(self, database: str) -> dict[str, int]:
        if self.permanent_store is not None:
            self.permanent_store.close()
        self.permanent_store = SQLiteSemanticMemory(database)
        return self.permanent_store.stats()

    def write_permanent_fact(self, subject: str, content, **kwargs) -> int:
        if self.permanent_store is None:
            raise RuntimeError("Connect a permanent SQLite memory store first")
        return self.permanent_store.put_fact(subject, content, **kwargs)

    def write_permanent_rule(self, subject: str, conditions: dict, effects: dict,
                             **kwargs) -> int:
        if self.permanent_store is None:
            raise RuntimeError("Connect a permanent SQLite memory store first")
        return self.permanent_store.put_rule(subject, conditions, effects, **kwargs)

    def retrieve_permanent_memory(self, center: tuple[float, float, float], *,
                                  radius: float = 0.25, top_k: int = 12,
                                  kind: str | None = None) -> list[dict]:
        if self.permanent_store is None:
            return []
        return self.permanent_store.query_3d_neighborhood(
            center, radius=radius, top_k=top_k, kind=kind
        )

    def encode_permanent_context(self, records: list[dict], *,
                                 device: torch.device | str = "cpu",
                                 max_patches: int = 8) -> torch.Tensor:
        if not records:
            raise ValueError("at least one retrieved memory record is required")
        serialized = model_memory_payload(records[:64])
        text = json.dumps(serialized, ensure_ascii=False, sort_keys=True)
        patches = self.perception.encode_utf8([text], device=device, max_patches=max_patches)
        coords = records[0]["coordinates"]
        confidence = float(records[0]["confidence"])
        frame_row = [float(coords[0]), float(coords[1]), float(coords[2]),
                     confidence, 0.0, 0.0]
        frames = torch.tensor([frame_row], dtype=torch.float32, device=device).unsqueeze(1)
        frames = frames.expand(-1, patches.shape[1], -1).contiguous()
        return self.perception(patches, frames)

    def close_permanent_memory(self) -> None:
        if self.permanent_store is not None:
            self.permanent_store.close()
            self.permanent_store = None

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
                action_ids: torch.Tensor | None = None,
                next_byte_patches: torch.Tensor | None = None,
                next_frames: torch.Tensor | None = None,
                external_memory_context: torch.Tensor | None = None,
                external_memory_byte_patches: torch.Tensor | None = None,
                external_memory_frames: torch.Tensor | None = None,
                previous_affect: torch.Tensor | None = None,
                affect_dt: float = 1.0,
                harm_signal: torch.Tensor | float | None = None,
                prosocial_signal: torch.Tensor | float | None = None,
                success_signal: torch.Tensor | float | None = None,
                obstruction_signal: torch.Tensor | float | None = None,
                rollout_horizon: int = 0) -> dict[str, torch.Tensor | None]:
        z = self.perception(byte_patches, frames)
        next_z = None
        if next_byte_patches is not None:
            if next_frames is None:
                raise ValueError("next_frames is required with next_byte_patches")
            next_z = self.perception(next_byte_patches, next_frames).detach()
        world = self.world_model(z, action_ids, next_z)
        imagined_trajectories = None
        if int(rollout_horizon) > 0:
            imagined_trajectories = self.world_model.imagine_actions(
                z, horizon=int(rollout_horizon)
            )
        if external_memory_byte_patches is not None:
            if external_memory_frames is None:
                raise ValueError("external_memory_frames is required with external_memory_byte_patches")
            # Encode retrieved SQLite text inside the root model forward so
            # FSDP pre-forward hooks gather perception parameters correctly.
            encoded_context = self.perception(
                external_memory_byte_patches, external_memory_frames
            )
            external_memory_context = (
                encoded_context if external_memory_context is None
                else external_memory_context + encoded_context
            )
        elif external_memory_frames is not None:
            raise ValueError("external_memory_byte_patches is required with external_memory_frames")
        # Normalize per-sample JEPA prediction error into [0,1]. During training,
        # only high-surprise transitions write one-shot FP32 fast memory.
        # These episode-local buffers are not optimizer parameters; Sleep
        # clears them and the DCP writer serializes a zeroed snapshot.
        surprise_score = None
        fast_memory_write_count = 0
        if world["target"] is not None:
            prediction_error = (
                world["prediction"].detach().float() - world["target"].detach().float()
            ).square().mean(dim=(1, 2))
            target_energy = world["target"].detach().float().square().mean(
                dim=(1, 2)
            ).clamp_min(1e-6)
            relative_error = prediction_error / target_energy
            surprise_score = relative_error / (1.0 + relative_error)
            if self.training:
                for batch_index in range(z.shape[0]):
                    wrote = self.memory.write_one_shot(
                        z[batch_index].detach().mean(dim=0),
                        world["target"][batch_index].detach().mean(dim=0),
                        float(surprise_score[batch_index].detach().cpu().item()),
                        threshold=0.8,
                        forgetting=0.005,
                    )
                    fast_memory_write_count += int(wrote)

        # Keep external data out of the generic working-state pathway; it
        # enters the cortical volume through the explicit memory-interface face.
        memory = self.memory(z + world["prediction"])
        if external_memory_context is not None:
            if external_memory_context.ndim == 2:
                external_memory_context = external_memory_context.unsqueeze(1)
            if external_memory_context.ndim != 3 or external_memory_context.shape[-1] != self.d_model:
                raise ValueError("external_memory_context must have shape [B,T,d_model] or [B,d_model]")
            if external_memory_context.shape[0] == 1 and z.shape[0] > 1:
                external_memory_context = external_memory_context.expand(z.shape[0], -1, -1)
            if external_memory_context.shape[1] == 1 and z.shape[1] > 1:
                external_memory_context = external_memory_context.expand(-1, z.shape[1], -1)
            if external_memory_context.shape != z.shape:
                raise ValueError("external memory context batch/time dimensions must match the latent")
        thought = self.thought_core(
            z + world["prediction"] + memory,
            memory_context=external_memory_context,
        )
        policy = self.planner_affect(
            thought["thought"], previous_affect,
            dt=affect_dt, harm_signal=harm_signal,
            prosocial_signal=prosocial_signal,
            success_signal=success_signal,
            obstruction_signal=obstruction_signal,
            imagined_trajectories=imagined_trajectories,
        )
        return {
            "latent": z,
            "predicted_next_latent": world["prediction"],
            "jepa_loss": world["loss"],
            "thought": thought["thought"],
            "cortical_stages_used": thought["cortical_stages_used"],
            "cortical_halted": thought["cortical_halted"],
            "certainty": thought["certainty"],
            "thought_ticks": thought["thought_ticks"],
            "critic_uncertainty": thought["critic_uncertainty"],
            "selected_banks": thought["selected_banks"],
            "surprise_score": surprise_score,
            "fast_memory_write_count": torch.tensor(
                fast_memory_write_count, dtype=torch.int64, device=z.device
            ),
            "action_scores": policy["action_scores"],
            "action_probabilities": policy["action_probabilities"],
            "expected_free_energy": policy["expected_free_energy"],
            "rollout_candidate_efe": policy["rollout_candidate_efe"],
            "affect": policy["affect"],
            "repair_drive": policy["repair_drive"],
            "preference": policy["preference"],
            "risk": policy["risk"],
            "risk_logits": policy["risk_logits"],
            "ambiguity": policy["ambiguity"],
            "ambiguity_logits": policy["ambiguity_logits"],
            "epistemic_value": policy["epistemic_value"],
            "epistemic_logits": policy["epistemic_logits"],
            "harm_signal": policy["harm_signal"],
            "prosocial_signal": policy["prosocial_signal"],
            "success_signal": policy["success_signal"],
            "obstruction_signal": policy["obstruction_signal"],
        }

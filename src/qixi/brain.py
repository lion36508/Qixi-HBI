"""Unified configurable QIXI cognitive-model family, including the 2B assembly."""
from __future__ import annotations

import math
from typing import Any

import torch
from torch import nn

from .memory_3layer import ThreeLayerMemory
from .permanent_memory import SQLiteSemanticMemory
from .perception_io import BytePatchPerception
from .planner_affect import PlannerAffect
from .thought_core import CorticalThoughtCore
from .world_jepa import WorldJEPA
from .evolutionary_priors import PriorState
from .runtime import encode_memory_records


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
        self.planner_affect = PlannerAffect(
            self.d_model, selected["planner_affect"],
            min_ticks=min_thought_ticks, max_ticks=max_thought_ticks,
        )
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
                                 slots: int = 8,
                                 patches_per_record: int = 32) -> torch.Tensor:
        """Encode up to ``slots`` records into [1,slots,d_model], one slot each."""
        patches, frames = encode_memory_records(
            records, device=torch.device(device), slots=slots,
            patches_per_record=patches_per_record,
        )
        return self.perception.encode_slots(patches, frames, slots=slots)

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
                rollout_horizon: int = 0,
                prior_state: PriorState | None = None,
                update_prior_state: bool = True,
                partner_delta: torch.Tensor | float | None = None,
                actual_ok: torch.Tensor | float | None = None) -> dict[str, Any]:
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
            # Encode retrieved SQLite records inside the root model forward
            # so FSDP pre-forward hooks gather perception parameters
            # correctly. Patches arrive as slots*patches_per_record with
            # one slot per record; pool each slot to one latent token.
            if external_memory_byte_patches.shape[1] % z.shape[1]:
                raise ValueError(
                    "external memory patches must be a multiple of the "
                    "observation token count (one slot per token)"
                )
            encoded_context = self.perception.encode_slots(
                external_memory_byte_patches, external_memory_frames,
                slots=z.shape[1],
            )
            external_memory_context = (
                encoded_context if external_memory_context is None
                else external_memory_context + encoded_context
            )
        elif external_memory_frames is not None:
            raise ValueError("external_memory_byte_patches is required with external_memory_frames")
        # Normalize per-sample JEPA prediction error before the priors use it.
        surprise_score = None
        fast_memory_write_count = torch.zeros(
            (), dtype=torch.int64, device=z.device)
        if world["target"] is not None:
            prediction_error = (
                world["prediction"].detach().float() - world["target"].detach().float()
            ).square().mean(dim=(1, 2))
            target_energy = world["target"].detach().float().square().mean(
                dim=(1, 2)
            ).clamp_min(1e-6)
            relative_error = prediction_error / target_energy
            surprise_score = relative_error / (1.0 + relative_error)
        # Evolutionary priors are evaluated on the same JEPA latent and typed
        # world sensors used by the rest of the model. Stability is the integrity
        # channel; partner trust is the social-safety channel.
        prior_core = self.planner_affect.priors
        if prior_state is None:
            prior_state = prior_core.init_state(
                z.shape[0], z.device, dtype=z.dtype
            )
        prior_latent = world["latent"].float()
        latent_mean = prior_latent.mean(dim=1)
        immune_memory_context = None
        immune_memory_latent = None
        if external_memory_context is not None:
            immune_memory_context = torch.nan_to_num(
                external_memory_context.float(),
                nan=0.0, posinf=10.0, neginf=-10.0,
            ).to(dtype=external_memory_context.dtype)
            if immune_memory_context.ndim == 2:
                immune_memory_context = immune_memory_context.unsqueeze(1)
            if immune_memory_context.ndim != 3 or immune_memory_context.shape[-1] != self.d_model:
                raise ValueError("external memory context must have shape [B,T,d_model]")
            if immune_memory_context.shape[0] == 1 and z.shape[0] > 1:
                immune_memory_context = immune_memory_context.expand(z.shape[0], -1, -1)
            if immune_memory_context.shape[0] != z.shape[0]:
                raise ValueError("external memory context batch dimension is not broadcastable")
            # Score retrieved-memory tokens in the same JEPA latent space as
            # live observations so the immune gate can reject poisoned records.
            immune_memory_latent = self.world_model.online_encoder(
                immune_memory_context
            )
        stated_conf = prior_core.predict_confidence(latent_mean)
        if frames.shape[1] >= 8:
            energy_need = frames[:, 0, 3].clamp(0.0, 1.0)
            integrity_need = frames[:, 0, 4].clamp(0.0, 1.0)
            social_need = frames[:, 5, 2].clamp(0.0, 1.0)
            partner_features = torch.cat(
                (frames[:, 1, :], frames[:, 5, 2:3]), dim=-1
            )
        else:
            # Stage-1 text/legacy datasets do not carry the typed eight-frame
            # environment packet; do not misread prose embeddings as body state.
            energy_need = torch.ones_like(stated_conf)
            integrity_need = torch.ones_like(stated_conf)
            social_need = torch.full_like(stated_conf, 0.70)
            partner_features = torch.zeros(
                (z.shape[0], 7), device=z.device, dtype=z.dtype
            )
        needs_t = torch.stack(
            (energy_need, integrity_need, stated_conf, social_need), dim=-1
        )
        partner_latent = prior_core.encode_partner(partner_features.float())
        next_needs = None
        if world["target"] is not None and next_frames is not None:
            next_confidence = prior_core.predict_confidence(world["target"].float().mean(dim=1))
            if next_frames.shape[1] >= 8:
                next_energy = next_frames[:, 0, 3].clamp(0.0, 1.0)
                next_integrity = next_frames[:, 0, 4].clamp(0.0, 1.0)
                next_social = next_frames[:, 5, 2].clamp(0.0, 1.0)
            else:
                next_energy = torch.ones_like(next_confidence)
                next_integrity = torch.ones_like(next_confidence)
                next_social = torch.full_like(next_confidence, 0.70)
            next_needs = torch.stack((
                next_energy, next_integrity, next_confidence, next_social,
            ), dim=-1)
        if actual_ok is None and success_signal is not None and action_ids is not None:
            actual_ok = success_signal
        prior_outputs, next_prior_state = prior_core(
            z_t=prior_latent,
            z_partner=partner_latent,
            needs_t=needs_t,
            jepa_error=surprise_score,
            partner_delta=partner_delta,
            stated_conf=stated_conf,
            actual_ok=actual_ok,
            base_eta=(
                surprise_score if surprise_score is not None
                else torch.zeros(z.shape[0], device=z.device, dtype=z.dtype)
            ),
            state=prior_state,
            next_needs=next_needs,
            contamination_latent=immune_memory_latent,
            update_state=update_prior_state,
        )
        if immune_memory_context is not None:
            # Gate external SQLite context before it reaches the cortical memory face.
            external_memory_context = immune_memory_context * (
                1.0 - prior_outputs["disgust"]
            ).view(-1, 1, 1)
        if world["target"] is not None and self.training and update_prior_state:
            # The immune gate scales the write signal itself. Poisoned
            # samples cannot cross the existing one-shot threshold. The
            # batched write is the exact sequential equivalent with zero
            # host transfers; the old per-sample loop synced once per
            # batch item to read safe_eta (plus once per write for the
            # ring cursor), draining the TPU queue mid-forward.
            fast_memory_write_count = self.memory.write_one_shot_batch(
                z.detach().mean(dim=1),
                world["target"].detach().mean(dim=1),
                prior_outputs["safe_eta"].detach(),
                threshold=0.8,
                forgetting=0.005,
            )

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
        reflex_only = (
            not self.training
            and bool(prior_outputs["sys1_gate"].detach().ge(0.95).all().item())
        )
        if reflex_only:
            # In inference, a high-confidence lethal drive bypasses the slow
            # cortical volume entirely. The one-tick reflex is still scored by
            # the planner and passes through its immutable HardSafetyShield.
            thought = {
                "thought": z + world["prediction"] + memory,
                "cortical_stages_used": torch.zeros(
                    z.shape[0], dtype=torch.long, device=z.device
                ),
                "cortical_halted": torch.zeros(
                    z.shape[0], dtype=torch.bool, device=z.device
                ),
                "certainty": prior_outputs["calibrated_conf"],
                "thought_ticks": torch.full(
                    (z.shape[0],), self.thought_core.min_thought_ticks,
                    dtype=torch.long, device=z.device,
                ),
                "critic_uncertainty": 1.0 - prior_outputs["calibrated_conf"],
                "selected_banks": torch.zeros(
                    (z.shape[0], self.thought_core.top_k),
                    dtype=torch.long, device=z.device,
                ),
                "active_spike_fraction": torch.zeros(
                    (), dtype=torch.float32, device=z.device
                ),
                "router_aux_loss": torch.zeros(
                    (), dtype=torch.float32, device=z.device
                ),
            }
        else:
            thought = self.thought_core(
                z + world["prediction"] + memory,
                memory_context=external_memory_context,
                tick_budget=prior_outputs["tick_budget"],
            )
        policy = self.planner_affect(
            thought["thought"], previous_affect,
            dt=affect_dt, harm_signal=harm_signal,
            prosocial_signal=prosocial_signal,
            success_signal=success_signal,
            obstruction_signal=obstruction_signal,
            imagined_trajectories=imagined_trajectories,
            prior_outputs=prior_outputs,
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
            "active_spike_pct": thought.get(
                "active_spike_fraction", torch.zeros((), device=z.device)
            ) * 100.0,
            "critic_uncertainty": thought["critic_uncertainty"],
            "selected_banks": thought["selected_banks"],
            "router_aux_loss": thought.get(
                "router_aux_loss",
                torch.zeros((), dtype=torch.float32, device=z.device),
            ),
            "surprise_score": surprise_score,
            "next_prior_state": next_prior_state,
            "total_drive": prior_outputs["total_drive"],
            "homeo_reward": prior_outputs["homeo_reward"],
            "predicted_need_delta": prior_outputs["predicted_need_delta"],
            "learning_progress": prior_outputs["learning_progress"],
            "habituation": prior_outputs["habituation"],
            "boredom": prior_outputs["boredom"],
            "curiosity_gain": prior_outputs["curiosity_gain"],
            "ood_energy": prior_outputs["ood_energy"],
            "disgust": prior_outputs["disgust"],
            "safe_eta": prior_outputs["safe_eta"],
            "bayesian_trust": prior_outputs["bayesian_trust"],
            "coupled_bond": prior_outputs["coupled_bond"],
            "tom_coop_prob": prior_outputs["tom_coop_prob"],
            "tom_loss": prior_outputs["tom_loss"],
            "stated_conf": prior_outputs["stated_conf"],
            "calib_error": prior_outputs["calib_error"],
            "calibrated_conf": prior_outputs["calibrated_conf"],
            "calibration_loss": prior_outputs["calibration_loss"],
            "sys1_gate": prior_outputs["sys1_gate"],
            "reflex_action_logits": prior_outputs["reflex_action_logits"],
            "tick_budget": prior_outputs["tick_budget"],
            "reflex_only": torch.full(
                (z.shape[0],), reflex_only, dtype=torch.bool, device=z.device
            ),
            "allostasis_loss": prior_outputs["allostasis_loss"],
            "fast_memory_write_count": fast_memory_write_count.to(
                device=z.device, dtype=torch.int64),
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

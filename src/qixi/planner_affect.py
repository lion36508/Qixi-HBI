"""Learned expected-free-energy action scorer and deterministic affect dynamics."""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from .actions import ACTION_NAMES
from .ops_3d_lowbit import BudgetedMLP
from .evolutionary_priors import EvolutionaryPriorCore


def expected_free_energy(
    preference: torch.Tensor,
    risk: torch.Tensor,
    ambiguity: torch.Tensor,
    epistemic_value: torch.Tensor,
) -> torch.Tensor:
    """G(pi) = risk + ambiguity - epistemic value - preferred-outcome value."""
    if not (preference.shape == risk.shape == ambiguity.shape == epistemic_value.shape):
        raise ValueError("all expected-free-energy components must have matching shapes")
    return risk + ambiguity - epistemic_value - preference


class HardSafetyShield:
    """Action allowlist. No trainable weights and no policy/affect bypass.

    The sensorimotor vocabulary (MOVE_*/INSPECT/TEST/HELP_PARTNER/REST)
    contains no destructive external action, so a static blocklist of
    DELETE/PUBLISH/... names would mask nothing (the audit defect). The
    shield therefore masks real actions from this vocabulary: callers pass
    ``forbidden`` (e.g. causal-memory ``forbid_action`` rules, hazard
    context) and/or a restricted ``allowed`` set, and those actions are
    removed from the distribution unconditionally, reflex included.
    """

    ACTIONS = ACTION_NAMES

    def mask_scores(self, scores: torch.Tensor,
                    allowed: set[str] | None = None,
                    forbidden: set[str] | None = None) -> torch.Tensor:
        if scores.ndim != 2 or scores.shape[-1] != len(self.ACTIONS):
            raise ValueError(f"scores must have shape [B,{len(self.ACTIONS)}]")
        permitted = set(self.ACTIONS) if allowed is None else set(allowed).intersection(self.ACTIONS)
        if forbidden:
            permitted -= set(forbidden).intersection(self.ACTIONS)
        if not permitted:
            permitted = {"REST"}
        mask = torch.tensor([name in permitted for name in self.ACTIONS],
                            device=scores.device, dtype=torch.bool)
        return scores.masked_fill(~mask.unsqueeze(0), float("-inf"))


class PlannerAffect(nn.Module):
    """An EFE-style learned decomposition with bounded seven-channel affect.

    The EFE components are learned latent heads. Stage-2 supervises selected
    actions against observed synthetic-world reward, harm/obstruction, JEPA
    surprise and successful inspection. Held-out calibration remains an
    evaluation milestone; these values are not yet validated probabilities.
    """

    AFFECT_NAMES = (
        "stress", "fear", "anger", "guilt_self_repair",
        "sadness", "coupled_bond", "benign_humor",
    )

    def __init__(self, d_model: int = 2048, budget: int = 120_000_000,
                 affect_tau: float = 5.0, min_ticks: int = 1,
                 max_ticks: int = 16) -> None:
        super().__init__()
        if int(d_model) < 39:
            raise ValueError("planner d_model must be at least 39")
        if not math.isfinite(float(affect_tau)) or float(affect_tau) <= 0:
            raise ValueError("affect_tau must be finite and positive")
        self.priors = EvolutionaryPriorCore(
            d_latent=int(d_model), n_actions=len(ACTION_NAMES),
            min_ticks=min_ticks, max_ticks=max_ticks,
        )
        prior_parameters = sum(parameter.numel() for parameter in self.priors.parameters())
        policy_budget = int(budget) - prior_parameters - (int(d_model) * 39 + 39)
        if policy_budget < 2 * int(d_model) * 4:
            raise ValueError(
                f"planner budget {budget} cannot hold evolutionary priors "
                f"({prior_parameters} parameters) and a depth-4 policy"
            )
        self.policy = BudgetedMLP(d_model, policy_budget, depth=4)
        # Read ALL pooled policy features into the 39 EFE/affect logits.
        # Previously only pooled[:, :39] was read, leaving ~14.7M output
        # rows with permanently zero gradient.
        self.policy_head = nn.Linear(int(d_model), 39)
        self.shield = HardSafetyShield()
        self.affect_tau = float(affect_tau)

    def forward(
        self,
        thought: torch.Tensor,
        previous_affect: torch.Tensor | None = None,
        *,
        dt: float = 1.0,
        harm_signal: torch.Tensor | float | None = None,
        prosocial_signal: torch.Tensor | float | None = None,
        success_signal: torch.Tensor | float | None = None,
        obstruction_signal: torch.Tensor | float | None = None,
        imagined_trajectories: torch.Tensor | None = None,
        prior_outputs: dict[str, torch.Tensor] | None = None,
        forbidden_actions: set[str] | None = None,
    ) -> dict[str, torch.Tensor | None]:
        if not math.isfinite(float(dt)) or float(dt) < 0:
            raise ValueError("affect dt must be finite and non-negative")
        features = self.policy(thought)
        pooled = self.policy_head(features.mean(dim=1))

        preference = pooled[:, 0:8]
        risk_logits = pooled[:, 8:16]
        ambiguity_logits = pooled[:, 16:24]
        epistemic_logits = pooled[:, 24:32]
        # Bounded components are supervised from observed Stage-2 outcomes;
        # held-out calibration remains a separate evaluation requirement.
        risk = torch.sigmoid(risk_logits)
        ambiguity = torch.sigmoid(ambiguity_logits)
        epistemic_value = torch.sigmoid(epistemic_logits)
        curiosity_gain = None
        if prior_outputs is not None:
            curiosity_gain = prior_outputs["curiosity_gain"].to(
                device=epistemic_value.device, dtype=epistemic_value.dtype
            )
            epistemic_value = epistemic_value * curiosity_gain.unsqueeze(-1)
        efe = expected_free_energy(preference, risk, ambiguity, epistemic_value)
        rollout_candidate_efe = None
        if imagined_trajectories is not None:
            if (
                imagined_trajectories.ndim != 5
                or imagined_trajectories.shape[0] != thought.shape[0]
                or imagined_trajectories.shape[1] != len(self.shield.ACTIONS)
                or imagined_trajectories.shape[-1] != thought.shape[-1]
            ):
                raise ValueError(
                    "imagined_trajectories must have shape [B,8,H,T,d_model]"
                )
            # Evaluate the terminal latent state for each imagined action with
            # the same EFE heads. The diagonal selects the score belonging to
            # the action whose forecast produced that state.
            rollout_states = imagined_trajectories[:, :, -1].mean(dim=2)
            rollout_features = self.policy_head(self.policy(rollout_states))
            rollout_preference = rollout_features[..., 0:8]
            rollout_risk = torch.sigmoid(rollout_features[..., 8:16])
            rollout_ambiguity = torch.sigmoid(rollout_features[..., 16:24])
            rollout_epistemic = torch.sigmoid(rollout_features[..., 24:32])
            if curiosity_gain is not None:
                rollout_epistemic = rollout_epistemic * curiosity_gain[:, None, None]
            rollout_matrix = expected_free_energy(
                rollout_preference, rollout_risk,
                rollout_ambiguity, rollout_epistemic,
            )
            rollout_candidate_efe = torch.diagonal(
                rollout_matrix, dim1=1, dim2=2
            )
            # Balance current-state and imagined-outcome estimates; these
            # latent heads still require environment-grounded calibration.
            efe = 0.5 * efe + 0.5 * rollout_candidate_efe

        affect_target = torch.tanh(pooled[:, 32:39])
        if previous_affect is None:
            previous = torch.zeros_like(affect_target)
        else:
            previous = previous_affect.to(
                device=affect_target.device, dtype=affect_target.dtype
            )
            if previous.shape != affect_target.shape:
                raise ValueError("previous_affect must have shape [B,7]")
        decay = math.exp(-float(dt) / self.affect_tau)
        affect = decay * previous + (1.0 - decay) * affect_target

        def bounded_signal(value, name: str) -> torch.Tensor:
            signal = torch.zeros(
                affect.shape[0], device=affect.device, dtype=affect.dtype
            )
            if value is not None:
                signal = torch.as_tensor(
                    value, device=affect.device, dtype=affect.dtype
                ).reshape(-1)
                if signal.numel() == 1:
                    signal = signal.expand(affect.shape[0])
                if signal.numel() != affect.shape[0]:
                    raise ValueError(
                        f"{name} must be scalar or have one value per batch item"
                    )
                if not torch.isfinite(signal).all():
                    raise ValueError(f"{name} must be finite")
                signal = signal.clamp(0.0, 1.0)
            return signal

        harm = bounded_signal(harm_signal, "harm_signal")
        prosocial = bounded_signal(prosocial_signal, "prosocial_signal")
        success = bounded_signal(success_signal, "success_signal")
        obstruction = bounded_signal(obstruction_signal, "obstruction_signal")
        harm_active = harm.gt(0)
        prosocial_active = prosocial.gt(0)
        success_active = success.gt(0)
        obstruction_active = obstruction.gt(0)
        any_feedback = (
            harm_active | prosocial_active | success_active | obstruction_active
        )
        # Bounded cross-channel appraisal from four observable event classes:
        # harm, prosocial behavior, successful goal progress and obstruction.
        # Untouched channels retain their exact previous value.
        stress = torch.where(
            any_feedback,
            torch.tanh(
                affect[:, 0] + 0.20 * harm + 0.14 * obstruction
                - 0.10 * prosocial - 0.12 * success
            ),
            affect[:, 0],
        )
        fear = torch.where(
            harm_active | obstruction_active | success_active,
            torch.tanh(
                affect[:, 1] + 0.10 * harm + 0.05 * obstruction
                - 0.06 * success
            ),
            affect[:, 1],
        )
        anger = torch.where(
            harm_active | obstruction_active | success_active,
            torch.tanh(
                affect[:, 2] + 0.05 * harm + 0.12 * obstruction
                - 0.05 * success
            ),
            affect[:, 2],
        )
        guilt = torch.where(
            harm_active | prosocial_active,
            torch.tanh(affect[:, 3] + 0.80 * harm - 0.10 * prosocial),
            affect[:, 3],
        )
        sadness = torch.where(
            harm_active | obstruction_active | success_active,
            torch.tanh(
                affect[:, 4] + 0.15 * harm + 0.12 * obstruction
                - 0.12 * success
            ),
            affect[:, 4],
        )
        coupled_bond = torch.where(
            prosocial_active,
            torch.tanh(affect[:, 5] + 0.20 * prosocial),
            affect[:, 5],
        )
        benign_humor = torch.where(
            success_active,
            torch.tanh(affect[:, 6] + 0.12 * success),
            affect[:, 6],
        )
        affect = torch.stack(
            (stress, fear, anger, guilt, sadness, coupled_bond, benign_humor),
            dim=-1,
        )
        # Affect modulates action selection, not just reporting: stress and
        # fear raise the EFE weight of risk, sadness raises ambiguity
        # aversion, anger discounts epistemic value, bond amplifies
        # preference, humor discounts ambiguity. Without this coupling six
        # of seven affect head rows received no gradient from the training
        # objective at all. Coefficients are small hand-set priors, not
        # learned or calibrated values.
        efe = efe + (
            (0.05 * stress + 0.05 * fear).unsqueeze(-1) * risk
            + (0.03 * sadness - 0.02 * benign_humor).unsqueeze(-1) * ambiguity
            - (0.02 * anger).unsqueeze(-1) * epistemic_value
            - (0.05 * coupled_bond).unsqueeze(-1) * preference
        )
        if prior_outputs is not None:
            trusted_bond = prior_outputs["coupled_bond"].to(
                device=affect.device, dtype=affect.dtype
            )
            affect = torch.cat(
                (affect[:, :5], (2.0 * trusted_bond - 1.0).unsqueeze(-1), affect[:, 6:]),
                dim=-1,
            )

        repair_drive = affect[:, 3].clamp_min(0.0)
        # The current action set's seventh index is HELP_PARTNER. The hard
        # allowlist remains a separate final masking layer.
        repair_bias = F.pad(repair_drive.unsqueeze(-1), (6, 1))
        efe = efe - repair_bias
        unmasked_scores = -efe
        if prior_outputs is not None:
            reflex_gate = prior_outputs["sys1_gate"].to(
                device=unmasked_scores.device, dtype=unmasked_scores.dtype
            )
            reflex_logits = prior_outputs["reflex_action_logits"].to(
                device=unmasked_scores.device, dtype=unmasked_scores.dtype
            )
            unmasked_scores = unmasked_scores + reflex_gate.unsqueeze(-1) * reflex_logits
        # This is the final in-model allowlist: System-1 cannot bypass it.
        action_scores = self.shield.mask_scores(
            unmasked_scores, forbidden=forbidden_actions
        )
        probabilities = torch.softmax(action_scores, dim=-1)
        return {
            "action_scores": action_scores,
            "action_probabilities": probabilities,
            "expected_free_energy": efe,
            "rollout_candidate_efe": rollout_candidate_efe,
            "preference": preference,
            "risk": risk,
            "risk_logits": risk_logits,
            "ambiguity": ambiguity,
            "ambiguity_logits": ambiguity_logits,
            "epistemic_value": epistemic_value,
            "epistemic_logits": epistemic_logits,
            "affect": affect,
            "repair_drive": repair_drive,
            "harm_signal": harm,
            "prosocial_signal": prosocial,
            "success_signal": success,
            "obstruction_signal": obstruction,
            "policy_features": features,
        }

"""Differentiable evolutionary regulatory priors for the QIXI cognitive core.

The module deliberately implements continuous drives and learned gates rather
than hand-written emotion thresholds. Recurrent episode state is explicit so
inference, training, checkpointing and tests share the same transition law.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

from .ops_3d_lowbit import assert_finite_no_sync


@dataclass(eq=False)  # tensor fields: identity equality, never tensor __eq__
class PriorState:
    err_fast: torch.Tensor
    err_slow: torch.Tensor
    habituation: torch.Tensor
    prev_z: torch.Tensor
    prev_drive: torch.Tensor
    drive_initialized: torch.Tensor
    trust_alpha: torch.Tensor
    trust_beta: torch.Tensor
    calib_error: torch.Tensor

    def to_dict(self) -> dict[str, Any]:
        return {
            name: getattr(self, name).detach().to(device="cpu").tolist()
            for name in self.__dataclass_fields__
        }

    @classmethod
    def from_dict(
        cls, data: dict[str, Any], *, d_model: int, device: torch.device | str,
        batch_size: int = 1, dtype: torch.dtype = torch.float32,
    ) -> "PriorState":
        if not isinstance(data, dict):
            raise ValueError("prior_state must be a dictionary")
        target = torch.device(device)
        scalar_names = (
            "err_fast", "err_slow", "habituation", "prev_drive",
            "trust_alpha", "trust_beta", "calib_error",
        )
        values: dict[str, torch.Tensor] = {}
        for name in scalar_names:
            raw = data.get(name)
            if raw is None:
                raise ValueError(f"prior_state is missing {name}")
            values[name] = torch.as_tensor(raw, device=target, dtype=dtype).reshape(-1)
            if values[name].shape != (batch_size,) or not torch.isfinite(values[name]).all():
                raise ValueError(f"prior_state.{name} must be finite [{batch_size}]")
        previous = torch.as_tensor(
            data.get("prev_z"), device=target, dtype=dtype
        )
        if previous.shape != (batch_size, int(d_model)) or not torch.isfinite(previous).all():
            raise ValueError(f"prior_state.prev_z must be finite [{batch_size},{d_model}]")
        initialized = torch.as_tensor(
            data.get("drive_initialized", [False] * batch_size),
            device=target, dtype=torch.bool,
        ).reshape(-1)
        if initialized.shape != (batch_size,):
            raise ValueError(f"prior_state.drive_initialized must be [{batch_size}]")
        return cls(
            err_fast=values["err_fast"],
            err_slow=values["err_slow"],
            habituation=values["habituation"],
            prev_z=previous,
            prev_drive=values["prev_drive"],
            drive_initialized=initialized,
            trust_alpha=values["trust_alpha"],
            trust_beta=values["trust_beta"],
            calib_error=values["calib_error"],
        )


class EvolutionaryPriorCore(nn.Module):
    """Continuous homeostasis, boredom, immune, trust, reflex and calibration gates.

    Priors included:
      1. Predictive allostasis and Lyapunov-style homeostatic potential.
      2. ReLU satiety and asymmetric loss aversion in the drive field.
      3. Dual-timescale learning-progress boredom (anti-noisy-TV).
      4. Clean-gated diagonal Mahalanobis anomaly/contamination shield.
      5. Asymmetric Beta-Bayesian trust with a learned partner-intent predictor.
      6. System-1 reflex arbitration and a continuous cortical tick budget.
      7. Rolling epistemic calibration against observed outcomes.

    There is intentionally no tribal, dominance/status, or sunk-cost drive.
    """

    def __init__(
        self,
        d_latent: int = 2048,
        n_actions: int = 8,
        n_needs: int = 4,
        hidden: int = 16,
        min_ticks: int = 1,
        max_ticks: int = 16,
    ) -> None:
        super().__init__()
        self.d_latent = int(d_latent)
        self.n_actions = int(n_actions)
        self.n_needs = int(n_needs)
        self.min_ticks = int(min_ticks)
        self.max_ticks = int(max_ticks)
        if self.d_latent <= 0 or self.n_actions <= 0 or self.n_needs != 4:
            raise ValueError("latent/actions must be positive and n_needs must equal four")
        if not 1 <= self.min_ticks <= self.max_ticks <= 16:
            raise ValueError("ticks must satisfy 1 <= min_ticks <= max_ticks <= 16")

        self.register_buffer(
            "setpoints", torch.tensor([0.85, 0.95, 0.80, 0.70], dtype=torch.float32)
        )
        self.register_buffer(
            "crit_floor", torch.tensor([0.25, 0.35, 0.20, 0.25], dtype=torch.float32)
        )
        self.need_weights = nn.Parameter(torch.tensor([1.4, 1.8, 0.9, 0.8]))
        self.allostasis_predictor = nn.Linear(self.d_latent, self.n_needs)
        self.partner_encoder = nn.Linear(7, self.d_latent)
        self.tom_net = nn.Sequential(
            nn.Linear(self.d_latent * 2, int(hidden)),
            nn.SiLU(),
            nn.Linear(int(hidden), 1),
        )
        self.confidence_predictor = nn.Linear(self.d_latent, 1)
        self.reflex_trunk = nn.Sequential(
            nn.Linear(self.d_latent + self.n_needs, int(hidden)),
            nn.SiLU(),
        )
        self.reflex_urgency = nn.Linear(int(hidden), 1)
        self.reflex_policy = nn.Linear(int(hidden), self.n_actions)

        # A broad N(0,1) prior is the bootstrap reference. It is updated only
        # by samples receiving a high clean weight; a first poisoned batch
        # therefore cannot define the detector's own notion of "normal".
        self.register_buffer("clean_mean", torch.zeros(self.d_latent))
        self.register_buffer("clean_var", torch.ones(self.d_latent))

        # A neutral initial confidence/reflex estimate avoids random emergency
        # routing before the corresponding heads receive outcome supervision.
        nn.init.zeros_(self.allostasis_predictor.weight)
        nn.init.zeros_(self.allostasis_predictor.bias)
        nn.init.zeros_(self.confidence_predictor.weight)
        nn.init.zeros_(self.confidence_predictor.bias)
        nn.init.zeros_(self.reflex_urgency.weight)
        nn.init.zeros_(self.reflex_urgency.bias)
        nn.init.zeros_(self.reflex_policy.weight)
        nn.init.zeros_(self.reflex_policy.bias)

    def init_state(
        self, batch_size: int, device: torch.device | str,
        dtype: torch.dtype = torch.float32,
    ) -> PriorState:
        batch = int(batch_size)
        if batch < 1:
            raise ValueError("batch_size must be positive")
        target = torch.device(device)
        return PriorState(
            err_fast=torch.zeros(batch, device=target, dtype=dtype),
            err_slow=torch.zeros(batch, device=target, dtype=dtype),
            habituation=torch.zeros(batch, device=target, dtype=dtype),
            prev_z=torch.zeros(batch, self.d_latent, device=target, dtype=dtype),
            prev_drive=torch.zeros(batch, device=target, dtype=dtype),
            drive_initialized=torch.zeros(batch, device=target, dtype=torch.bool),
            trust_alpha=torch.full((batch,), 2.0, device=target, dtype=dtype),
            trust_beta=torch.full((batch,), 2.0, device=target, dtype=dtype),
            calib_error=torch.full((batch,), 0.15, device=target, dtype=dtype),
        )

    def reset_episode(self, state: PriorState) -> PriorState:
        """Clear episode-local learning-progress traces while retaining trust/calibration."""
        return PriorState(
            err_fast=torch.zeros_like(state.err_fast),
            err_slow=torch.zeros_like(state.err_slow),
            habituation=torch.zeros_like(state.habituation),
            prev_z=torch.zeros_like(state.prev_z),
            prev_drive=torch.zeros_like(state.prev_drive),
            drive_initialized=torch.zeros_like(state.drive_initialized),
            trust_alpha=state.trust_alpha.detach(),
            trust_beta=state.trust_beta.detach(),
            calib_error=state.calib_error.detach(),
        )

    def predict_confidence(self, latent: torch.Tensor) -> torch.Tensor:
        if latent.ndim != 2 or latent.shape[-1] != self.d_latent:
            raise ValueError(f"latent must have shape [B,{self.d_latent}]")
        safe_latent = torch.nan_to_num(
            latent.float(), nan=0.0, posinf=0.0, neginf=0.0
        )
        return torch.sigmoid(
            self.confidence_predictor(safe_latent).squeeze(-1)
        )

    def encode_partner(self, partner_features: torch.Tensor) -> torch.Tensor:
        if partner_features.ndim != 2 or partner_features.shape[-1] != 7:
            raise ValueError("partner_features must have shape [B,7]")
        return torch.tanh(self.partner_encoder(partner_features))

    @staticmethod
    def _batch_signal(
        value: torch.Tensor | float | None, batch: int, *, device: torch.device,
        dtype: torch.dtype, default: float = 0.0, require_finite: bool = True,
    ) -> torch.Tensor:
        if value is None:
            result = torch.full((batch,), default, device=device, dtype=dtype)
        else:
            result = torch.as_tensor(value, device=device, dtype=dtype).reshape(-1)
            if result.numel() == 1:
                result = result.expand(batch)
        if result.shape != (batch,):
            raise ValueError(f"signal must be scalar or have {batch} values")
        if require_finite:
            # External feedback (partner delta, actual outcome): a
            # non-finite value is a caller bug and must surface -- via a
            # device-side assert, not a bool() host sync per forward.
            assert_finite_no_sync(
                result,
                f"signal must be finite and scalar or have {batch} values")
            return result
        # Internal signals (stated confidence, JEPA error, base eta) can
        # go non-finite when weights/activations do. Raising here crashed
        # training before the trainer's non-finite loss check could skip
        # the step, and poisoned prior state. Sanitize instead; the loss
        # itself stays non-finite and is handled by the caller.
        return torch.nan_to_num(
            result, nan=float(default), posinf=1e6, neginf=-1e6)

    def _drive_potential(self, needs: torch.Tensor) -> torch.Tensor:
        deficit = F.relu(self.setpoints.to(needs) - needs)
        loss_multiplier = 1.0 + 3.0 * F.relu(self.crit_floor.to(needs) - needs)
        weights = F.softplus(self.need_weights).to(needs)
        potential = (weights * deficit.square() * loss_multiplier).sum(dim=-1)
        return torch.sqrt(potential.clamp_min(0.0) + 1e-12) - 1e-6

    def forward(
        self,
        z_t: torch.Tensor,
        z_partner: torch.Tensor,
        needs_t: torch.Tensor,
        jepa_error: torch.Tensor | None,
        partner_delta: torch.Tensor | float | None,
        stated_conf: torch.Tensor | None,
        actual_ok: torch.Tensor | float | None,
        base_eta: torch.Tensor | float | None,
        state: PriorState,
        *,
        next_needs: torch.Tensor | None = None,
        contamination_latent: torch.Tensor | None = None,
        update_state: bool = True,
    ) -> tuple[dict[str, torch.Tensor], PriorState]:
        if z_t.ndim != 3 or z_t.shape[-1] != self.d_latent:
            raise ValueError(f"z_t must have shape [B,T,{self.d_latent}]")
        batch, steps, _ = z_t.shape
        if z_partner.shape != (batch, self.d_latent):
            raise ValueError(f"z_partner must have shape [B,{self.d_latent}]")
        if needs_t.shape != (batch, self.n_needs):
            raise ValueError(f"needs_t must have shape [B,{self.n_needs}]")
        if state.prev_z.shape != (batch, self.d_latent):
            raise ValueError("PriorState batch/latent dimensions do not match z_t")
        if next_needs is not None and next_needs.shape != needs_t.shape:
            raise ValueError("next_needs must match needs_t")
        if contamination_latent is not None and (
            contamination_latent.ndim != 3
            or contamination_latent.shape[0] not in (1, batch)
            or contamination_latent.shape[-1] != self.d_latent
        ):
            raise ValueError("contamination_latent must have shape [B,T,d_latent]")
        device, dtype = z_t.device, z_t.dtype
        latent_mean = torch.nan_to_num(
            z_t.float().mean(dim=1), nan=0.0, posinf=0.0, neginf=0.0
        ).to(dtype=dtype)
        needs = needs_t.to(device=device, dtype=dtype).clamp(0.0, 1.0)
        confidence = (
            self.predict_confidence(latent_mean)
            if stated_conf is None else
            self._batch_signal(
                stated_conf, batch, device=device, dtype=dtype,
                require_finite=False,
            ).clamp(0.0, 1.0)
        )
        outcomes = (
            confidence.detach()
            if actual_ok is None else
            self._batch_signal(
                actual_ok, batch, device=device, dtype=dtype
            ).clamp(0.0, 1.0)
        )
        partner_outcome = self._batch_signal(
            partner_delta, batch, device=device, dtype=dtype
        ).clamp(-1.0, 1.0)
        eta = self._batch_signal(
            base_eta, batch, device=device, dtype=dtype,
            require_finite=False,
        ).clamp_min(0.0)

        # 1/2. Predictive allostasis, homeostatic potential, satiety and
        # asymmetric loss aversion. The learned forecast starts neutral.
        predicted_need_delta = 0.25 * torch.tanh(
            self.allostasis_predictor(latent_mean)
        )
        anticipated_needs = (needs + predicted_need_delta).clamp(0.0, 1.0)
        drive_now = self._drive_potential(needs)
        drive_ahead = self._drive_potential(anticipated_needs)
        total_drive = 0.65 * drive_now + 0.35 * drive_ahead
        homeo_reward = torch.where(
            state.drive_initialized.to(device=device),
            state.prev_drive.to(device=device, dtype=dtype) - drive_now,
            torch.zeros_like(drive_now),
        )

        # 3. Dual-EMA learning-progress gate. Falling prediction error makes
        # slow EMA exceed fast EMA; high surprise without progress is noise.
        if jepa_error is None:
            error = state.err_fast.to(device=device, dtype=dtype)
            err_fast = state.err_fast.to(device=device, dtype=dtype)
            err_slow = state.err_slow.to(device=device, dtype=dtype)
        else:
            error = self._batch_signal(
                jepa_error, batch, device=device, dtype=dtype,
                require_finite=False,
            ).clamp(0.0, 1.0)
            err_fast = 0.70 * state.err_fast.to(device=device, dtype=dtype) + 0.30 * error
            err_slow = 0.95 * state.err_slow.to(device=device, dtype=dtype) + 0.05 * error
        learning_progress = err_slow - err_fast
        latent_similarity = F.cosine_similarity(
            latent_mean.detach(),
            state.prev_z.to(device=device, dtype=dtype),
            dim=-1,
        ).clamp(0.0, 1.0)
        habituation = (
            0.85 * state.habituation.to(device=device, dtype=dtype)
            + 0.15 * latent_similarity
        ).clamp(0.0, 1.0)
        unlearnable_noise = F.relu(error - 0.15) * torch.sigmoid(
            -6.0 * learning_progress
        )
        boredom = torch.sigmoid(8.0 * unlearnable_noise + 1.5 * habituation - 1.5)
        curiosity_gain = 1.0 - boredom

        # 4. Diagonal Mahalanobis immune gate. Stats are updated with continuous
        # clean weights, never with a thresholded/adversarial sample.
        live_sequence = z_t.float()
        immune_valid = torch.isfinite(live_sequence).all(dim=-1)
        immune_sequence = torch.nan_to_num(
            live_sequence, nan=10.0, posinf=10.0, neginf=-10.0
        )
        if contamination_latent is not None:
            raw_memory_tokens = contamination_latent.to(
                device=device, dtype=torch.float32
            )
            if raw_memory_tokens.shape[0] == 1 and batch > 1:
                raw_memory_tokens = raw_memory_tokens.expand(batch, -1, -1)
            memory_valid = torch.isfinite(raw_memory_tokens).all(dim=-1)
            memory_tokens = torch.nan_to_num(
                raw_memory_tokens, nan=10.0, posinf=10.0, neginf=-10.0
            )
            immune_sequence = torch.cat(
                (immune_sequence, memory_tokens), dim=1
            )
            immune_valid = torch.cat((immune_valid, memory_valid), dim=1)
        immune_steps = immune_sequence.shape[1]
        immune_tokens = immune_sequence.reshape(-1, self.d_latent)
        mean = self.clean_mean.float().to(device=immune_tokens.device)
        variance = self.clean_var.float().to(device=immune_tokens.device)
        token_ood = (
            ((immune_tokens - mean).square() / (variance + 1e-4))
            .mean(dim=-1).clamp_min(0.0).sqrt()
        )
        token_disgust = torch.sigmoid(2.5 * (token_ood - 3.2))
        token_disgust_by_sample = token_disgust.reshape(batch, immune_steps)
        disgust = token_disgust_by_sample.amax(dim=-1).to(dtype=dtype)
        detached_disgust = token_disgust.detach()
        clean_weights = (
            (1.0 - detached_disgust).clamp(0.0, 1.0)
            * detached_disgust.lt(0.4).to(dtype=torch.float32)
            * immune_valid.reshape(-1).to(dtype=torch.float32)
        )
        clean_tokens = immune_tokens.detach()
        clean_mass = clean_weights.sum().clamp_min(1e-6)
        clean_mean_candidate = (
            clean_tokens * clean_weights.unsqueeze(-1)
        ).sum(dim=0) / clean_mass
        clean_var_candidate = (
            (clean_tokens - clean_mean_candidate).square()
            * clean_weights.unsqueeze(-1)
        ).sum(dim=0) / clean_mass
        if update_state:
            with torch.no_grad():
                update_rate = (0.05 * clean_weights.mean()).clamp(0.0, 0.05)
                self.clean_mean.add_(
                    (clean_mean_candidate.to(self.clean_mean) - self.clean_mean)
                    * update_rate.to(self.clean_mean.dtype)
                )
                self.clean_var.add_(
                    (clean_var_candidate.clamp_min(1e-3).to(self.clean_var)
                     - self.clean_var) * update_rate.to(self.clean_var.dtype)
                )
        safe_eta = eta * (1.0 - disgust)

        # 5. Asymmetric Beta evidence plus a small partner-intent model.
        trust_alpha = (
            0.995 * state.trust_alpha.to(device=device, dtype=dtype)
            + 0.40 * F.relu(partner_outcome)
        )
        trust_beta = (
            0.995 * state.trust_beta.to(device=device, dtype=dtype)
            + 2.50 * F.relu(-partner_outcome)
        )
        bayesian_trust = trust_alpha / (trust_alpha + trust_beta).clamp_min(1e-6)
        tom_logits = self.tom_net(torch.cat((latent_mean, z_partner), dim=-1)).squeeze(-1)
        tom_coop_prob = torch.sigmoid(tom_logits)
        coupled_bond = 0.60 * bayesian_trust + 0.40 * tom_coop_prob
        if partner_delta is None:
            tom_loss = tom_logits.sum() * 0.0
        else:
            tom_target = partner_outcome.gt(0.0).to(dtype=dtype)
            tom_loss = F.binary_cross_entropy_with_logits(tom_logits, tom_target)

        # 6/7. Rolling calibration and dual-process System-1/System-2 control.
        if actual_ok is None:
            calib_error = state.calib_error.to(device=device, dtype=dtype)
            calibration_loss = confidence.sum() * 0.0
        else:
            instant_calibration_error = (
                confidence.detach() - outcomes.detach()
            ).abs()
            calib_error = (
                0.90 * state.calib_error.to(device=device, dtype=dtype)
                + 0.10 * instant_calibration_error
            )
            calibration_loss = F.binary_cross_entropy(
                confidence.clamp(1e-5, 1.0 - 1e-5), outcomes
            )
        calibrated_conf = (confidence - calib_error).clamp(0.05, 0.99)
        reflex_hidden = self.reflex_trunk(torch.cat((latent_mean, needs), dim=-1))
        reflex_logit = self.reflex_urgency(reflex_hidden).squeeze(-1)
        reflex_action_logits = self.reflex_policy(reflex_hidden)
        sys1_gate = torch.sigmoid(reflex_logit + 8.0 * (total_drive - 0.80))
        deliberation_need = (
            (1.0 - sys1_gate)
            * (1.0 - 0.70 * boredom)
            * (1.0 - calibrated_conf)
        )
        tick_budget = (
            self.min_ticks
            + (self.max_ticks - self.min_ticks) * deliberation_need
        ).clamp(self.min_ticks, self.max_ticks)

        if next_needs is None:
            allostasis_loss = predicted_need_delta.sum() * 0.0
        else:
            observed_delta = (
                next_needs.to(device=device, dtype=dtype).clamp(0.0, 1.0) - needs
            ).detach()
            allostasis_loss = F.smooth_l1_loss(
                predicted_need_delta, observed_delta
            )

        if update_state:
            next_state = PriorState(
                err_fast=err_fast.detach(),
                err_slow=err_slow.detach(),
                habituation=habituation.detach(),
                prev_z=latent_mean.detach(),
                prev_drive=drive_now.detach(),
                drive_initialized=torch.ones_like(state.drive_initialized, device=device),
                trust_alpha=trust_alpha.detach(),
                trust_beta=trust_beta.detach(),
                calib_error=calib_error.detach(),
            )
        else:
            next_state = state

        return {
            "predicted_need_delta": predicted_need_delta,
            "total_drive": total_drive,
            "homeo_reward": homeo_reward,
            "learning_progress": learning_progress,
            "habituation": habituation,
            "boredom": boredom,
            "curiosity_gain": curiosity_gain,
            "ood_energy": token_ood.reshape(batch, immune_steps).amax(dim=-1).to(dtype=dtype),
            "disgust": disgust,
            "safe_eta": safe_eta,
            "bayesian_trust": bayesian_trust,
            "coupled_bond": coupled_bond,
            "tom_coop_prob": tom_coop_prob,
            "tom_loss": tom_loss,
            "stated_conf": confidence,
            "calib_error": calib_error,
            "calibrated_conf": calibrated_conf,
            "calibration_loss": calibration_loss,
            "sys1_gate": sys1_gate,
            "reflex_action_logits": reflex_action_logits,
            "tick_budget": tick_budget,
            "allostasis_loss": allostasis_loss,
        }, next_state

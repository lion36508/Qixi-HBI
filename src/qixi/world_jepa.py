"""Action-conditioned JEPA-style latent predictor with a stop-gradient EMA target."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .actions import ACTION_NAMES
from .ops_3d_lowbit import BudgetedMLP

# Elements per EMA workspace chunk. One FP32 chunk is 8 MiB; the update
# keeps only a few chunk tensors live, so transient workspace is bounded
# independent of encoder tensor size (largest at 2B scale: ~20M elements,
# where whole-tensor FP32 copies plus rounding noise peaked at several
# hundred MiB of HBM per EMA step against the 16 GB budget).
_EMA_CHUNK_ELEMENTS = 1 << 21


class WorldJEPA(nn.Module):
    def __init__(self, d_model: int = 2048, budget: int = 240_000_000,
                 ema_decay: float = 0.996) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.ema_decay = float(ema_decay)
        fixed = len(ACTION_NAMES) * self.d_model
        mlp_budget = int(budget) - fixed
        first = mlp_budget // 3
        second = mlp_budget // 3
        third = mlp_budget - first - second
        self.online_encoder = BudgetedMLP(self.d_model, first, depth=2)
        self.target_encoder = BudgetedMLP(self.d_model, second, depth=2)
        self.predictor = BudgetedMLP(self.d_model, third, depth=2)
        self.action_embedding = nn.Embedding(len(ACTION_NAMES), self.d_model)
        # EMA target starts as an exact copy of the online encoder. Skip tensor
        # copies during meta-device shape audits, where no parameter data exists.
        with torch.no_grad():
            for online, target in zip(self.online_encoder.parameters(),
                                      self.target_encoder.parameters()):
                if online.device.type != "meta" and target.device.type != "meta":
                    target.copy_(online)
        for parameter in self.target_encoder.parameters():
            parameter.requires_grad_(False)

    def forward(self, latent: torch.Tensor, action_ids: torch.Tensor | None,
                next_latent: torch.Tensor | None = None) -> dict[str, torch.Tensor | None]:
        online = self.online_encoder(latent)
        if action_ids is None:
            # Before policy selection, use a neutral expectation across actions.
            action = self.action_embedding.weight[:len(ACTION_NAMES)].mean(dim=0)
            action = action.view(1, 1, self.d_model).expand(
                latent.shape[0], latent.shape[1], -1
            )
        else:
            action = self.action_embedding(action_ids.long().clamp(0, len(ACTION_NAMES) - 1))
            if action.ndim == 2:
                action = action.unsqueeze(1)
        prediction = self.predictor(online + action)
        target, loss = None, None
        if next_latent is not None:
            with torch.no_grad():
                target = self.target_encoder(next_latent)
            loss = F.mse_loss(prediction.float(), target.float())
        return {"latent": online, "prediction": prediction, "target": target, "loss": loss}

    def imagine_actions(
        self,
        latent: torch.Tensor,
        *,
        horizon: int = 3,
        candidate_action_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Roll out all candidate actions in parallel.

        Returns [B,A,H,T,D]. Each candidate action is held fixed for the
        requested horizon. No environment reward is fabricated here: this is
        an action-conditioned latent forecast for the planner to evaluate.
        """
        if latent.ndim != 3 or latent.shape[-1] != self.d_model:
            raise ValueError("latent must have shape [B,T,d_model]")
        if int(horizon) < 1 or int(horizon) > 5:
            raise ValueError("mental rollout horizon must be in [1,5]")
        if candidate_action_ids is None:
            candidate_action_ids = torch.arange(
                8, device=latent.device, dtype=torch.long
            )
        else:
            candidate_action_ids = torch.as_tensor(
                candidate_action_ids, device=latent.device, dtype=torch.long
            ).reshape(-1)
        if candidate_action_ids.numel() < 1:
            raise ValueError("at least one candidate action is required")
        batch, steps, width = latent.shape
        actions = candidate_action_ids.clamp(0, len(ACTION_NAMES) - 1)
        candidates = actions.numel()
        state = latent.unsqueeze(1).expand(
            batch, candidates, steps, width
        ).reshape(batch * candidates, steps, width)
        action_context = self.action_embedding(actions).view(
            1, candidates, 1, width
        ).expand(batch, candidates, steps, width).reshape(
            batch * candidates, steps, width
        )
        forecasts = []
        for _ in range(int(horizon)):
            online = self.online_encoder(state)
            state = self.predictor(online + action_context)
            forecasts.append(state.reshape(batch, candidates, steps, width))
        return torch.stack(forecasts, dim=2)

    @torch.no_grad()
    def update_target(self, *, only_if_online_trained: bool = False) -> bool:
        """EMA step toward the online encoder, BF16-erasure-proof.

        With ``only_if_online_trained`` the step is skipped (returns
        False) when no online-encoder parameter is gradient-active.
        The rotating-window trainer trains the online encoder only in
        the sensory_jepa window (1 of 6 wake steps, and only some idle
        replays); running the EMA on the other steps still moved the
        target toward an unchanged online encoder, so the effective
        decay per actual online update was decay**6 (~0.976 instead of
        the configured 0.996 -- the target tracked ~6x too fast) and an
        80M-parameter pass ran 5 of every 6 steps for nothing. Callers
        that train every parameter each step, and explicit manual
        syncs, keep the default unconditional behaviour.

        On the single-TPU path the resident weights are BF16, whose
        spacing is ~0.4% of magnitude. One EMA increment is
        ``(1 - decay) * (online - target)`` -- with decay 0.996 that is
        ~0.4% of an already small gap, far below BF16 spacing, so a
        plain in-place BF16 ``mul_/add_`` deterministically rounds
        almost every increment back to the old value: measured on CPU,
        after 1000 steps (98% convergence in exact arithmetic) the
        target had closed only ~2% of the gap, i.e. the JEPA target
        stayed a frozen copy of its initialization while the predictor
        trained toward it. Computing the EMA in FP32 and stochastically
        rounding back to BF16 (the same fix the optimizer uses for
        sub-spacing updates) keeps E[target] on the exact EMA
        trajectory with zero extra resident memory. The update streams
        fixed-size chunks, so transient FP32 workspace is bounded
        (a few 8 MiB chunks) instead of several whole-tensor FP32
        copies of the largest ~20M-element encoder matrix. FP32
        targets keep the exact deterministic update.
        """
        from .xla_training import stochastic_round_bf16

        if only_if_online_trained and not any(
                parameter.requires_grad
                for parameter in self.online_encoder.parameters()):
            return False
        decay = self.ema_decay
        for online, target in zip(self.online_encoder.parameters(),
                                  self.target_encoder.parameters()):
            if not (online.is_contiguous() and target.is_contiguous()):
                # Flattening would copy, and chunk writes would not land
                # in the parameter; keep the whole-tensor path.
                if target.dtype == torch.bfloat16:
                    updated = (decay * target.float()
                               + (1.0 - decay) * online.float())
                    target.copy_(stochastic_round_bf16(updated))
                else:
                    target.mul_(decay).add_(online, alpha=1.0 - decay)
                continue
            online_flat = online.reshape(-1)
            target_flat = target.reshape(-1)
            for start in range(0, target_flat.numel(), _EMA_CHUNK_ELEMENTS):
                stop = min(target_flat.numel(), start + _EMA_CHUNK_ELEMENTS)
                if target.dtype == torch.bfloat16:
                    updated = (decay * target_flat[start:stop].float()
                               + (1.0 - decay)
                               * online_flat[start:stop].float())
                    target_flat[start:stop].copy_(
                        stochastic_round_bf16(updated))
                else:
                    target_flat[start:stop].mul_(decay).add_(
                        online_flat[start:stop], alpha=1.0 - decay)
        return True

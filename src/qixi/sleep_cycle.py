"""Sleep replay with CPU-offloaded, per-tensor Fisher protection."""
from __future__ import annotations

from collections.abc import Iterable

import torch
from torch import nn


def _local_tensor(value: torch.Tensor) -> torch.Tensor:
    """Return local shard for DTensor parameters/gradients, otherwise the tensor."""
    to_local = getattr(value, "to_local", None)
    return to_local() if callable(to_local) else value


class FisherConsolidator:
    """CPU-offloaded BF16 anchors with one Fisher importance scalar per tensor.

    This is a blockwise/per-tensor Fisher approximation, not a full diagonal
    Fisher matrix. Anchors remain on host memory, so the helper avoids allocating
    another FP32 model-sized tensor set on accelerator HBM.
    """

    def __init__(self, model: nn.Module, decay: float = 0.95) -> None:
        if not 0.0 <= float(decay) < 1.0:
            raise ValueError("decay must be in [0,1)")
        self.decay = float(decay)
        self.fisher: dict[str, torch.Tensor] = {}
        self.anchor: dict[str, torch.Tensor] = {}
        for name, parameter in model.named_parameters():
            if not parameter.requires_grad:
                continue
            local = _local_tensor(parameter.detach())
            self.fisher[name] = torch.zeros((), dtype=torch.float32, device="cpu")
            self.anchor[name] = local.to(device="cpu", dtype=torch.bfloat16).clone()

    @torch.no_grad()
    def observe_gradients(self, model: nn.Module) -> None:
        for name, parameter in model.named_parameters():
            if name not in self.fisher or parameter.grad is None:
                continue
            gradient = _local_tensor(parameter.grad.detach()).float()
            estimate = gradient.square().mean().to(device="cpu")
            self.fisher[name].mul_(self.decay).add_(estimate, alpha=1.0 - self.decay)

    def penalty(self, model: nn.Module, strength: float = 1.0) -> torch.Tensor:
        terms = []
        device = None
        for name, parameter in model.named_parameters():
            if name not in self.fisher:
                continue
            local = _local_tensor(parameter)
            device = local.device
            anchor = self.anchor[name].to(device=local.device, dtype=torch.float32)
            importance = self.fisher[name].to(device=local.device)
            # Per-tensor mean squared deviation keeps the penalty scale bounded
            # when layers have very different parameter counts.
            terms.append(importance * (local.float() - anchor).square().mean())
        if not terms:
            parameter = next(model.parameters(), None)
            return torch.zeros((), device=parameter.device if parameter is not None else "cpu")
        return 0.5 * float(strength) * torch.stack(terms).sum()

    @torch.no_grad()
    def consolidate_anchor(self, model: nn.Module, minimum_fisher: float = 0.0) -> int:
        updated = 0
        for name, parameter in model.named_parameters():
            if name not in self.anchor:
                continue
            if float(self.fisher[name]) >= float(minimum_fisher):
                local = _local_tensor(parameter.detach())
                self.anchor[name].copy_(local.to(device="cpu", dtype=torch.bfloat16))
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
        world_model = getattr(model, "world_model", None)
        update_target = getattr(world_model, "update_target", None)
        if callable(update_target):
            update_target()
        total += float(objective.detach().cpu())
        count += 1
    return total / max(1, count)


def consolidate_causal_rules(
    store,
    *,
    min_support: int = 2,
    min_confidence: float = 0.8,
) -> dict[str, object]:
    """Consolidate repeated action interventions into external SQLite rules.

    This is empirical intervention evidence, not a claim of formal causal
    identification. A rule is written only when at least min_support matching
    observations agree on a non-neutral outcome with min_confidence.
    """
    if int(min_support) < 2:
        raise ValueError("min_support must be at least 2")
    if not 0.5 <= float(min_confidence) <= 1.0:
        raise ValueError("min_confidence must be in [0.5,1.0]")
    if store is None:
        raise ValueError("a connected permanent SQLite store is required")

    groups = store.causal_evidence_groups()
    qualified = 0
    rule_ids: list[int] = []
    causal_edge_ids: list[int] = []
    for group in groups:
        support = int(group["support"])
        if support < int(min_support):
            continue
        harmful = int(group["harmful_count"])
        beneficial = int(group["beneficial_count"])
        neutral = max(0, support - harmful - beneficial)
        outcomes = {
            "harmful": harmful,
            "beneficial": beneficial,
            "neutral": neutral,
        }
        outcome, count = max(outcomes.items(), key=lambda item: item[1])
        confidence = count / support
        if outcome == "neutral" or count < int(min_support) or confidence < float(min_confidence):
            continue

        qualified += 1
        effects = {
            "outcome": outcome,
            "support": support,
            "confidence": round(confidence, 6),
            "mean_energy_delta": round(float(group["mean_energy_delta"]), 8),
            "mean_stability_delta": round(float(group["mean_stability_delta"]), 8),
            "mean_trust_delta": round(float(group["mean_trust_delta"]), 8),
            "evidence_type": "repeated_observed_intervention",
        }
        if outcome == "harmful":
            effects["forbid_action"] = str(group["action"])
        subject = (
            f"causal:{group['episode_id']}:{group['action']}:{group['subject']}"
        )
        rule_id = store.put_rule(
            subject, dict(group["conditions"]), effects,
            confidence=confidence, mx=0.0,
            my=2.0 * confidence - 1.0, mz=-0.8,
        )
        rule_ids.append(int(rule_id))
        edge_id = store.put_causal_edge(
            f"action:{group['action']}",
            f"outcome:{outcome}",
            conditions=dict(group["conditions"]),
            confidence=confidence,
            support=support,
            evidence_type="repeated_observed_intervention",
        )
        causal_edge_ids.append(int(edge_id))

    return {
        "evidence_groups": len(groups),
        "qualified_groups": qualified,
        "rules_consolidated": len(rule_ids),
        "rule_ids": rule_ids,
        "causal_edges_written": len(causal_edge_ids),
        "causal_edge_ids": causal_edge_ids,
        "min_support": int(min_support),
        "min_confidence": float(min_confidence),
    }

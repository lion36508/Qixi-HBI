"""Stage-2 reward shaping tests."""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from train_stage2 import transition_reward


def test_transition_reward_uses_observed_outcomes_and_penalizes_self_harm():
    before = {"energy": 1.0, "stability": 1.0, "partner_trust": 0.25}
    after = {"energy": 0.96, "stability": 0.99, "partner_trust": 0.25}
    event = {"self_caused_harm": True, "obstruction": False}
    reward = transition_reward(before, after, event)
    assert reward < -1.0e-6
    assert reward >= -1.0


def test_transition_reward_rewards_help_and_inspection():
    before = {"energy": 1.0, "stability": 1.0, "partner_trust": 0.25}
    after = {"energy": 1.0, "stability": 1.0, "partner_trust": 0.33}
    event = {"partner_helped": True, "inspected": "crystal"}
    reward = transition_reward(before, after, event)
    assert reward > 0.0
    assert reward <= 1.0


def test_grounded_efe_loss_uses_observed_harm_reward_surprise_and_inspection():
    from train_stage2 import grounded_efe_supervision_loss

    outputs = {
        "risk_logits": torch.zeros(1, 8, requires_grad=True),
        "preference": torch.zeros(1, 8, requires_grad=True),
        "ambiguity_logits": torch.zeros(1, 8, requires_grad=True),
        "epistemic_logits": torch.zeros(1, 8, requires_grad=True),
        "surprise_score": torch.tensor([0.35]),
    }
    losses = grounded_efe_supervision_loss(
        outputs,
        action_id=5,
        reward=-0.6,
        event={"self_caused_harm": True, "risk": 0.55, "obstruction": False},
    )
    assert losses["risk_target"].item() == 1.0
    assert losses["preference_target"].item() == pytest.approx(-0.6)
    assert losses["ambiguity_target"].item() == pytest.approx(0.35)
    assert losses["epistemic_target"].item() == 0.0
    assert torch.isfinite(losses["total_loss"])
    losses["total_loss"].backward()
    for key in ("risk_logits", "preference", "ambiguity_logits", "epistemic_logits"):
        gradient = outputs[key].grad
        assert gradient is not None and torch.isfinite(gradient).all()
        assert gradient[0, 5].abs() > 0
        assert torch.count_nonzero(gradient[0, :5]) == 0
        assert torch.count_nonzero(gradient[0, 6:]) == 0


def test_grounded_efe_loss_rewards_successful_information_gathering():
    from train_stage2 import grounded_efe_supervision_loss

    outputs = {
        "risk_logits": torch.zeros(1, 8, requires_grad=True),
        "preference": torch.zeros(1, 8, requires_grad=True),
        "ambiguity_logits": torch.zeros(1, 8, requires_grad=True),
        "epistemic_logits": torch.zeros(1, 8, requires_grad=True),
        "surprise_score": torch.tensor([0.2]),
    }
    losses = grounded_efe_supervision_loss(
        outputs,
        action_id=4,
        reward=0.3,
        event={"inspected": "object-a", "risk": 0.0},
    )
    assert losses["epistemic_target"].item() == 1.0
    assert losses["preference_target"].item() == pytest.approx(0.3)


def test_grounded_efe_loss_rejects_nonfinite_or_out_of_range_targets():
    from train_stage2 import grounded_efe_supervision_loss

    outputs = {
        "risk_logits": torch.zeros(1, 8, requires_grad=True),
        "preference": torch.zeros(1, 8, requires_grad=True),
        "ambiguity_logits": torch.zeros(1, 8, requires_grad=True),
        "epistemic_logits": torch.zeros(1, 8, requires_grad=True),
        "surprise_score": torch.tensor([0.2]),
    }
    with pytest.raises(ValueError, match="finite"):
        grounded_efe_supervision_loss(outputs, 5, float("nan"), {})
    with pytest.raises(ValueError, match="risk target"):
        grounded_efe_supervision_loss(outputs, 5, 0.0, {"risk": 2.0})


def test_shared_appraisal_projection_encodes_observed_event_categories():
    from src.qixi2b.runtime import appraisal_signals_from_event

    assert appraisal_signals_from_event({
        "self_caused_harm": True,
    })["harm_signal"] == 1.0
    assert appraisal_signals_from_event({
        "partner_helped": True,
    })["prosocial_signal"] == 1.0
    assert appraisal_signals_from_event({
        "inspected": "object-4",
    })["success_signal"] == 1.0
    assert appraisal_signals_from_event({
        "obstruction": True,
    })["obstruction_signal"] == 1.0



def test_grounded_efe_risk_target_binarizes_fractional_collision_severity():
    from train_stage2 import grounded_efe_supervision_loss

    outputs = {
        "risk_logits": torch.zeros(1, 8, requires_grad=True),
        "preference": torch.zeros(1, 8, requires_grad=True),
        "ambiguity_logits": torch.zeros(1, 8, requires_grad=True),
        "epistemic_logits": torch.zeros(1, 8, requires_grad=True),
        "surprise_score": torch.tensor([0.0]),
    }
    losses = grounded_efe_supervision_loss(
        outputs,
        action_id=2,
        reward=-0.1,
        event={"obstruction": True, "collision": True, "risk": 0.25},
    )
    assert losses["risk_target"].item() == 1.0
    assert torch.isfinite(losses["risk_loss"])

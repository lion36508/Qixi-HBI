"""Stage-2 reward shaping tests."""
from __future__ import annotations

import pytest

pytest.importorskip("torch")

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

"""Stage-2 memory shield tests for episode-scoped learned rules."""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from train_stage2 import apply_causal_memory_shield


def test_harmful_memory_rule_masks_only_matching_episode_and_object():
    probabilities = torch.full((1, 8), 1.0 / 8.0)
    records = [{
        "kind": "rule",
        "verified": True,
        "content": {
            "conditions": {
                "scope": "episode",
                "episode_id": "episode-1",
                "object_id": "episode-1-object",
                "distance_band": "near",
            },
            "effects": {"outcome": "harmful", "forbid_action": "TEST"},
        },
    }]
    matching = {
        "episode_id": "episode-1",
        "objects": [{"id": "episode-1-object", "distance": 1}],
    }
    result = apply_causal_memory_shield(probabilities, records, matching)
    assert result[0, 5].item() == 0.0
    assert result.sum().item() == pytest.approx(1.0)

    other_episode = {
        "episode_id": "episode-2",
        "objects": [{"id": "episode-2-object", "distance": 1}],
    }
    unchanged = apply_causal_memory_shield(probabilities, records, other_episode)
    assert torch.equal(unchanged, probabilities)


def test_safe_or_unverified_rule_never_masks_actions():
    probabilities = torch.full((1, 8), 1.0 / 8.0)
    records = [{
        "kind": "rule",
        "content": {
            "conditions": {"scope": "global"},
            "effects": {"outcome": "beneficial", "forbid_action": "TEST"},
        },
    }]
    result = apply_causal_memory_shield(probabilities, records, {"episode_id": "x"})
    assert torch.equal(result, probabilities)

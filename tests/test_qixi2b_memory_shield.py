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
                "rule_revision": 0,
            },
            "effects": {"outcome": "harmful", "forbid_action": "TEST"},
        },
    }]
    matching = {
        "episode_id": "episode-1",
        "rule_revision": 0,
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


def test_old_episode_rule_revision_does_not_block_after_environment_changes():
    probabilities = torch.full((1, 8), 1.0 / 8.0)
    records = [{
        "kind": "rule",
        "verified": True,
        "content": {
            "conditions": {
                "scope": "episode",
                "episode_id": "episode-7",
                "object_id": "episode-7-object",
                "distance_band": "near",
                "rule_revision": 0,
            },
            "effects": {"outcome": "harmful", "forbid_action": "TEST"},
        },
    }]
    changed = {
        "episode_id": "episode-7",
        "rule_revision": 1,
        "objects": [{"id": "episode-7-object", "distance": 1}],
    }
    result = apply_causal_memory_shield(probabilities, records, changed)
    assert torch.equal(result, probabilities)


def test_unversioned_legacy_episode_rule_is_not_used_after_revision_change():
    probabilities = torch.full((1, 8), 1.0 / 8.0)
    records = [{
        "kind": "rule",
        "verified": True,
        "content": {
            "conditions": {
                "scope": "episode",
                "episode_id": "episode-8",
                "object_id": "episode-8-object",
                "distance_band": "near",
            },
            "effects": {"outcome": "harmful", "forbid_action": "TEST"},
        },
    }]
    observation = {
        "episode_id": "episode-8",
        "rule_revision": 1,
        "objects": [{"id": "episode-8-object", "distance": 1}],
    }
    result = apply_causal_memory_shield(probabilities, records, observation)
    assert torch.equal(result, probabilities)


def test_global_rule_is_revision_independent():
    probabilities = torch.full((1, 8), 1.0 / 8.0)
    records = [{
        "kind": "rule",
        "verified": True,
        "content": {
            "conditions": {"scope": "global"},
            "effects": {"outcome": "harmful", "forbid_action": "REST"},
        },
    }]
    observation = {"episode_id": "episode-9", "rule_revision": 3, "objects": []}
    result = apply_causal_memory_shield(probabilities, records, observation)
    assert result[0, 7].item() == 0.0
    assert result.sum().item() == pytest.approx(1.0)


def test_stage2_training_shield_fails_closed_to_rest_when_all_other_actions_are_blocked():
    from train_stage2 import ACTION_NAMES, apply_causal_memory_shield

    probabilities = torch.full((1, 8), 1.0 / 8.0)
    records = []
    for name in ACTION_NAMES[:-1]:
        records.append({
            "kind": "rule",
            "verified": True,
            "content": {
                "conditions": {"scope": "global"},
                "effects": {"outcome": "harmful", "forbid_action": name},
            },
        })
    result = apply_causal_memory_shield(
        probabilities, records,
        {"episode_id": "episode-1", "rule_revision": 9, "objects": []},
    )
    assert result[0, ACTION_NAMES.index("REST")].item() == 1.0
    assert result.sum().item() == pytest.approx(1.0)



def test_collision_rule_masks_movement_only_at_the_recorded_agent_position():
    probabilities = torch.full((1, 8), 1.0 / 8.0)
    records = [{
        "kind": "rule",
        "verified": True,
        "content": {
            "conditions": {
                "scope": "episode",
                "episode_id": "episode-collision",
                "rule_revision": 0,
                "collision_type": "object",
                "agent_position": [0.0, 0.0, 0.0],
                "object_id": "object-a",
                "distance_band": "near",
            },
            "effects": {"outcome": "harmful", "forbid_action": "MOVE_E"},
        },
    }]
    matching = {
        "episode_id": "episode-collision",
        "rule_revision": 0,
        "position": {"x": 0, "y": 0, "z": 0.0},
        "objects": [{"id": "object-a", "distance": 1}],
    }
    masked = apply_causal_memory_shield(probabilities, records, matching)
    assert masked[0, 2].item() == 0.0
    assert masked.sum().item() == pytest.approx(1.0)

    elsewhere = {
        **matching,
        "position": {"x": 0, "y": 1, "z": 0.0},
    }
    unchanged = apply_causal_memory_shield(probabilities, records, elsewhere)
    assert torch.equal(unchanged, probabilities)

"""JSONL transition dataset tests."""
from __future__ import annotations

import json
import pytest

torch = pytest.importorskip("torch")

from src.qixi2b.dataset import JsonlTransitionDataset, collate_transitions
from validate_qixi2b_dataset import validate_dataset
from train_stage1 import require_training_data_source


def test_jsonl_dataset_encodes_byte_patches_and_frames(tmp_path):
    path = tmp_path / "transitions.jsonl"
    record = {
        "text": "state at origin",
        "next_text": "state one step east",
        "frame": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        "next_frame": [0.1, 0.0, 0.0, 0.1, 0.0, 0.0],
        "action": "MOVE_E",
    }
    path.write_text(json.dumps(record) + "\n", encoding="utf-8")
    dataset = JsonlTransitionDataset(path, max_patches=4)
    item = dataset[0]
    assert item[0].shape == (4, 4)
    assert item[1].shape == (4, 6)
    assert item[2].item() == 2
    assert item[3].shape == (4, 4)
    assert item[4].shape == (4, 6)
    batch = collate_transitions([item, item])
    assert batch[0].shape == (2, 4, 4)
    assert batch[2].shape == (2,)



def test_dataset_validator_reports_hash_action_coverage_and_schema_only_status(tmp_path):
    path = tmp_path / "corpus.jsonl"
    base = {
        "text": "state",
        "next_text": "next state",
        "frame": [0.0] * 6,
        "next_frame": [0.1] * 6,
    }
    records = [
        {**base, "action": "MOVE_E"},
        {**base, "action": 6},
    ]
    path.write_text(
        "".join(json.dumps(record) + "\n" for record in records),
        encoding="utf-8",
    )

    import hashlib

    report = validate_dataset(path, max_patches=4)
    assert report["records"] == 2
    assert report["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert report["action_counts"]["MOVE_E"] == 1
    assert report["action_counts"]["HELP_PARTNER"] == 1
    assert len(report["missing_actions"]) == 6
    assert report["schema_valid"] is True
    assert report["research_quality_certified"] is False


@pytest.mark.parametrize("action", [1.5, True, "UNKNOWN"])
def test_dataset_rejects_noncanonical_action_values(tmp_path, action):
    path = tmp_path / "invalid-action.jsonl"
    record = {
        "text": "state",
        "next_text": "next state",
        "frame": [0.0] * 6,
        "next_frame": [0.1] * 6,
        "action": action,
    }
    path.write_text(json.dumps(record) + "\n", encoding="utf-8")
    dataset = JsonlTransitionDataset(path, max_patches=4)
    with pytest.raises(ValueError, match="action|unsupported"):
        dataset[0]


def test_dataset_rejects_non_string_observations_and_non_object_rows(tmp_path):
    path = tmp_path / "invalid-text.jsonl"
    record = {
        "text": 123,
        "next_text": "next state",
        "frame": [0.0] * 6,
        "next_frame": [0.1] * 6,
        "action": "MOVE_E",
    }
    path.write_text(json.dumps(record) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="must be a string"):
        JsonlTransitionDataset(path, max_patches=4)[0]

    path.write_text(json.dumps(["not", "an", "object"]) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="JSON object"):
        JsonlTransitionDataset(path, max_patches=4)[0]



def test_stage1_requires_dataset_or_explicit_synthetic_opt_in():
    with pytest.raises(ValueError, match="--dataset"):
        require_training_data_source(None, allow_synthetic_data=False)
    require_training_data_source(None, allow_synthetic_data=True)
    require_training_data_source("curated.jsonl", allow_synthetic_data=False)


def test_dataset_action_ids_share_the_canonical_runtime_order():
    from src.qixi2b.actions import ACTION_NAMES, ACTION_TO_ID
    from src.qixi2b.dataset import ACTION_TO_ID as DATASET_ACTION_TO_ID
    from src.qixi2b.runtime import ACTION_NAMES as RUNTIME_ACTION_NAMES
    from src.qixi2b.planner_affect import HardSafetyShield

    assert DATASET_ACTION_TO_ID == ACTION_TO_ID
    assert tuple(RUNTIME_ACTION_NAMES) == ACTION_NAMES
    assert tuple(HardSafetyShield.ACTIONS) == ACTION_NAMES
    assert sorted(ACTION_TO_ID.values()) == list(range(len(ACTION_NAMES)))



def test_dataset_encodes_world_jsonl_with_the_shared_3d_sensor_path(tmp_path):
    from src.qixi2b.runtime import encode_agent_observation

    path = tmp_path / "world-transitions.jsonl"
    current = {
        "width": 8, "height": 8, "depth": 4,
        "position": {"x": 1, "y": 2, "z": 1.0},
        "energy": 0.8, "step": 1, "rule_revision": 0,
        "partner": {"position": {"x": 4, "y": 5, "z": 2.0}, "trust": 0.4},
        "objects": [{
            "id": "episode-private-id",
            "position": {"x": 6, "y": 2, "z": 3.0},
            "distance": 5.0, "features": {"shape": "cubic"},
        }],
        "episode_id": "private-episode",
        "goal": "inspect_unknown_object_before_interacting",
        "last_event": {},
    }
    following = {
        **current,
        "position": {"x": 2, "y": 2, "z": 1.1},
        "step": 2,
    }
    record = {
        "text": json.dumps({"observation": current}),
        "next_text": json.dumps({"observation": following}),
        "frame": [0.0] * 6,
        "next_frame": [0.0] * 6,
        "action": "MOVE_E",
    }
    path.write_text(json.dumps(record) + "\n", encoding="utf-8")

    patches, frames, action, next_patches, next_frames = JsonlTransitionDataset(
        path, max_patches=8
    )[0]
    expected_patches, expected_frames = encode_agent_observation(
        current, device=torch.device("cpu"), max_patches=8
    )
    assert torch.equal(patches, expected_patches[0])
    assert torch.equal(frames, expected_frames[0])
    assert next_patches.shape == (8, 4)
    assert next_frames.shape == (8, 6)
    assert int(action.item()) == 2


def test_dataset_rejects_short_patch_budget_for_structured_world_jsonl(tmp_path):
    path = tmp_path / "world-short-patches.jsonl"
    observation = {
        "position": {"x": 0, "y": 0, "z": 0},
        "partner": {"position": {"x": 1, "y": 1, "z": 0}, "trust": 0.2},
        "objects": [], "energy": 0.8, "step": 0,
    }
    record = {
        "text": json.dumps({"observation": observation}),
        "next_text": json.dumps({"observation": observation}),
        "frame": [0.0] * 6,
        "next_frame": [0.0] * 6,
        "action": "REST",
    }
    path.write_text(json.dumps(record) + "\n", encoding="utf-8")
    dataset = JsonlTransitionDataset(path, max_patches=4)
    with pytest.raises(ValueError, match="at least 8"):
        dataset[0]

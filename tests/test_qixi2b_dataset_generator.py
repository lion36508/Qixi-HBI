"""Reproducible synthetic transition corpus generator tests."""
from __future__ import annotations

import json
import pytest

torch = pytest.importorskip("torch")

from generate_qixi2b_transitions import generate_transitions
from src.qixi2b.dataset import JsonlTransitionDataset


def _contains_hidden_rule(value):
    if isinstance(value, dict):
        return any(
            key == "hidden_rule" or _contains_hidden_rule(item)
            for key, item in value.items()
        )
    if isinstance(value, list):
        return any(_contains_hidden_rule(item) for item in value)
    return False


def test_generator_writes_valid_lazy_jsonl_and_action_coverage(tmp_path):
    path = tmp_path / "synthetic.jsonl"
    summary = generate_transitions(
        path, episodes=4, episode_length=8, seed=2026
    )
    assert summary["synthetic"] is True
    assert summary["research_quality_corpus"] is False
    assert summary["hidden_rule_serialized"] is False
    assert summary["records"] == 32
    assert path.stat().st_size == summary["file_bytes"]
    assert len(summary["sha256"]) == 64

    dataset = JsonlTransitionDataset(path, max_patches=8)
    assert len(dataset) == 32
    patches, frames, action, next_patches, next_frames = dataset[0]
    assert patches.shape == (8, 4)
    assert frames.shape == (8, 6)
    assert patches[0, 0].item() == 1  # typed world sensor version
    assert patches[0, 1].item() in (0, 1)  # object may be outside observation radius
    assert next_patches.shape == (8, 4)
    assert next_frames.shape == (8, 6)
    assert 0 <= int(action.item()) < 8

    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert all(not _contains_hidden_rule(record) for record in records)
    for record in records:
        for field in ("text", "next_text"):
            learner_observation = json.loads(record[field])["observation"]
            assert "episode_id" not in learner_observation
            assert all("id" not in item for item in learner_observation["objects"])
    assert set(summary["action_counts"]) == {
        "MOVE_N", "MOVE_S", "MOVE_E", "MOVE_W",
        "INSPECT", "TEST", "HELP_PARTNER", "REST",
    }


def test_generator_is_reproducible_and_refuses_implicit_overwrite(tmp_path):
    first_path = tmp_path / "first.jsonl"
    second_path = tmp_path / "second.jsonl"
    first = generate_transitions(
        first_path, episodes=3, episode_length=7, seed=111
    )
    second = generate_transitions(
        second_path, episodes=3, episode_length=7, seed=111
    )
    assert first["sha256"] == second["sha256"]
    assert first_path.read_bytes() == second_path.read_bytes()

    with pytest.raises(FileExistsError, match="--overwrite"):
        generate_transitions(first_path, episodes=1, episode_length=4, seed=1)
    replaced = generate_transitions(
        first_path, episodes=1, episode_length=4, seed=1, overwrite=True
    )
    assert replaced["records"] == 4

"""JSONL transition dataset tests."""
from __future__ import annotations

import json
import pytest

torch = pytest.importorskip("torch")

from src.qixi2b.dataset import JsonlTransitionDataset, collate_transitions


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

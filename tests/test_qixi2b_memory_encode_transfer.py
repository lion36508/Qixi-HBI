"""encode_memory_records: host build + two transfers, not per-record H2D.

Measured on the old code (TorchDispatchMode op counts, 8 records):
16 aten.lift_fresh (torch.tensor(..., device=device) creations -- a
host->device transfer each on an accelerator) + 16 device copy_ slice
writes + 2 device zeros per call. The XLA trainer calls this once per
world per step, so batch 8 paid 128 small H2D creations + 128 device
copies before every forward; runtime.step() paid 16 + 16 per step.
Records are host data (SQLite rows): both static-shape tensors are now
built on the host and transferred once each, values bit-identical.
"""
from __future__ import annotations

import collections
import json

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from src.qixi.perception_io import BytePatchPerception
from src.qixi.runtime import encode_memory_records


def _record(i: int, **overrides):
    record = {
        "kind": "rule" if i % 2 else "fact",
        "content": {
            "note": f"héllo-{i} " * 4,
            "effects": {"outcome": i},
            "id": "must-not-leak",
            "nested": {"subject": "must-not-leak", "keep": [1, 2]},
        },
        "confidence": 0.5 + i / 100,
        "coordinates": [i * 0.1, -float(i), 2.5],
        "distance": 0.3 * i,
    }
    record.update(overrides)
    return record


class _OpCounter(TorchDispatchMode):
    def __init__(self):
        self.counts: collections.Counter = collections.Counter()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.counts[str(func)] += 1
        return func(*args, **(kwargs or {}))


def _expected(records, slots=8, patches_per_record=32):
    """Independent spec of the encoding, built record by record."""
    total = slots * patches_per_record
    patches = torch.zeros((1, total, 4), dtype=torch.long)
    frames = torch.zeros((1, total, 6), dtype=torch.float32)
    for slot, record in enumerate(records[:slots]):
        content = record["content"]
        if isinstance(content, dict):
            scrubbed = {
                key: ({"keep": [1, 2]} if key == "nested" else value)
                for key, value in content.items() if key != "id"
            }
            ordered = {"effects": scrubbed["effects"]} if "effects" in scrubbed else {}
            ordered.update(
                (key, scrubbed[key]) for key in sorted(scrubbed)
                if key not in ordered
            )
            content = ordered
        text = json.dumps(content, ensure_ascii=False, separators=(",", ":"))
        start = slot * patches_per_record
        patches[0, start:start + patches_per_record] = (
            BytePatchPerception.encode_utf8(
                [text], max_patches=patches_per_record)[0]
        )
        coords = record["coordinates"]
        frames[0, start:start + patches_per_record] = torch.tensor([
            float(coords[0]), float(coords[1]), float(coords[2]),
            float(record["confidence"]),
            min(1.0, float(record.get("distance", 0.0))),
            1.0 if record["kind"] == "rule" else 0.0,
        ], dtype=torch.float32)
    return patches, frames


def test_values_bit_identical_to_per_record_spec():
    records = [_record(i) for i in range(8)]
    patches, frames = encode_memory_records(
        records, device=torch.device("cpu"))
    expected_patches, expected_frames = _expected(records)
    assert torch.equal(patches, expected_patches)
    assert torch.equal(frames, expected_frames)
    # Identity keys never reach the byte patches.
    raw = bytes(patches.reshape(-1).tolist()).decode("utf-8", "ignore")
    assert "must-not-leak" not in raw


def test_empty_partial_and_overfull_slots():
    empty_patches, empty_frames = encode_memory_records(
        [], device=torch.device("cpu"))
    assert empty_patches.shape == (1, 256, 4)
    assert empty_frames.shape == (1, 256, 6)
    assert not empty_patches.any() and not empty_frames.any()

    records = [_record(i) for i in range(11)]  # 3 beyond the 8 slots
    patches, frames = encode_memory_records(
        records, device=torch.device("cpu"))
    expected_patches, expected_frames = _expected(records)
    assert torch.equal(patches, expected_patches)
    assert torch.equal(frames, expected_frames)

    # Non-dict content and a missing distance keep their old encoding.
    odd = [_record(0, content="plain text", distance=None)]
    odd[0].pop("distance")
    patches, frames = encode_memory_records(
        odd, device=torch.device("cpu"), slots=2, patches_per_record=4)
    assert patches.shape == (1, 8, 4) and frames.shape == (1, 8, 6)
    assert torch.equal(
        patches[0, :4],
        BytePatchPerception.encode_utf8(['"plain text"'], max_patches=4)[0],
    )
    assert not patches[0, 4:].any() and not frames[0, 4:].any()
    assert frames[0, 0, 4] == 0.0  # missing distance defaults to 0


def test_two_transfers_regardless_of_record_count():
    # "meta" stands in for the accelerator: every torch.tensor(...,
    # device=meta) creation and device copy_ in the old loop shows up
    # here, while host work + the final .to(device) shows as _to_copy.
    for count in (1, 8):
        counter = _OpCounter()
        with counter:
            patches, frames = encode_memory_records(
                [_record(i) for i in range(count)],
                device=torch.device("meta"),
            )
        assert patches.device.type == frames.device.type == "meta"
        # Old code at 8 records: 16 copy_ on meta (16 lift_fresh
        # device-tensor creations + 16 slice copy_ measured on CPU).
        assert counter.counts["aten.lift_fresh.default"] <= 2, counter.counts
        assert counter.counts["aten.copy_.default"] <= 2, counter.counts
        assert counter.counts["aten._to_copy.default"] == 2, counter.counts

    counter = _OpCounter()
    with counter:
        encode_memory_records([], device=torch.device("meta"))
    assert counter.counts["aten.lift_fresh.default"] == 0
    assert counter.counts["aten._to_copy.default"] == 2

"""Batched world/memory/curriculum encoding: one transfer per tensor.

Measured on the old per-world loops (meta device standing in for the
accelerator, batch 8): current observations 16 small host->device
creations (encode_bytes(device=...) + frames .to(device) per world)
plus 2 device cats, memory records 16 transfers + 2 cats, next
observations another 16 + 2 cats, and each curriculum row a device
tensor creation + slice copy_ for its prompt and again for its answer
-- 48+ small creations before every forward. Observations, records and
curriculum payloads are all host data, so the batched encoders build
on the host and transfer each finished static-shape tensor once:
2 transfers per encode regardless of batch size, values bit-identical
to the per-item loops they replace.
"""
from __future__ import annotations

import collections

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from src.qixi.perception_io import BytePatchPerception
from src.qixi.runtime import (
    encode_agent_observation,
    encode_agent_observations,
    encode_memory_records,
    encode_memory_records_batch,
)
from src.voxel_physics_world import VoxelEpisodeEngine
from train_stage2_xla import _overwrite_curriculum_rows

CPU = torch.device("cpu")
META = torch.device("meta")


def _observations(count: int = 8) -> list[dict]:
    """Real voxel-world observations, worlds stepped differently."""
    engine = VoxelEpisodeEngine(seed=7, episode_length=32)
    worlds = [engine.next_episode() for _ in range(count)]
    actions = ["INSPECT", "MOVE_N", "MOVE_E", "REST",
               "TEST", "HELP_PARTNER", "MOVE_S", "MOVE_W"]
    observations = []
    for index, world in enumerate(worlds):
        for step in range(index % 4):
            world.step(actions[(index + step) % len(actions)])
        observations.append(world.observe())
    return observations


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


class _TransferCounter(TorchDispatchMode):
    """Count host->device transfers/creations aimed at the meta device.

    ``aten._to_copy`` landing on meta is a ``.to(device)`` transfer.
    ``torch.tensor(..., device=meta)`` factory creations bypass dispatch
    (on a real accelerator each is a small H2D creation), so
    ``encode_bytes``/``encode_utf8`` calls with a non-CPU device are
    counted by wrapping them for the duration.
    """

    def __init__(self):
        self.counts: collections.Counter = collections.Counter()
        self.device_encode_creations = 0
        self._saved = {}

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        name = str(func)
        if isinstance(out, torch.Tensor) and out.device.type == "meta":
            self.counts[name] += 1
        elif (args and isinstance(args[0], torch.Tensor)
              and args[0].device.type == "meta"):
            self.counts[name] += 1
        return out

    def __enter__(self):
        for name in ("encode_bytes", "encode_utf8"):
            original = getattr(BytePatchPerception, name)
            self._saved[name] = original

            def counting(payloads, *, device="cpu", max_patches=64,
                         _original=original):
                if torch.device(device).type != "cpu":
                    self.device_encode_creations += 1
                return _original(payloads, device=device,
                                 max_patches=max_patches)

            setattr(BytePatchPerception, name, staticmethod(counting))
        return super().__enter__()

    def __exit__(self, *exc):
        for name, original in self._saved.items():
            setattr(BytePatchPerception, name, staticmethod(original))
        return super().__exit__(*exc)

    @property
    def transfers(self) -> int:
        return (self.counts["aten._to_copy.default"]
                + self.device_encode_creations)


def test_batched_observations_bit_identical_to_per_world_loop():
    observations = _observations(8)
    for max_patches in (8, 16):
        patches, frames = encode_agent_observations(
            observations, device=CPU, max_patches=max_patches)
        per_world = [encode_agent_observation(
            obs, device=CPU, max_patches=max_patches) for obs in observations]
        assert patches.shape == (8, max_patches, 4)
        assert frames.shape == (8, max_patches, 6)
        assert patches.dtype == torch.long
        assert frames.dtype == torch.float32
        assert torch.equal(patches, torch.cat([p for p, _ in per_world]))
        assert torch.equal(frames, torch.cat([f for _, f in per_world]))
    single_patches, single_frames = encode_agent_observations(
        observations[:1], device=CPU)
    expected_patches, expected_frames = encode_agent_observation(
        observations[0], device=CPU)
    assert torch.equal(single_patches, expected_patches)
    assert torch.equal(single_frames, expected_frames)


def test_batched_memory_bit_identical_to_per_world_loop():
    # Varied retrieval counts per world: empty, partial, full, overfull.
    counts = [0, 1, 3, 8, 11, 2, 0, 5]
    records_per_world = [
        [_record(world * 20 + i) for i in range(count)]
        for world, count in enumerate(counts)
    ]
    patches, frames = encode_memory_records_batch(
        records_per_world, device=CPU)
    per_world = [encode_memory_records(records, device=CPU)
                 for records in records_per_world]
    assert patches.shape == (8, 256, 4)
    assert frames.shape == (8, 256, 6)
    assert torch.equal(patches, torch.cat([p for p, _ in per_world]))
    assert torch.equal(frames, torch.cat([f for _, f in per_world]))
    # Non-default static shape stays bit-identical too.
    patches, frames = encode_memory_records_batch(
        records_per_world[:3], device=CPU, slots=2, patches_per_record=4)
    per_world = [encode_memory_records(
        records, device=CPU, slots=2, patches_per_record=4)
        for records in records_per_world[:3]]
    assert patches.shape == (3, 8, 4) and frames.shape == (3, 8, 6)
    assert torch.equal(patches, torch.cat([p for p, _ in per_world]))
    assert torch.equal(frames, torch.cat([f for _, f in per_world]))


def test_two_transfers_regardless_of_batch_size():
    observations = _observations(8)
    records_per_world = [[_record(i)] for i in range(8)]
    for batch in (1, 8):
        counter = _TransferCounter()
        with counter:
            patches, frames = encode_agent_observations(
                observations[:batch], device=META)
        assert patches.device.type == frames.device.type == "meta"
        assert counter.transfers == 2, counter.counts
        assert counter.counts["aten.cat.default"] == 0  # cat is host-side

        counter = _TransferCounter()
        with counter:
            patches, frames = encode_memory_records_batch(
                records_per_world[:batch], device=META)
        assert patches.device.type == frames.device.type == "meta"
        assert counter.transfers == 2, counter.counts
        assert counter.counts["aten.cat.default"] == 0


def test_old_per_world_loops_paid_two_transfers_per_world():
    # The defect being removed, documented against the still-public
    # single-item encoders the trainer used to loop over.
    observations = _observations(8)
    counter = _TransferCounter()
    with counter:
        for obs in observations:
            encode_agent_observation(obs, device=META)
    assert counter.transfers == 16, counter.counts

    counter = _TransferCounter()
    with counter:
        for _ in range(8):
            encode_memory_records([_record(0)], device=META)
    assert counter.transfers == 16, counter.counts


def test_empty_batch_shapes_and_transfers():
    patches, frames = encode_agent_observations([], device=CPU)
    assert patches.shape == (0, 8, 4) and patches.dtype == torch.long
    assert frames.shape == (0, 8, 6) and frames.dtype == torch.float32
    patches, frames = encode_agent_observations(
        [], device=CPU, max_patches=16)
    assert patches.shape == (0, 16, 4) and frames.shape == (0, 16, 6)

    patches, frames = encode_memory_records_batch([], device=CPU)
    assert patches.shape == (0, 256, 4) and patches.dtype == torch.long
    assert frames.shape == (0, 256, 6) and frames.dtype == torch.float32

    for encode in (lambda: encode_agent_observations([], device=META),
                   lambda: encode_memory_records_batch([], device=META)):
        counter = _TransferCounter()
        with counter:
            patches, frames = encode()
        assert patches.device.type == frames.device.type == "meta"
        assert counter.transfers == 2, counter.counts


def test_validation_errors_preserved():
    observations = _observations(3)
    for bad in (7, 65, True, "8"):
        with pytest.raises(ValueError, match=r"max_patches.*\[8,64\]"):
            encode_agent_observations(observations, device=CPU,
                                      max_patches=bad)
    # max_patches is rejected before any observation is inspected,
    # exactly as in the single encoder.
    with pytest.raises(ValueError, match="max_patches"):
        encode_agent_observations([{"energy": float("nan")}], device=CPU,
                                  max_patches=7)
    malformed = _observations(3)
    malformed[1] = {**malformed[1], "energy": float("nan")}
    with pytest.raises(ValueError, match="finite"):
        encode_agent_observations(malformed, device=CPU)
    malformed = _observations(2)
    malformed[0] = {**malformed[0], "width": 0}
    with pytest.raises(ValueError, match="positive"):
        encode_agent_observations(malformed, device=CPU)

    with pytest.raises(ValueError, match="slots"):
        encode_memory_records_batch([[]], device=CPU, slots=0)
    with pytest.raises(ValueError, match="patches_per_record"):
        encode_memory_records_batch([[]], device=CPU, patches_per_record=65)
    # Same exception types as the single encoder for malformed records.
    missing_content = _record(0)
    del missing_content["content"]
    with pytest.raises(KeyError):
        encode_memory_records([missing_content], device=CPU)
    with pytest.raises(KeyError):
        encode_memory_records_batch([[], [missing_content]], device=CPU)
    short_coords = _record(0, coordinates=[0.0, 1.0])
    with pytest.raises(IndexError):
        encode_memory_records_batch([[short_coords]], device=CPU)


def test_curriculum_row_overwrite_bit_identical_and_batched():
    torch.manual_seed(3)
    patches = torch.randint(0, 256, (8, 8, 4))
    frames = torch.randn(8, 8, 6)
    indices = [1, 4, 6]
    payloads = [b"logic:2+2=?", b"", b"x" * 100]  # empty + truncated rows

    expected_patches, expected_frames = patches.clone(), frames.clone()
    for index, payload in zip(indices, payloads):
        expected_patches[index] = BytePatchPerception.encode_bytes(
            [payload], device=CPU, max_patches=8)[0]
        expected_frames[index] = 0.0

    _overwrite_curriculum_rows(patches, frames, indices, payloads, CPU)
    assert torch.equal(patches, expected_patches)
    assert torch.equal(frames, expected_frames)

    # No curriculum rows: untouched, no transfers.
    untouched_patches, untouched_frames = patches.clone(), frames.clone()
    _overwrite_curriculum_rows(patches, frames, [], [], CPU)
    assert torch.equal(patches, untouched_patches)
    assert torch.equal(frames, untouched_frames)

    # On the accelerator: one transfer + one index_copy_ + one
    # index_fill_ for all rows, versus a device creation + slice copy_
    # per row in the old loop.
    meta_patches = torch.zeros(8, 8, 4, dtype=torch.long, device=META)
    meta_frames = torch.zeros(8, 8, 6, device=META)
    counter = _TransferCounter()
    with counter:
        _overwrite_curriculum_rows(
            meta_patches, meta_frames, indices, payloads, META)
    assert counter.transfers == 1, counter.counts
    assert counter.counts["aten.index_copy_.default"] == 1
    assert counter.counts["aten.index_fill_.int_Scalar"] == 1
    assert counter.counts["aten.copy_.default"] == 0

    counter = _TransferCounter()
    with counter:
        for index, payload in zip(indices, payloads):
            meta_patches[index] = BytePatchPerception.encode_bytes(
                [payload], device=META, max_patches=8)[0]
            meta_frames[index] = 0.0
    assert counter.device_encode_creations == len(indices)
    # One slice write per row for the patches plus one for the frames
    # zero-fill (copy_ on older torch, fill_.Scalar on newer).
    slice_writes = (counter.counts["aten.copy_.default"]
                    + counter.counts["aten.fill_.Scalar"])
    assert slice_writes == 2 * len(indices), counter.counts
    assert counter.counts["aten.copy_.default"] >= len(indices)

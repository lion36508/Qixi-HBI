"""Batched fast-memory write: same sequential result, zero host syncs.

The training forward looped over the batch calling write_one_shot per
sample: one .cpu().item() host sync per batch item to read safe_eta,
one more per actual write to read the ring cursor, and a full FP32
fast_state decay (2048x2048 at 2B scale) per sample on every step.
write_one_shot_batch must reproduce the sequential semantics exactly
(decay interleaving, threshold, alpha cap, ring wrap, NaN/inf scores)
while transferring nothing to the host.
"""
from __future__ import annotations

import pytest
import torch

from src.qixi.memory_3layer import ThreeLayerMemory


def _memory(capacity=8, cursor=0, seed=11):
    torch.manual_seed(seed)
    memory = ThreeLayerMemory(d_model=32, budget=10_000, fast_budget=6_000,
                              working_slots=capacity)
    with torch.no_grad():
        memory.fast_state.copy_(torch.randn_like(memory.fast_state) * 0.1)
        memory.working_slots.copy_(torch.randn_like(memory.working_slots))
        memory.write_cursor.fill_(cursor)
    return memory


def _sequential(memory, keys, values, scores, **kwargs):
    return sum(int(memory.write_one_shot(keys[i], values[i], float(scores[i]),
                                         **kwargs))
               for i in range(keys.shape[0]))


def test_batch_matches_sequential_including_nan_inf_and_ring_wrap():
    torch.manual_seed(5)
    keys = torch.randn(8, 32)
    values = torch.randn(8, 32)
    # Below, above, exactly at threshold, NaN (writes, alpha 1), +inf,
    # just below, alpha-capped, negative.
    scores = torch.tensor([0.1, 0.95, 0.8, float("nan"), float("inf"),
                           0.79, 1.5, -1.0])
    reference = _memory(capacity=8, cursor=6)  # writes wrap the ring
    batched = _memory(capacity=8, cursor=6)
    expected = _sequential(reference, keys, values, scores,
                           threshold=0.8, forgetting=0.005)
    count = batched.write_one_shot_batch(keys, values, scores,
                                         threshold=0.8, forgetting=0.005)
    assert expected == 5
    assert int(count) == expected
    assert int(batched.write_cursor) == int(reference.write_cursor)
    assert torch.allclose(batched.fast_state, reference.fast_state,
                          atol=1e-6)
    assert torch.allclose(batched.working_slots, reference.working_slots,
                          atol=1e-6)


def test_batch_write_transfers_nothing_to_host(monkeypatch):
    transfers = []
    original_cpu = torch.Tensor.cpu
    original_item = torch.Tensor.item

    def counting_cpu(self, *args, **kwargs):
        transfers.append("cpu")
        return original_cpu(self, *args, **kwargs)

    def counting_item(self, *args, **kwargs):
        transfers.append("item")
        return original_item(self, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "cpu", counting_cpu)
    monkeypatch.setattr(torch.Tensor, "item", counting_item)
    memory = _memory(capacity=8, cursor=3)
    keys = torch.randn(8, 32)
    values = torch.randn(8, 32)
    scores = torch.tensor([0.9] * 8)  # every sample writes
    count = memory.write_one_shot_batch(keys, values, scores)
    assert transfers == []
    assert int(count) == 8


def test_batch_decay_only_when_nothing_is_surprising():
    memory = _memory(capacity=8, cursor=2)
    state_before = memory.fast_state.clone()
    slots_before = memory.working_slots.clone()
    count = memory.write_one_shot_batch(
        torch.randn(8, 32), torch.randn(8, 32),
        torch.full((8,), 0.1), threshold=0.8, forgetting=0.005)
    assert int(count) == 0
    # Continuous forgetting still applies once per sample.
    assert torch.allclose(memory.fast_state, state_before * 0.995 ** 8,
                          atol=1e-7)
    assert torch.equal(memory.working_slots, slots_before)
    assert int(memory.write_cursor) == 2


def test_batch_larger_than_ring_capacity_matches_sequential():
    torch.manual_seed(9)
    keys = torch.randn(5, 32)
    values = torch.randn(5, 32)
    scores = torch.tensor([0.9, 0.1, 0.95, 0.85, 0.99])
    reference = _memory(capacity=2, cursor=1)
    batched = _memory(capacity=2, cursor=1)
    expected = _sequential(reference, keys, values, scores,
                           threshold=0.8, forgetting=0.01)
    count = batched.write_one_shot_batch(keys, values, scores,
                                         threshold=0.8, forgetting=0.01)
    assert int(count) == expected == 4
    assert int(batched.write_cursor) == int(reference.write_cursor)
    assert torch.allclose(batched.fast_state, reference.fast_state,
                          atol=1e-6)
    assert torch.allclose(batched.working_slots, reference.working_slots,
                          atol=1e-6)


def test_batch_rejects_mismatched_shapes():
    memory = _memory()
    with pytest.raises(ValueError):
        memory.write_one_shot_batch(torch.randn(4, 32), torch.randn(3, 32),
                                    torch.randn(4))
    with pytest.raises(ValueError):
        memory.write_one_shot_batch(torch.randn(4, 32), torch.randn(4, 32),
                                    torch.randn(3))

"""Regression: live T4 ignition crash 2026-12-19 (steps 31-39).

SurpriseReplayBuffer.add evicted via list.remove(weakest); ReplayTransition
is a dataclass holding multi-element tensors, so the generated __eq__
compared tensors and raised "Boolean value of Tensor with more than one
value is ambiguous" once the buffer filled (capacity 256 = 32 steps x
batch 8, matching the live crash after step 30).
"""
import torch

from src.qixi.evolutionary_priors import PriorState
from src.qixi.sleep_cycle import ReplayTransition, SurpriseReplayBuffer


def _transition(surprise: float) -> ReplayTransition:
    t = lambda: torch.randn(4, 8)  # multi-element: __eq__ is ambiguous
    return ReplayTransition(
        patches=t(), frames=t(), next_patches=t(), next_frames=t(),
        memory_patches=t(), memory_frames=t(), action=1, reward=0.5,
        reward_baseline=0.0, event={}, appraisal={}, partner_delta=0.0,
        actual_ok=1.0, surprise=surprise)


def test_replay_buffer_eviction_with_tensor_transitions():
    buffer = SurpriseReplayBuffer(capacity=8)
    # Descending surprise: weakest is last, so eviction must scan past
    # every other stored transition (the live crash ordering).
    for i in range(7, -1, -1):
        assert buffer.add(_transition(float(i)))
    # Buffer full: higher-surprise adds must evict the weakest, repeatedly.
    for i in range(8, 40):
        assert buffer.add(_transition(float(i)))
    assert len(buffer) == 8
    kept = sorted(item.surprise for item in buffer.top(8))
    assert kept == [float(i) for i in range(32, 40)]
    # Lower-surprise add is rejected without touching stored items.
    assert not buffer.add(_transition(0.5))
    assert len(buffer) == 8


def test_tensor_dataclasses_use_identity_equality():
    a, b = _transition(1.0), _transition(1.0)
    assert a == a and a != b  # no tensor comparison, no RuntimeError
    fields = {name: torch.zeros(3) for name in PriorState.__dataclass_fields__}
    p, q = PriorState(**fields), PriorState(**fields)
    assert p == p and p != q

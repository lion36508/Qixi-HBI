"""Stage-2 external semantic-memory adapter tests."""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from train_stage2 import encode_memory_records


def test_encode_memory_records_returns_aligned_patches_and_frames():
    records = [{
        "kind": "fact",
        "subject": "test hazard",
        "content": {"energy_delta": -0.04},
        "confidence": 0.55,
        "coordinates": [-0.8, -0.1, -0.8],
        "distance": 0.12,
    }]
    patches, frames = encode_memory_records(records, torch.device("cpu"))
    # 8 record slots x 32 patches, static shape even when empty.
    assert patches.shape == (1, 256, 4)
    assert frames.shape == (1, 256, 6)
    assert frames[0, 0, :3].tolist() == pytest.approx([-0.8, -0.1, -0.8])
    assert frames[0, 32].abs().sum() == 0  # second slot empty
    empty_patches, empty_frames = encode_memory_records([], torch.device("cpu"))
    assert empty_patches.shape == patches.shape
    assert empty_frames.shape == frames.shape
    assert empty_patches.abs().sum() == 0
    assert empty_frames.abs().sum() == 0


def test_unwrap_qixi_brain_supports_fsdp1_module_proxy():
    from train_stage2 import unwrap_qixi_brain

    underlying = object()
    class Wrapper:
        module = underlying

    wrapper = Wrapper()
    assert unwrap_qixi_brain(wrapper) is underlying
    assert unwrap_qixi_brain(underlying) is underlying

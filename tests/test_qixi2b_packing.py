"""Packing/unpacking tests for the 2-bit ternary checkpoint format."""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from pack_lowbit import pack_state_dict, pack_ternary, unpack_state_dict, unpack_ternary


def test_pack_unpack_ternary_symbols_and_shape():
    original = torch.tensor([[-2.0, -0.1, 0.0, 0.1, 2.0]], dtype=torch.float32)
    payload, scale, shape = pack_ternary(original)
    restored = unpack_ternary(payload, scale, shape)
    assert restored.shape == original.shape
    assert set((restored / scale).flatten().tolist()).issubset({-1.0, 0.0, 1.0})
    assert restored[0, 0] < 0
    assert restored[0, 4] > 0
    assert restored[0, 2] == 0


def test_pack_state_dict_archive_roundtrip_and_metadata():
    state = {
        "weight": torch.tensor([1.0, -1.0, 0.0, 0.5]),
        "integer_counter": torch.tensor([1, 2], dtype=torch.int64),
    }
    archive = pack_state_dict(state, source="toy.pt")
    assert archive["parameter_count_packed"] == 4
    assert archive["tensor_count"] == 1
    restored = unpack_state_dict(archive)
    assert set(restored) == {"weight"}
    assert restored["weight"].shape == state["weight"].shape


def test_unpack_rejects_reserved_symbol_code():
    # Four two-bit symbols are all '11' (reserved).
    payload = bytes([0xFF])
    with pytest.raises(ValueError, match="reserved"):
        unpack_ternary(payload, 1.0, (4,))

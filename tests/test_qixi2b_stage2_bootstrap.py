"""Stage-2 bootstrap mode validation tests."""
from __future__ import annotations

import pytest

pytest.importorskip("torch")

from train_stage2 import resolve_stage2_checkpoint


def test_stage2_can_start_world_first_from_random_weights():
    assert resolve_stage2_checkpoint(None, init_from_scratch=True) is None


def test_stage2_accepts_existing_checkpoint_path(tmp_path):
    checkpoint = tmp_path / "step-00000010"
    checkpoint.mkdir()
    assert resolve_stage2_checkpoint(
        str(checkpoint), init_from_scratch=False
    ) == checkpoint


def test_stage2_requires_exactly_one_bootstrap_mode():
    with pytest.raises(ValueError, match="exactly one"):
        resolve_stage2_checkpoint(None, init_from_scratch=False)
    with pytest.raises(ValueError, match="exactly one"):
        resolve_stage2_checkpoint("checkpoint", init_from_scratch=True)


def test_stage2_rejects_missing_checkpoint(tmp_path):
    with pytest.raises(FileNotFoundError):
        resolve_stage2_checkpoint(
            str(tmp_path / "missing"), init_from_scratch=False
        )

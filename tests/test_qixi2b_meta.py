"""QIXI-2B assembly and budget tests; never allocate real 2B weight storage."""
from __future__ import annotations

import importlib.util
import pytest


@pytest.mark.skipif(importlib.util.find_spec("torch") is None,
                    reason="Install requirements-2b.txt for QIXI-2B shape verification.")
def test_2b_meta_shape_verification_honest_count() -> None:
    from verify_2b import verify
    result = verify()
    # Honest count after removing padding tails/dead rows: under the 2B
    # budget ceiling, not padded up to a round number.
    assert result["parameter_count"] == 1_999_922_562
    assert result["within_2b_budget_verified"] is True
    assert result["all_parameters_on_meta_device"] is True
    assert result["tensor_shapes"]["thought_stages"] == 24
    assert result["tensor_shapes"]["working_buffer"] == [8, 2048]
    assert result["tensor_shapes"]["cortical_voxel_shape"] == [4, 8, 8, 8]
    assert result["tensor_shapes"]["white_matter_shortcuts_per_stage"] == 666
    assert result["tensor_shapes"]["thought_tick_range"] == [1, 16]
    assert result["all_parameter_shapes_enumerated"] is True
    assert len(result["parameter_manifest"]) == result["parameter_tensors"]
    assert (
        result["trainable_parameter_count"] + result["frozen_parameter_count"]
        == result["parameter_count"]
    )
    assert result["module_parameter_breakdown"] == {
        "perception_io": 59_994_112,
        "world_jepa": 239_976_448,
        "memory_3layer": 429_985_792,
        "thought_core": 1_149_977_672,
        "planner_affect": 119_988_538,
    }

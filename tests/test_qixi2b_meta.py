"""QIXI-2B assembly and budget tests; never allocate real 2B weight storage."""
from __future__ import annotations

import importlib.util
import pytest


@pytest.mark.skipif(importlib.util.find_spec("torch") is None,
                    reason="Install requirements-2b.txt for QIXI-2B shape verification.")
def test_exact_2b_meta_shape_verification() -> None:
    from verify_2b import verify
    result = verify()
    assert result["parameter_count"] == 2_000_000_000
    assert result["exact_2b_verified"] is True
    assert result["all_parameters_on_meta_device"] is True
    assert result["tensor_shapes"]["thought_stages"] == 24
    assert result["tensor_shapes"]["working_buffer"] == [8, 2048]
    assert result["tensor_shapes"]["cortical_voxel_shape"] == [4, 8, 8, 8]
    assert result["tensor_shapes"]["white_matter_shortcuts_per_stage"] == 666
    assert result["tensor_shapes"]["thought_tick_range"] == [1, 16]
    assert result["all_parameter_shapes_enumerated"] is True
    assert len(result["parameter_manifest"]) == result["parameter_tensors"]
    assert result["trainable_parameter_count"] + result["frozen_parameter_count"] == 2_000_000_000
    assert result["module_parameter_breakdown"] == {
        "perception_io": 60_000_000,
        "world_jepa": 240_000_000,
        "memory_3layer": 430_000_000,
        "thought_core": 1_150_000_000,
        "planner_affect": 120_000_000,
    }

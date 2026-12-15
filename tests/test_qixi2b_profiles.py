"""Exact compact model profile audits; only metadata is allocated."""
from __future__ import annotations

import importlib.util
import pytest


@pytest.mark.skipif(importlib.util.find_spec("torch") is None,
                    reason="Install requirements-2b.txt for profile shape audits.")
def test_compact_model_profiles_have_exact_counts_and_meta_only(tmp_path):
    from verify_profiles import verify_profiles

    result = verify_profiles(
        output_path=str(tmp_path / "qixi-profile-audit.json")
    )
    assert set(result["profiles"]) == {"15m", "50m"}
    expected = {"15m": 15_000_000, "50m": 50_000_000}
    for name, report in result["profiles"].items():
        assert report["parameter_count"] == expected[name]
        assert report["exact_parameter_budget_verified"] is True
        assert report["all_parameters_on_meta_device"] is True
        shape = report["tensor_shapes"]
        assert shape["gradient_checkpointing"] is True
        assert shape["d_model"] == (
            shape["cortex_channels"]
            * shape["cortex_shape"][0]
            * shape["cortex_shape"][1]
            * shape["cortex_shape"][2]
        )


def test_all_profiles_enable_cortical_activation_checkpointing():
    from src.qixi2b.profiles import load_profile
    for name in ("15m", "50m", "2b"):
        profile = load_profile(name)
        assert profile["model_kwargs"]["gradient_checkpointing"] is True
        assert profile["model_kwargs"]["min_cortical_stages"] == 2

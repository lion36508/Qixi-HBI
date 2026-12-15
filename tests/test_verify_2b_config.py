"""Canonical 2B audit config and compatibility pointer tests."""
from __future__ import annotations

from pathlib import Path

from verify_2b import load_2b_profile_spec


def test_2b_audit_uses_same_profile_kwargs_as_training():
    path, config, profile = load_2b_profile_spec("model_profiles.yaml")
    assert path.name == "model_profiles.yaml"
    assert config["version"] == "0.1.0"
    assert profile["name"] == "2b"
    assert profile["expected_parameters"] == 2_000_000_000
    kwargs = profile["model_kwargs"]
    assert kwargs["d_model"] == 2048
    assert kwargs["thought_stages"] == 24
    assert kwargs["min_cortical_stages"] == 2
    assert kwargs["fast_memory_budget"] == 300_000_000
    assert kwargs["budgets"]["thought_core"] == 1_150_000_000


def test_deprecated_2b_yaml_redirects_to_canonical_profile():
    pointer = Path("2b.yaml")
    assert pointer.is_file()
    path, _config, profile = load_2b_profile_spec(pointer)
    assert path.name == "model_profiles.yaml"
    assert profile["name"] == "2b"
    assert profile["expected_parameters"] == 2_000_000_000

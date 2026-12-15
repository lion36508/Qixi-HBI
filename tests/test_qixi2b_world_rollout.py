"""Candidate-action JEPA mental rollout tests."""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from src.qixi2b.world_jepa import WorldJEPA


def test_world_jepa_parallel_action_rollout_shape_and_horizon_guard():
    world = WorldJEPA(d_model=32, budget=10_000)
    latent = torch.randn(2, 3, 32)
    forecasts = world.imagine_actions(latent, horizon=3)
    assert forecasts.shape == (2, 8, 3, 3, 32)
    with pytest.raises(ValueError, match="horizon"):
        world.imagine_actions(latent, horizon=6)

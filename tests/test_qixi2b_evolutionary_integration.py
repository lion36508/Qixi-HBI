"""End-to-end QIXI model wiring tests for evolutionary priors and reflex arbitration."""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from src.qixi.brain import QixiNet2B
from src.qixi.profiles import load_profile
from src.qixi.runtime import encode_agent_observation
from src.voxel_physics_world import VoxelPhysicsWorld


def test_lethal_voxel_state_bypasses_cortex_and_uses_finally_shielded_reflex_head():
    profile = load_profile("15m")
    model = QixiNet2B(**profile["model_kwargs"]).eval()
    world = VoxelPhysicsWorld(episode_seed=1201)
    world.energy = 0.05
    world.stability = 0.10
    patches, frames = encode_agent_observation(
        world.observe(), device=torch.device("cpu")
    )

    with torch.no_grad():
        outputs = model(patches, frames, None, rollout_horizon=0)

    assert outputs["sys1_gate"].item() > 0.95
    assert outputs["reflex_only"].tolist() == [True]
    assert outputs["cortical_stages_used"].tolist() == [0]
    assert outputs["thought_ticks"].tolist() == [
        model.thought_core.min_thought_ticks
    ]
    probabilities = outputs["action_probabilities"]
    assert torch.isfinite(probabilities).all()
    assert (probabilities >= 0).all()
    assert probabilities.sum(dim=-1).item() == pytest.approx(1.0)

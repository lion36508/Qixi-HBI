"""CPU-side tests for XLA checkpoint sidecars and telemetry-safe state restore."""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from src.qixi.evolutionary_priors import EvolutionaryPriorCore
from src.voxel_physics_world import VoxelPhysicsWorld
from train_stage2_xla import _load_world_sidecar, _save_world_sidecar


def test_xla_voxel_sidecar_restores_world_affect_and_prior_state(tmp_path):
    core = EvolutionaryPriorCore(d_latent=64)
    world = VoxelPhysicsWorld(episode_seed=811, episode_index=3, episode_length=20)
    world.step("MOVE_N")
    second = VoxelPhysicsWorld(episode_seed=811, episode_index=4, episode_length=20)
    second.step("MOVE_E")
    prior = core.init_state(2, "cpu")
    prior.err_fast.fill_(0.33)
    prior.err_slow.fill_(0.57)
    prior.trust_alpha.fill_(4.2)
    prior.trust_beta.fill_(3.1)
    affect = torch.tensor([[0.1, -0.1, 0.2, 0.3, -0.2, 0.4, 0.0],
                           [0.0, 0.2, -0.1, 0.0, 0.1, -0.3, 0.2]])
    path = tmp_path / "voxel-sidecar.json"

    _save_world_sidecar(
        path, [world, second], step=41, reward_baselines=[0.23, -0.1],
        affect_state=affect, prior_state=prior,
    )
    restored, baselines, restored_affect, restored_prior = _load_world_sidecar(
        path, expected_step=41, prior_core=core, device=torch.device("cpu")
    )
    assert len(restored) == 2
    assert restored[0].snapshot()["episode_id"] == world.snapshot()["episode_id"]
    assert restored[1].snapshot()["episode_id"] == second.snapshot()["episode_id"]
    assert restored[0].position == world.position
    assert restored[0].velocity == world.velocity
    assert restored[0].last_event == world.last_event
    assert baselines == pytest.approx([0.23, -0.1])
    assert torch.equal(restored_affect, affect)
    for name in prior.__dataclass_fields__:
        assert torch.equal(
            getattr(restored_prior, name), getattr(prior, name)
        )


def test_xla_voxel_sidecar_rejects_checkpoint_step_mismatch(tmp_path):
    core = EvolutionaryPriorCore(d_latent=64)
    world = VoxelPhysicsWorld(episode_seed=812)
    prior = core.init_state(1, "cpu")
    path = tmp_path / "wrong-step.json"
    _save_world_sidecar(
        path, [world], step=7, reward_baselines=[0.0],
        affect_state=torch.zeros((1, 7)), prior_state=prior,
    )
    with pytest.raises(ValueError, match="does not match"):
        _load_world_sidecar(
            path, expected_step=8, prior_core=core, device=torch.device("cpu")
        )

"""Stage-two world bootstrap and resume-sidecar tests."""
from __future__ import annotations

import json

import pytest

pytest.importorskip("torch")

from src.qixi.world import SpatialLifeWorld, WorldObject
from train_stage2 import load_world_resume, save_world_resume


def test_world_state_resume_roundtrip(tmp_path):
    world = SpatialLifeWorld(
        start=(2, 3), object_position=(4, 3), partner_position=(1, 2),
        terrain_heights={"2,3": 0.4, "4,3": 1.2, "1,2": 0.8, "3,3": 0.7},
        initial_rule="hazardous", flip_at=25, energy=0.73
    )
    world.episode_id = "qixi-test-episode"
    world.episode_index = 17
    world.goal = "inspect_unknown_object_before_interacting"
    world.episode_seed = 2468
    world.episode_length = 64
    world.rule_revision = 1
    world.rule_flipped = True
    world.object = WorldObject(
        object_id="qixi-test-object", x=world.object.x, y=world.object.y,
        features={**world.object.features, "secret_shape": "cube"},
        z=world.object.z,
    )
    world.step_count = 7
    world.partner_trust = 0.61
    world.stability = 0.88
    world.inspected.add(world.object.object_id)
    world.position = (3.0, 3.0, world._terrain_z(3, 3))
    world.step("HELP_PARTNER")
    path = tmp_path / "world_state.json"

    save_world_resume(path, world, step=100, reward_baseline=-0.12)
    restored, baseline = load_world_resume(path, expected_step=100)

    assert restored.position == world.position
    assert restored.partner_position == world.partner_position
    assert restored.terrain_heights == world.terrain_heights
    assert restored.object.z == world.object.z
    assert restored.object.x == world.object.x and restored.object.y == world.object.y
    assert restored.object.object_id == world.object.object_id
    assert restored.object.features == world.object.features
    assert restored.episode_id == world.episode_id
    assert restored.episode_index == world.episode_index
    assert restored.goal == world.goal
    assert restored.episode_seed == world.episode_seed
    assert restored.episode_length == world.episode_length
    assert restored.rule_revision == world.rule_revision
    assert restored.rule_flipped == world.rule_flipped
    assert restored.hidden_rule == world.hidden_rule
    assert restored.flip_at == world.flip_at
    assert restored.step_count == world.step_count
    assert restored.energy == world.energy
    assert restored.partner_trust == world.partner_trust
    assert restored.stability == world.stability
    assert restored.inspected == world.inspected
    assert restored.observe()["last_event"]["partner_helped"] is True
    assert baseline == pytest.approx(-0.12)


def test_world_state_resume_rejects_model_world_step_mismatch(tmp_path):
    world = SpatialLifeWorld()
    path = tmp_path / "world_state.json"
    save_world_resume(path, world, step=10, reward_baseline=0.0)
    with pytest.raises(ValueError, match="does not match"):
        load_world_resume(path, expected_step=11)


def test_first_stage2_run_can_start_from_stage1_dcp_without_world_sidecar(tmp_path):
    # No world sidecars means this is the initial transition from data-only
    # stage-one pretraining to the first embodied stage-two run.
    sidecars = list(tmp_path.glob("world_state_rank_00_step-*.json"))
    assert sidecars == []
    world = SpatialLifeWorld()
    baseline = 0.0
    assert world.step_count == 0 and baseline == 0.0


def test_resume_requires_matching_sidecar_after_stage2_has_started(tmp_path):
    world = SpatialLifeWorld()
    save_world_resume(
        tmp_path / "world_state_rank_00_step-00000020.json",
        world, step=20, reward_baseline=0.1
    )
    with pytest.raises(FileNotFoundError):
        load_world_resume(
            tmp_path / "world_state_rank_00_step-00000021.json",
            expected_step=21
        )


def test_affect_state_roundtrips_with_world_resume_sidecar(tmp_path):
    import torch

    world = SpatialLifeWorld()
    affect = torch.tensor([[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]])
    path = tmp_path / "world_affect_state.json"
    save_world_resume(
        path, world, step=9, reward_baseline=0.2, affect_state=affect
    )
    _, baseline, restored_affect = load_world_resume(
        path, expected_step=9, return_affect=True
    )
    assert baseline == pytest.approx(0.2)
    assert torch.equal(restored_affect, affect)


def test_legacy_world_sidecar_defaults_affect_to_zero(tmp_path):
    import torch

    world = SpatialLifeWorld()
    path = tmp_path / "legacy_world_state.json"
    save_world_resume(path, world, step=4, reward_baseline=0.0)
    _, _, affect = load_world_resume(path, expected_step=4, return_affect=True)
    assert torch.equal(affect, torch.zeros(1, 7))


def test_legacy_flipped_world_sidecar_infers_rule_revision(tmp_path):
    world = SpatialLifeWorld(initial_rule="hazardous", flip_at=1)
    world.step("REST")
    assert world.hidden_rule == "safe"
    path = tmp_path / "legacy_flipped_world.json"
    save_world_resume(path, world, step=5, reward_baseline=0.0)
    data = json.loads(path.read_text(encoding="utf-8"))
    data.pop("rule_revision")
    data.pop("rule_flipped")
    path.write_text(json.dumps(data), encoding="utf-8")

    restored, _ = load_world_resume(path, expected_step=5)
    assert restored.rule_revision == 1
    assert restored.rule_flipped is True

def test_evolutionary_prior_state_roundtrips_with_world_resume(tmp_path):
    import torch

    from src.qixi.evolutionary_priors import EvolutionaryPriorCore

    world = SpatialLifeWorld()
    core = EvolutionaryPriorCore(d_latent=64)
    state = core.init_state(1, "cpu")
    state.err_fast.fill_(0.31)
    state.err_slow.fill_(0.52)
    state.habituation.fill_(0.73)
    state.trust_alpha.fill_(4.25)
    state.trust_beta.fill_(2.75)
    state.calib_error.fill_(0.22)
    affect = torch.full((1, 7), 0.1)
    path = tmp_path / "world_prior_state.json"
    save_world_resume(
        path, world, step=12, reward_baseline=0.4,
        affect_state=affect, prior_state=state,
    )

    _, baseline, restored_affect, restored = load_world_resume(
        path, expected_step=12, return_affect=True, return_prior=True,
        prior_core=core, device="cpu",
    )
    assert baseline == pytest.approx(0.4)
    assert torch.equal(restored_affect, affect)
    for name in state.__dataclass_fields__:
        assert torch.equal(getattr(restored, name), getattr(state, name))


def test_legacy_world_resume_initializes_missing_evolutionary_state(tmp_path):
    from src.qixi.evolutionary_priors import EvolutionaryPriorCore

    world = SpatialLifeWorld()
    path = tmp_path / "legacy_prior_state.json"
    save_world_resume(path, world, step=13, reward_baseline=0.0)
    core = EvolutionaryPriorCore(d_latent=64)
    _, _, _, prior = load_world_resume(
        path, expected_step=13, return_affect=True, return_prior=True,
        prior_core=core, device="cpu",
    )
    assert prior.prev_z.shape == (1, 64)
    assert prior.trust_alpha.item() == pytest.approx(2.0)

"""World-state resume sidecar tests."""
from __future__ import annotations

import pytest

pytest.importorskip("torch")

from src.qixi.world import SpatialLifeWorld
from train_stage2 import load_world_resume, save_world_resume


def test_world_state_resume_roundtrip(tmp_path):
    world = SpatialLifeWorld(
        start=(2, 3), object_position=(4, 3), partner_position=(1, 2),
        initial_rule="hazardous", flip_at=25, energy=0.73
    )
    world.step_count = 7
    world.partner_trust = 0.61
    world.stability = 0.88
    world.inspected.add(world.object.object_id)
    world.position = (3, 3)
    path = tmp_path / "world_state.json"

    save_world_resume(path, world, step=100, reward_baseline=-0.12)
    restored, baseline = load_world_resume(path, expected_step=100)

    assert restored.position == world.position
    assert restored.partner_position == world.partner_position
    assert restored.object.x == world.object.x and restored.object.y == world.object.y
    assert restored.hidden_rule == world.hidden_rule
    assert restored.flip_at == world.flip_at
    assert restored.step_count == world.step_count
    assert restored.energy == world.energy
    assert restored.partner_trust == world.partner_trust
    assert restored.stability == world.stability
    assert restored.inspected == world.inspected
    assert baseline == pytest.approx(-0.12)


def test_world_state_resume_rejects_model_world_step_mismatch(tmp_path):
    world = SpatialLifeWorld()
    path = tmp_path / "world_state.json"
    save_world_resume(path, world, step=10, reward_baseline=0.0)
    with pytest.raises(ValueError, match="does not match"):
        load_world_resume(path, expected_step=11)


def test_versioned_world_sidecars_keep_previous_resume_point(tmp_path):
    first = SpatialLifeWorld(start=(1, 0), energy=0.9)
    second = SpatialLifeWorld(start=(2, 0), energy=0.8)
    path1 = tmp_path / "world_state_step-00000010.json"
    path2 = tmp_path / "world_state_step-00000020.json"
    save_world_resume(path1, first, step=10, reward_baseline=0.1)
    save_world_resume(path2, second, step=20, reward_baseline=0.2)

    restored1, baseline1 = load_world_resume(path1, expected_step=10)
    restored2, baseline2 = load_world_resume(path2, expected_step=20)
    assert restored1.position == (1, 0)
    assert restored2.position == (2, 0)
    assert baseline1 == pytest.approx(0.1)
    assert baseline2 == pytest.approx(0.2)

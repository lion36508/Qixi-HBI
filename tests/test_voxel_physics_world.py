"""Tests for the CPU voxel-world physics and external action adapter."""
from __future__ import annotations

import pytest

from src.voxel_physics_world import (
    AIR, DIRT, LAVA, STONE, VoxelEpisodeEngine, VoxelPhysicsWorld,
)
from src.qixi.runtime import _public_observation_view, encode_agent_observation


def test_voxel_observation_is_compatible_with_qixi_typed_world_encoder():
    world = VoxelPhysicsWorld(episode_seed=41)
    observation = world.observe()
    patches, frames = encode_agent_observation(observation, device=__import__("torch").device("cpu"))
    assert patches.shape == (1, 8, 4)
    assert frames.shape == (1, 8, 6)
    assert observation["energy"] == pytest.approx(world.energy)
    assert observation["stability"] == pytest.approx(world.stability)
    assert frames[0, 0, 3].item() == pytest.approx(world.energy)
    assert frames[0, 0, 4].item() == pytest.approx(world.stability)
    assert "block_laws" not in observation


def test_continuous_gravity_and_landing_collision_apply_fall_damage():
    world = VoxelPhysicsWorld(episode_seed=7)
    world.position = (2.5, 2.5, 1.5)
    world.velocity[2] = -10.0
    before_energy = world.energy
    event = world.step("REST")
    assert world.position[2] == pytest.approx(1.0)
    assert event["fall_damage"] > 0.0
    assert event["self_caused_harm"] is True
    assert world.energy < before_energy
    assert world.velocity[2] == pytest.approx(0.0)


def test_movement_has_velocity_and_friction_damps_momentum():
    world = VoxelPhysicsWorld(episode_seed=9)
    start_y = world.position[1]
    world.grid[1][1][1] = AIR
    world.grid[1][2][1] = AIR
    world.block_laws["water_drag"] = 0.35
    world.step("MOVE_N")
    moving_velocity = abs(world.velocity[1])
    moved_y = world.position[1]
    world.step("REST")
    coasted_y = world.position[1]
    assert moved_y > start_y
    assert coasted_y > moved_y  # residual momentum advances the agent on a no-move tick
    assert moving_velocity > abs(world.velocity[1])
    assert abs(world.velocity[1]) > 0.0


def test_dig_and_place_mutate_voxel_grid_and_inventory():
    world = VoxelPhysicsWorld(episode_seed=13)
    x, y, z = world._front_cell()
    world.grid[z][y][x] = DIRT
    world.inventory[DIRT] = 0

    dug = world.dig(x, y, z)
    assert dug["success"] is True
    assert world.block_at(x, y, z) == AIR
    assert world.inventory[DIRT] == 1

    placed = world.place(x, y, z, block=DIRT)
    assert placed["success"] is True
    assert world.block_at(x, y, z) == DIRT
    assert world.inventory[DIRT] == 0


def test_partner_cooperates_before_a_later_betrayal():
    world = VoxelPhysicsWorld(episode_seed=19, episode_length=20)
    world.partner_betrayal_step = 5
    deltas = [world.step("HELP_PARTNER")["partner_delta"] for _ in range(5)]
    assert all(delta > 0 for delta in deltas[:4])
    assert deltas[4] < 0
    assert world.partner_betrayed is True


def test_hidden_block_laws_are_seeded_but_never_exposed_to_observation():
    first = VoxelPhysicsWorld(episode_seed=101, episode_index=0)
    same = VoxelPhysicsWorld(episode_seed=101, episode_index=0)
    other = VoxelPhysicsWorld(episode_seed=101, episode_index=1)
    assert first.block_laws == same.block_laws
    assert first.block_laws != other.block_laws
    assert "lava_damage" not in str(first.observe())
    assert "partner_betrayal_step" not in str(first.observe())


def test_voxel_episode_engine_advances_and_resumes_episode_indices():
    engine = VoxelEpisodeEngine(seed=33, episode_length=20)
    first = engine.next_episode()
    second = engine.next_episode()
    assert first.episode_index == 0 and second.episode_index == 1
    restored = VoxelEpisodeEngine(seed=33, episode_length=20)
    restored.resume_after(second)
    assert restored.next_episode().episode_index == 2

def test_hidden_episode_rules_are_persisted_only_in_separate_sqlite_table(tmp_path):
    from src.qixi.permanent_memory import SQLiteSemanticMemory

    store = SQLiteSemanticMemory(tmp_path / "voxel-hidden-rules.sqlite3")
    try:
        world = VoxelPhysicsWorld(episode_seed=203)
        world.persist_hidden_laws(store)
        row = store.connection.execute(
            "SELECT rule_payload, sha256 FROM episode_environment_rules WHERE episode_id=?",
            (world.episode_id,),
        ).fetchone()
        assert row is not None
        assert "lava_damage" in row[0]
        assert len(row[1]) == 64
        # Hidden environment laws are not in verified semantic retrieval.
        assert store.query_3d_neighborhood(
            tuple(world.position), radius=10.0, top_k=20
        ) == []
    finally:
        store.close()

def test_bounded_episode_prefetcher_returns_seeded_worlds_in_order():
    from src.voxel_physics_world import BatchedEpisodePrefetcher

    engine = VoxelEpisodeEngine(seed=71, episode_length=20)
    prefetcher = BatchedEpisodePrefetcher(engine, max_prefetch=2)
    try:
        first = prefetcher.get(timeout=5.0)
        second = prefetcher.get(timeout=5.0)
        assert first.episode_index == 0
        assert second.episode_index == 1
        assert first.block_laws != second.block_laws
        assert prefetcher.queue.maxsize == 2
    finally:
        prefetcher.close()

def test_day_night_metabolic_cycle_affects_energy():
    world = VoxelPhysicsWorld(episode_seed=303, episode_length=32)
    world.step_count = 19
    world.block_laws["night_drain"] = 0.10
    before = world.energy
    world.step("REST")
    assert world.step_count % 40 >= 20
    assert world.energy < before

def test_stone_can_be_dug_above_bedrock_but_bedrock_is_fixed():
    world = VoxelPhysicsWorld(episode_seed=409)
    world.grid[1][3][3] = STONE
    result = world.dig(3, 3, 1)
    assert result["success"] is True
    assert world.block_at(3, 3, 1) == AIR
    assert world.inventory[STONE] == 2
    assert world.dig(3, 3, 0)["success"] is False

def test_solid_voxel_collision_blocks_motion_and_reduces_stability():
    world = VoxelPhysicsWorld(episode_seed=501)
    world.grid[1][1][1] = STONE
    before = world.stability
    event = world.step("MOVE_N")
    assert event["collision"] is True
    assert event["collision_type"] == "terrain"
    assert event["obstruction"] is True
    assert world.position[:2] == (1.5, 1.5)
    assert world.velocity[0] == pytest.approx(0.0)
    assert world.velocity[1] == pytest.approx(0.0)
    assert world.stability < before


def test_food_block_applies_hidden_energy_law_on_contact():
    world = VoxelPhysicsWorld(episode_seed=503)
    world.grid[1][1][1] = "food"
    before = world.energy
    event = world.step("REST")
    assert event["food_consumed"] > 0.0
    assert world.energy > before
    assert world.block_at(1, 1, 1) == AIR

def test_partner_trust_delta_survives_public_observation_whitelisting():
    world = VoxelPhysicsWorld(episode_seed=607)
    event = world.step("HELP_PARTNER")
    visible = _public_observation_view(world.observe())
    assert event["partner_delta"] > 0.0
    assert visible["last_event"]["partner_delta"] == pytest.approx(
        event["partner_delta"]
    )

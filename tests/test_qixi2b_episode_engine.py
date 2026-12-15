"""Reproducible dynamic hidden-rule world episode tests."""
from __future__ import annotations

import pytest

from src.qixi2b.episode_engine import DynamicEpisodeEngine


def test_episode_engine_changes_hidden_facts_and_keeps_them_out_of_observation():
    engine = DynamicEpisodeEngine(seed=123)
    first = engine.next_episode()
    second = engine.next_episode()

    assert first.episode_id != second.episode_id
    assert first.episode_index == 0 and second.episode_index == 1
    assert first.object.object_id != second.object.object_id
    episodes = [first, second] + [engine.next_episode() for _ in range(22)]
    assert {episode.hidden_rule for episode in episodes} == {"hazardous", "safe"}
    assert all(episode.episode_id.startswith("qixi-episode-") for episode in episodes)
    assert all(len(episode.episode_id.rsplit("-", 1)[-1]) == 16 for episode in episodes)
    assert first.goal != second.goal
    assert 16 <= first.flip_at <= 31
    assert 16 <= second.flip_at <= 31
    first.position = (
        first.object.x, first.object.y,
        first.terrain_heights.get(f"{first.object.x},{first.object.y}", 0.0),
    )
    observed = first.observe()
    assert observed["objects"][0]["features"] == {}
    assert "hidden_rule" not in observed
    assert first.snapshot().get("hidden_rule") is None


def test_episode_engine_reproduces_episode_sequence_from_seed():
    first_engine = DynamicEpisodeEngine(seed=99)
    replay_engine = DynamicEpisodeEngine(seed=99)
    first_a = first_engine.next_episode()
    first_b = replay_engine.next_episode()

    assert first_a.episode_id == first_b.episode_id
    assert first_a.position == first_b.position
    assert first_a.object.features == first_b.object.features
    assert first_a.hidden_rule == first_b.hidden_rule


def test_episode_engine_resume_advances_after_restored_episode():
    engine = DynamicEpisodeEngine(seed=1, episode_length=64)
    previous = engine.next_episode()
    engine.resume_after(previous)
    next_world = engine.next_episode()
    assert next_world.episode_index == previous.episode_index + 1


def test_hidden_rule_revision_changes_inside_hazardous_episode_without_leaking_rule_name():
    world = None
    for seed in range(10_000):
        candidate = DynamicEpisodeEngine(seed=seed, episode_length=32).next_episode()
        if candidate.hidden_rule == "hazardous":
            world = candidate
            break
    assert world is not None
    assert world.observe()["rule_revision"] == 0
    for _ in range(world.flip_at):
        event = world.step("REST")
    assert event["rule_changed"] is True
    assert event["rule_revision"] == 1
    observed = world.observe()
    assert observed["rule_revision"] == 1
    assert "hidden_rule" not in observed
    assert world.hidden_rule == "safe"


def test_safe_initial_episode_does_not_fabricate_a_rule_change():
    world = None
    for seed in range(10_000):
        candidate = DynamicEpisodeEngine(seed=seed, episode_length=32).next_episode()
        if candidate.hidden_rule == "safe":
            world = candidate
            break
    assert world is not None
    for _ in range(world.flip_at):
        event = world.step("REST")
    assert event["rule_changed"] is False
    assert event["rule_revision"] == 0
    assert world.hidden_rule == "safe"


def test_hidden_rule_sequence_is_reproducible_but_not_encoded_in_episode_id():
    first_engine = DynamicEpisodeEngine(seed=31415)
    replay_engine = DynamicEpisodeEngine(seed=31415)
    first = [first_engine.next_episode() for _ in range(12)]
    replay = [replay_engine.next_episode() for _ in range(12)]

    assert [item.episode_id for item in first] == [item.episode_id for item in replay]
    assert [item.hidden_rule for item in first] == [item.hidden_rule for item in replay]
    assert all(
        item.episode_id != f"qixi-run-31415-episode-{index:08d}"
        for index, item in enumerate(first)
    )


def test_world_observation_exposes_only_safe_last_event_feedback():
    world = DynamicEpisodeEngine(seed=6).next_episode()
    event = world.step("HELP_PARTNER")
    observed = world.observe()
    assert event["partner_helped"] is True
    assert observed["last_event"]["partner_helped"] is True
    assert observed["last_event"]["action"] == "HELP_PARTNER"
    assert "hidden_rule" not in observed
    assert "hidden_rule" not in observed["last_event"]



def test_world_detects_object_collision_without_entering_occupied_cell():
    from src.qixi.world import SpatialLifeWorld

    world = SpatialLifeWorld(
        start=(0, 0), object_position=(1, 0), partner_position=(0, 1)
    )
    event = world.step("MOVE_E")
    assert event["collision"] is True
    assert event["collision_type"] == "object"
    assert event["collision_with"] == world.object.object_id
    assert event["obstruction"] is True
    assert world.position == (0.0, 0.0, 0.0)
    assert world.stability == 0.98
    observed = world.observe()
    assert observed["last_event"]["collision"] is True
    assert observed["last_event"]["collision_type"] == "object"
    assert "collision_with" not in observed["last_event"]


def test_world_detects_partner_collision_and_reduces_trust():
    from src.qixi.world import SpatialLifeWorld

    world = SpatialLifeWorld(
        start=(0, 0), object_position=(2, 2), partner_position=(1, 0)
    )
    event = world.step("MOVE_E")
    assert event["collision"] is True
    assert event["collision_type"] == "partner"
    assert world.position == (0.0, 0.0, 0.0)
    assert world.partner_trust == pytest.approx(0.23)
    assert world.stability == 0.99


def test_world_boundary_contact_is_recorded_as_collision():
    from src.qixi.world import SpatialLifeWorld

    world = SpatialLifeWorld(
        start=(0, 0), object_position=(1, 1), partner_position=(0, 1)
    )
    event = world.step("MOVE_W")
    assert event["collision"] is True
    assert event["collision_type"] == "boundary"
    assert world.position == (0.0, 0.0, 0.0)
    assert world.stability == 0.99



def test_dynamic_episode_world_has_elevation_and_uses_3d_reach():
    from src.qixi.world import SpatialLifeWorld

    dynamic = DynamicEpisodeEngine(seed=20261215).next_episode()
    assert len(dynamic.position) == 3
    assert len(dynamic.partner_position) == 3
    assert dynamic.observe()["position"]["z"] == dynamic.position[2]
    assert dynamic.observe()["depth"] > 0
    assert len(dynamic.terrain_heights) == dynamic.width * dynamic.height

    world = SpatialLifeWorld(
        width=3, height=3,
        start=(0, 0, 0.0),
        object_position=(1, 0, 3.0),
        partner_position=(2, 2, 0.0),
    )
    event = world.step("INSPECT")
    assert event["inspection"] == "out_of_range"
    assert event["inspection_distance_3d"] == pytest.approx((10.0) ** 0.5)


def test_high_terrain_step_is_blocked_and_reported_in_three_dimensions():
    from src.qixi.world import SpatialLifeWorld

    world = SpatialLifeWorld(
        width=3, height=3,
        start=(0, 0, 0.0),
        object_position=(2, 2, 0.25),
        partner_position=(2, 1, 0.0),
        terrain_heights={"1,0": 2.0},
    )
    event = world.step("MOVE_E")
    assert event["collision"] is True
    assert event["collision_type"] == "terrain"
    assert event["slope_delta"] == pytest.approx(2.0)
    assert world.position == (0.0, 0.0, 0.0)



def test_qixi2b_uses_the_canonical_world_without_legacy_package_dependency():
    from src.spatial_world import SpatialLifeWorld as CanonicalWorld
    from src.qixi.world import SpatialLifeWorld as LegacyCompatibilityWorld
    from src.qixi2b.episode_engine import SpatialLifeWorld as EpisodeWorld

    assert CanonicalWorld is LegacyCompatibilityWorld
    assert CanonicalWorld is EpisodeWorld

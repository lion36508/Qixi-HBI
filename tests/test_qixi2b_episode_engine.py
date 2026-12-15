"""Reproducible dynamic hidden-rule world episode tests."""
from __future__ import annotations

from src.qixi2b.episode_engine import DynamicEpisodeEngine


def test_episode_engine_changes_hidden_facts_and_keeps_them_out_of_observation():
    engine = DynamicEpisodeEngine(seed=123)
    first = engine.next_episode()
    second = engine.next_episode()

    assert first.episode_id != second.episode_id
    assert first.episode_index == 0 and second.episode_index == 1
    assert first.object.object_id != second.object.object_id
    assert first.hidden_rule != second.hidden_rule
    assert first.goal != second.goal
    first.position = (first.object.x, first.object.y)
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
    engine = DynamicEpisodeEngine(seed=1)
    previous = engine.next_episode()
    engine.resume_after(previous)
    next_world = engine.next_episode()
    assert next_world.episode_index == previous.episode_index + 1

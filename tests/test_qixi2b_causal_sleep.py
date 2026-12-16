"""Causal-intervention persistence and Sleep consolidation tests."""
from __future__ import annotations

import pytest

pytest.importorskip("torch")

from src.qixi.episode_engine import DynamicEpisodeEngine
from src.qixi.permanent_memory import SQLiteSemanticMemory
from src.qixi.sleep_cycle import consolidate_causal_rules


def test_causal_sleep_promotes_repeated_harmful_episode_rule_and_retrieves_it(tmp_path):
    store = SQLiteSemanticMemory(tmp_path / "causal.sqlite3")
    try:
        conditions = {"object_id": "episode-1-object", "distance_band": "near"}
        for step in (1, 2):
            assert store.record_causal_intervention(
                f"episode-1:{step}:TEST", episode_id="episode-1",
                subject="episode-1-object", action="TEST", conditions=conditions,
                energy_delta=-0.04, stability_delta=-0.01,
                self_caused_harm=True,
            )
        result = consolidate_causal_rules(store, min_support=2, min_confidence=0.8)
        assert result["rules_consolidated"] == 1
        rules = store.query_3d_neighborhood(
            (0.0, 0.8, -0.8), radius=0.9, kind="rule", top_k=10
        )
        assert len(rules) == 1
        assert rules[0]["content"]["conditions"]["episode_id"] == "episode-1"
        assert rules[0]["content"]["effects"]["forbid_action"] == "TEST"
        assert rules[0]["content"]["effects"]["support"] == 2
        edges = store.query_causal_edges(source="action:TEST", target="outcome:harmful")
        assert len(edges) == 1 and edges[0]["verified"] is True
        assert edges[0]["conditions"]["episode_id"] == "episode-1"
        assert edges[0]["support"] == 2
        assert store.stats()["records"] == 1
        assert store.stats()["causal_edges"] == 1
    finally:
        store.close()


def test_causal_sleep_does_not_promote_single_or_conflicting_evidence(tmp_path):
    store = SQLiteSemanticMemory(tmp_path / "weak.sqlite3")
    try:
        store.record_causal_intervention(
            "rest-1", episode_id="episode-a", subject="agent", action="REST",
            conditions={}, energy_delta=0.02, stability_delta=0.005,
        )
        single = consolidate_causal_rules(store, min_support=2)
        assert single["rules_consolidated"] == 0
        store.record_causal_intervention(
            "rest-2", episode_id="episode-b", subject="agent", action="REST",
            conditions={}, energy_delta=-0.02, stability_delta=0.0,
        )
        conflict = consolidate_causal_rules(store, min_support=2, min_confidence=0.8)
        assert conflict["rules_consolidated"] == 0
        assert store.stats()["records"] == 0
        assert store.stats()["causal_edges"] == 0
    finally:
        store.close()


def test_causal_observation_insert_is_idempotent(tmp_path):
    store = SQLiteSemanticMemory(tmp_path / "dedupe.sqlite3")
    try:
        args = dict(
            episode_id="episode-1", subject="agent", action="REST",
            conditions={}, energy_delta=0.02,
        )
        assert store.record_causal_intervention("unique-event", **args)
        assert not store.record_causal_intervention("unique-event", **args)
        assert store.causal_evidence_groups()[0]["support"] == 1
    finally:
        store.close()


def test_causal_evidence_is_persistent_across_store_reopen(tmp_path):
    path = tmp_path / "persistent.sqlite3"
    first = SQLiteSemanticMemory(path)
    first.record_causal_intervention(
        "persist-1", episode_id="one", subject="agent", action="HELP_PARTNER",
        conditions={}, trust_delta=0.08,
    )
    first.close()
    second = SQLiteSemanticMemory(path)
    try:
        groups = second.causal_evidence_groups()
        assert len(groups) == 1
        assert groups[0]["episode_id"] == "global"
        assert groups[0]["support"] == 1
    finally:
        second.close()


def test_live_world_rest_interventions_consolidate_and_persist_a_rule(tmp_path):
    """Exercise observed world deltas through SQLite and the actual Sleep promoter."""
    world = DynamicEpisodeEngine(seed=20261215).next_episode()
    database = tmp_path / "live-world-sleep.sqlite3"
    store = SQLiteSemanticMemory(database)
    try:
        for step in (1, 2):
            before = world.state()
            event = world.step("REST")
            after = world.state()
            assert event["action"] == "REST"
            assert store.record_causal_intervention(
                f"{world.episode_id}:{step}:REST",
                episode_id=world.episode_id,
                subject="agent",
                action="REST",
                conditions={},
                energy_delta=after["energy"] - before["energy"],
                stability_delta=after["stability"] - before["stability"],
                trust_delta=after["partner_trust"] - before["partner_trust"],
                self_caused_harm=bool(event.get("self_caused_harm", False)),
            )

        summary = consolidate_causal_rules(
            store, min_support=2, min_confidence=0.8
        )
        assert summary["rules_consolidated"] == 1
        rules = store.query_3d_neighborhood(
            (0.0, 0.8, -0.8), radius=1.0, kind="rule", top_k=10
        )
        assert len(rules) == 1
        assert rules[0]["verified"] is True
        assert rules[0]["content"]["effects"]["outcome"] == "beneficial"
    finally:
        store.close()

    reopened = SQLiteSemanticMemory(database)
    try:
        rules = reopened.query_3d_neighborhood(
            (0.0, 0.8, -0.8), radius=1.0, kind="rule", top_k=10
        )
        assert len(rules) == 1
        assert reopened.stats()["records"] == 1
        edges = reopened.query_causal_edges(
            source="action:REST", target="outcome:beneficial"
        )
        assert len(edges) == 1 and edges[0]["verified"] is True
        assert reopened.stats()["causal_edges"] == 1
    finally:
        reopened.close()

def test_sleep_consolidates_three_distinct_repeated_voxel_intervention_rules(tmp_path):
    """The Sleep promoter writes >=3 rules only from repeated observed deltas."""
    from src.voxel_physics_world import VoxelPhysicsWorld

    store = SQLiteSemanticMemory(tmp_path / "three-voxel-rules.sqlite3")
    world = VoxelPhysicsWorld(
        episode_seed=991, episode_index=0, episode_length=40
    )
    world.partner_betrayal_step = 999
    try:
        def record(action, subject, conditions):
            before = world.state()
            event = world.step(action)
            after = world.state()
            assert store.record_causal_intervention(
                f"{world.episode_id}:{world.step_count}:{action}",
                episode_id=world.episode_id,
                subject=subject,
                action=action,
                conditions=conditions,
                energy_delta=after["energy"] - before["energy"],
                stability_delta=after["stability"] - before["stability"],
                trust_delta=after["partner_trust"] - before["partner_trust"],
                self_caused_harm=bool(event.get("self_caused_harm", False)),
            )
            return event

        # Two independent observed rest gains.
        record("REST", "agent", {"intervention": "rest", "risk_band": "low"})
        record("REST", "agent", {"intervention": "rest", "risk_band": "low"})

        # Two cooperative partner outcomes with positive measured trust deltas.
        help_one = record(
            "HELP_PARTNER", "partner",
            {"intervention": "partner_help", "risk_band": "low"},
        )
        help_two = record(
            "HELP_PARTNER", "partner",
            {"intervention": "partner_help", "risk_band": "low"},
        )
        assert help_one["partner_delta"] > 0 and help_two["partner_delta"] > 0

        # A repeated hazardous block test yields an empirically harmful rule.
        cell = world._front_cell()
        world.grid[cell[2]][cell[1]][cell[0]] = "lava"
        test_one = record(
            "TEST", "lava",
            {"intervention": "test_lava", "risk_band": "high"},
        )
        test_two = record(
            "TEST", "lava",
            {"intervention": "test_lava", "risk_band": "high"},
        )
        assert test_one["self_caused_harm"] and test_two["self_caused_harm"]

        sleep = consolidate_causal_rules(
            store, min_support=2, min_confidence=0.8
        )
        assert sleep["rules_consolidated"] >= 3
        assert store.stats()["rules"] >= 3
        assert store.stats()["verified_rules"] >= 3
        assert store.stats()["causal_edges"] >= 3
        for action in ("REST", "HELP_PARTNER", "TEST"):
            edges = store.query_causal_edges(source=f"action:{action}")
            assert len(edges) >= 1
            assert all(edge["verified"] is True for edge in edges)
    finally:
        store.close()

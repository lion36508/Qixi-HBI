"""Bounded NetworkX mirror behavior for SQLite semantic memory."""
from __future__ import annotations

import sqlite3

import pytest

pytest.importorskip("torch")

from src.qixi2b.permanent_memory import SQLiteSemanticMemory


def test_sqlite_remains_lossless_when_networkx_mirror_is_bounded(tmp_path):
    store = SQLiteSemanticMemory(tmp_path / "bounded.sqlite3", graph_capacity=2)
    try:
        for i in range(5):
            store.put_fact(
                f"event-{i}", {"event": i}, confidence=0.6,
                mx=0.0, my=0.0, mz=0.0
            )
        assert store.stats()["records"] == 5
        if store.graph is not None:
            assert store.stats()["graph_nodes"] == 2
        all_records = store.query_3d_neighborhood((0.0, 0.0, 0.0), radius=0.1, top_k=10)
        assert len(all_records) == 5
        assert {item["subject"] for item in all_records} == {
            f"event-{i}" for i in range(5)
        }
    finally:
        store.close()


def test_external_3d_memory_roundtrip_integrity_and_certainty(tmp_path):
    store = SQLiteSemanticMemory(tmp_path / "facts.sqlite3")
    try:
        fact_id = store.put_fact(
            "red crystal", {"property": "hazardous"},
            confidence=0.9, mx=-0.8, my=0.8, mz=-0.7
        )
        store.put_rule(
            "avoid crystal", {"object": "red crystal"}, {"action": "do_not_touch"},
            confidence=0.95, mx=-0.9, my=0.9, mz=-0.7
        )
        hits = store.query_3d_neighborhood((-0.85, 0.85, -0.7), radius=0.3)
        assert len(hits) == 2
        assert all(item["verified"] for item in hits)
        assert store.promote_certainty(fact_id, amount=0.05) is True
        promoted = store.query_3d_neighborhood((-0.8, 0.85, -0.7), radius=0.3)
        matching_fact = next(item for item in promoted if item["kind"] == "fact")
        assert matching_fact["my"] > 0.8
        assert matching_fact["verified"] is True
        assert store.stats()["records"] == 2
        if store.graph is not None:
            assert len(store.graph) == 2
    finally:
        store.close()



def test_merge_worker_databases_is_verified_deduplicated_and_repeatable(tmp_path):
    worker0_path = tmp_path / "semantic_memory_rank_00.sqlite3"
    worker1_path = tmp_path / "semantic_memory_rank_01.sqlite3"
    merged_path = tmp_path / "semantic_memory_merged.sqlite3"
    worker0 = SQLiteSemanticMemory(worker0_path)
    worker1 = SQLiteSemanticMemory(worker1_path)
    merged = SQLiteSemanticMemory(merged_path, graph_capacity=2)
    try:
        worker0.put_fact(
            "shared", {"value": 7}, confidence=0.9, mx=0.1, my=0.8, mz=-0.2
        )
        worker1.put_fact(
            "shared", {"value": 7}, confidence=0.9, mx=0.1, my=0.8, mz=-0.2
        )
        worker1.put_rule(
            "route", {"blocked": False}, {"action": "MOVE_E"},
            confidence=0.8, mx=0.2, my=0.6, mz=-0.2
        )
        worker1.put_causal_edge(
            "action:TEST", "outcome:harmful",
            conditions={"scope": "episode", "episode_id": "worker-1"},
            confidence=0.9, support=3,
        )

        first = merged.merge_from(worker0_path)
        second = merged.merge_from(worker1_path)
        repeated = merged.merge_from(worker1_path)

        assert first == {
            "source_records": 1, "inserted": 1, "duplicates": 0,
            "source_edges": 0, "inserted_edges": 0, "duplicate_edges": 0,
        }
        assert second == {
            "source_records": 2, "inserted": 1, "duplicates": 1,
            "source_edges": 1, "inserted_edges": 1, "duplicate_edges": 0,
        }
        assert repeated == {
            "source_records": 2, "inserted": 0, "duplicates": 2,
            "source_edges": 1, "inserted_edges": 0, "duplicate_edges": 1,
        }
        records = merged.query_3d_neighborhood(
            (0.0, 0.0, 0.0), radius=1.0, top_k=10
        )
        assert len(records) == 2
        assert all(record["verified"] for record in records)
        assert {record["subject"] for record in records} == {"shared", "route"}
        causal_edges = merged.query_causal_edges()
        assert len(causal_edges) == 1 and causal_edges[0]["verified"] is True
        assert causal_edges[0]["source"] == "action:TEST"
        assert merged.stats()["causal_edges"] == 1
        if merged.graph is not None:
            assert merged.stats()["graph_nodes"] <= 2
    finally:
        worker0.close()
        worker1.close()
        merged.close()


def test_merge_corrupt_source_rolls_back_all_rows(tmp_path):
    source_path = tmp_path / "worker.sqlite3"
    destination_path = tmp_path / "merged.sqlite3"
    source = SQLiteSemanticMemory(source_path)
    destination = SQLiteSemanticMemory(destination_path)
    try:
        source.put_fact("valid-first", {"value": 1})
        source.put_fact("tampered-second", {"value": 2})
        destination.put_fact("existing", {"keep": True})

        raw = sqlite3.connect(source_path)
        try:
            raw.execute(
                "UPDATE semantic_records SET content_json=? WHERE subject=?",
                ('{"value":999}', "tampered-second"),
            )
            raw.commit()
        finally:
            raw.close()

        with pytest.raises(ValueError, match="integrity check failed"):
            destination.merge_from(source_path)

        records = destination.query_3d_neighborhood(
            (0.0, 0.0, 0.0), radius=1.0, top_k=10
        )
        assert [record["subject"] for record in records] == ["existing"]
    finally:
        source.close()
        destination.close()


def test_merge_rejects_destination_as_its_own_source(tmp_path):
    database = tmp_path / "same.sqlite3"
    store = SQLiteSemanticMemory(database)
    try:
        store.put_fact("one", {"value": 1})
        with pytest.raises(ValueError, match="must differ"):
            store.merge_from(database)
    finally:
        store.close()



def test_fts_search_indexes_existing_and_new_semantic_records(tmp_path):
    path = tmp_path / "fts-semantic.sqlite3"
    first = SQLiteSemanticMemory(path)
    try:
        fact_id = first.put_fact(
            "rest_energy",
            {"action": "REST", "outcome": "rest energy increased by 0.02"},
            confidence=0.95,
        )
        matches = first.search_text("REST energy increased", top_k=5)
        assert any(item["id"] == fact_id and item["verified"] for item in matches)
    finally:
        first.close()

    reopened = SQLiteSemanticMemory(path)
    try:
        matches = reopened.search_text("REST energy increased", top_k=5)
        assert any(item["id"] == fact_id and item["verified"] for item in matches)
    finally:
        reopened.close()

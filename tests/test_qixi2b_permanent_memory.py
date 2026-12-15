"""Bounded NetworkX mirror behavior for SQLite semantic memory."""
from __future__ import annotations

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

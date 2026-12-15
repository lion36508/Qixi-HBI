"""SQLite semantic-memory and neural bridge integration tests."""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from src.qixi2b.permanent_memory import SQLiteSemanticMemory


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

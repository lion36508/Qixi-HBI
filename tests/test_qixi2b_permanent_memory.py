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

"""Tests for the bounded asynchronous SQLite experience writer."""
from __future__ import annotations

import pytest

from src.qixi.async_memory_writer import AsyncSQLiteExperienceWriter
from src.qixi.permanent_memory import SQLiteSemanticMemory


def test_async_writer_commits_facts_and_interventions_before_flush_returns(tmp_path):
    database = tmp_path / "async-memory.sqlite3"
    writer = AsyncSQLiteExperienceWriter(database, max_queue=4)
    try:
        writer.put_fact(
            "async-world-fact",
            {"action": "REST", "observed_energy_delta": 0.02},
            confidence=0.9,
            mx=0.1, my=0.8, mz=-0.5,
        )
        writer.record_causal_intervention(
            "async-world:1:REST",
            episode_id="async-world",
            subject="agent",
            action="REST",
            conditions={"risk_band": "low"},
            energy_delta=0.02,
            stability_delta=0.005,
            trust_delta=0.0,
            self_caused_harm=False,
        )
        writer.flush()

        store = SQLiteSemanticMemory(database)
        try:
            facts = store.query_3d_neighborhood(
                (0.1, 0.8, -0.5), radius=0.1, kind="fact"
            )
            assert len(facts) == 1
            groups = store.causal_evidence_groups()
            assert len(groups) == 1
            assert groups[0]["action"] == "REST"
            assert groups[0]["support"] == 1
        finally:
            store.close()
    finally:
        writer.close()


def test_async_writer_propagates_worker_validation_errors_and_still_closes(tmp_path):
    writer = AsyncSQLiteExperienceWriter(tmp_path / "async-error.sqlite3")
    writer.record_causal_intervention(
        "bad:1:BOGUS",
        episode_id="bad",
        subject="agent",
        action="BOGUS",
        conditions={},
    )
    with pytest.raises(RuntimeError, match="writer failed"):
        writer.flush()
    with pytest.raises(RuntimeError, match="writer failed"):
        writer.close()

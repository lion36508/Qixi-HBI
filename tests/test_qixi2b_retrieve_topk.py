"""3D neighbourhood retrieve must do bounded work per query.

Measured on the old code (20,000 fact rows in the vault, the runtime's
own retrieve shape -- centre z=-0.8, radius 1.25, top_k=6): one query
took ~494 ms and ran 20,000 JSON parses plus 20,000 SHA-256 digest
verifications to return 6 records, because ``query_3d_neighborhood``
materialised, parsed and digest-checked every row inside the sphere
before sorting and truncating to ``top_k``. The runtime issues two
such queries (rules radius 1.5/top_k 12, facts radius 1.25/top_k 6) on
every inference step, and the external fact vault is designed to grow
without bound, so per-step retrieve cost grew linearly with vault size
(~1 s/step at 20k rows) for a fixed-size result.

The query now ranks by squared distance in SQLite (C-side scan/sort of
the bounding box, no content column in the sorter), exact-filters with
``math.dist`` in Python, stops after ``top_k`` accepted rows, and only
then fetches/parses/digest-verifies the returned records' content.
Ranking semantics are unchanged: nearest first, confidence breaks
distance ties, id breaks remaining ties deterministically, the exact
spherical radius filter and the ``verified`` flag are computed exactly
as before for every returned record.
"""
from __future__ import annotations

import math
import sqlite3

import pytest

pytest.importorskip("torch")

from src.qixi.permanent_memory import SQLiteSemanticMemory


def _fill(store, count, *, kind="fact"):
    """Insert ``count`` records all inside radius 1.25 of (0.6, 0, -0.8)."""
    for i in range(count):
        store.put(
            kind, f"record-{i}", {"value": i},
            confidence=0.9,
            mx=((i % 100) - 50) / 100.0,
            my=(((i // 100) % 50) - 25) / 50.0,
            mz=-0.8 + ((i % 10) - 5) / 50.0,
        )


def test_retrieve_digest_work_is_bounded_by_top_k(tmp_path, monkeypatch):
    store = SQLiteSemanticMemory(tmp_path / "vault.sqlite3")
    try:
        _fill(store, 400)
        digest_calls = []
        original_digest = SQLiteSemanticMemory._digest

        def counting_digest(cls, payload):
            digest_calls.append(payload["subject"])
            return original_digest(payload)

        monkeypatch.setattr(
            SQLiteSemanticMemory, "_digest", classmethod(counting_digest))
        hits = store.query_3d_neighborhood(
            (0.6, 0.0, -0.8), radius=1.25, top_k=6, kind="fact")
        assert len(hits) == 6
        assert all(hit["verified"] for hit in hits)
        # Old code digest-verified all 400 in-sphere rows here.
        assert len(digest_calls) == 6
    finally:
        store.close()


def test_retrieve_ignores_corrupt_content_beyond_top_k(tmp_path):
    path = tmp_path / "vault.sqlite3"
    store = SQLiteSemanticMemory(path)
    try:
        store.put_fact("nearest", {"value": 1}, confidence=0.9,
                       mx=0.6, my=0.0, mz=-0.8)
        store.put_fact("farther", {"value": 2}, confidence=0.9,
                       mx=0.0, my=0.0, mz=-0.8)
        raw = sqlite3.connect(path)
        try:
            raw.execute(
                "UPDATE semantic_records SET content_json=? WHERE subject=?",
                ("{not json", "farther"),
            )
            raw.commit()
        finally:
            raw.close()
        # Old code parsed every in-sphere row before truncating, so the
        # corrupt far record broke a top_k=1 retrieve it was not part of.
        hits = store.query_3d_neighborhood(
            (0.6, 0.0, -0.8), radius=1.25, top_k=1, kind="fact")
        assert [hit["subject"] for hit in hits] == ["nearest"]
        assert hits[0]["verified"] is True
        # A corrupt record inside the returned set still surfaces loudly,
        # exactly as before -- it is never silently dropped or trusted.
        with pytest.raises(ValueError):
            store.query_3d_neighborhood(
                (0.6, 0.0, -0.8), radius=1.25, top_k=2, kind="fact")
    finally:
        store.close()


def test_retrieve_ranking_matches_brute_force_reference(tmp_path):
    store = SQLiteSemanticMemory(tmp_path / "vault.sqlite3")
    try:
        placed = []
        for i in range(60):
            mx = ((i * 37) % 180 - 90) / 100.0
            my = ((i * 53) % 180 - 90) / 100.0
            mz = ((i * 29) % 180 - 90) / 100.0
            confidence = 0.5 + (i % 7) / 20.0
            kind = "rule" if i % 5 == 0 else "fact"
            record_id = store.put(
                kind, f"r{i}", {"value": i}, confidence=confidence,
                mx=mx, my=my, mz=mz)
            placed.append((record_id, kind, confidence, mx, my, mz))
        center = (0.1, -0.2, 0.3)
        radius, top_k = 0.9, 9
        expected = sorted(
            (p for p in placed
             if p[1] == "fact"
             and math.dist(center, p[3:]) <= radius),
            key=lambda p: (math.dist(center, p[3:]), -p[2]),
        )[:top_k]
        hits = store.query_3d_neighborhood(
            center, radius=radius, top_k=top_k, kind="fact")
        assert [hit["id"] for hit in hits] == [p[0] for p in expected]
        for hit, p in zip(hits, expected):
            assert hit["distance"] == math.dist(center, p[3:])
            assert hit["confidence"] == p[2]
            assert hit["coordinates"] == [p[3], p[4], p[5]]
            assert hit["content"] == {"value": int(hit["subject"][1:])}
            assert hit["verified"] is True
    finally:
        store.close()


def test_retrieve_ties_boundary_and_unverified_flag(tmp_path):
    path = tmp_path / "vault.sqlite3"
    store = SQLiteSemanticMemory(path)
    try:
        # Equal distance: higher confidence first; equal both: lower id.
        low = store.put_fact("low-conf", {"v": 1}, confidence=0.6,
                             mx=0.5, my=0.0, mz=0.0)
        high = store.put_fact("high-conf", {"v": 2}, confidence=0.9,
                              mx=-0.5, my=0.0, mz=0.0)
        twin_a = store.put_fact("twin-a", {"v": 3}, confidence=0.7,
                                mx=0.0, my=0.5, mz=0.0)
        twin_b = store.put_fact("twin-b", {"v": 4}, confidence=0.7,
                                mx=0.0, my=-0.5, mz=0.0)
        # Exactly on the sphere: included. Just outside: excluded, even
        # though it sits inside the axis-aligned bounding box corner.
        edge = store.put_fact("edge", {"v": 5}, confidence=0.99,
                              mx=0.0, my=0.0, mz=0.5)
        store.put_fact("outside", {"v": 6}, confidence=0.99,
                       mx=0.4, my=0.4, mz=0.4)
        raw = sqlite3.connect(path)
        try:
            raw.execute(
                "UPDATE semantic_records SET content_json=? WHERE subject=?",
                ('{"v": 999}', "edge"),
            )
            raw.commit()
        finally:
            raw.close()
        hits = store.query_3d_neighborhood(
            (0.0, 0.0, 0.0), radius=0.5, top_k=10, kind="fact")
        assert [hit["id"] for hit in hits] == [edge, high, twin_a, twin_b, low]
        # Tampered content is reported unverified, never trusted silently.
        assert hits[0]["verified"] is False
        assert all(hit["verified"] for hit in hits[1:])
        # Radius zero matches only an exact-centre record; none here.
        assert store.query_3d_neighborhood(
            (0.0, 0.0, 0.0), radius=0.0, top_k=10) == []
        # top_k is clamped to at least one, as before.
        one = store.query_3d_neighborhood(
            (0.0, 0.0, 0.0), radius=0.5, top_k=0, kind="fact")
        assert [hit["id"] for hit in one] == [edge]
    finally:
        store.close()

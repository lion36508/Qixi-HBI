"""Grounded, non-generative responder with abstention (§8.5)."""
from __future__ import annotations

import sqlite3

from ..types import Answer
from .store import content_text


def _abstain(reason: str) -> Answer:
    return Answer("abstain", "", [], 0.0, reason)


class GroundedResponder:
    def __init__(self, store, min_conf: float = 0.6, min_overlap: float = 0.5):
        self.store, self.min_conf, self.min_overlap = store, min_conf, min_overlap

    def answer(self, query: str) -> Answer:
        if self.store is None:
            return _abstain("store unavailable")
        query = (query or "").strip()
        if not query:
            return _abstain("empty query")
        try:
            if self.store.newest_corrupt(query):
                return _abstain("newest record failed verification")
            rows = self.store.by_subject(query)
            if not rows:
                hits = [h for h in self.store.search(query) if h["kind"] == "fact" and h["match_score"] >= self.min_overlap]
                for h in hits:
                    newest = self.store.by_subject(h["subject"])
                    # A stale revision must not resurface through its old wording.
                    if newest and newest[0]["id"] == h["id"] and not self.store.newest_corrupt(h["subject"]):
                        rows = newest
                        break
        except (sqlite3.Error, AttributeError, OSError):
            return _abstain("store unavailable")
        if not rows:
            return _abstain("no verified match")
        best = rows[0]
        text = content_text(best["content"])
        if any(r["recency"] == best["recency"] and content_text(r["content"]) != text for r in rows[1:]):
            return _abstain("conflicting records")
        if best["confidence"] < self.min_conf:
            return _abstain("low confidence")
        return Answer("answer", text, [best["id"]], float(best["confidence"]))

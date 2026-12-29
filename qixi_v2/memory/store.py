"""v2 view over the v1 SQLite permanent memory (§1.2, §8.5)."""
from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path

import numpy as np
import torch

from src.qixi.actions import ACTION_NAMES, ACTION_TO_ID
from src.qixi.permanent_memory import SQLiteSemanticMemory
from src.qixi.runtime import _in_scope_rule, apply_verified_memory_shield, retrieve_verified_memory

SCHEMA = (Path(__file__).parent / "schema.sql").read_text()


def content_text(content) -> str:
    return content if isinstance(content, str) else json.dumps(content, ensure_ascii=False, sort_keys=True)


def connect(path) -> sqlite3.Connection:
    con = sqlite3.connect(str(path), check_same_thread=False, timeout=10)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA journal_mode=WAL")
    con.execute("PRAGMA synchronous=NORMAL")
    con.execute("PRAGMA foreign_keys=ON")
    con.executescript(SCHEMA)
    return con


def rule_forbids(record: dict, obs: dict) -> str | None:
    """Reuse the v1 rule-matching logic per record. Returns the forbidden action name."""
    try:
        name = str(record.get("content", {}).get("effects", {}).get("forbid_action", "")).upper()
        if name not in ACTION_TO_ID or not _in_scope_rule(record, obs):
            return None
        # Uniform mass; the matched-rule count says whether this rule applies.
        _, n = apply_verified_memory_shield(torch.ones(1, len(ACTION_NAMES)), [record], obs)
        return name if n else None
    except (AttributeError, TypeError, ValueError):
        return None


class V2MemoryStore:
    def __init__(self, path, encoder_version: str = "mem-key-v1"):
        self.path = str(path)
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self.db = SQLiteSemanticMemory(self.path)
        self.con = connect(self.path)
        self.encoder_version = encoder_version
        self._local_rev = 0

    def close(self):
        self.con.close()
        self.db.close()

    def version(self):
        return (self.con.execute("PRAGMA data_version").fetchone()[0], self._local_rev)

    # -- reading ---------------------------------------------------------------
    def _decode(self, row) -> dict | None:
        try:
            content = json.loads(row["content_json"])
            payload = self.db._payload(row["kind"], row["subject"], content, row["confidence"],
                                       row["mx"], row["my"], row["mz"])
            ok = self.db._digest(payload) == row["digest"]
        except (ValueError, TypeError):
            return None
        if not ok:
            return None
        rec = {"created_at": row["created_at"], **payload, "id": int(row["id"]), "verified": True, "distance": 0.0}
        rev = self.con.execute("SELECT revised_at FROM v2_record_revisions WHERE record_id=?", (rec["id"],)).fetchone()
        rec["recency"] = max(row["created_at"], rev[0]) if rev else row["created_at"]
        return rec

    def get(self, rid: int) -> dict | None:
        row = self.con.execute("SELECT * FROM semantic_records WHERE id=?", (rid,)).fetchone()
        return None if row is None else self._decode(row)

    def by_subject(self, subject: str, kind: str | None = "fact") -> list[dict]:
        q, args = "SELECT * FROM semantic_records WHERE subject=?", [subject]
        if kind:
            q += " AND kind=?"; args.append(kind)
        rows = [r for r in map(self._decode, self.con.execute(q, args).fetchall()) if r]
        return sorted(rows, key=lambda r: (r["recency"], r["id"]), reverse=True)

    def newest_corrupt(self, subject: str, kind: str = "fact") -> bool:
        row = self.con.execute(
            "SELECT r.* FROM semantic_records r LEFT JOIN v2_record_revisions v ON v.record_id=r.id "
            "WHERE r.subject=? AND r.kind=? ORDER BY MAX(r.created_at, COALESCE(v.revised_at,0)) DESC, r.id DESC LIMIT 1",
            (subject, kind)).fetchone()
        return row is not None and self._decode(row) is None

    def search(self, query: str, k: int = 10) -> list[dict]:
        try:
            hits = self.db.search_text(query, top_k=k)
        except (ValueError, TypeError, sqlite3.Error):
            return []
        out = []
        for h in hits:
            rec = self.get(h["id"]) if h.get("verified") else None
            if rec:
                out.append({**rec, "match_score": h["match_score"]})
        return out

    def recent(self, kind: str, limit: int = 256) -> list[dict]:
        rows = self.con.execute("SELECT * FROM semantic_records WHERE kind=? ORDER BY id DESC LIMIT ?", (kind, limit))
        return [r for r in map(self._decode, rows.fetchall()) if r]

    def rules(self, obs: dict, limit: int = 4096) -> list[dict]:
        out = []
        for r in self.recent("rule", limit):
            try:
                if _in_scope_rule(r, obs):
                    out.append(r)
            except (TypeError, ValueError):
                pass
        return out

    def retrieve(self, obs: dict, n_rules: int = 12, n_facts: int = 12) -> list[dict]:
        try:
            seed = retrieve_verified_memory(self.db, obs)
        except (ValueError, TypeError, sqlite3.Error):
            seed = []
        out, seen = [], set()

        def add(rec):
            key = (rec["kind"], rec["subject"])
            if key in seen:
                return False
            seen.add(key); out.append(rec); return True

        full = [{**g, "distance": r["distance"]} for r in seed if (g := self.get(r["id"]))]
        rules = [r for r in full if r["kind"] == "rule"]
        facts = [r for r in full if r["kind"] == "fact"]
        for r in rules:
            if len(out) < n_rules:
                add(r)
        if len(out) < n_rules:
            for r in self.rules(obs, 256):
                if len(out) >= n_rules:
                    break
                add(r)
        lim = len(out) + n_facts
        more = facts + (self.recent("fact", 64) if len(facts) < n_facts else [])
        for r in more:
            if len(out) >= lim:
                break
            if (r["kind"], r["subject"]) not in seen and not self.newest_corrupt(r["subject"]):
                add({**self.by_subject(r["subject"])[0], "distance": r["distance"]})
        return out

    # -- writing ---------------------------------------------------------------
    def put(self, kind, subject, content, key=None, **kw) -> int:
        rid = self.db.put(kind, subject, content, **kw)
        last = self.con.execute(
            "SELECT MAX(MAX(r.created_at, COALESCE(v.revised_at, 0))) FROM semantic_records r "
            "LEFT JOIN v2_record_revisions v ON v.record_id=r.id WHERE r.subject=? AND r.id<>?", (subject, rid)).fetchone()[0]
        with self.con:
            if last is not None:
                self.con.execute("INSERT OR REPLACE INTO v2_record_revisions VALUES (?,?)",
                                 (rid, max(time.time(), last + 1e-3)))
            if key is not None:
                blob = torch.as_tensor(key).detach().float().cpu().numpy().astype("<f2").tobytes()
                self.con.execute("INSERT OR REPLACE INTO v2_memory_keys VALUES (?,?,?)", (rid, blob, self.encoder_version))
        self._local_rev += 1
        return rid

    def put_fact(self, subject, content, **kw):
        return self.put("fact", subject, content, **kw)

    def put_rule(self, subject, conditions, effects, **kw):
        return self.put("rule", subject, {"conditions": conditions, "effects": effects}, **kw)

    def delete(self, rid: int):
        with self.con:
            self.con.execute("DELETE FROM semantic_records WHERE id=?", (rid,))
        self._local_rev += 1

    def by_key(self, key, k=8, scan=8192) -> list[dict]:
        rows = self.con.execute("SELECT record_id, key FROM v2_memory_keys WHERE encoder_version=? "
                                "ORDER BY record_id DESC LIMIT ?", (self.encoder_version, scan)).fetchall()
        if not rows:
            return []
        M = np.stack([np.frombuffer(r["key"], dtype="<f2") for r in rows]).astype(np.float32)
        sims = M @ torch.as_tensor(key).detach().float().cpu().numpy().reshape(-1)
        out = []
        for i in np.argsort(-sims)[:k * 2]:
            rec = self.get(rows[int(i)]["record_id"])
            if rec:
                out.append({**rec, "relevance": float(sims[i])})
            if len(out) == k:
                break
        return out

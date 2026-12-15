"""Lossless external SQLite semantic store with 3D coordinates and SHA-256 checks."""
from __future__ import annotations

import hashlib
import json
import math
import sqlite3
import time
from pathlib import Path
from typing import Any


class SQLiteSemanticMemory:
    """External facts/rules store; this data is not part of neural parameters."""

    def __init__(self, database: str | Path, *, graph_capacity: int = 4096) -> None:
        self.database = str(database)
        self.graph_capacity = max(0, int(graph_capacity))
        self.connection = sqlite3.connect(self.database)
        self.connection.row_factory = sqlite3.Row
        self.connection.execute("PRAGMA journal_mode=WAL")
        self.connection.execute("PRAGMA synchronous=NORMAL")
        self.connection.executescript("""
        CREATE TABLE IF NOT EXISTS semantic_records (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            kind TEXT NOT NULL,
            subject TEXT NOT NULL,
            content_json TEXT NOT NULL,
            confidence REAL NOT NULL,
            mx REAL NOT NULL,
            my REAL NOT NULL,
            mz REAL NOT NULL,
            digest TEXT NOT NULL,
            created_at REAL NOT NULL
        );
        CREATE INDEX IF NOT EXISTS semantic_records_xyz
          ON semantic_records(mx, my, mz);
        CREATE INDEX IF NOT EXISTS semantic_records_kind_subject
          ON semantic_records(kind, subject);
        CREATE INDEX IF NOT EXISTS semantic_records_digest
          ON semantic_records(digest);
        """)
        self.connection.commit()
        try:
            import networkx as nx
            self.graph = nx.MultiDiGraph() if self.graph_capacity > 0 else None
        except ImportError:
            self.graph = None
        self._rebuild_graph()

    @staticmethod
    def _clamp(value: float) -> float:
        result = float(value)
        if not math.isfinite(result):
            raise ValueError("semantic coordinates and confidence must be finite")
        return max(-1.0, min(1.0, result))

    @staticmethod
    def _canonical(payload: dict[str, Any]) -> str:
        return json.dumps(payload, ensure_ascii=False, sort_keys=True,
                          separators=(",", ":"), allow_nan=False)

    @classmethod
    def _digest(cls, payload: dict[str, Any]) -> str:
        return hashlib.sha256(cls._canonical(payload).encode("utf-8")).hexdigest()

    def _payload(self, kind: str, subject: str, content: Any, confidence: float,
                 mx: float, my: float, mz: float) -> dict[str, Any]:
        return {
            "kind": str(kind), "subject": str(subject), "content": content,
            "confidence": float(confidence), "mx": float(mx),
            "my": float(my), "mz": float(mz),
        }

    def put(self, kind: str, subject: str, content: Any, *,
            confidence: float = 1.0, mx: float = 0.0,
            my: float | None = None, mz: float = 0.0) -> int:
        score = max(0.0, min(1.0, float(confidence)))
        stake, domain = self._clamp(mx), self._clamp(mz)
        certainty = self._clamp(2.0 * score - 1.0 if my is None else my)
        payload = self._payload(kind, subject, content, score, stake, certainty, domain)
        digest = self._digest(payload)
        cursor = self.connection.execute(
            """INSERT INTO semantic_records
               (kind,subject,content_json,confidence,mx,my,mz,digest,created_at)
               VALUES(?,?,?,?,?,?,?,?,?)""",
            (str(kind), str(subject), self._canonical(content), score,
             stake, certainty, domain, digest, time.time())
        )
        self.connection.commit()
        record_id = int(cursor.lastrowid)
        self._graph_add(record_id, payload)
        return record_id

    def put_fact(self, subject: str, content: Any, **kwargs: Any) -> int:
        return self.put("fact", subject, content, **kwargs)

    def put_rule(self, subject: str, conditions: dict[str, Any],
                 effects: dict[str, Any], **kwargs: Any) -> int:
        return self.put("rule", subject,
                        {"conditions": conditions, "effects": effects}, **kwargs)

    def merge_from(self, source_database: str | Path) -> dict[str, int]:
        """Merge one worker database atomically, verifying and deduplicating records.

        The source is opened read-only. Exact semantic payloads are deduplicated
        by their SHA-256 digest, making repeated imports safe. A corrupt source
        row aborts the entire import from that database.
        """
        source_path = Path(source_database).expanduser()
        if not source_path.is_file():
            raise FileNotFoundError(f"semantic-memory source does not exist: {source_path}")
        if self.database != ":memory:":
            target_path = Path(self.database).expanduser().resolve()
            if source_path.resolve() == target_path:
                raise ValueError("source and destination semantic-memory databases must differ")

        source_uri = source_path.resolve().as_uri() + "?mode=ro"
        source = sqlite3.connect(source_uri, uri=True)
        source.row_factory = sqlite3.Row
        inserted = 0
        duplicates = 0
        source_records = 0
        try:
            columns = {
                str(row["name"])
                for row in source.execute("PRAGMA table_info(semantic_records)")
            }
            required = {
                "id", "kind", "subject", "content_json", "confidence",
                "mx", "my", "mz", "digest", "created_at",
            }
            missing = sorted(required - columns)
            if missing:
                raise ValueError(
                    "source is not a compatible semantic-memory database; "
                    f"missing columns: {', '.join(missing)}"
                )

            if self.connection.in_transaction:
                raise RuntimeError("destination has an active transaction; finish it before merge")

            rows = source.execute("SELECT * FROM semantic_records ORDER BY id")
            self.connection.execute("BEGIN IMMEDIATE")
            try:
                for row in rows:
                    source_records += 1
                    content = json.loads(row["content_json"])
                    payload = self._payload(
                        row["kind"], row["subject"], content,
                        row["confidence"], row["mx"], row["my"], row["mz"],
                    )
                    expected_digest = self._digest(payload)
                    if expected_digest != str(row["digest"]):
                        raise ValueError(
                            "semantic-memory integrity check failed for "
                            f"{source_path} record id={row['id']}"
                        )

                    existing = self.connection.execute(
                        "SELECT 1 FROM semantic_records WHERE digest=? LIMIT 1",
                        (expected_digest,),
                    ).fetchone()
                    if existing is not None:
                        duplicates += 1
                        continue

                    self.connection.execute(
                        """INSERT INTO semantic_records
                           (kind,subject,content_json,confidence,mx,my,mz,digest,created_at)
                           VALUES(?,?,?,?,?,?,?,?,?)""",
                        (
                            str(row["kind"]), str(row["subject"]),
                            self._canonical(content), float(row["confidence"]),
                            float(row["mx"]), float(row["my"]), float(row["mz"]),
                            expected_digest, float(row["created_at"]),
                        ),
                    )
                    inserted += 1
                self.connection.commit()
            except BaseException:
                self.connection.rollback()
                raise
        finally:
            source.close()

        self._rebuild_graph()
        return {
            "source_records": source_records,
            "inserted": inserted,
            "duplicates": duplicates,
        }

    def _graph_add(self, record_id: int, payload: dict[str, Any]) -> None:
        if self.graph is None:
            return
        self.graph.add_node(
            f"semantic:{record_id}", record_id=int(record_id),
            kind=payload["kind"], subject=payload["subject"],
            mx=payload["mx"], my=payload["my"], mz=payload["mz"],
            confidence=payload["confidence"], content=payload["content"],
        )
        # NetworkX is only a bounded in-memory mirror/cache. SQLite remains the
        # lossless source of truth and neighborhood queries do not depend on it.
        overflow = self.graph.number_of_nodes() - self.graph_capacity
        if overflow > 0:
            oldest = sorted(
                self.graph.nodes(data=True),
                key=lambda item: int(item[1].get("record_id", 0))
            )[:overflow]
            self.graph.remove_nodes_from(node_id for node_id, _ in oldest)

    def _rebuild_graph(self) -> None:
        if self.graph is None:
            return
        self.graph.clear()
        for row in self.connection.execute(
            "SELECT * FROM semantic_records ORDER BY id DESC LIMIT ?",
            (self.graph_capacity,),
        ):
            self._graph_add(row["id"], self._payload(
                row["kind"], row["subject"], json.loads(row["content_json"]),
                row["confidence"], row["mx"], row["my"], row["mz"]
            ))

    def query_3d_neighborhood(self, center: tuple[float, float, float], *,
                              radius: float = 0.25, top_k: int = 12,
                              kind: str | None = None) -> list[dict[str, Any]]:
        if len(center) != 3 or float(radius) < 0:
            raise ValueError("center must be a 3D point and radius must be non-negative")
        cx, cy, cz = (self._clamp(v) for v in center)
        r = float(radius)
        params: list[Any] = [cx-r, cx+r, cy-r, cy+r, cz-r, cz+r]
        sql = """SELECT * FROM semantic_records
                 WHERE mx BETWEEN ? AND ? AND my BETWEEN ? AND ? AND mz BETWEEN ? AND ?"""
        if kind is not None:
            sql += " AND kind = ?"
            params.append(str(kind))
        results = []
        for row in self.connection.execute(sql, params):
            distance = math.dist((cx, cy, cz), (row["mx"], row["my"], row["mz"]))
            if distance > r:
                continue
            content = json.loads(row["content_json"])
            payload = self._payload(row["kind"], row["subject"], content,
                                    row["confidence"], row["mx"], row["my"], row["mz"])
            results.append({
                "id": int(row["id"]), "kind": row["kind"], "subject": row["subject"],
                "content": content, "confidence": float(row["confidence"]),
                "coordinates": [float(row["mx"]), float(row["my"]), float(row["mz"])],
                "mx": float(row["mx"]), "my": float(row["my"]), "mz": float(row["mz"]),
                "distance": distance, "verified": self._digest(payload) == row["digest"],
            })
        results.sort(key=lambda item: (item["distance"], -item["confidence"]))
        return results[:max(1, min(1000, int(top_k)))]

    def promote_certainty(self, record_id: int, *, amount: float = 0.05) -> bool:
        row = self.connection.execute(
            "SELECT * FROM semantic_records WHERE id=?", (int(record_id),)
        ).fetchone()
        if row is None:
            return False
        new_my = self._clamp(row["my"] + float(amount))
        new_confidence = max(float(row["confidence"]), (new_my + 1.0) / 2.0)
        content = json.loads(row["content_json"])
        payload = self._payload(row["kind"], row["subject"], content,
                                new_confidence, row["mx"], new_my, row["mz"])
        self.connection.execute(
            """UPDATE semantic_records SET confidence=?,my=?,digest=?,created_at=?
               WHERE id=?""",
            (new_confidence, new_my, self._digest(payload), time.time(), int(record_id))
        )
        self.connection.commit()
        self._rebuild_graph()
        return True

    def stats(self) -> dict[str, int]:
        records = int(self.connection.execute(
            "SELECT COUNT(*) FROM semantic_records"
        ).fetchone()[0])
        return {"records": records, "graph_nodes": len(self.graph) if self.graph is not None else 0}

    def close(self) -> None:
        self.connection.close()

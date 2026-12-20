"""Lossless external SQLite semantic store with 3D coordinates and SHA-256 checks."""
from __future__ import annotations

import hashlib
import json
import math
import re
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
        CREATE TABLE IF NOT EXISTS causal_observations (
            event_key TEXT PRIMARY KEY,
            episode_id TEXT NOT NULL,
            subject TEXT NOT NULL,
            action TEXT NOT NULL,
            conditions_json TEXT NOT NULL,
            energy_delta REAL NOT NULL,
            stability_delta REAL NOT NULL,
            trust_delta REAL NOT NULL,
            self_caused_harm INTEGER NOT NULL,
            created_at REAL NOT NULL
        );
        CREATE INDEX IF NOT EXISTS causal_observations_context
          ON causal_observations(episode_id, subject, action);
        CREATE TABLE IF NOT EXISTS causal_edges (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            source TEXT NOT NULL,
            target TEXT NOT NULL,
            conditions_json TEXT NOT NULL,
            confidence REAL NOT NULL,
            support INTEGER NOT NULL,
            evidence_type TEXT NOT NULL,
            digest TEXT NOT NULL UNIQUE,
            created_at REAL NOT NULL
        );
        CREATE INDEX IF NOT EXISTS causal_edges_source_target
          ON causal_edges(source, target);
        """)
        self.fts_available = False
        fts_preexisting = self.connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='semantic_records_fts'"
        ).fetchone() is not None
        try:
            self.connection.executescript("""
            CREATE VIRTUAL TABLE IF NOT EXISTS semantic_records_fts
            USING fts5(subject, content_json, content='semantic_records', content_rowid='id');
            CREATE TRIGGER IF NOT EXISTS semantic_records_ai AFTER INSERT ON semantic_records BEGIN
                INSERT INTO semantic_records_fts(rowid, subject, content_json)
                VALUES (new.id, new.subject, new.content_json);
            END;
            CREATE TRIGGER IF NOT EXISTS semantic_records_ad AFTER DELETE ON semantic_records BEGIN
                INSERT INTO semantic_records_fts(semantic_records_fts, rowid, subject, content_json)
                VALUES ('delete', old.id, old.subject, old.content_json);
            END;
            CREATE TRIGGER IF NOT EXISTS semantic_records_au AFTER UPDATE ON semantic_records BEGIN
                INSERT INTO semantic_records_fts(semantic_records_fts, rowid, subject, content_json)
                VALUES ('delete', old.id, old.subject, old.content_json);
                INSERT INTO semantic_records_fts(rowid, subject, content_json)
                VALUES (new.id, new.subject, new.content_json);
            END;
            """)
            if not fts_preexisting:
                self.connection.execute(
                    "INSERT INTO semantic_records_fts(semantic_records_fts) VALUES('rebuild')"
                )
            self.fts_available = True
        except sqlite3.OperationalError:
            # Some embedded SQLite builds omit FTS5; LIKE fallback stays correct.
            self.fts_available = False
        self.connection.commit()
        try:
            import networkx as nx
            self.graph = nx.MultiDiGraph() if self.graph_capacity > 0 else None
            self.causal_graph = nx.MultiDiGraph() if self.graph_capacity > 0 else None
        except ImportError:
            self.graph = None
            self.causal_graph = None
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
        existing = self.connection.execute(
            "SELECT id FROM semantic_records WHERE digest=? ORDER BY id LIMIT 1",
            (digest,),
        ).fetchone()
        if existing is not None:
            return int(existing["id"])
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

    @staticmethod
    def _causal_edge_payload(
        source: str, target: str, conditions: dict[str, Any],
        confidence: float, support: int, evidence_type: str,
    ) -> dict[str, Any]:
        return {
            "source": str(source),
            "target": str(target),
            "conditions": conditions,
            "confidence": float(confidence),
            "support": int(support),
            "evidence_type": str(evidence_type),
        }

    def put_causal_edge(
        self,
        source: str,
        target: str,
        *,
        conditions: dict[str, Any],
        confidence: float,
        support: int,
        evidence_type: str = "repeated_observed_intervention",
    ) -> int:
        """Persist a digest-verified directed edge in the external causal graph."""
        source_name, target_name = str(source).strip(), str(target).strip()
        kind = str(evidence_type).strip()
        score = float(confidence)
        if not source_name or not target_name or not kind:
            raise ValueError("causal edge source, target and evidence_type must be non-empty")
        if not isinstance(conditions, dict):
            raise TypeError("causal edge conditions must be a dictionary")
        if not math.isfinite(score) or not 0.0 <= score <= 1.0:
            raise ValueError("causal edge confidence must be finite and in [0,1]")
        if isinstance(support, bool) or int(support) < 1:
            raise ValueError("causal edge support must be a positive integer")
        payload = self._causal_edge_payload(
            source_name, target_name, conditions, score, int(support), kind
        )
        digest = self._digest(payload)
        existing = self.connection.execute(
            "SELECT id FROM causal_edges WHERE digest=? LIMIT 1", (digest,)
        ).fetchone()
        if existing is not None:
            return int(existing["id"])
        cursor = self.connection.execute(
            """INSERT INTO causal_edges
               (source,target,conditions_json,confidence,support,evidence_type,digest,created_at)
               VALUES(?,?,?,?,?,?,?,?)""",
            (
                source_name, target_name, self._canonical(conditions), score,
                int(support), kind, digest, time.time(),
            ),
        )
        self.connection.commit()
        edge_id = int(cursor.lastrowid)
        self._causal_graph_add(edge_id, payload, digest)
        return edge_id

    def query_causal_edges(
        self,
        *,
        source: str | None = None,
        target: str | None = None,
        top_k: int = 100,
    ) -> list[dict[str, Any]]:
        """Return persistent directed edges, marking each digest verification result."""
        clauses, params = [], []
        if source is not None:
            clauses.append("source=?")
            params.append(str(source))
        if target is not None:
            clauses.append("target=?")
            params.append(str(target))
        sql = "SELECT * FROM causal_edges"
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " ORDER BY id DESC LIMIT ?"
        params.append(max(1, min(10000, int(top_k))))
        results = []
        for row in self.connection.execute(sql, params):
            conditions = json.loads(row["conditions_json"])
            payload = self._causal_edge_payload(
                row["source"], row["target"], conditions,
                row["confidence"], row["support"], row["evidence_type"],
            )
            results.append({
                "id": int(row["id"]),
                **payload,
                "verified": self._digest(payload) == str(row["digest"]),
            })
        return results

    def record_causal_intervention(
        self, event_key: str, *, episode_id: str, subject: str, action: str,
        conditions: dict[str, Any], energy_delta: float = 0.0,
        stability_delta: float = 0.0, trust_delta: float = 0.0,
        self_caused_harm: bool = False,
    ) -> bool:
        """Persist one observed action intervention outside the neural weights.

        REST and HELP_PARTNER have environment-invariant effects in this world
        and are pooled globally. Object interactions remain episode-scoped so
        a changed hidden rule cannot leak into a later episode.
        """
        key = str(event_key).strip()
        if not key:
            raise ValueError("event_key must be non-empty")
        action_name = str(action).upper()
        if action_name not in {"MOVE_N", "MOVE_S", "MOVE_E", "MOVE_W",
                               "INSPECT", "TEST", "HELP_PARTNER", "REST"}:
            raise ValueError(f"unsupported causal intervention action: {action}")
        if not isinstance(conditions, dict):
            raise TypeError("conditions must be a dictionary")
        deltas = (float(energy_delta), float(stability_delta), float(trust_delta))
        if not all(math.isfinite(value) for value in deltas):
            raise ValueError("causal intervention deltas must be finite")
        global_action = action_name in {"REST", "HELP_PARTNER"}
        scope_id = "global" if global_action else str(episode_id)
        context = dict(conditions)
        context["scope"] = "global" if global_action else "episode"
        if not global_action:
            context["episode_id"] = scope_id
        self.connection.execute(
            """INSERT OR IGNORE INTO causal_observations
               (event_key,episode_id,subject,action,conditions_json,
                energy_delta,stability_delta,trust_delta,self_caused_harm,created_at)
               VALUES(?,?,?,?,?,?,?,?,?,?)""",
            (key, scope_id, str(subject), action_name, self._canonical(context),
             deltas[0], deltas[1], deltas[2], int(bool(self_caused_harm)), time.time()),
        )
        inserted = self.connection.execute("SELECT changes()").fetchone()[0] == 1
        self.connection.commit()
        return bool(inserted)

    def causal_evidence_groups(self) -> list[dict[str, Any]]:
        """Return aggregate evidence grouped by episode/action/context."""
        rows = self.connection.execute(
            """SELECT episode_id,subject,action,conditions_json,
                      COUNT(*) AS support,
                      SUM(CASE WHEN self_caused_harm=1 OR
                                    energy_delta < -0.000001 OR
                                    stability_delta < -0.000001 OR
                                    trust_delta < -0.000001
                               THEN 1 ELSE 0 END) AS harmful_count,
                      SUM(CASE WHEN self_caused_harm=0 AND
                                    energy_delta >= -0.000001 AND
                                    stability_delta >= -0.000001 AND
                                    trust_delta >= -0.000001 AND
                                    (energy_delta > 0.000001 OR
                                     stability_delta > 0.000001 OR
                                     trust_delta > 0.000001)
                               THEN 1 ELSE 0 END) AS beneficial_count,
                      AVG(energy_delta) AS mean_energy_delta,
                      AVG(stability_delta) AS mean_stability_delta,
                      AVG(trust_delta) AS mean_trust_delta
               FROM causal_observations
               GROUP BY episode_id,subject,action,conditions_json
               ORDER BY episode_id,subject,action"""
        )
        result = []
        for row in rows:
            result.append({
                "episode_id": str(row["episode_id"]),
                "subject": str(row["subject"]),
                "action": str(row["action"]),
                "conditions": json.loads(row["conditions_json"]),
                "support": int(row["support"]),
                "harmful_count": int(row["harmful_count"] or 0),
                "beneficial_count": int(row["beneficial_count"] or 0),
                "mean_energy_delta": float(row["mean_energy_delta"] or 0.0),
                "mean_stability_delta": float(row["mean_stability_delta"] or 0.0),
                "mean_trust_delta": float(row["mean_trust_delta"] or 0.0),
            })
        return result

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
        inserted_edges = 0
        duplicate_edges = 0
        source_edges = 0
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

                edge_table = source.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='causal_edges'"
                ).fetchone()
                if edge_table is not None:
                    edge_columns = {
                        str(row["name"])
                        for row in source.execute("PRAGMA table_info(causal_edges)")
                    }
                    edge_required = {
                        "id", "source", "target", "conditions_json", "confidence",
                        "support", "evidence_type", "digest", "created_at",
                    }
                    missing_edge_columns = sorted(edge_required - edge_columns)
                    if missing_edge_columns:
                        raise ValueError(
                            "source causal graph is incompatible; missing columns: "
                            + ", ".join(missing_edge_columns)
                        )
                    for edge in source.execute("SELECT * FROM causal_edges ORDER BY id"):
                        source_edges += 1
                        edge_conditions = json.loads(edge["conditions_json"])
                        edge_payload = self._causal_edge_payload(
                            edge["source"], edge["target"], edge_conditions,
                            edge["confidence"], edge["support"], edge["evidence_type"],
                        )
                        edge_digest = self._digest(edge_payload)
                        if edge_digest != str(edge["digest"]):
                            raise ValueError(
                                "causal graph integrity check failed for "
                                f"{source_path} edge id={edge['id']}"
                            )
                        exists = self.connection.execute(
                            "SELECT 1 FROM causal_edges WHERE digest=? LIMIT 1",
                            (edge_digest,),
                        ).fetchone()
                        if exists is not None:
                            duplicate_edges += 1
                            continue
                        self.connection.execute(
                            """INSERT INTO causal_edges
                               (source,target,conditions_json,confidence,support,evidence_type,digest,created_at)
                               VALUES(?,?,?,?,?,?,?,?)""",
                            (
                                str(edge["source"]), str(edge["target"]),
                                self._canonical(edge_conditions),
                                float(edge["confidence"]), int(edge["support"]),
                                str(edge["evidence_type"]), edge_digest,
                                float(edge["created_at"]),
                            ),
                        )
                        inserted_edges += 1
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
            "source_edges": source_edges,
            "inserted_edges": inserted_edges,
            "duplicate_edges": duplicate_edges,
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

    def _causal_graph_add(
        self, edge_id: int, payload: dict[str, Any], digest: str
    ) -> None:
        if self.causal_graph is None:
            return
        source_node = f"action:{payload['source']}"
        target_node = f"effect:{payload['target']}"
        self.causal_graph.add_node(source_node, node_type="action", name=payload["source"])
        self.causal_graph.add_node(target_node, node_type="effect", name=payload["target"])
        self.causal_graph.add_edge(
            source_node, target_node, key=int(edge_id),
            edge_id=int(edge_id), confidence=payload["confidence"],
            support=payload["support"], conditions=payload["conditions"],
            evidence_type=payload["evidence_type"], digest=digest,
        )
        overflow = self.causal_graph.number_of_edges() - self.graph_capacity
        if overflow > 0:
            oldest = sorted(
                self.causal_graph.edges(keys=True, data=True),
                key=lambda item: int(item[3].get("edge_id", 0)),
            )[:overflow]
            self.causal_graph.remove_edges_from(
                (source, target, key) for source, target, key, _ in oldest
            )

    def _rebuild_graph(self) -> None:
        if self.graph is not None:
            self.graph.clear()
            for row in self.connection.execute(
                "SELECT * FROM semantic_records ORDER BY id DESC LIMIT ?",
                (self.graph_capacity,),
            ):
                self._graph_add(row["id"], self._payload(
                    row["kind"], row["subject"], json.loads(row["content_json"]),
                    row["confidence"], row["mx"], row["my"], row["mz"]
                ))
        if self.causal_graph is not None:
            self.causal_graph.clear()
            for row in self.connection.execute(
                "SELECT * FROM causal_edges ORDER BY id DESC LIMIT ?",
                (self.graph_capacity,),
            ):
                conditions = json.loads(row["conditions_json"])
                payload = self._causal_edge_payload(
                    row["source"], row["target"], conditions,
                    row["confidence"], row["support"], row["evidence_type"],
                )
                if self._digest(payload) == str(row["digest"]):
                    self._causal_graph_add(row["id"], payload, row["digest"])

    def query_3d_neighborhood(self, center: tuple[float, float, float], *,
                              radius: float = 0.25, top_k: int = 12,
                              kind: str | None = None) -> list[dict[str, Any]]:
        """Nearest verified-flagged records inside the exact 3D sphere.

        Ranking is nearest first, confidence breaks distance ties and id
        breaks remaining ties deterministically. The work is bounded by
        ``top_k``, not by vault size: SQLite ranks the bounding box by
        squared distance (C-side scan/sort, content column excluded so
        the sorter never carries record bodies), Python exact-filters
        with ``math.dist`` and stops after ``top_k`` accepted rows, and
        only those returned records are fetched, JSON-parsed and
        SHA-256 digest-verified. The previous implementation parsed and
        digest-checked every in-sphere row before truncating -- at
        20,000 vault rows the runtime's radius-1.25/top_k=6 fact query
        cost ~494 ms and 20,000 parses + digests per inference step,
        growing linearly with the unbounded fact vault. A corrupt
        record outside the returned set therefore no longer breaks the
        retrieve; a corrupt record inside it still raises, and tampered
        content is still reported ``verified=False``, never trusted.
        """
        if len(center) != 3 or float(radius) < 0:
            raise ValueError("center must be a 3D point and radius must be non-negative")
        cx, cy, cz = (self._clamp(v) for v in center)
        r = float(radius)
        limit = max(1, min(1000, int(top_k)))
        # Squared-distance ranking in SQLite; the exact spherical filter
        # below stays in Python so boundary inclusion is bit-identical
        # to math.dist(...) <= radius, not a squared approximation.
        params: list[Any] = [cx, cx, cy, cy, cz, cz,
                             cx-r, cx+r, cy-r, cy+r, cz-r, cz+r]
        sql = """SELECT id, kind, subject, confidence, mx, my, mz, digest,
                        ((mx-?)*(mx-?) + (my-?)*(my-?) + (mz-?)*(mz-?))
                            AS dist2
                 FROM semantic_records
                 WHERE mx BETWEEN ? AND ? AND my BETWEEN ? AND ?
                   AND mz BETWEEN ? AND ?"""
        if kind is not None:
            sql += " AND kind = ?"
            params.append(str(kind))
        sql += " ORDER BY dist2 ASC, confidence DESC, id ASC"
        # Rows arrive nearest-first, so once the squared distance is
        # provably beyond the sphere (margin far above double rounding
        # of the squared sum) every later row is outside too and the
        # scan can stop instead of walking the whole bounding box.
        beyond = r * r * (1.0 + 1e-9) + 1e-12

        def scan(row_limit: int | None) -> tuple[list[tuple[sqlite3.Row, float]], int]:
            query = sql if row_limit is None else sql + " LIMIT ?"
            bound = params if row_limit is None else [*params, row_limit]
            accepted: list[tuple[sqlite3.Row, float]] = []
            fetched = 0
            cursor = self.connection.execute(query, bound)
            try:
                for row in cursor:
                    fetched += 1
                    if row["dist2"] > beyond:
                        break
                    distance = math.dist(
                        (cx, cy, cz), (row["mx"], row["my"], row["mz"]))
                    if distance > r:
                        continue
                    accepted.append((row, distance))
                    if len(accepted) >= limit:
                        break
            finally:
                cursor.close()
            return accepted, fetched

        # LIMIT lets SQLite keep a top-k sorter instead of sorting the
        # whole bounding box. It is exact here, not approximate: if the
        # exact filter rejects any of the limited rows (only possible
        # for rows within rounding distance of the sphere surface) and
        # more rows may exist beyond them, rescan unbounded and refill.
        selected, fetched = scan(limit)
        if len(selected) < limit and fetched >= limit:
            selected, _ = scan(None)
        if not selected:
            return []
        placeholders = ",".join("?" for _ in selected)
        content_by_id = {
            int(row["id"]): row["content_json"]
            for row in self.connection.execute(
                "SELECT id, content_json FROM semantic_records"
                f" WHERE id IN ({placeholders})",
                [int(row["id"]) for row, _ in selected],
            )
        }
        results = []
        for row, distance in selected:
            content = json.loads(content_by_id[int(row["id"])])
            payload = self._payload(row["kind"], row["subject"], content,
                                    row["confidence"], row["mx"], row["my"], row["mz"])
            results.append({
                "id": int(row["id"]), "kind": row["kind"], "subject": row["subject"],
                "content": content, "confidence": float(row["confidence"]),
                "coordinates": [float(row["mx"]), float(row["my"]), float(row["mz"])],
                "mx": float(row["mx"]), "my": float(row["my"]), "mz": float(row["mz"]),
                "distance": distance, "verified": self._digest(payload) == row["digest"],
            })
        # Exact-distance order for the returned set (stable, so the SQL
        # confidence/id tie-breaks survive exact distance ties).
        results.sort(key=lambda item: (item["distance"], -item["confidence"]))
        return results

    def search_text(self, query: str, *, top_k: int = 10) -> list[dict[str, Any]]:
        """Search verified external records lexically for the grounded language port.

        Full-text search is used when SQLite FTS5 is available. A bounded LIKE
        fallback keeps the API portable on SQLite builds without FTS5.
        """
        if not isinstance(query, str):
            raise TypeError("query must be a string")
        tokens = re.findall(r"[a-z0-9_]+", query.lower())
        stopwords = {
            "what", "when", "where", "why", "how", "does", "do", "did",
            "is", "are", "was", "were", "the", "a", "an", "of", "to",
            "in", "on", "for", "with", "will", "can", "could", "should",
            "would", "if", "it", "this", "that", "i", "we", "you",
        }
        terms = list(dict.fromkeys(
            token for token in tokens if token not in stopwords
        ))[:12]
        if not terms:
            return []
        candidate_limit = max(100, min(5000, int(top_k) * 100))
        if self.fts_available:
            fts_query = " OR ".join(
                '"' + term.replace('"', '""') + '"' for term in terms
            )
            rows = self.connection.execute(
                """SELECT r.* FROM semantic_records_fts f
                   JOIN semantic_records r ON r.id=f.rowid
                   WHERE semantic_records_fts MATCH ?
                   ORDER BY bm25(semantic_records_fts), r.confidence DESC, r.id DESC
                   LIMIT ?""",
                (fts_query, candidate_limit),
            ).fetchall()
        else:
            clauses = " OR ".join(
                "(lower(subject) LIKE ? OR lower(content_json) LIKE ?)"
                for _ in terms
            )
            params: list[Any] = []
            for term in terms:
                pattern = f"%{term}%"
                params.extend((pattern, pattern))
            params.append(candidate_limit)
            rows = self.connection.execute(
                f"SELECT * FROM semantic_records WHERE {clauses} "
                "ORDER BY confidence DESC, id DESC LIMIT ?",
                params,
            ).fetchall()

        minimum_overlap = 1 if len(terms) == 1 else max(2, (len(terms) + 1) // 2)
        ranked: list[dict[str, Any]] = []
        term_set = set(terms)
        for row in rows:
            content = json.loads(row["content_json"])
            payload = self._payload(
                row["kind"], row["subject"], content,
                row["confidence"], row["mx"], row["my"], row["mz"],
            )
            text_value = (
                str(row["subject"]) + " " + self._canonical(content)
            ).lower()
            matched = term_set.intersection(re.findall(r"[a-z0-9_]+", text_value))
            if len(matched) < minimum_overlap:
                continue
            ranked.append({
                "id": int(row["id"]),
                "kind": str(row["kind"]),
                "subject": str(row["subject"]),
                "content": content,
                "confidence": float(row["confidence"]),
                "coordinates": [
                    float(row["mx"]), float(row["my"]), float(row["mz"])
                ],
                "matched_terms": sorted(matched),
                "match_score": len(matched) / len(term_set),
                "verified": self._digest(payload) == str(row["digest"]),
            })
        ranked.sort(
            key=lambda item: (
                -item["match_score"], -item["confidence"], -item["id"]
            )
        )
        return ranked[:max(1, min(100, int(top_k)))]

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
        rule_rows = self.connection.execute(
            """SELECT kind, subject, content_json, confidence,
                      mx, my, mz, digest
               FROM semantic_records WHERE kind='rule'"""
        ).fetchall()
        verified_rules = 0
        for row in rule_rows:
            payload = self._payload(
                str(row["kind"]),
                str(row["subject"]),
                json.loads(row["content_json"]),
                float(row["confidence"]),
                float(row["mx"]),
                float(row["my"]),
                float(row["mz"]),
            )
            if self._digest(payload) == str(row["digest"]):
                verified_rules += 1
        causal_edges = int(self.connection.execute(
            "SELECT COUNT(*) FROM causal_edges"
        ).fetchone()[0])
        return {
            "records": records,
            "rules": len(rule_rows),
            "verified_rules": verified_rules,
            "graph_nodes": len(self.graph) if self.graph is not None else 0,
            "causal_edges": causal_edges,
            "causal_graph_edges": (
                self.causal_graph.number_of_edges()
                if self.causal_graph is not None else 0
            ),
        }

    def close(self) -> None:
        self.connection.close()

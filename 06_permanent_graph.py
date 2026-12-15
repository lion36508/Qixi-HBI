"""Part 6: durable, separate fact and causal-rule store using SQLite."""
from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path
from typing import Any


class PermanentGraph:
    def __init__(self, database: str | Path = "qixi_hbi.sqlite3") -> None:
        self.connection = sqlite3.connect(str(database))
        self.connection.row_factory = sqlite3.Row
        self.connection.execute("PRAGMA foreign_keys = ON")
        self.connection.executescript("""
        CREATE TABLE IF NOT EXISTS facts (
            id INTEGER PRIMARY KEY,
            subject TEXT NOT NULL,
            predicate TEXT NOT NULL,
            object_json TEXT NOT NULL,
            confidence REAL NOT NULL,
            digest TEXT NOT NULL,
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        );
        CREATE INDEX IF NOT EXISTS facts_lookup ON facts(subject, predicate);
        CREATE TABLE IF NOT EXISTS causal_rules (
            id INTEGER PRIMARY KEY,
            action TEXT NOT NULL,
            conditions_json TEXT NOT NULL,
            effects_json TEXT NOT NULL,
            evidence_count INTEGER NOT NULL DEFAULT 1,
            confidence REAL NOT NULL DEFAULT 0.5,
            digest TEXT NOT NULL,
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        );
        """)
        self.connection.commit()

    @staticmethod
    def _canonical(value: Any) -> str:
        return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))

    @staticmethod
    def _digest(payload: str) -> str:
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def add_fact(self, subject: str, predicate: str, value: Any,
                 confidence: float = 1.0) -> int:
        payload = self._canonical({"subject": subject, "predicate": predicate, "value": value})
        cursor = self.connection.execute(
            "INSERT INTO facts(subject,predicate,object_json,confidence,digest) VALUES(?,?,?,?,?)",
            (subject, predicate, self._canonical(value), max(0.0, min(1.0, confidence)), self._digest(payload)),
        )
        self.connection.commit()
        return int(cursor.lastrowid)

    def find_facts(self, subject: str | None = None, predicate: str | None = None,
                   limit: int = 50) -> list[dict[str, Any]]:
        sql, params = "SELECT * FROM facts WHERE 1=1", []
        if subject is not None:
            sql += " AND subject = ?"
            params.append(subject)
        if predicate is not None:
            sql += " AND predicate = ?"
            params.append(predicate)
        sql += " ORDER BY id DESC LIMIT ?"
        params.append(max(1, min(500, int(limit))))
        rows = self.connection.execute(sql, params).fetchall()
        result = []
        for row in rows:
            value = json.loads(row["object_json"])
            payload = self._canonical({"subject": row["subject"], "predicate": row["predicate"], "value": value})
            result.append({
                "id": row["id"], "subject": row["subject"], "predicate": row["predicate"],
                "value": value, "confidence": row["confidence"],
                "verified": self._digest(payload) == row["digest"],
            })
        return result

    def add_causal_rule(self, action: str, conditions: dict[str, Any], effects: dict[str, Any],
                        evidence_count: int = 1, confidence: float = 0.5) -> int:
        payload = self._canonical({"action": action, "conditions": conditions, "effects": effects})
        cursor = self.connection.execute(
            """INSERT INTO causal_rules(action,conditions_json,effects_json,evidence_count,confidence,digest)
               VALUES(?,?,?,?,?,?)""",
            (action, self._canonical(conditions), self._canonical(effects), max(1, evidence_count),
             max(0.0, min(1.0, confidence)), self._digest(payload)),
        )
        self.connection.commit()
        return int(cursor.lastrowid)

    def rules(self, action: str | None = None, limit: int = 50) -> list[dict[str, Any]]:
        sql, params = "SELECT * FROM causal_rules", []
        if action is not None:
            sql += " WHERE action = ?"
            params.append(action)
        sql += " ORDER BY confidence DESC, evidence_count DESC LIMIT ?"
        params.append(max(1, min(500, int(limit))))
        output = []
        for row in self.connection.execute(sql, params).fetchall():
            conditions, effects = json.loads(row["conditions_json"]), json.loads(row["effects_json"])
            payload = self._canonical({"action": row["action"], "conditions": conditions, "effects": effects})
            output.append({
                "id": row["id"], "action": row["action"], "conditions": conditions, "effects": effects,
                "evidence_count": row["evidence_count"], "confidence": row["confidence"],
                "verified": self._digest(payload) == row["digest"],
            })
        return output

    def close(self) -> None:
        self.connection.close()

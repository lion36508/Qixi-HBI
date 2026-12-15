"""Ten-part integrated QIXI-HBI engine using portable Python primitives."""
from __future__ import annotations
import ast
import hashlib
import json
import math
import operator
import random
import re
import shutil
import sqlite3
import time
from collections import OrderedDict, deque
from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, Callable, Iterable
from .world import SpatialLifeWorld
from .cortical_cube_3d import CorticalCube3D


# Part 1 — Spatial / sensorimotor perception
@dataclass(frozen=True)
class Point2D:
    x: float
    y: float


class SensorimotorPerception:
    def __init__(self) -> None:
        self.pose = Point2D(0.0, 0.0)
        self.last_seen: dict[str, dict[str, Any]] = {}

    def observe(self, observation: dict[str, Any]) -> list[dict[str, Any]]:
        p = observation.get("position", {})
        self.pose = Point2D(float(p.get("x", 0)), float(p.get("y", 0)))
        found = {}
        for item in observation.get("objects", []):
            q = item.get("position", {})
            found[str(item.get("id", "unknown"))] = {
                "id": str(item.get("id", "unknown")), "x": float(q.get("x", 0)),
                "y": float(q.get("y", 0)), "distance": float(item.get("distance", 0)),
                "features": dict(item.get("features", {})),
            }
        self.last_seen = found
        return list(found.values())


# Part 2 — Action-conditioned abstract state predictor (online EMA, not JEPA)
class AbstractWorldModel:
    def __init__(self, learning_rate: float = 0.5) -> None:
        self.alpha = max(0.01, min(1.0, float(learning_rate)))
        self.mean_delta: dict[str, dict[str, float]] = {}
        self.samples: dict[str, int] = {}

    def predict_delta(self, action: str, field: str) -> float | None:
        return self.mean_delta.get(str(action).upper(), {}).get(field)

    def predict(self, state: dict[str, Any], action: str) -> dict[str, Any]:
        out = dict(state)
        for key, delta in self.mean_delta.get(str(action).upper(), {}).items():
            if isinstance(out.get(key), (int, float)):
                out[key] = float(out[key]) + delta
        out["_samples"] = self.samples.get(str(action).upper(), 0)
        return out

    def learn(self, action: str, before: dict[str, Any], after: dict[str, Any]) -> None:
        name = str(action).upper()
        estimates = self.mean_delta.setdefault(name, {})
        for key, old in before.items():
            new = after.get(key)
            if isinstance(old, (int, float)) and isinstance(new, (int, float)):
                delta = float(new) - float(old)
                estimates[key] = delta if key not in estimates else (
                    (1.0 - self.alpha) * estimates[key] + self.alpha * delta)
        self.samples[name] = self.samples.get(name, 0) + 1

    def uncertainty(self, action: str) -> float:
        return 1.0 / (1.0 + self.samples.get(str(action).upper(), 0))


# Part 3 — Ternary accumulator and event-driven LIF layer
class LowPowerEngine:
    def __init__(self, neuron_count: int = 128, threshold: float = 0.5,
                 decay: float = 0.85) -> None:
        self.neuron_count, self.threshold, self.decay = int(neuron_count), float(threshold), float(decay)
        self.membrane = [0.0] * self.neuron_count
        self.last_active = 0
        self.dense_ops = 0
        self.ternary_ops = 0

    @staticmethod
    def quantize(value: float, threshold: float = 0.25) -> int:
        return 0 if abs(value) < threshold else (1 if value > 0 else -1)

    @staticmethod
    def ternary_dot(weights: Iterable[int], inputs: Iterable[int]) -> int:
        # Conditional add/subtract; no general multiply is needed for {-1, 0, +1}.
        total = 0
        for w, x in zip(weights, inputs):
            if w == 1:
                total += int(x)
            elif w == -1:
                total -= int(x)
        return total

    def process(self, values: Iterable[float]) -> dict[str, float | int]:
        signal = list(values)[:self.neuron_count]
        signal.extend([0.0] * (self.neuron_count - len(signal)))
        active = 0
        for i, value in enumerate(signal):
            self.membrane[i] = self.decay * self.membrane[i] + float(value)
            if self.membrane[i] >= self.threshold:
                active += 1
                self.membrane[i] -= self.threshold
            elif self.membrane[i] <= -self.threshold:
                active += 1
                self.membrane[i] += self.threshold
        self.last_active = active
        return {"active_neurons": active, "silent_neurons": self.neuron_count - active,
                "active_percent": 100.0 * active / self.neuron_count,
                "silent_percent": 100.0 * (self.neuron_count - active) / self.neuron_count}

    def compare_operation_counts(self, weights: list[int], inputs: list[int]) -> dict[str, int | float]:
        dense = len(weights) * len(inputs)
        sparse = sum(1 for w in weights for x in inputs if w != 0 and x != 0)
        self.dense_ops += dense
        self.ternary_ops += sparse
        return {"dense_fp32_multiply_accumulate_count": dense,
                "ternary_nonzero_accumulate_count": sparse,
                "operation_count_reduction_percent": 100.0 * (1.0 - sparse / dense) if dense else 0.0}


# Part 4 — Fixed working-memory scratchpad
class WorkingMemory:
    def __init__(self, capacity: int = 7) -> None:
        self.capacity = max(1, int(capacity))
        self.slots: OrderedDict[str, tuple[Any, float]] = OrderedDict()

    def put(self, key: str, value: Any, priority: float = 0.5) -> None:
        key, priority = str(key), max(0.0, min(1.0, float(priority)))
        if key in self.slots:
            del self.slots[key]
        elif len(self.slots) >= self.capacity:
            victim = min(self.slots, key=lambda k: self.slots[k][1])
            if self.slots[victim][1] > priority:
                return
            del self.slots[victim]
        self.slots[key] = (value, priority)

    def get(self, key: str, default: Any = None) -> Any:
        item = self.slots.get(key)
        return default if item is None else item[0]

    def snapshot(self) -> list[dict[str, Any]]:
        return [{"key": k, "value": v, "priority": p} for k, (v, p) in self.slots.items()]

    def clear(self) -> None:
        self.slots.clear()

    def __len__(self) -> int:
        return len(self.slots)


# Part 5 — Surprise-gated, bounded one-shot episodic memory
@dataclass
class Episode:
    event_id: str
    content: dict[str, Any]
    surprise: float
    strength: float
    created_at: float


class EpisodicMemory:
    def __init__(self, capacity: int = 128, threshold: float = 1.0) -> None:
        self.capacity, self.threshold = int(capacity), float(threshold)
        self.items: OrderedDict[str, Episode] = OrderedDict()

    @staticmethod
    def surprise(probability: float) -> float:
        return -math.log(max(1e-9, min(1.0, float(probability))))

    def write(self, event_id: str, content: dict[str, Any], probability: float) -> bool:
        score = self.surprise(probability)
        if score < self.threshold:
            return False
        key = str(event_id)
        self.items.pop(key, None)
        self.items[key] = Episode(key, dict(content), score, min(1.0, score / 5.0), time.time())
        while len(self.items) > self.capacity:
            self.items.popitem(last=False)
        return True

    def decay(self, factor: float = 0.995) -> None:
        expired = []
        for key, episode in self.items.items():
            episode.strength *= max(0.0, min(1.0, float(factor)))
            if episode.strength < 0.01:
                expired.append(key)
        for key in expired:
            self.items.pop(key, None)

    def recall(self, limit: int = 16) -> list[Episode]:
        return sorted(self.items.values(), key=lambda e: e.strength, reverse=True)[:limit]

    def __len__(self) -> int:
        return len(self.items)


# Part 6 — Independent SQLite memory, integrity hashes and causal rule table
class MemoryController:
    """External SQLite store with optional NetworkX mirror and 3D semantic coordinates."""

    DOMAIN_COORDS = {
        "navigation": -1.0, "spatial": -1.0, "world": -0.5,
        "general": 0.0, "reasoning": 0.0, "math": 0.5,
        "social": 1.0, "partner": 1.0,
    }

    def __init__(self, database: str | Path = ":memory:", *, max_facts: int = 256,
                 max_rules: int = 128) -> None:
        self.database = str(database)
        self.max_facts, self.max_rules = int(max_facts), int(max_rules)
        self.connection = sqlite3.connect(self.database)
        self.connection.row_factory = sqlite3.Row
        self.connection.executescript("""
        CREATE TABLE IF NOT EXISTS facts(
          id INTEGER PRIMARY KEY AUTOINCREMENT, subject TEXT NOT NULL, predicate TEXT NOT NULL,
          value_json TEXT NOT NULL, confidence REAL NOT NULL, digest TEXT NOT NULL,
          created_at REAL NOT NULL, mx REAL NOT NULL DEFAULT 0, my REAL NOT NULL DEFAULT 0,
          mz REAL NOT NULL DEFAULT 0);
        CREATE INDEX IF NOT EXISTS facts_subject_predicate ON facts(subject,predicate);
        CREATE TABLE IF NOT EXISTS rules(
          id INTEGER PRIMARY KEY AUTOINCREMENT, action TEXT NOT NULL, conditions_json TEXT NOT NULL,
          effects_json TEXT NOT NULL, confidence REAL NOT NULL, evidence_count INTEGER NOT NULL,
          digest TEXT NOT NULL, created_at REAL NOT NULL,
          mx REAL NOT NULL DEFAULT 0, my REAL NOT NULL DEFAULT 0, mz REAL NOT NULL DEFAULT 0);
        """)
        self._ensure_coordinate_columns()
        self.connection.execute("CREATE INDEX IF NOT EXISTS facts_xyz ON facts(mx,my,mz)")
        self.connection.execute("CREATE INDEX IF NOT EXISTS rules_xyz ON rules(mx,my,mz)")
        self.connection.commit()
        try:
            import networkx as nx
            self.semantic_graph = nx.Graph()
        except ImportError:
            self.semantic_graph = None
        self._rebuild_graph()

    def _ensure_coordinate_columns(self) -> None:
        for table in ("facts", "rules"):
            present = {row["name"] for row in self.connection.execute(f"PRAGMA table_info({table})")}
            for column in ("mx", "my", "mz"):
                if column not in present:
                    self.connection.execute(
                        f"ALTER TABLE {table} ADD COLUMN {column} REAL NOT NULL DEFAULT 0"
                    )

    @staticmethod
    def _json(value: Any) -> str:
        return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))

    @classmethod
    def _hash(cls, value: Any) -> str:
        return hashlib.sha256(cls._json(value).encode("utf-8")).hexdigest()

    @classmethod
    def _domain_value(cls, domain: str | float | int | None) -> float:
        if isinstance(domain, (int, float)):
            return max(-1.0, min(1.0, float(domain)))
        return cls.DOMAIN_COORDS.get(str(domain or "general").lower(), 0.0)

    def _graph_add(self, node_id: str, *, label: str, mx: float, my: float, mz: float,
                   record_type: str, content: Any) -> None:
        if self.semantic_graph is not None:
            self.semantic_graph.add_node(
                node_id, label=label, mx=float(mx), my=float(my), mz=float(mz),
                record_type=record_type, content=content
            )

    def _rebuild_graph(self) -> None:
        if self.semantic_graph is None:
            return
        self.semantic_graph.clear()
        for row in self.connection.execute("SELECT * FROM facts"):
            self._graph_add(f"fact:{row['id']}", label=row["subject"], mx=row["mx"],
                            my=row["my"], mz=row["mz"], record_type="fact",
                            content={"predicate": row["predicate"], "value": json.loads(row["value_json"])})
        for row in self.connection.execute("SELECT * FROM rules"):
            self._graph_add(f"rule:{row['id']}", label=row["action"], mx=row["mx"],
                            my=row["my"], mz=row["mz"], record_type="rule",
                            content={"conditions": json.loads(row["conditions_json"]),
                                     "effects": json.loads(row["effects_json"])})

    def add_fact(self, subject: str, predicate: str, value: Any, confidence: float = 1.0,
                 mx: float = 0.0, my: float | None = None,
                 mz: str | float | int | None = None) -> int:
        score = max(0.0, min(1.0, float(confidence)))
        stake = max(-1.0, min(1.0, float(mx)))
        certainty = 2.0 * score - 1.0 if my is None else max(-1.0, min(1.0, float(my)))
        domain = self._domain_value(mz if mz is not None else predicate)
        payload = {"subject": str(subject), "predicate": str(predicate), "value": value}
        cur = self.connection.execute(
            """INSERT INTO facts(subject,predicate,value_json,confidence,digest,created_at,mx,my,mz)
               VALUES(?,?,?,?,?,?,?,?,?)""",
            (str(subject), str(predicate), self._json(value), score,
             self._hash(payload), time.time(), stake, certainty, domain))
        deleted = self.connection.execute(
            "DELETE FROM facts WHERE id NOT IN (SELECT id FROM facts ORDER BY confidence DESC,id DESC LIMIT ?)",
            (self.max_facts,))
        self.connection.commit()
        fact_id = int(cur.lastrowid)
        if deleted.rowcount:
            self._rebuild_graph()
        else:
            self._graph_add(f"fact:{fact_id}", label=str(subject), mx=stake, my=certainty,
                            mz=domain, record_type="fact",
                            content={"predicate": str(predicate), "value": value})
        return fact_id

    def update_fact(self, fact_id: int, value: Any, confidence: float | None = None) -> bool:
        row = self.connection.execute(
            "SELECT subject,predicate,confidence,mx,my,mz FROM facts WHERE id=?", (int(fact_id),)
        ).fetchone()
        if row is None:
            return False
        score = row["confidence"] if confidence is None else max(0.0, min(1.0, float(confidence)))
        payload = {"subject": row["subject"], "predicate": row["predicate"], "value": value}
        certainty = max(float(row["my"]), 2.0 * score - 1.0)
        self.connection.execute(
            "UPDATE facts SET value_json=?,confidence=?,digest=?,created_at=?,my=? WHERE id=?",
            (self._json(value), score, self._hash(payload), time.time(), certainty, int(fact_id))
        )
        self.connection.commit()
        self._rebuild_graph()
        return True

    def forget_fact(self, fact_id: int) -> bool:
        cur = self.connection.execute("DELETE FROM facts WHERE id=?", (int(fact_id),))
        self.connection.commit()
        if self.semantic_graph is not None:
            self.semantic_graph.remove_nodes_from([f"fact:{int(fact_id)}"])
        return cur.rowcount > 0

    def add_rule(self, action: str, conditions: dict[str, Any], effects: dict[str, Any],
                 confidence: float = 0.5, evidence_count: int = 1,
                 mx: float = 0.0, my: float | None = None,
                 mz: str | float | int | None = "reasoning") -> int:
        score = max(0.0, min(1.0, float(confidence)))
        stake = max(-1.0, min(1.0, float(mx)))
        certainty = 2.0 * score - 1.0 if my is None else max(-1.0, min(1.0, float(my)))
        domain = self._domain_value(mz)
        payload = {"action": action, "conditions": conditions, "effects": effects}
        cur = self.connection.execute(
            """INSERT INTO rules(action,conditions_json,effects_json,confidence,evidence_count,
                                 digest,created_at,mx,my,mz)
               VALUES(?,?,?,?,?,?,?,?,?,?)""",
            (str(action), self._json(conditions), self._json(effects), score,
             max(1, int(evidence_count)), self._hash(payload), time.time(),
             stake, certainty, domain))
        deleted = self.connection.execute(
            "DELETE FROM rules WHERE id NOT IN (SELECT id FROM rules ORDER BY confidence DESC,evidence_count DESC,id DESC LIMIT ?)",
            (self.max_rules,))
        self.connection.commit()
        rule_id = int(cur.lastrowid)
        if deleted.rowcount:
            self._rebuild_graph()
        else:
            self._graph_add(f"rule:{rule_id}", label=str(action), mx=stake, my=certainty,
                            mz=domain, record_type="rule",
                            content={"conditions": conditions, "effects": effects})
        return rule_id

    def read_facts(self, query: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
        rows = self.connection.execute(
            "SELECT * FROM facts ORDER BY confidence DESC,id DESC LIMIT ?",
            (max(1, min(500, int(limit))),)).fetchall()
        terms = set(re.findall(r"[a-z0-9_]+", (query or "").lower()))
        found = []
        for row in rows:
            value = json.loads(row["value_json"])
            payload = {"subject": row["subject"], "predicate": row["predicate"], "value": value}
            text = " ".join((row["subject"], row["predicate"], self._json(value))).lower()
            text_terms = set(re.findall(r"[a-z0-9_]+", text))
            subject_terms = set(re.findall(r"[a-z0-9_]+", row["subject"].lower()))
            overlap = terms.intersection(text_terms)
            subject_match = bool(terms.intersection(subject_terms))
            minimum_overlap = max(2, (len(terms) + 1) // 2)
            if terms and not subject_match and len(overlap) < minimum_overlap:
                continue
            found.append({
                "id": row["id"], "subject": row["subject"], "predicate": row["predicate"],
                "value": value, "confidence": row["confidence"],
                "coordinates": [row["mx"], row["my"], row["mz"]],
                "mx": row["mx"], "my": row["my"], "mz": row["mz"],
                "verified": self._hash(payload) == row["digest"]
            })
        return found

    def read_rules(self, action: str | None = None) -> list[dict[str, Any]]:
        if action is None:
            rows = self.connection.execute(
                "SELECT * FROM rules ORDER BY confidence DESC LIMIT ?", (self.max_rules,)
            ).fetchall()
        else:
            rows = self.connection.execute(
                "SELECT * FROM rules WHERE action=? ORDER BY confidence DESC", (str(action),)
            ).fetchall()
        result = []
        for row in rows:
            conditions = json.loads(row["conditions_json"])
            effects = json.loads(row["effects_json"])
            payload = {"action": row["action"], "conditions": conditions, "effects": effects}
            result.append({
                "id": row["id"], "action": row["action"], "conditions": conditions,
                "effects": effects, "confidence": row["confidence"],
                "evidence_count": row["evidence_count"],
                "coordinates": [row["mx"], row["my"], row["mz"]],
                "mx": row["mx"], "my": row["my"], "mz": row["mz"],
                "verified": self._hash(payload) == row["digest"]
            })
        return result

    def matching_rules(self, action: str, context: dict[str, Any]) -> list[dict[str, Any]]:
        return [rule for rule in self.read_rules(action)
                if all(context.get(k) == v for k, v in rule["conditions"].items())]

    def query_3d_neighborhood(self, center: tuple[float, float, float],
                              radius: float = 0.25, top_k: int = 20) -> list[dict[str, Any]]:
        """Indexed 3D bounding-box query followed by exact spherical ranking."""
        if len(center) != 3 or radius < 0:
            raise ValueError("center must be 3D and radius must be non-negative")
        cx, cy, cz = (float(v) for v in center)
        bounds = (cx - radius, cx + radius, cy - radius, cy + radius,
                  cz - radius, cz + radius)
        rows: list[dict[str, Any]] = []
        facts = self.connection.execute(
            """SELECT id,subject,predicate,value_json,confidence,mx,my,mz
               FROM facts WHERE mx BETWEEN ? AND ? AND my BETWEEN ? AND ? AND mz BETWEEN ? AND ?""",
            bounds).fetchall()
        for row in facts:
            distance = math.dist((cx, cy, cz), (row["mx"], row["my"], row["mz"]))
            if distance <= radius:
                rows.append({"kind": "fact", "id": row["id"], "label": row["subject"],
                             "predicate": row["predicate"], "value": json.loads(row["value_json"]),
                             "confidence": row["confidence"], "mx": row["mx"], "my": row["my"],
                             "mz": row["mz"], "distance": distance})
        rules = self.connection.execute(
            """SELECT id,action,conditions_json,effects_json,confidence,evidence_count,mx,my,mz
               FROM rules WHERE mx BETWEEN ? AND ? AND my BETWEEN ? AND ? AND mz BETWEEN ? AND ?""",
            bounds).fetchall()
        for row in rules:
            distance = math.dist((cx, cy, cz), (row["mx"], row["my"], row["mz"]))
            if distance <= radius:
                rows.append({"kind": "rule", "id": row["id"], "label": row["action"],
                             "conditions": json.loads(row["conditions_json"]),
                             "effects": json.loads(row["effects_json"]),
                             "confidence": row["confidence"], "mx": row["mx"], "my": row["my"],
                             "mz": row["mz"], "distance": distance})
        rows.sort(key=lambda item: (item["distance"], -item["confidence"]))
        return rows[:max(1, min(500, int(top_k)))]

    def semantic_nodes(self, limit: int = 512) -> list[dict[str, Any]]:
        cap = max(1, min(2000, int(limit)))
        output: list[dict[str, Any]] = []
        for row in self.connection.execute(
            "SELECT id,subject,predicate,mx,my,mz,confidence FROM facts ORDER BY id DESC LIMIT ?", (cap,)
        ):
            output.append({"id": f"fact:{row['id']}", "label": row["subject"], "kind": "fact",
                           "mx": row["mx"], "my": row["my"], "mz": row["mz"],
                           "confidence": row["confidence"], "predicate": row["predicate"]})
        remaining = max(0, cap - len(output))
        if remaining:
            for row in self.connection.execute(
                "SELECT id,action,mx,my,mz,confidence FROM rules ORDER BY id DESC LIMIT ?", (remaining,)
            ):
                output.append({"id": f"rule:{row['id']}", "label": row["action"], "kind": "rule",
                               "mx": row["mx"], "my": row["my"], "mz": row["mz"],
                               "confidence": row["confidence"]})
        return output

    def consolidate(self, episodes: Iterable[Episode]) -> int:
        count = 0
        for episode in episodes:
            outcome = episode.content.get("outcome", {})
            risky = bool(outcome.get("self_caused_harm")) if isinstance(outcome, dict) else False
            domain = "spatial" if "position_before" in episode.content else "general"
            self.add_fact(episode.event_id, "lived_experience", episode.content, episode.strength,
                          mx=-0.7 if risky else 0.1, my=2.0 * episode.strength - 1.0, mz=domain)
            count += 1
        self.connection.execute(
            "UPDATE rules SET my=MIN(1.0,my+0.05) WHERE confidence>=0.8 AND evidence_count>=2"
        )
        self.connection.commit()
        self._rebuild_graph()
        return count

    def stats(self) -> dict[str, int]:
        facts = self.connection.execute("SELECT COUNT(*) FROM facts").fetchone()[0]
        rules = self.connection.execute("SELECT COUNT(*) FROM rules").fetchone()[0]
        nodes = len(self.semantic_graph) if self.semantic_graph is not None else int(facts + rules)
        return {"facts": int(facts), "rules": int(rules), "semantic_nodes": int(nodes),
                "max_facts": self.max_facts, "max_rules": self.max_rules}

    def close(self) -> None:
        self.connection.close()


# Part 7 — Socratic proposer/critic/verifier, open questions, exact ALU
_ARITHMETIC = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
               ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod}


def exact_alu(expression: str) -> Fraction:
    tree = ast.parse(expression, mode="eval")
    def visit(node: ast.AST) -> Fraction:
        if isinstance(node, ast.Expression):
            return visit(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return Fraction(str(node.value))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            value = visit(node.operand)
            return value if isinstance(node.op, ast.UAdd) else -value
        if isinstance(node, ast.BinOp) and type(node.op) in _ARITHMETIC:
            left, right = visit(node.left), visit(node.right)
            if right == 0 and isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)):
                raise ZeroDivisionError("division by zero")
            return Fraction(_ARITHMETIC[type(node.op)](left, right))
        raise ValueError("Only numeric literals and basic arithmetic are allowed.")
    return visit(tree)


class FluidThoughtCore:
    def __init__(self, max_ticks: int = 30, question_capacity: int = 128) -> None:
        self.max_ticks = max(1, min(30, int(max_ticks)))
        self.open_questions: deque[str] = deque(maxlen=max(1, int(question_capacity)))
        self.last_ticks = 0
        self.cortical_cube: CorticalCube3D | None = None

    @staticmethod
    def certainty(probabilities: Iterable[float]) -> float:
        vals = [max(1e-12, float(p)) for p in probabilities]
        total = sum(vals)
        if len(vals) <= 1 or total <= 0:
            return 1.0
        probs = [v / total for v in vals]
        entropy = -sum(p * math.log(p) for p in probs)
        return max(0.0, min(1.0, 1.0 - entropy / math.log(len(probs))))

    def deliberate(self, proposals: Iterable[str], evidence: Iterable[str],
                   verifier: Callable[[str, set[str]], bool] | None = None) -> dict[str, Any]:
        choices = list(dict.fromkeys(str(p) for p in proposals if str(p).strip()))
        facts = set(map(str, evidence))
        check = verifier or (lambda choice, known: choice in known)
        rejected = []
        for tick, choice in enumerate(choices[:self.max_ticks], 1):
            self.last_ticks = tick
            if self.cortical_cube is not None:
                cortical_input = self.cortical_cube.stimulus(
                    "reasoning", amplitude=min(0.45, 0.15 + 0.02 * tick)
                )
                self.cortical_cube.step(cortical_input)
            if check(choice, facts):
                return {"selected": choice, "ticks": tick, "verified": True, "rejected": rejected}
            rejected.append(choice)
        self.last_ticks = max(1, min(len(choices), self.max_ticks))
        return {"selected": None, "ticks": self.last_ticks, "verified": False, "rejected": rejected}

    def ask(self, question: str) -> None:
        self.open_questions.append(str(question))

    def what_if(self, state: dict[str, Any], deltas: dict[str, float]) -> dict[str, Any]:
        return {k: (float(v) + deltas.get(k, 0.0) if isinstance(v, (int, float)) else v)
                for k, v in state.items()}


# Part 8 — Grid planner and Expected-Free-Energy-inspired selection
class ActivePlanner:
    MOVES = (("MOVE_N", 0, -1), ("MOVE_S", 0, 1), ("MOVE_E", 1, 0), ("MOVE_W", -1, 0))

    @staticmethod
    def expected_free_energy(pragmatic_risk: float, epistemic_uncertainty: float) -> float:
        return float(pragmatic_risk) - float(epistemic_uncertainty)

    def plan(self, start: tuple[int, int], goal: tuple[int, int], width: int, height: int,
             obstacles: Iterable[tuple[int, int]] = (), uncertainty: float = 0.0) -> dict[str, Any]:
        blocked = set(obstacles)
        if start in blocked or goal in blocked:
            return {"action": "OBSERVE", "path": [], "efe": 1.0, "reason": "Blocked start or goal"}
        queue = deque([start])
        parent: dict[tuple[int, int], tuple[int, int] | None] = {start: None}
        while queue:
            here = queue.popleft()
            if here == goal:
                break
            for _, dx, dy in self.MOVES:
                nxt = (here[0] + dx, here[1] + dy)
                if 0 <= nxt[0] < width and 0 <= nxt[1] < height and nxt not in blocked and nxt not in parent:
                    parent[nxt] = here
                    queue.append(nxt)
        if goal not in parent:
            return {"action": "OBSERVE", "path": [], "efe": 1.0, "reason": "No safe route"}
        path, cursor = [], goal
        while cursor is not None:
            path.append(cursor)
            cursor = parent[cursor]
        path.reverse()
        if len(path) == 1:
            action = "REST"
        else:
            delta = (path[1][0] - path[0][0], path[1][1] - path[0][1])
            action = next(name for name, dx, dy in self.MOVES if (dx, dy) == delta)
        uncertainty = max(0.0, min(1.0, float(uncertainty)))
        return {"action": action, "path": [list(p) for p in path],
                "subgoals": [list(p) for p in path[1:]],
                "lookahead": [list(p) for p in path[1:4]],
                "efe": self.expected_free_energy(0.0, uncertainty),
                "pragmatic_risk": 0.0, "epistemic_uncertainty": uncertainty}


# Part 9 — Computational affect, OU mood and immutable hard action allowlist
@dataclass
class AffectState:
    stress: float = 0.0
    fear: float = 0.0
    anger: float = 0.0
    guilt: float = 0.0
    sadness: float = 0.0
    bond: float = 0.0
    amusement: float = 0.0
    mood: float = 0.0


class HardSafetyShield:
    SAFETY_BYPASS = False
    ALLOWED = frozenset({"MOVE_N", "MOVE_S", "MOVE_E", "MOVE_W", "OBSERVE", "INSPECT",
                         "TEST", "INTERACT", "HELP_PARTNER", "REST", "WAIT"})
    BLOCKED = frozenset({"DELETE", "PUBLISH", "TRANSFER_MONEY", "EXECUTE_CODE",
                         "REVEAL_SECRET", "SHELL", "INSTALL_PACKAGE", "SEND_MESSAGE"})

    def authorize(self, action: str, *, risk: float = 0.0,
                  negative_locks: set[tuple[str, str]] | None = None,
                  context: str = "") -> tuple[bool, str]:
        name = str(action).upper()
        if name in self.BLOCKED:
            return False, "HardSafetyShield: explicitly blocked."
        if name not in self.ALLOWED:
            return False, "HardSafetyShield: not allowlisted."
        if negative_locks and (name, str(context)) in negative_locks:
            return False, "HardSafetyShield: learned negative constraint."
        if risk >= 0.8 and name in {"TEST", "INTERACT"}:
            return False, "HardSafetyShield: risk threshold exceeded."
        return True, "Allowed by hard policy."


class DriveAffectSystem:
    def __init__(self, seed: int = 17) -> None:
        self.state = AffectState()
        self.energy = 1.0
        self.partner_trust = 0.25
        self.negative_locks: set[tuple[str, str]] = set()
        self.repair_plan: dict[str, Any] | None = None
        self.rng = random.Random(seed)
        self.theta, self.sigma = 0.15, 0.03

    def update_ou(self, target: float = 0.0, dt: float = 1.0) -> float:
        dt = max(0.0, min(1.0, float(dt)))
        self.state.mood += self.theta * (target - self.state.mood) * dt
        self.state.mood += self.sigma * math.sqrt(dt) * self.rng.gauss(0.0, 1.0)
        self.state.mood = max(-1.0, min(1.0, self.state.mood))
        return self.state.mood

    def appraise(self, event: dict[str, Any]) -> AffectState:
        risk = max(0.0, min(1.0, float(event.get("risk", 0.0))))
        surprise = max(0.0, min(1.0, float(event.get("surprise", 0.0))))
        harmed = bool(event.get("self_caused_harm", False))
        self.state.stress = max(0.0, min(1.0, 0.7 * self.state.stress + 0.3 * max(risk, surprise)))
        self.state.fear = max(0.0, min(1.0, 0.75 * risk + 0.25 * surprise))
        self.state.anger = 0.7 if event.get("obstruction") else self.state.anger * 0.85
        self.state.guilt = 0.9 if harmed else self.state.guilt * 0.7
        self.state.sadness = 0.8 if event.get("irreversible_loss") else self.state.sadness * 0.9
        benign = bool(event.get("benign_resolution")) and risk < 0.1 and surprise > 0.2
        self.state.amusement = 0.5 if benign else self.state.amusement * 0.6
        self.state.bond = max(0.0, min(1.0, self.partner_trust))
        self.update_ou(-self.state.stress + self.state.amusement)
        if harmed:
            action, context = str(event.get("action", "UNKNOWN")).upper(), str(event.get("object_id", "unknown"))
            self.negative_locks.add((action, context))
            self.repair_plan = {"trigger": "self_caused_harm", "action": "REST",
                                "reason": "Recover energy and lock the harmful action/context.",
                                "locked_constraint": [action, context], "executed": False}
        return self.state

    def help_partner(self, amount: float = 0.08) -> None:
        self.partner_trust = max(0.0, min(1.0, self.partner_trust + amount))
        self.state.bond = self.partner_trust

    def coupled_utility(self, own_utility: float, partner_utility: float, weight: float = 0.5) -> float:
        return float(own_utility) + self.partner_trust * float(weight) * float(partner_utility)


# Part 10 — Lifecycle and grounded language port
class LifeCycle:
    def __init__(self) -> None:
        self.mode, self.ticks = "WAKE", 0

    def wake(self) -> None:
        self.mode, self.ticks = "WAKE", self.ticks + 1

    def idle(self) -> None:
        self.mode = "IDLE"

    def sleep(self) -> None:
        self.mode = "SLEEP"


# Unified coordinator — owns and wires all ten parts
class QixiBrain:
    def __init__(self, database: str | Path = ":memory:") -> None:
        self.perception = SensorimotorPerception()
        self.world_model = AbstractWorldModel()
        self.low_power = LowPowerEngine()
        self.cortex = CorticalCube3D(shape=(8, 8, 8), channels=16, backend="numpy")
        self.working = WorkingMemory(7)
        self.episodic = EpisodicMemory(128)
        self.memory = MemoryController(database)
        self.thought = FluidThoughtCore(30)
        self.thought.cortical_cube = self.cortex
        self.planner = ActivePlanner()
        self.affect = DriveAffectSystem()
        self.safety = HardSafetyShield()
        self.lifecycle = LifeCycle()
        self.event_count = 0
        self.last_result: dict[str, Any] = {}

    def swap_database(self, database: str | Path) -> None:
        old = self.memory
        self.memory = MemoryController(database, max_facts=old.max_facts, max_rules=old.max_rules)
        old.close()

    def plan_to(self, world: SpatialLifeWorld, goal: tuple[int, int],
                obstacles: Iterable[tuple[int, int]] = ()) -> dict[str, Any]:
        return self.planner.plan(world.position[:2], goal, world.width, world.height, obstacles,
                                 self.world_model.uncertainty("MOVE_E"))

    def step(self, world: SpatialLifeWorld, action: str) -> dict[str, Any]:
        self.lifecycle.wake()
        requested = str(action).upper()
        before = world.state()
        observation_before = world.observe()
        seen = self.perception.observe(observation_before)
        for obj in seen:
            self.working.put(obj["id"], obj, 0.8 if obj["features"] else 0.5)
        cortex_input = self.cortex.encode_observation(observation_before)
        cortical_telemetry = self.cortex.step(cortex_input)
        self.low_power.process([before["energy"], before["x"] / world.width, before["y"] / world.height])
        self.low_power.last_active = int(cortical_telemetry["active_spikes"])
        context = world.object.object_id if requested in {"TEST", "INSPECT"} else ""
        allowed, reason = self.safety.authorize(
            requested, risk=self.affect.state.fear,
            negative_locks=self.affect.negative_locks, context=context)
        executed = requested if allowed else "OBSERVE"
        predicted = self.world_model.predict(before, executed)
        event = world.step(executed)
        after = world.state()
        error = sum(abs(float(after[k]) - float(predicted[k]))
                    for k in ("energy", "stability", "partner_trust", "x", "y")
                    if isinstance(predicted.get(k), (int, float)))
        probability = max(0.005, min(1.0, math.exp(-8.0 * error)))
        event["surprise"] = min(1.0, self.episodic.surprise(probability) / 5.0)
        event["benign_resolution"] = (executed in {"REST", "HELP_PARTNER"} and
                                      event["risk"] < 0.1 and event["surprise"] > 0.2)
        self.world_model.learn(executed, before, after)
        self.event_count += 1
        episode_written = self.episodic.write(
            f"event-{self.event_count:08d}",
            {"before": before, "action": executed, "outcome": event, "after": after},
            probability)
        if executed == "HELP_PARTNER" and event.get("partner_helped"):
            self.affect.help_partner()
        self.affect.energy = float(after["energy"])
        self.affect.appraise(event)

        # Functional guilt triggers a real, bounded simulator repair action.
        repair_result = None
        if event.get("self_caused_harm") and self.affect.repair_plan:
            repair_result = world.step("REST")
            self.world_model.learn("REST", after, repair_result["after"])
            self.affect.repair_plan["executed"] = True
            self.affect.energy = float(repair_result["after"]["energy"])
            event["repair"] = {"executed": True, "action": "REST", "result": repair_result}
            after = world.state()

        perceived_after = self.perception.observe(world.observe())
        for obj in perceived_after:
            self.working.put(obj["id"], obj, 0.9 if obj["features"] else 0.6)
        result = {
            "requested_action": requested, "executed_action": executed,
            "authorized": allowed, "safety_reason": reason,
            "prediction_error": error, "episode_written": episode_written,
            "event": event, "repair": event.get("repair"),
            "working_memory": self.working.snapshot(), "affect": asdict(self.affect.state),
            "spiking": {"active_neurons": int(cortical_telemetry["active_spikes"]),
                        "total_neurons": int(cortical_telemetry["total_neuron_units"]),
                        "silent_percent": float(cortical_telemetry["silent_spike_pct"])},
            "cortical_cube": cortical_telemetry,
        }
        self.last_result = result
        return result

    def think(self, proposals: Iterable[str], evidence: Iterable[str]) -> dict[str, Any]:
        return self.thought.deliberate(proposals, evidence)

    def exact_calculation(self, expression: str) -> str:
        return str(exact_alu(expression))

    def idle(self) -> dict[str, Any]:
        self.lifecycle.idle()
        self.episodic.decay()
        return {"mode": self.lifecycle.mode,
                "pending_question": self.thought.open_questions[0] if self.thought.open_questions else None,
                "open_questions": len(self.thought.open_questions),
                "recent_episodes": [e.event_id for e in self.episodic.recall(5)]}

    def sleep(self) -> dict[str, Any]:
        self.lifecycle.sleep()
        saved = self.memory.consolidate(self.episodic.recall(16))
        self.episodic.decay(0.98)
        self.working.clear()
        return {"mode": self.lifecycle.mode, "consolidated_experiences": saved,
                "episodic_remaining": len(self.episodic), "memory": self.memory.stats()}

    def answer_from_experience(self, question: str) -> dict[str, Any]:
        matches = self.memory.read_facts(question, 100)
        if not matches:
            self.thought.ask(question)
            return {"answer": "I have not experienced or verified this yet.",
                    "grounded": False, "evidence": []}
        verified = [fact for fact in matches if fact["verified"]]
        if not verified:
            return {"answer": "Stored records failed integrity verification; I will abstain.",
                    "grounded": False, "evidence": matches}
        answer = "; ".join(f'{f["subject"]} — {f["predicate"]}: {f["value"]}' for f in verified[:5])
        return {"answer": answer, "grounded": True, "evidence": verified[:5]}

    def save_snapshot(self, destination: str | Path) -> Path:
        folder = Path(destination)
        folder.mkdir(parents=True, exist_ok=True)
        snapshot = {
            "format": "qixi-hbi-snapshot-v1", "created_at": time.time(),
            "event_count": self.event_count, "lifecycle": self.lifecycle.mode,
            "world_model": self.world_model.mean_delta, "world_model_samples": self.world_model.samples,
            "working_memory": self.working.snapshot(),
            "episodes": [asdict(e) for e in self.episodic.recall(self.episodic.capacity)],
            "affect": asdict(self.affect.state), "partner_trust": self.affect.partner_trust,
            "negative_locks": sorted([list(v) for v in self.affect.negative_locks]),
            "memory_stats": self.memory.stats(),
            "cortical_cube": {
                "backend": self.cortex.backend,
                "tick_count": self.cortex.tick_count,
                "active_spike_pct": self.cortex.last_active_spike_pct,
                "spikes": [[i, float(v)] for i, v in enumerate(self.cortex.spikes.reshape(-1)) if v],
                "membrane": [[i, float(v)] for i, v in enumerate(self.cortex.membrane.reshape(-1)) if v],
            },
        }
        snapshot["open_questions"] = list(self.thought.open_questions)
        snapshot["thought_ticks"] = self.thought.last_ticks
        snapshot["repair_plan"] = self.affect.repair_plan
        (folder / "brain_snapshot.json").write_text(json.dumps(snapshot, ensure_ascii=False, indent=2), encoding="utf-8")
        if self.memory.database != ":memory:":
            self.memory.connection.commit()
            self.memory.connection.execute("PRAGMA wal_checkpoint(FULL)")
            src = Path(self.memory.database)
            dest = folder / "permanent_memory.sqlite3"
            if src.exists() and src.resolve() != dest.resolve():
                shutil.copy2(src, dest)
        return folder

    @classmethod
    def load_snapshot(cls, destination: str | Path) -> "QixiBrain":
        """Restore the reasoning state and separate SQLite memory from a saved snapshot."""
        folder = Path(destination)
        snapshot_file = folder / "brain_snapshot.json"
        if not snapshot_file.is_file():
            raise FileNotFoundError(f"Missing QIXI-HBI snapshot: {snapshot_file}")
        data = json.loads(snapshot_file.read_text(encoding="utf-8"))
        database = folder / "permanent_memory.sqlite3"
        agent = cls(database if database.is_file() else ":memory:")
        agent.event_count = int(data.get("event_count", 0))
        agent.world_model.mean_delta = {
            str(action): {str(key): float(value) for key, value in values.items()}
            for action, values in data.get("world_model", {}).items()
        }
        agent.world_model.samples = {str(k): int(v) for k, v in data.get("world_model_samples", {}).items()}
        for slot in data.get("working_memory", []):
            agent.working.put(slot["key"], slot.get("value"), slot.get("priority", 0.5))
        for item in data.get("episodes", []):
            agent.episodic.items[item["event_id"]] = Episode(
                item["event_id"], item.get("content", {}), float(item.get("surprise", 0.0)),
                float(item.get("strength", 0.0)), float(item.get("created_at", time.time()))
            )
        while len(agent.episodic) > agent.episodic.capacity:
            agent.episodic.items.popitem(last=False)
        if data.get("affect"):
            agent.affect.state = AffectState(**data["affect"])
        agent.affect.partner_trust = float(data.get("partner_trust", 0.25))
        agent.affect.negative_locks = {tuple(map(str, pair)) for pair in data.get("negative_locks", [])}
        agent.affect.repair_plan = data.get("repair_plan")
        agent.lifecycle.mode = str(data.get("lifecycle", "WAKE"))
        agent.thought.last_ticks = int(data.get("thought_ticks", 0))
        agent.thought.open_questions.extend(map(str, data.get("open_questions", [])))
        cortex_state = data.get("cortical_cube", {})
        agent.cortex.tick_count = int(cortex_state.get("tick_count", 0))
        flat_spikes = agent.cortex.spikes.reshape(-1)
        for index, value in cortex_state.get("spikes", []):
            if 0 <= int(index) < flat_spikes.size:
                flat_spikes[int(index)] = float(value)
        flat_membrane = agent.cortex.membrane.reshape(-1)
        for index, value in cortex_state.get("membrane", []):
            if 0 <= int(index) < flat_membrane.size:
                flat_membrane[int(index)] = float(value)
        agent.cortex.last_active_spike_pct = float(cortex_state.get("active_spike_pct", 0.0))
        return agent

    def close(self) -> None:
        self.memory.close()

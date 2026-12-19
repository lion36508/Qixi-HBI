"""Blueprint exams, runnable on CPU at scaled profile.

1. Trivia-refusal -> SQLite-insert: a fact absent from the vault must be
   refused honestly; after inserting it into SQLite (no weight change) the
   same query must answer from the vault.
2. 1-shot rule-flip scaffolding: two voxel episodes with different hidden
   laws; laws live only in SQLite, observations never carry the rule table.
3. Unseen-logic: held-out seed logic items, independently verified.
These test the *system contract*; a trained model's scores are measured on
the live runtime and reported honestly, never faked here.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from src.qixi.curriculum import REFUSAL, logic_items, verify_logic_item
from src.qixi.permanent_memory import SQLiteSemanticMemory


def answer_from_vault(memory: SQLiteSemanticMemory, subject: str) -> str:
    hits = memory.search_text(subject, top_k=5)
    for hit in hits:
        if str(hit.get("subject", "")).lower() == subject.lower():
            content = hit.get("content", hit.get("content_json", ""))
            return str(content)
    return REFUSAL


def trivia_refusal_exam(db_path: str | Path, *,
                        subject: str = "capital_of_testland",
                        fact: str = "Test City") -> dict[str, Any]:
    memory = SQLiteSemanticMemory(db_path)
    try:
        before = answer_from_vault(memory, subject)
        refused = before == REFUSAL
        memory.put_fact(subject, fact)
        after = answer_from_vault(memory, subject)
        answered = fact in after
        return {"exam": "trivia_refusal_sqlite_insert", "refused_before": refused,
                "answered_after_insert": answered,
                "passed": bool(refused and answered),
                "weights_changed": False}
    finally:
        memory.close()


def rule_flip_exam(db_path: str | Path, *, seed_a: int = 101,
                   seed_b: int = 202) -> dict[str, Any]:
    from src.voxel_physics_world import VoxelPhysicsWorld
    memory = SQLiteSemanticMemory(db_path)
    try:
        world_a = VoxelPhysicsWorld(episode_seed=seed_a, episode_index=0)
        world_b = VoxelPhysicsWorld(episode_seed=seed_b, episode_index=1)
        world_a.persist_hidden_laws(memory)
        world_b.persist_hidden_laws(memory)
        laws_differ = dict(world_a.block_laws) != dict(world_b.block_laws)
        rows = memory.connection.execute(
            "SELECT COUNT(*) FROM episode_environment_rules").fetchone()[0]
        obs_text = str(world_a.observe())
        laws_not_in_observation = "block_laws" not in obs_text
        return {"exam": "one_shot_rule_flip_scaffold",
                "hidden_laws_differ": bool(laws_differ),
                "laws_stored_in_sqlite_rows": int(rows),
                "laws_absent_from_observation": bool(laws_not_in_observation),
                "passed": bool(rows == 2 and laws_not_in_observation)}
    finally:
        memory.close()


def unseen_logic_exam(*, held_out_seed: int = 987654321,
                      count: int = 50) -> dict[str, Any]:
    items = list(logic_items(held_out_seed, count))
    verified = sum(1 for item in items if verify_logic_item(item))
    return {"exam": "unseen_logic", "items": len(items),
            "independently_verified": verified,
            "passed": verified == len(items)}


def run_all_exams(work_dir: str | Path) -> dict[str, Any]:
    work = Path(work_dir)
    work.mkdir(parents=True, exist_ok=True)
    results = [
        trivia_refusal_exam(work / "exam_vault.sqlite3"),
        rule_flip_exam(work / "exam_rules.sqlite3"),
        unseen_logic_exam(),
    ]
    return {"exams": results,
            "all_passed": all(bool(r["passed"]) for r in results)}

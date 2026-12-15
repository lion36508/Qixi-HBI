"""Part 10: Qixi-HBI orchestration, wake/idle/sleep and grounded language port.

Run: python 10_life_loop_and_lang.py
The demo uses a tiny synthetic 2D world; no camera, microphone or network is used.
"""
from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path
from typing import Any


def _module(name: str):
    root = str(Path(__file__).resolve().parent)
    if root not in sys.path:
        sys.path.insert(0, root)
    return importlib.import_module(name)


Perception = _module("01_perception_frames").SensorimotorPerception
WorldModel = _module("02_world_predictor").AbstractWorldModel
WorkingBuffer = _module("04_working_buffer").WorkingBuffer
EpisodicMemory = _module("05_episodic_forgetting").EpisodicMemory
PermanentGraph = _module("06_permanent_graph").PermanentGraph
ThoughtCore = _module("07_fluid_thought_core").FluidThoughtCore
Planner = _module("08_active_planner").ActivePlanner
GridPoint = _module("08_active_planner").GridPoint
Safety = _module("09_drives_affect_safety").DriveAffectSafety
Appraisal = _module("09_drives_affect_safety").Appraisal


class QixiHBI:
    def __init__(self, database: str = "qixi_hbi.sqlite3") -> None:
        self.perception = Perception()
        self.world_model = WorldModel()
        self.working = WorkingBuffer(capacity=6)
        self.episodes = EpisodicMemory(capacity=256)
        self.graph = PermanentGraph(database)
        self.thought = ThoughtCore(max_ticks=12)
        self.planner = Planner()
        self.safety = Safety()
        self.lifecycle = "WAKE"
        self.open_questions: list[str] = []

    def wake_step(self, objects: list[dict[str, Any]], *,
                  pose: tuple[float, float, float] = (0.0, 0.0, 0.0),
                  goal: tuple[int, int] | None = None,
                  obstacles: list[tuple[int, int]] | None = None) -> dict[str, Any]:
        self.lifecycle = "WAKE"
        self.perception.set_pose(*pose)
        seen = self.perception.observe(objects)
        for item in seen:
            self.working.put(
                item.object_id, item.to_dict(),
                priority=item.confidence,
            )
        plan = None
        if goal is not None:
            start = GridPoint(round(pose[0]), round(pose[1]))
            target = GridPoint(*goal)
            blocked = [GridPoint(*point) for point in (obstacles or [])]
            plan = self.planner.choose_action(start, target, blocked)
            approved, reason = self.safety.authorize(str(plan["action"]))
            plan["authorized"] = approved
            plan["safety_reason"] = reason
            if not approved:
                plan["action"] = "OBSERVE"
        return {
            "lifecycle": self.lifecycle,
            "observations": [item.to_dict() for item in seen],
            "working_memory": self.working.snapshot(),
            "plan": plan,
        }

    def learn_experience(self, event_id: str, action: str, before: dict[str, Any],
                         after: dict[str, Any], probability: float = 0.2) -> bool:
        self.world_model.learn(action, before, after)
        content = {"action": action, "before": before, "after": after}
        return self.episodes.write(event_id, content, probability)

    def answer_from_memory(self, question: str) -> dict[str, Any]:
        """Return stored evidence only; explicitly abstain when no fact is found."""
        tokens = {word.lower().strip(" ?.,!;:") for word in question.split() if len(word) > 2}
        facts = self.graph.find_facts(limit=100)
        matches = [
            fact for fact in facts
            if tokens.intersection(
                {word.lower() for word in str(fact["subject"]).split()} |
                {word.lower() for word in str(fact["predicate"]).split()} |
                {word.lower() for word in json.dumps(fact["value"], ensure_ascii=False).split()}
            )
        ]
        if not matches:
            self.open_questions.append(question)
            return {"answer": "मेरी स्थायी मेमोरी में इसका सत्यापित तथ्य नहीं मिला।",
                    "grounded": False, "evidence": []}
        best = matches[:5]
        return {
            "answer": "उपलब्ध संग्रहीत तथ्यों के अनुसार: " + "; ".join(
                f'{item["subject"]} — {item["predicate"]}: {item["value"]}' for item in best
            ),
            "grounded": all(item["verified"] for item in best),
            "evidence": best,
        }

    def idle(self) -> dict[str, Any]:
        self.lifecycle = "IDLE"
        self.episodes.decay()
        return {"lifecycle": self.lifecycle, "open_questions": self.open_questions[:10],
                "recent_episodes": self.episodes.recall(5)}

    def sleep(self) -> dict[str, Any]:
        self.lifecycle = "SLEEP"
        saved = 0
        # Episodes are archived as experiences, not promoted to universal causal laws.
        for episode in self.episodes.recall(10):
            self.graph.add_fact(
                subject=episode["event_id"],
                predicate="observed_experience",
                value=episode["content"],
                confidence=min(1.0, episode["strength"]),
            )
            saved += 1
        self.episodes.decay()
        self.working.clear()
        return {"lifecycle": self.lifecycle, "archived_experiences": saved,
                "remaining_episodes": len(self.episodes)}

    def close(self) -> None:
        self.graph.close()


def demo() -> None:
    agent = QixiHBI(":memory:")
    try:
        print(json.dumps(agent.wake_step(
            [{"id": "unknown-object", "position": {"x": 2, "y": 1},
              "features": {"shape": "round", "brightness": "high"}}],
            pose=(0, 0, 0), goal=(4, 1),
        ), ensure_ascii=False, indent=2))
        agent.learn_experience("event-001", "INSPECT",
                               {"energy": 1.0}, {"energy": 0.95}, probability=0.05)
        print(json.dumps(agent.idle(), ensure_ascii=False, indent=2))
        print(json.dumps(agent.sleep(), ensure_ascii=False, indent=2))
    finally:
        agent.close()


if __name__ == "__main__":
    demo()

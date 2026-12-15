"""Run the integrated QIXI-HBI simulation and save a portable snapshot."""
from __future__ import annotations
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from src.qixi_legacy import QixiBrain, SpatialLifeWorld


def main() -> int:
    output = ROOT / "artifacts" / "qixi_brain_v1"
    output.mkdir(parents=True, exist_ok=True)
    brain = QixiBrain(output / "permanent_memory.sqlite3")
    world = SpatialLifeWorld(start=(0, 0), object_position=(1, 0), flip_at=35)
    actions = ["MOVE_E", "INSPECT", "TEST", "HELP_PARTNER", "REST"] + (
        ["MOVE_S", "MOVE_N", "OBSERVE", "REST"] * 8 + ["TEST", "HELP_PARTNER", "REST"] * 8)
    log_path = output / "experience_log.jsonl"
    try:
        with log_path.open("w", encoding="utf-8") as stream:
            for index, action in enumerate(actions, 1):
                record = brain.step(world, action)
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
                if index % 16 == 0:
                    brain.idle()
        sleep = brain.sleep()
        brain.memory.add_fact("crystal", "observed_effect",
                              "A simulated TEST action changed the energy state in an observed trial", 0.8)
        known = brain.answer_from_experience("crystal observed_effect")
        unknown = brain.answer_from_experience("unknown nebula property")
        brain.save_snapshot(output)
        summary = {"steps": len(actions), "world": world.snapshot(), "sleep": sleep,
                   "grounded_known_query": known, "unknown_query": unknown,
                   "snapshot": str(output / "brain_snapshot.json"),
                   "experience_log": str(log_path)}
        (output / "run_summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    finally:
        brain.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

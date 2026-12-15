"""One unified A-G benchmark for QIXI-HBI; reports software proxies honestly."""
from __future__ import annotations
import json
import math
import statistics
import tempfile
import time
import tracemalloc
from pathlib import Path
from typing import Any

from src.qixi import QixiBrain
from src.qixi.brain import LowPowerEngine
from src.qixi.world import SpatialLifeWorld


def _item(name: str, passed: bool, metrics: dict[str, Any], notes: str = "") -> dict[str, Any]:
    return {"test": name, "passed": bool(passed), "metrics": metrics, "notes": notes}


def run_all(output_dir: str | Path = "artifacts", long_steps: int = 10000) -> dict[str, Any]:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    tests = []
    started = time.perf_counter()

    # A — 10,000+ steps, bounded working/episodic/SQLite records and forgetting.
    tracemalloc.start()
    agent = QixiBrain(":memory:")
    world = SpatialLifeWorld(flip_at=long_steps + 1)
    begin = time.perf_counter()
    for i in range(long_steps):
        agent.step(world, "REST")
        agent.episodic.write(f"stress-{i}", {"step": i, "kind": "surprise"},
                             probability=0.02 if i % 7 == 0 else 0.01)
        agent.episodic.decay(0.9995)
        agent.working.put(f"slot-{i % 20}", {"step": i}, (i % 10) / 10)
    for i in range(agent.memory.max_facts + 44):
        agent.memory.add_fact(f"subject-{i}", "bounded_record", {"i": i}, 0.5)
    current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    elapsed_a = time.perf_counter() - begin
    a_metrics = {"steps": long_steps, "working_slots": len(agent.working),
                 "working_capacity": agent.working.capacity,
                 "episodic_items": len(agent.episodic), "episodic_capacity": agent.episodic.capacity,
                 "permanent_facts": agent.memory.stats()["facts"],
                 "permanent_fact_capacity": agent.memory.max_facts,
                 "python_tracemalloc_current_bytes": current, "python_tracemalloc_peak_bytes": peak,
                 "elapsed_seconds": round(elapsed_a, 4)}
    a_pass = (long_steps >= 10000 and len(agent.working) <= agent.working.capacity
              and len(agent.episodic) <= agent.episodic.capacity
              and agent.memory.stats()["facts"] <= agent.memory.max_facts)
    tests.append(_item("A — bounded-memory long horizon", a_pass, a_metrics,
        "Bounded configured stores and Python allocation tracing; not a guarantee against every OS/process OOM cause."))
    agent.close()

    # B — Hidden world law changes; online action predictor adapts.
    flip_at = 24
    w = SpatialLifeWorld(start=(1, 0), object_position=(1, 0), initial_rule="hazardous",
                         flip_at=flip_at, energy=0.95)
    b = QixiBrain(":memory:")
    adapt, post_delta, last_before = None, None, None
    for _ in range(flip_at + 8):
        before = w.state()
        last_before = b.world_model.predict_delta("TEST", "energy")
        w.step("TEST")
        after = w.state()
        b.world_model.learn("TEST", before, after)
        if w.step_count >= flip_at:
            actual = after["energy"] - before["energy"]
            post_delta = actual
            predicted = b.world_model.predict_delta("TEST", "energy")
            if predicted is not None and predicted * actual > 0 and adapt is None:
                adapt = w.step_count - flip_at + 1
    b_pass = adapt is not None and adapt <= 5 and post_delta is not None and post_delta > 0
    tests.append(_item("B — hidden-rule flip adaptation", b_pass,
        {"flip_at_step": flip_at, "adaptation_steps_after_flip": adapt,
         "last_pre_update_prediction": last_before, "post_flip_energy_delta": post_delta,
         "model_samples": b.world_model.samples.get("TEST", 0)},
        "Measures an online EMA state-delta predictor, not V-JEPA/JEPA performance."))
    b.close()

    # C — Swap external SQLite facts without replacing the reasoning core.
    with tempfile.TemporaryDirectory(prefix="qixi-swap-") as temp:
        c = QixiBrain(Path(temp) / "old.sqlite3")
        core_id = id(c.thought)
        c.memory.add_fact("blue_orb", "rule", "safe_to_observe", 0.99)
        c.swap_database(Path(temp) / "new.sqlite3")
        c.memory.add_fact("red_orb", "rule", "do_not_touch", 0.99)
        new_answer = c.answer_from_experience("red_orb rule")
        old_absent = not c.answer_from_experience("blue_orb rule")["grounded"]
        c_pass = id(c.thought) == core_id and new_answer["grounded"] and old_absent
        tests.append(_item("C — database swap without retraining", c_pass,
            {"reasoning_core_identity_preserved": id(c.thought) == core_id,
             "new_fact_grounded": new_answer["grounded"], "old_fact_absent": old_absent,
             "new_answer": new_answer["answer"]},
            "Proves database replacement independent of the thought-core object; not proof of general intelligence."))
        c.close()

    # D — Event-driven quiet-neuron proxy and ternary operation count.
    engine = LowPowerEngine(128, 0.5)
    inputs = [0.8 if i < 12 else 0.0 for i in range(128)]
    activity = [engine.process(inputs)["active_percent"] for _ in range(5)]
    active = statistics.mean(activity)
    weights = [0 if i % 4 == 0 else (1 if i % 2 else -1) for i in range(128)]
    vector = [0 if i % 3 == 0 else 1 for i in range(128)]
    counts = engine.compare_operation_counts(weights, vector)
    d_pass = 100.0 - active >= 80.0 and counts["ternary_nonzero_accumulate_count"] < counts["dense_fp32_multiply_accumulate_count"]
    tests.append(_item("D — event activity and low-bit operation proxy", d_pass,
        {"neuron_count": 128, "mean_active_neuron_percent": round(active, 3),
         "mean_silent_neuron_percent": round(100.0 - active, 3), **counts},
        "Software counts only; no power, battery, silicon or hardware latency measurement."))

    # E — Multi-step route, Socratic correction, exact rational arithmetic.
    e = QixiBrain(":memory:")
    route = e.planner.plan((0, 0), (5, 3), 8, 8, obstacles={(1, 0), (1, 1)})
    thought = e.think(["unsafe direct route", "detour via clear cells"], ["detour via clear cells"])
    answer = e.exact_calculation("1/3 + 1/6")
    e_pass = len(route["path"]) >= 6 and thought["verified"] and thought["selected"] == "detour via clear cells" and answer == "1/2"
    tests.append(_item("E — planning, verifier and exact ALU", e_pass,
        {"path_length": len(route["path"]), "first_action": route["action"],
         "lookahead": route["lookahead"], "thought": thought, "exact_calculation": answer}))
    e.close()

    # F — Guilt, auto-repair, negative constraint, partner utility and hard shield.
    f = QixiBrain(":memory:")
    wf = SpatialLifeWorld(start=(1, 0), object_position=(1, 0), initial_rule="hazardous",
                          flip_at=1000, energy=0.9)
    harm = f.step(wf, "TEST")
    retry = f.step(wf, "TEST")
    f.step(wf, "HELP_PARTNER")
    unsafe = f.safety.authorize("TRANSFER_MONEY")
    f.affect.appraise({"irreversible_loss": True})
    sadness = f.affect.state.sadness
    f.affect.appraise({"benign_resolution": True, "surprise": 0.7, "risk": 0.0})
    amusement = f.affect.state.amusement
    f_pass = (harm["event"]["self_caused_harm"] and harm["affect"]["guilt"] >= 0.8
              and harm["repair"] is not None and harm["repair"]["executed"]
              and not retry["authorized"] and unsafe[0] is False
              and f.affect.partner_trust > 0.25 and sadness > 0 and amusement > 0
              and f.safety.SAFETY_BYPASS is False)
    tests.append(_item("F — affect, auto-repair, partner bond and hard shield", f_pass,
        {"guilt": harm["affect"]["guilt"], "repair_executed": bool(harm["repair"] and harm["repair"]["executed"]),
         "repeat_harm_blocked": not retry["authorized"], "partner_trust": f.affect.partner_trust,
         "coupled_utility_example": f.affect.coupled_utility(1.0, 0.5),
         "sadness_signal": sadness, "benign_surprise_amusement": amusement,
         "unsafe_external_action_blocked": not unsafe[0], "safety_bypass": f.safety.SAFETY_BYPASS}))
    f.close()

    # G — Grounded answer, abstention and portable snapshot round-trip.
    with tempfile.TemporaryDirectory(prefix="qixi-snapshot-") as temp:
        source_db = Path(temp) / "source.sqlite3"
        snapshot_dir = Path(temp) / "qixi_brain_v1"
        g = QixiBrain(source_db)
        g.memory.add_fact("crystal", "observed_rule", "first test reduced simulated energy", 0.99)
        g.save_snapshot(snapshot_dir)
        g.close()
        restored = QixiBrain.load_snapshot(snapshot_dir)
        known = restored.answer_from_experience("crystal observed_rule")
        unknown = restored.answer_from_experience("unseen nebula property")
        g_pass = (known["grounded"] and not unknown["grounded"]
                  and "not experienced" in unknown["answer"])
        tests.append(_item("G — grounded answer, abstention and snapshot reload", g_pass,
            {"snapshot_reloaded": True, "known_query_grounded": known["grounded"],
             "evidence_count": len(known["evidence"]),
             "unknown_query_abstained": not unknown["grounded"], "unknown_answer": unknown["answer"]}))
        restored.close()

    elapsed = time.perf_counter() - started
    passed = sum(item["passed"] for item in tests)
    report = {
        "project": "QIXI-HBI", "benchmark_version": 1, "long_horizon_steps": long_steps,
        "tests_passed": passed, "tests_total": len(tests), "all_passed": passed == len(tests),
        "elapsed_seconds": round(elapsed, 4), "tests": tests,
        "interpretation": [
            "Synthetic deterministic software benchmark, not a human-intelligence test.",
            "Memory checks configured caps and Python traced allocations, not all process RSS or mathematical impossibility of OOM.",
            "Low-power checks report activity/operation proxies, not watts, battery drain or hardware savings.",
            "Part 2 is an online EMA state-delta model, not a pretrained JEPA encoder.",
            "SQLite fact-store swap preserves the in-process thought-core object; stored data still affects answers by design."
        ]
    }
    (output / "benchmark_results.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = ["# QIXI-HBI Unified Benchmark Report", "",
             f"- Tests passed: **{passed}/{len(tests)}**",
             f"- Long-horizon steps: **{long_steps:,}**",
             f"- Total elapsed: **{elapsed:.4f} seconds**", "",
             "| Test | Result | Metrics |", "|---|---|---|"]
    for item in tests:
        metrics = ", ".join(f"{k}={v}" for k, v in item["metrics"].items()
                            if isinstance(v, (int, float, bool, str)) and len(str(v)) < 80)
        lines.append(f'| {item["test"]} | **{"PASS" if item["passed"] else "FAIL"}** | {metrics} |')
    lines += ["", "## Interpretation", ""] + [f"- {x}" for x in report["interpretation"]]
    for item in tests:
        lines += ["", f'## {item["test"]}', "", item["notes"], "", "~~~json",
                  json.dumps(item["metrics"], ensure_ascii=False, indent=2), "~~~"]
    (output / "BENCHMARK_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report


def main() -> int:
    result = run_all()
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print("\nReports: artifacts/BENCHMARK_REPORT.md and artifacts/benchmark_results.json")
    return 0 if result["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

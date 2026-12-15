"""One unified A-G benchmark for QIXI-HBI; reports software proxies honestly."""
from __future__ import annotations
import json
import math
import numpy as np
import statistics
import tempfile
import time
import tracemalloc
from pathlib import Path
from typing import Any

from src.qixi_legacy import QixiBrain
from src.qixi_legacy.brain import LowPowerEngine
from src.qixi_legacy.world import SpatialLifeWorld
from src.qixi_legacy.cortical_cube_3d import CorticalCube3D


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

    # H — 3D cortical cube, shortcut propagation, semantic coordinates and integration.
    cube = CorticalCube3D(shape=(8, 8, 8), channels=16, shortcut_fraction=0.05,
                          neighborhood=6, threshold=1.0, backend="numpy")
    active_samples = []
    all_active_samples = []
    for tick in range(16):
        stimulus = cube.stimulus("sensory", amplitude=0.75) if tick < 3 else None
        telemetry = cube.step(stimulus)
        all_active_samples.append(float(telemetry["active_spike_pct"]))
        if tick >= 5:
            active_samples.append(float(telemetry["active_spike_pct"]))
    mean_active_pct = statistics.mean(active_samples) if active_samples else 0.0
    peak_active_pct = max(all_active_samples) if all_active_samples else 0.0
    start_corner, goal_corner = (0, 0, 0), (7, 7, 7)
    hops_without = cube.shortest_path_hops(start_corner, goal_corner, include_shortcuts=False)
    hops_with = cube.shortest_path_hops(start_corner, goal_corner, include_shortcuts=True)
    dense_columns = cube.columns * cube.columns
    sparse_columns = cube.sparse_spatial_connections
    connection_reduction = 100.0 * (1.0 - sparse_columns / dense_columns)
    parameter_reduction = 100.0 * (1.0 - cube.parameter_count / dense_columns)

    # A QixiBrain world step must now tick the cortical cube.
    integrated = QixiBrain(":memory:")
    integrated_world = SpatialLifeWorld()
    integrated_result = integrated.step(integrated_world, "OBSERVE")
    integrated_cortex_wired = (
        integrated_result["cortical_cube"]["tick_count"] == integrated.cortex.tick_count
        and integrated.cortex.columns == 512
    )
    integrated.close()

    # Rule adaptation is checked in the same hidden-rule SpatialLifeWorld fixture.
    adaptation_brain = QixiBrain(":memory:")
    adaptation_world = SpatialLifeWorld(
        start=(1, 0), object_position=(1, 0), initial_rule="hazardous",
        flip_at=8, energy=0.9
    )
    adaptation_steps = None
    for _ in range(16):
        before_h = adaptation_world.state()
        event_h = adaptation_world.step("TEST")
        after_h = adaptation_world.state()
        adaptation_brain.world_model.learn("TEST", before_h, after_h)
        adaptation_brain.cortex.step(
            adaptation_brain.cortex.encode_observation(event_h["observation"], surprise=0.2)
        )
        if adaptation_world.step_count >= adaptation_world.flip_at:
            actual_h = after_h["energy"] - before_h["energy"]
            predicted_h = adaptation_brain.world_model.predict_delta("TEST", "energy")
            if predicted_h is not None and predicted_h * actual_h > 0 and adaptation_steps is None:
                adaptation_steps = adaptation_world.step_count - adaptation_world.flip_at + 1

    # SQLite semantic coordinates, indexed neighbourhood lookup and sleep promotion.
    semantic = adaptation_brain.memory
    semantic.add_fact("hazard-zone", "observed-risk", "energy loss", confidence=0.95,
                      mx=-0.8, my=0.9, mz="spatial")
    semantic.add_rule("TEST", {"object": "hazard-zone"}, {"effect": "avoid"},
                      confidence=0.95, evidence_count=3, mx=-0.9, my=0.8, mz="spatial")
    nearby = semantic.query_3d_neighborhood((-0.85, 0.85, -1.0), radius=0.3, top_k=10)
    before_rule_my = semantic.read_rules("TEST")[0]["my"]
    semantic.consolidate([])
    after_rule_my = semantic.read_rules("TEST")[0]["my"]
    semantic_ok = (len(nearby) >= 2 and after_rule_my > before_rule_my
                   and semantic.stats()["semantic_nodes"] >= 2)
    adaptation_brain.close()

    hops_ok = hops_with is not None and hops_with <= 5 and hops_without is not None and hops_without >= 20
    peak_spike_observed = peak_active_pct > 0.0
    memory_ok = cube.parameter_count < dense_columns and cube.ternary_weight_bytes < cube.dense_baseline_weight_bytes
    h_pass = (
        cube.columns == 512
        and connection_reduction >= 90.0
        and parameter_reduction >= 90.0
        and memory_ok
        and mean_active_pct < 25.0
        and peak_spike_observed
        and hops_ok
        and integrated_cortex_wired
        and adaptation_steps is not None and adaptation_steps <= 4
        and semantic_ok
    )
    h_metrics = {
        "lattice": "8x8x8",
        "cortical_columns": cube.columns,
        "channels": cube.channels,
        "tensor_shape": telemetry["tensor_shape"],
        "dense_2d_column_connections": dense_columns,
        "local_6_neighbor_edges": cube.local_spatial_edges,
        "white_matter_shortcuts": len(cube.src_idx),
        "sparse_spatial_connections_total": sparse_columns,
        "connection_reduction_percent": round(connection_reduction, 4),
        "sparse_to_dense_connection_ratio": round(dense_columns / sparse_columns, 3),
        "shared_ternary_kernel_parameters": int(np.count_nonzero(cube.local_mask) * cube.channels**2),
        "shortcut_weight_parameters": len(cube.src_idx),
        "total_parameter_count": cube.parameter_count,
        "dense_fp32_weight_memory_kb": round(cube.dense_baseline_weight_bytes / 1024, 3),
        "ternary_2bit_packed_weight_memory_kb": round(cube.ternary_weight_bytes / 1024, 3),
        "parameter_reduction_percent": round(parameter_reduction, 4),
        "peak_active_spike_percent_during_stimulus": round(peak_active_pct, 6),
        "mean_active_spike_percent_all_ticks": round(statistics.mean(all_active_samples), 6),
        "active_spike_percent_steady_window": round(mean_active_pct, 6),
        "silent_spike_percent_steady_window": round(100.0 - mean_active_pct, 6),
        "corner_to_corner_graph_hops_without_shortcuts": hops_without,
        "corner_to_corner_graph_hops_with_shortcuts": hops_with,
        "task_rule_adaptation_steps_after_flip": adaptation_steps,
        "cortical_cube_wired_into_qixibrain": integrated_cortex_wired,
        "semantic_neighborhood_results": len(nearby),
        "semantic_graph_nodes": semantic_ok,
        "rule_certainty_my_before_sleep": before_rule_my,
        "rule_certainty_my_after_sleep": after_rule_my,
        "backend": cube.backend,
        "actual_numpy_weight_and_index_bytes": cube.telemetry()["actual_numpy_weight_and_index_bytes"],
        "state_buffer_bytes": cube.telemetry()["state_buffer_bytes"],
    }
    tests.append(_item("H — 3D cortical cube vs dense 2D baseline", h_pass, h_metrics,
        "Connection/parameter counts and LIF firing are software proxies. The graph-hop value is a shortest-path topology count, not measured signal latency. The 2-bit packed size is theoretical; actual NumPy array/index bytes are reported separately. No watts, actual CPU sparse-compute speedup, battery saving or 1 ms lookup guarantee is claimed."))

    elapsed = time.perf_counter() - started
    passed = sum(item["passed"] for item in tests)
    report = {
        "project": "QIXI-HBI", "benchmark_version": 2, "long_horizon_steps": long_steps, "suite": "A-H",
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

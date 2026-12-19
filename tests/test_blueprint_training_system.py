"""Blueprint system tests: ping-pong backup, curriculum, hardware, exams."""
import json
import sqlite3

import pytest
import torch

from src.qixi.backup_system import (BackupTrigger, EmergencySaveHook,
                                    PingPongBackup, zero_episodic_buffers)
from src.qixi.curriculum import (assert_no_trivia_source, curriculum_stream,
                                 evolutionary_episode, logic_items,
                                 validate_mix, verify_logic_item)
from src.qixi.exams import run_all_exams
from src.qixi.hardware import assert_peak_within_budget, detect_hardware


def _save(backup, step, value=b"x"):
    return backup.save(step=step,
                       write_checkpoint=lambda tmp: tmp.write_bytes(value * 100),
                       training_state={"profile": "15m"},
                       prior_state={"trust": [0.5]})


def test_ping_pong_alternates_and_pointer_verifies(tmp_path):
    backup = PingPongBackup(tmp_path)
    first = _save(backup, 150)
    second = _save(backup, 300, b"y")
    assert first["slot"] != second["slot"]
    decision = backup.resolve_resume()
    assert decision.source == second["slot"] and decision.step == 300
    pointer = json.loads(
        (tmp_path / "checkpoints" / "latest_pointer.json").read_text())
    assert pointer["sha256"] == second["sha256"] and pointer["bytes"] == 100


def test_corrupt_latest_slot_falls_back_to_previous(tmp_path):
    backup = PingPongBackup(tmp_path)
    _save(backup, 150)
    latest = _save(backup, 300, b"y")
    ckpt = tmp_path / "checkpoints" / latest["slot"] / "checkpoint.pt"
    ckpt.write_bytes(b"corrupted!")
    decision = backup.resolve_resume()
    assert decision.step == 150 and decision.source != latest["slot"]


def test_resume_falls_back_to_step0(tmp_path):
    step0 = tmp_path / "step0.pt"
    step0.write_bytes(b"step0")
    decision = PingPongBackup(tmp_path).resolve_resume(step0_path=step0)
    assert decision.source == "step0" and decision.step == 0


def test_milestone_never_overwritten(tmp_path):
    backup = PingPongBackup(tmp_path, milestone_every=1000)
    _save(backup, 1000, b"a")
    milestone = tmp_path / "milestones" / "step_001000.pt"
    assert milestone.read_bytes() == b"a" * 100
    _save(backup, 1000, b"b")
    assert milestone.read_bytes() == b"a" * 100


def test_sqlite_snapshot_and_metrics(tmp_path):
    db = tmp_path / "vault.sqlite3"
    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE t (v TEXT)")
    conn.execute("INSERT INTO t VALUES ('rule')")
    conn.commit(); conn.close()
    backup = PingPongBackup(tmp_path / "hub")
    backup.save(step=150, write_checkpoint=lambda tmp: tmp.write_bytes(b"z"),
                sqlite_path=db)
    snap = tmp_path / "hub" / "memory_vault" / "permanent_3d.sqlite3"
    rows = sqlite3.connect(snap).execute("SELECT v FROM t").fetchall()
    assert rows == [("rule",)]
    backup.append_metric({"step": 150, "loss": 1.5})
    lines = (tmp_path / "hub" / "logs" / "metrics.jsonl").read_text().splitlines()
    assert json.loads(lines[0])["loss"] == 1.5


def test_trigger_15min_or_150_steps():
    trigger = BackupTrigger()
    trigger.mark_saved(0, now=1000.0)
    assert not trigger.due(149, now=1000.0 + 14 * 60)
    assert trigger.due(150, now=1000.0)
    assert trigger.due(10, now=1000.0 + 15 * 60)


def test_zero_episodic_buffers_does_not_touch_live():
    state = {"memory.working_slots": torch.ones(2, 3),
             "memory.fast_state": torch.ones(3, 3),
             "cortex.weight": torch.ones(2, 2)}
    cleaned = zero_episodic_buffers(state)
    assert cleaned["memory.working_slots"].abs().sum() == 0
    assert cleaned["memory.fast_state"].abs().sum() == 0
    assert state["memory.fast_state"].abs().sum() == 9
    assert cleaned["cortex.weight"].abs().sum() == 4


def test_emergency_hook_flag():
    hook = EmergencySaveHook()
    with hook:
        hook._handle(15, None)
    assert hook.requested and hook.reason == "SIGTERM"


def test_curriculum_mix_and_trivia_guard():
    validate_mix({"physics": 0.35, "logic": 0.35,
                  "evolutionary": 0.20, "language": 0.10})
    with pytest.raises(ValueError):
        validate_mix({"physics": 0.3, "logic": 0.3,
                      "evolutionary": 0.2, "language": 0.2})
    with pytest.raises(ValueError):
        assert_no_trivia_source("wikipedia_trivia_dump")
    domains = [entry["domain"] for entry in curriculum_stream(7, 400)]
    assert domains.count("language") < domains.count("logic")
    assert set(domains) == {"physics", "logic", "evolutionary", "language"}


def test_logic_items_independently_verifiable():
    items = list(logic_items(42, 100))
    assert all(verify_logic_item(item) for item in items)
    assert {item.kind for item in items} >= {"transitivity", "equation"}


def test_evolutionary_episodes():
    poison = evolutionary_episode(3, "poison")
    assert all(abs(poison["signal"][i]) >= 50 for i in poison["poison_at"])
    betrayal = evolutionary_episode(3, "betrayal")
    assert betrayal["partner"][betrayal["defect_at"]] == "defect"
    assert evolutionary_episode(3, "noisy_tv")["learnable"] is False


def test_hardware_cpu_audit_and_budget():
    mode = detect_hardware()
    assert mode.device_kind in {"cpu", "cuda", "tpu"}
    assert_peak_within_budget(None)
    assert_peak_within_budget(10 * 1024 ** 3)
    with pytest.raises(MemoryError):
        assert_peak_within_budget(15 * 1024 ** 3)


def test_blueprint_exams_pass_on_cpu(tmp_path):
    result = run_all_exams(tmp_path)
    assert result["all_passed"], result

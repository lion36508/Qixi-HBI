"""CUDA ignition path tests (CPU-runnable scaled profile).

The T4 ignition reuses the device-agnostic trainer core; these tests prove
that core end-to-end on CPU with the 15m profile: Step-0 SHA gate, rotating
windows with nonzero grads, blueprint curriculum rows, ping-pong backup +
pointer, auto-resume, and train_master's CUDA branch wiring. Real VRAM
measurement only exists on CUDA and is guarded honestly.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from src.qixi.brain import QixiNet2B
from src.qixi.hardware import HardwareMode
from src.qixi.profiles import load_profile
from train_stage2_xla import (CudaRuntimeAdapter, _curriculum_row,
                              curriculum_domains_for_step, run)


def _make_hub(tmp_path: Path) -> Path:
    hub = tmp_path / "QIXI_2B_Hub"
    step0_dir = hub / "model_step0_bf16"
    step0_dir.mkdir(parents=True)
    profile = load_profile("15m")
    model = QixiNet2B(**profile["model_kwargs"])
    for name, parameter in model.named_parameters():
        dtype = (torch.float32 if name.startswith("planner_affect.priors.")
                 else torch.bfloat16)
        parameter.data = parameter.data.to(dtype=dtype)
    path = step0_dir / "qixi_2b_step0_bf16.pt"
    torch.save({"format": "qixi-xla-step0-v1", "profile": "15m",
                "model": model.state_dict()}, path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    (step0_dir / "source_manifest.json").write_text(json.dumps(
        {"profile": "15m", "model_sha256": digest}))
    return hub


def _args(hub: Path, steps: int) -> argparse.Namespace:
    return argparse.Namespace(
        hub_dir=str(hub), profile="15m", steps=steps, batch_size=4,
        fisher_strength=1000.0, replay_capacity=64,
        checkpoint_every_steps=3, checkpoint_minutes=15.0,
        keep_checkpoints=2, memory_write_queue=16, episode_length=4,
        episode_seed=1729, learning_rate=1e-4, resume=True,
        allow_compact=True)


def _summary(capsys) -> dict:
    out = capsys.readouterr().out
    start = out.rindex("\n{") + 1
    return json.loads(out[start:])


def test_curriculum_domains_track_blueprint_mix():
    counts = Counter()
    for step in range(1, 101):
        counts.update(curriculum_domains_for_step(step, 8))
    total = sum(counts.values())
    assert total == 800
    assert 0.30 <= counts["physics"] / total <= 0.40
    assert 0.30 <= counts["logic"] / total <= 0.40
    assert 0.15 <= counts["evolutionary"] / total <= 0.25
    assert 0.02 <= counts["language"] / total <= 0.12


def test_curriculum_rows_are_verifiable():
    for domain in ("logic", "language", "evolutionary"):
        row = _curriculum_row(domain, 12345)
        assert row["prompt"] and row["answer"]
        assert row["verified"] is True


def test_cuda_adapter_honest_without_gpu():
    if torch.cuda.is_available():
        adapter = CudaRuntimeAdapter()
        assert adapter.device_type() == "CUDA"
        assert adapter.get_memory_info(adapter.device())["peak_bytes_used"] >= 0
    else:
        with pytest.raises(RuntimeError, match="no CUDA GPU"):
            CudaRuntimeAdapter()


def test_ignition_core_end_to_end_and_resume(tmp_path, capsys):
    hub = _make_hub(tmp_path)
    assert run(_args(hub, steps=8), device_kind="cpu") == 0
    summary = _summary(capsys)
    assert summary["device_kind"] == "cpu"
    assert summary["total_step"] == 8
    assert summary["resume_source"] == "step0"
    # Every non-empty rotation window trained (15m profile has 4; the 2b
    # profile has all 6) with real nonzero gradients, no NaN.
    from src.qixi.xla_training import build_rotation_windows
    expected = {name for name, entries in build_rotation_windows(
        QixiNet2B(**load_profile("15m")["model_kwargs"])).items() if entries}
    report = summary["window_grad_report"]
    assert set(report) == expected
    for window, evidence in report.items():
        assert evidence["nonzero_grad_tensors"] > 0, window
        assert evidence["nan_grad_tensors_total"] == 0, window
    # Curriculum rows really flowed through training.
    counts = summary["curriculum_domain_counts"]
    assert sum(counts.values()) == 8 * 4
    assert counts.get("logic", 0) > 0 and counts.get("physics", 0) > 0
    assert summary["loss_first"] is not None
    assert summary["loss_final"] is not None
    assert summary["priors_final"]
    # Ping-pong backup + pointer written.
    pointer = json.loads(
        (hub / "checkpoints" / "latest_pointer.json").read_text())
    assert pointer["step"] == 8 and pointer["slot"] in ("slot_A", "slot_B")
    assert (hub / "checkpoints" / pointer["slot"] / "checkpoint.pt").is_file()
    assert summary["backup_pointer"]["sha256"] == pointer["sha256"]
    # Auto-resume continues from the checkpoint, not Step-0.
    assert run(_args(hub, steps=2), device_kind="cpu") == 0
    resumed = _summary(capsys)
    assert resumed["total_step"] == 10
    assert resumed["resume_source"] in ("slot_A", "slot_B")


def test_train_master_cuda_branch_runs_ignition(tmp_path, monkeypatch, capsys):
    import train_master
    import train_stage2_xla

    hub = _make_hub(tmp_path)
    monkeypatch.setattr(
        train_master, "detect_hardware",
        lambda: HardwareMode("cuda", "ignition", "Tesla T4",
                             16 * 1024 ** 3, "test"))
    captured = {}

    def fake_run(args, device_kind):
        captured["args"] = args
        captured["device_kind"] = device_kind
        return 0

    monkeypatch.setattr(train_stage2_xla, "run", fake_run)
    monkeypatch.setattr(
        "sys.argv",
        ["train_master.py", "--hub-dir", str(hub), "--train"])
    assert train_master.main() == 0
    assert captured["device_kind"] == "cuda"
    assert captured["args"].steps == 100  # blueprint ignition default
    assert captured["args"].profile == "2b"
    assert captured["args"].resume is True

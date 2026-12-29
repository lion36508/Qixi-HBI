"""Tests for train.py wrapper and auto_train_orchestrator.py."""
from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

ROOT = Path(__file__).resolve().parent.parent


def _load_orchestrator():
    spec = importlib.util.spec_from_file_location(
        "auto_train_orchestrator", ROOT / "scripts" / "auto_train_orchestrator.py"
    )
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_train_py_smoke_test_runs_cleanly():
    res = subprocess.run(
        [sys.executable, str(ROOT / "train.py"), "--smoke-test"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr or res.stdout
    data = json.loads(res.stdout.strip().splitlines()[-1])
    assert data["status"] == "ok"
    assert data["steps"] == 2
    assert data["backend"] in ("qixi_v1", "qixi_v2")


def test_orchestrator_bundle_and_auth_fallback(tmp_path, monkeypatch):
    orch = _load_orchestrator()

    monkeypatch.delenv("KAGGLE_USERNAME", raising=False)
    monkeypatch.delenv("KAGGLE_KEY", raising=False)
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    kdir = tmp_path / ".kaggle"
    kdir.mkdir()
    (kdir / "kaggle.json").write_text(json.dumps({"username": "demo_user", "key": "demo_key"}))

    assert orch.ensure_kaggle_auth() == "demo_user"

    monkeypatch.setattr(orch, "BUILD_DIR", tmp_path / "kaggle_build")
    bundle = orch.prepare_kaggle_bundle("demo_user")
    runner = (bundle / "kaggle_runner.py").read_text()
    compile(runner, str(bundle / "kaggle_runner.py"), "exec")

    assert "pip install" not in runner
    assert "downloads.rclone.org" in runner
    assert (bundle / "train.py").exists()
    meta = json.loads((bundle / "kernel-metadata.json").read_text())
    assert meta["id"] == "demo_user/auto-gpu-trainer"
    assert meta["is_private"] is True
    assert meta["enable_gpu"] is True

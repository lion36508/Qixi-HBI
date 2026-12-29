"""Tests for train.py wrapper and auto_train_orchestrator.py."""
from __future__ import annotations

import importlib.util
import io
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

    fake_commit = "deadbeef1234567890abcdef1234567890abcdef"
    monkeypatch.setattr(
        orch,
        "run_cmd",
        lambda cmd, **kw: subprocess.CompletedProcess(
            cmd, 0, stdout=f"{fake_commit}\trefs/heads/v2-implementation\n", stderr=""
        ),
    )
    monkeypatch.setattr(
        orch.urllib.request,
        "urlopen",
        lambda url, timeout=60: io.BytesIO(b"print('headless trainer')\n"),
    )

    monkeypatch.setattr(orch, "BUILD_DIR", tmp_path / "kaggle_build")
    bundle = orch.prepare_kaggle_bundle(
        {"target": "demo_user/qixi-v2-gpu-b", "source": "demo_user/qixi-v2-gpu-a", "step": 200},
        11.0,
        48,
    )
    runner = (bundle / "kaggle_runner.py").read_text()
    compile(runner, str(bundle / "kaggle_runner.py"), "exec")

    assert "QIXI_CFG" in runner
    assert fake_commit in runner
    assert '"expect_step": 200' in runner
    meta = json.loads((bundle / "kernel-metadata.json").read_text())
    assert meta["id"] == "demo_user/qixi-v2-gpu-b"
    assert meta["title"] == "qixi-v2-gpu-b"
    assert meta["is_private"] is True
    assert meta["enable_gpu"] is True
    assert meta["machine_shape"] == "NvidiaTeslaT4"
    assert meta["kernel_sources"] == ["demo_user/qixi-v2-gpu-a"]

    fresh = orch.prepare_kaggle_bundle(
        {"target": "demo_user/qixi-v2-gpu-a", "source": None, "step": 0},
        10.5,
        48,
    )
    fresh_meta = json.loads((fresh / "kernel-metadata.json").read_text())
    assert fresh_meta["kernel_sources"] == []

import ast
import os
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from qixi_v2.lifecycle.replay import ReplayBuffer
from qixi_v2.train import drive_sync as DS


def _stub(tmp_path):
    stage = tmp_path / "stage"
    d = stage / "step_00000100"
    d.mkdir(parents=True)
    ds = DS.DriveSync.__new__(DS.DriveSync)
    ds.stage = str(stage)
    ds.cache_interval = 0.01
    return ds, d


@pytest.mark.parametrize("fail", [False, True])
def test_upload_releases_cache_periodically_and_stops(tmp_path, monkeypatch, fail):
    ds, d = _stub(tmp_path)
    p = d / "core.pt"
    p.write_bytes(b"checkpoint")
    repeated = threading.Event()
    calls = []
    real = DS._drop_cache

    def drop(path):
        calls.append(path)
        real(path)
        if len(calls) >= 2:
            repeated.set()

    def upload(step, directory):
        assert repeated.wait(5)
        if fail:
            raise RuntimeError("upload failed")
        return "ok"

    monkeypatch.setattr(DS, "_drop_cache", drop)
    ds._upload_files = upload
    if fail:
        with pytest.raises(RuntimeError, match="upload failed"):
            ds._upload(100, str(d))
    else:
        assert ds._upload(100, str(d)) == "ok"
    assert p.read_bytes() == b"checkpoint"
    n = len(calls)
    assert n >= 2
    threading.Event().wait(0.05)
    assert len(calls) == n


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux page cache")
def test_drop_cache_preserves_hardlinked_checkpoint(tmp_path):
    ds, d = _stub(tmp_path)
    src = tmp_path / "original.pt"
    data = os.urandom(4 * 1024 * 1024)
    src.write_bytes(data)
    with open(src, "rb") as f:
        os.fsync(f.fileno())
        assert f.read() == data
    os.link(src, d / "core.pt")
    (d / "broken").symlink_to(tmp_path / "missing")
    DS._drop_cache(ds.stage)
    DS._drop_cache(str(tmp_path / "gone"))
    assert src.read_bytes() == data
    assert (d / "core.pt").read_bytes() == data


def test_replay_capacity_recovers_after_low_memory():
    path = Path(__file__).resolve().parents[2] / "kaggle" / "headless_train.py"
    tree = ast.parse(path.read_text())
    found = None
    for node in ast.walk(tree):
        for _, value in ast.iter_fields(node):
            if isinstance(value, list):
                for i, item in enumerate(value):
                    if isinstance(item, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "level" for t in item.targets):
                        found = value[i:i + 2]
    assert found and len(found) == 2
    code = compile(ast.Module(body=found, type_ignores=[]), str(path), "exec")
    buf = ReplayBuffer(100000)
    s = SimpleNamespace(buf=buf, pipe=None, replay_full=None)
    buf.n = 100000
    def shrink(b, cap):
        b.capacity = b.n = cap
    hm = SimpleNamespace(trim=lambda: None, shrink=shrink)
    env = dict(k=20, TINY=False, mx=lambda x: x, CFG={"ram_min_gb": 3.0}, s=s, HM=hm, say=lambda *a: None)

    def run(free, other=None):
        env["free"] = free
        env["mx"] = lambda x: x if other is None else max(x, other)
        exec(code, env)

    run(2.5)
    assert buf.capacity == 75000
    run(2.8)
    assert buf.capacity == 56250
    run(6.0)
    assert buf.capacity == 56250
    run(14.0, other=1)
    assert buf.capacity == 56250
    run(14.0)
    assert buf.capacity == 100000 and s.replay_full is None
    run(2.0)
    run(14.0)
    assert buf.capacity == 100000

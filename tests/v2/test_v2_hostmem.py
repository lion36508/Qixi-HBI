"""Host-RAM savings in the headless trainer keep the checkpoint contents unchanged."""
import copy
import os
import pickle

import numpy as np
import pytest
import torch

from qixi_v2.lifecycle.replay import ReplayBuffer, collate
from qixi_v2.config import tiny_config
from qixi_v2.train import checkpoint as CK
from qixi_v2.train import hostmem as HM
from qixi_v2.types import Feedback, Transition

from .helpers import transitions


def _E(v):   # legacy encoder of kaggle/headless_train.py
    if torch.is_tensor(v):
        return v.detach().cpu().numpy()
    return {k: _E(x) for k, x in vars(v).items()} if isinstance(v, Feedback) else v


def _U(v):
    if isinstance(v, np.ndarray):
        return torch.from_numpy(v.copy())
    return Feedback(**{k: _U(x) for k, x in v.items()}) if isinstance(v, dict) else v


def _same(a, b):
    a, b = _E(a), _E(b)
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, np.ndarray):
        return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()
    return a == b


def _check(x, y):
    assert len(x) == len(y)
    for s, t in zip(x, y):
        assert len(s) == len(t)
        for p, q in zip(s, t):
            assert all(_same(getattr(p, k), getattr(q, k)) for k in vars(p))


def _buf(n, compact=False):
    b = ReplayBuffer(1000)
    it = HM.install(b) if compact else HM.Interner()
    for s in transitions(n, 6, "memory"):
        e = b.new_episode()
        for tr in s:
            tr = copy.copy(tr); tr.episode = e; tr.dv = torch.arange(4.) * e
            b.add(tr)
    return b, it


@pytest.mark.parametrize("n", [0, 1, 2, 5])
@pytest.mark.parametrize("chunk", [1, 12, 2000])
def test_replay_blob_roundtrip_and_legacy_reader(tmp_path, n, chunk):
    ref, _ = _buf(n) if n else (ReplayBuffer(1000), None)
    b, it = _buf(n, True) if n else (ReplayBuffer(1000), HM.Interner())
    _check(ref.eps, b.eps)
    torch.save(HM.dump_replay(b, 1e9, it, str(tmp_path), chunk), tmp_path / "x.pt")
    d = torch.load(tmp_path / "x.pt", map_location="cpu", weights_only=False, mmap=True)
    _check(ref.eps, [[Transition(**{k: _U(x) for k, x in t.items()}) for t in e]
                     for e in pickle.loads(np.asarray(d["blob"]).tobytes())])
    c = ReplayBuffer(1000)
    HM.load_replay(c, d, HM.install(c))
    _check(ref.eps, c.eps)
    assert (c.n, c.total, c.stamp) == (ref.n, ref.total, ref.stamp)


def test_legacy_blob_loads_compact(tmp_path):
    ref, _ = _buf(4)
    raw = pickle.dumps([[{k: _E(x) for k, x in vars(t).items()} for t in e] for e in ref.eps])
    d = {"blob": np.frombuffer(raw, np.uint8), "eps": [], "total": ref.total, "next": ref._next, "stamp": ref.stamp}
    for src in (d, HM._rechunk(d)):
        c = ReplayBuffer(1000)
        HM.load_replay(c, src, HM.install(c))
        _check(ref.eps, c.eps)
        assert c.eps[0][0].fb_prev is c.eps[1][2].fb_prev
    assert "chunks" in HM._rechunk(d)
    cfg = tiny_config()
    x, y = collate(list(ref.eps), cfg), collate(list(c.eps), cfg)
    assert _same(x.fb[3], y.fb[3]) and torch.equal(x.forbidden, y.forbidden)
    HM.shrink(c, 12)
    assert c.n == 12 and len(c.stamp) == 2


def test_shard_views_saved_without_copy_or_bloat(tmp_path):
    big = {"m": torch.randn(4, 8, 100), "q": torch.randint(0, 255, (4, 8, 100), dtype=torch.uint8)}
    for v in big.values():
        w = CK._own_storage(v[2])
        assert w.data_ptr() == v[2].data_ptr() and torch.equal(w, v[2])
    p = CK.save_checkpoint(tmp_path, 1, tiny_config(), {}, {}, [("s", {k: v[2] for k, v in big.items()})])
    got = CK.load_file(p, "s")
    assert all(torch.equal(got[k], v[2]) for k, v in big.items())
    assert os.path.getsize(p / "s.pt") < sum(v.numel() * v.element_size() for v in big.values())


def test_memory_probes():
    total, free = HM.host()
    assert 0 < free <= total and HM.rss()[0] > 0
    assert HM.group_rss(os.getpgrp())
    HM.trim()

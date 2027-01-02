"""Parity of the accelerated trainer with the stock path, and resume compatibility."""
import ast
import base64
import math
import shutil
import time
from pathlib import Path

import numpy as np
import pytest
import torch

from qixi_v2.config import tiny_config
from qixi_v2.lifecycle.replay import collate
from qixi_v2.model.brain import QixiV2
from qixi_v2.ops.grouped_gemm import grouped_execute
from qixi_v2.train import drive_sync, fast, fast_data, fast_moe, fast_optim
from qixi_v2.train.bank_store import BankStore
from qixi_v2.train.optim import M_BOOK, V_BOOK, adam8_update, empty_moments
from qixi_v2.train.trainer import Trainer
from qixi_v2.types import Observation

from .helpers import rand_obs, transitions

ROOT = Path(__file__).resolve().parents[2]


def _cfg(**kw):
    return tiny_config(moe={"layers": 2, "n_banks": 16}, offload={"resident_per_layer": 8, "hot_per_layer": 2},
                       train={"batch": 6, "seq_len": 6, **kw})


def _trainer(c, out, jitter=True):
    torch.manual_seed(0)
    m = QixiV2(c, allocate_banks=False)
    if jitter:
        with torch.no_grad():
            for p in m.parameters():
                p.add_(torch.randn_like(p) * 0.05)
    return Trainer(m, out)


def _rel(a, b):
    return float((a - b).norm() / (a.norm() + 1e-9))


@pytest.fixture
def handle():
    hs = []
    yield lambda t, **kw: hs.append(fast.install(t, **kw)) or hs[-1]
    for h in hs:
        h.uninstall()


@pytest.mark.parametrize("skew", [False, True])
@pytest.mark.parametrize("recompute", [False, True])
def test_moe_matches_stock(tmp_path, skew, recompute):
    c = _cfg()
    t = _trainer(c, tmp_path)
    t.ensure_window()
    bs = t.store.sets[0]
    B = 24
    x = torch.randn(B, 4, 32, requires_grad=True)
    g = torch.randn(B, 2, requires_grad=True)
    loc = torch.stack([torch.randperm(8)[:2] for _ in range(B)])
    if skew:
        loc[:, 0] = 3
        loc[:, 1] = torch.where(loc[:, 1] == 3, 5, loc[:, 1])
    go = torch.randn(B, 4, 32)
    ref = grouped_execute(x, bs.resident[loc], g.softmax(-1), 16, bs)
    (ref * go).sum().backward()
    rx, rg, rw = x.grad.clone(), g.grad.clone(), [p.grad.clone() for p in (bs.w1, bs.w2, bs.gain)]
    t.store.zero_grad(); x.grad = g.grad = None
    with torch.no_grad():
        fast_optim.requant(t.store, 0)
    fast.S.force_recompute = recompute
    try:
        plan = fast_moe.make_plan(loc.numpy(), 8, x.device)
        assert (len(plan.groups) > 1) == skew or not skew
        for _ in range(2):   # two calls share deferred weight gradients
            out = fast_moe.routed(x, g.softmax(-1), bs, plan)
            (out * go).sum().mul(0.5).backward()
        fast_moe.flush()
    finally:
        fast.S.force_recompute = False
    assert torch.allclose(out, ref, atol=1e-5)
    assert _rel(rx, x.grad) < 1e-4 and _rel(rg, g.grad) < 1e-4
    for a, b in zip(rw, t.store._grads(0)):
        assert _rel(a, b) < 1e-4


def _grads(t, batch):
    t.m.train(); t._prepare(); t._zero(); t._routes = []
    torch.manual_seed(3)
    loss, terms, st = t.loss(batch, actor_on=True)
    loss.backward()
    t.store.mark(torch.cat(t._routes))
    return ({k: float(v.detach()) for k, v in terms.items()},
            {n: p.grad.clone() for n, p in t.m.core_parameters() if p.grad is not None},
            torch.cat([g.flatten() for l in range(t.store.L) for g in t.store._grads(l)]),
            t.store.touched.clone(), st["demand"], torch.get_rng_state())


@pytest.mark.parametrize("task,recompute", [("hazards", False), ("memory", True)])
def test_loss_and_grads_match_stock(tmp_path, handle, task, recompute):
    c = _cfg()
    t = _trainer(c, tmp_path)
    t.ensure_window()
    batch = collate(transitions(6, 6, task), c, t.m, rng=np.random.default_rng(0))
    a = _grads(t, batch)
    handle(t, recompute=recompute)
    b = _grads(t, batch)
    assert a[0].keys() == b[0].keys() and a[1].keys() == b[1].keys()
    for k in a[0]:
        assert math.isclose(a[0][k], b[0][k], rel_tol=2e-3, abs_tol=2e-3), k
    flat = lambda d: torch.cat([d[k].flatten() for k in sorted(d)])
    assert _rel(flat(a[1]), flat(b[1])) < 1e-2 and _rel(a[2], b[2]) < 1e-2
    assert torch.equal(a[3], b[3]) and torch.allclose(a[4], b[4], atol=1e-6) and torch.equal(a[5], b[5])


def test_adam8_matches_stock():
    n, G = 3 * 2048, 2
    m0, g = torch.randn(G, n) * 0.02, torch.randn(G, n) * 1e-3
    ref = [(m0[i].clone(), *empty_moments(n)) for i in range(G)]
    new = [m0.clone()] + [torch.stack([r[j] for r in ref]) for j in range(1, 5)]
    for s in (1, 2, 3):
        for r, gi in zip(ref, g):
            adam8_update(r[0], gi * s, *r[1:], s, 1e-3)
        c1 = torch.full((G, 1, 1), 1 - 0.9 ** s); c2 = torch.full((G, 1, 1), 1 - 0.95 ** s)
        fast_optim.adam8(new[0], g * s, *new[1:], c1, c2, 1e-3, (0.9, 0.95), 0.05)
    assert torch.allclose(torch.stack([r[0] for r in ref]), new[0], atol=1e-7)
    for book in (M_BOOK, V_BOOK):
        v = torch.randn(4096) * torch.logspace(-9, 0, 4096)
        v = v if book.signed else v.abs()
        assert (fast_optim._quant(book, v)[0] == book.quant(v)[0]).float().mean() > 0.999


def test_data_path_matches_stock(tmp_path, handle, monkeypatch):
    c = _cfg()
    o = rand_obs(c, 2, 1)
    blob = o.compress(1)
    ref = Observation.decompress(blob)
    with monkeypatch.context() as mp:
        mp.setattr(Observation, "decompress", None)   # the quick decoder must not fall back
        got = fast_data.decode(blob)
    for k, v in got.items():
        assert np.array_equal(v.astype(np.float64), getattr(ref, k)[0].double().numpy())
    t = _trainer(c, tmp_path)
    t.ensure_window()
    other = _trainer(c, tmp_path / "o")
    other.ensure_window()
    handle(other)
    t.collector.collect(30, "p1"); other.collector.collect(30, "p1")
    assert [x.action for x in t.buf.items()] == [x.action for x in other.buf.items()]
    a, b = t._sample(6, []), other._sample(6, [])
    assert torch.equal(a.actions, b.actions) and torch.equal(a.force_open, b.force_open)
    for x, y in zip(a.obs, b.obs):
        for k in fast_data._OUT:
            assert torch.equal(getattr(x, k), getattr(y, k)) and getattr(x, k).dtype == getattr(y, k).dtype
    assert torch.equal(a.fb[2].r_env, b.fb[2].r_env)
    other.collector.collect(2, "p2", 0.5)


def _legacy_fast(monkeypatch):
    """The fast path gpu-a runs (kaggle/headless_train.py install_fast)."""
    from qixi_v2.model import moe
    from qixi_v2.ops import bitlinear
    for cls, n in ((bitlinear.BitLinear, "forward"), (moe.CorticalMoELayer, "forward"),
                   (BankStore, "rotate"), (BankStore, "grad_sq"), (BankStore, "step")):
        monkeypatch.setattr(cls, n, getattr(cls, n))
    ns = {}
    tree = ast.parse((ROOT / "kaggle" / "headless_train.py").read_text())
    fn = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "install_fast"]
    exec(compile(ast.Module(fn, []), "legacy", "exec"), ns)
    return ns["install_fast"]()


def test_resume_from_legacy_checkpoint(tmp_path, monkeypatch, handle):
    c = _cfg()
    batch = collate(transitions(6, 6), c, rng=np.random.default_rng(0))
    with monkeypatch.context() as mp:
        clear, _ = _legacy_fast(mp)
        old = _trainer(c, tmp_path / "old")
        for _ in range(3):
            clear(); old.train_step(batch)
        path = old.save()
        clear(); want = old.train_step(batch)
        old.store.writeback()
    new = _trainer(c, tmp_path / "new", jitter=False)
    handle(new)
    new.load(path)
    assert new.step == 3 and torch.equal(new.store.resident, old.store.resident)
    got = new.train_step(batch)
    new.store.writeback()
    assert got["step"] == want["step"] == 4
    assert math.isclose(got["loss"], want["loss"], rel_tol=2e-3)
    assert math.isclose(got["grad_norm"], want["grad_norm"], rel_tol=2e-2)
    assert torch.equal(new.store.steps, old.store.steps)
    assert torch.allclose(new.store.master, old.store.master, atol=2e-3)
    # and a checkpoint written by the new path loads in the stock trainer
    back = _trainer(c, tmp_path / "back", jitter=False)
    back.load(new.save())
    assert back.step == 4 and torch.equal(back.store.master, new.store.master)


@pytest.mark.skipif(not shutil.which("rclone"), reason="needs rclone")
def test_drive_sync_roundtrip(tmp_path):
    inp, home, remote = tmp_path / "in" / "ds", tmp_path / "h", tmp_path / "remote"
    inp.mkdir(parents=True); (remote / "qixi_v2_runs" / "t4" / "step_00000001").mkdir(parents=True)
    (remote / "qixi_v2_runs" / "t4" / "step_00000001" / "x").write_text("keep")
    (inp / drive_sync.CONF_NAME).write_bytes(base64.b64encode(f"[gdrive]\ntype = alias\nremote = {remote}\n".encode()))
    logs = []
    ds = drive_sync.setup(str(tmp_path / "in"), str(home), logs.append, keep=2)
    assert ds.fetch_latest(str(tmp_path / "dl")) == (0, [])
    for s in (100, 200, 300):
        srcs = []
        for r in (0, 1):
            d = tmp_path / "w" / f"rank{r}" / f"step_{s:08d}"
            d.mkdir(parents=True); (d / "core.pt").write_bytes(b"abc" * s); srcs.append(str(d))
        ds.offer(srcs)
        shutil.rmtree(tmp_path / "w")
        while ds.done < s and not ds.failed:
            time.sleep(0.05)
    assert ds.close(30) == 300, logs
    root = remote / "qixi_v2_runs" / "headless"
    assert sorted(p.name for p in root.iterdir()) == ["step_00000200", "step_00000300"]
    (root / "step_00000400").mkdir()   # incomplete upload is ignored
    ds2 = drive_sync.setup(str(tmp_path / "in"), str(home), logs.append)
    step, srcs = ds2.fetch_latest(str(tmp_path / "dl"))
    assert step == 300 and (Path(srcs[1]) / "core.pt").read_bytes() == b"abc" * 300
    assert (remote / "qixi_v2_runs" / "t4" / "step_00000001" / "x").exists()
    with pytest.raises(ValueError):
        drive_sync.DriveSync("rclone", "", str(tmp_path / "s"), print, "gdrive:qixi_v2_runs/t4")


@pytest.mark.skipif(not shutil.which("rclone"), reason="needs rclone")
def test_drive_resume_choice(tmp_path):
    import json
    inp, home, remote = tmp_path / "in", tmp_path / "h", tmp_path / "remote"
    inp.mkdir(); root = remote / "qixi_v2_runs" / "headless"
    (inp / drive_sync.CONF_NAME).write_bytes(base64.b64encode(f"[gdrive]\ntype = alias\nremote = {remote}\n".encode()))

    def put(name, s, done=True):
        files = {}
        for r in (0, 1):
            rel = f"rank{r}/step_{s:08d}/core.pt"
            (root / name / rel).parent.mkdir(parents=True); (root / name / rel).write_bytes(b"x"); files[rel] = 1
        if done:
            (root / name / drive_sync.MARK).write_text(json.dumps({"step": s, "bytes": 2, "files": files}))
    put("resume-step_00000300", 300); put("step_00000200", 200); put("step_00000400", 400, False)
    put("gpu-a-final-step_00000900", 900)
    ds = drive_sync.setup(str(inp), str(home), lambda *_: None, keep=1)
    assert ds.find_latest(300) is None
    assert ds.find_latest(100)[0] == 300
    assert ds.fetch_latest(str(tmp_path / "dl"), name="step_00000200")[0] == 200
    for bad in ("step_00000400", "../t4", "gpu-a-final-step_00000900"):
        with pytest.raises((RuntimeError, ValueError)):
            ds.find_latest(name=bad)
    ds.done = 200; ds._prune()
    assert (root / "resume-step_00000300").exists()
    ds.close(1)


def test_pipeline_matches_sequential_p1(tmp_path, handle):
    c = _cfg(phases={"p1": 100, "p2": 10, "p3": 10}, ckpt_every=3)
    runs = []
    for i in (0, 1):
        t = _trainer(c, tmp_path / str(i), jitter=False)
        hd = handle(t)
        seen = []
        inner = t.train_step
        t.train_step = lambda b, inner=inner, seen=seen: (seen.append(b[0].actions.clone()), inner(b))[1]
        torch.manual_seed(7)
        (fast_data.Pipeline(hd).fit if i else t.fit)(5, log_every=1)
        runs.append((t, seen))
    (a, sa), (b, sb) = runs
    assert all(torch.equal(x, y) for x, y in zip(sa, sb)) and len(sa) == len(sb) == 5
    assert a.buf.total == b.buf.total and a.rng.random() == b.rng.random()


def test_pipeline_later_phases(tmp_path, handle):
    t = _trainer(_cfg(), tmp_path, jitter=False)
    fast_data.Pipeline(handle(t)).fit(8, log_every=1)
    assert t.step == 8

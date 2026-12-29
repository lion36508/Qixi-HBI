import json
import socket
import struct
import threading

import numpy as np
import pytest
import torch

from qixi_v2.env.base import frame
from qixi_v2.env.minecraft import MinecraftAdapter
from qixi_v2.env.voxel_v2 import TASKS, VoxelEnvV2
from qixi_v2.lifecycle.replay import ReplayBuffer, collate
from qixi_v2.model.brain import QixiV2
from qixi_v2.model.fast_weights import DeltaFastWeights
from qixi_v2.train import bank_store
from qixi_v2.train.bank_store import BankStore
from qixi_v2.train.collect import Collector
from qixi_v2.train.losses import LossComputer
from qixi_v2.train.optim import Adam8bit, lr_factor
from qixi_v2.train.trainer import Trainer, phase_of
from qixi_v2.types import Feedback, MemoryBatch, ScarMatch
from .helpers import rand_obs, transitions


def _kv(B=2, d=16):
    return torch.nn.functional.normalize(torch.randn(B, d), dim=-1), torch.randn(B, d) * 0.2


def test_delta_rule_reduces_error(cfg):
    fw = DeltaFastWeights(cfg)
    k, y = _kv()
    W = torch.zeros(2, 16, 16)
    prev = (fw.read(W, k) - y).norm()
    for _ in range(5):
        W = fw.update(W, k, y, torch.full((2,), .4), torch.ones(2))
        e = (fw.read(W, k) - y).norm()
        assert e < prev
        prev = e
    o = torch.tensor([[.7, -.2]] * 2)
    assert torch.allclose(fw.outcome(fw.extend_target(y, o)), o, atol=1e-5)


def test_trigger_and_window(cfg):
    fw = DeltaFastWeights(cfg)
    t = torch.tensor
    trig = fw.trigger(t([3., 3., 0, 0, 0]), t([25, 5, 0, 0, 0]), t([0, 0, 1, 0, 0]).bool(), t([0, 0, 0, .6, 0.]),
                      t([0, 0, 0, 0, 1]).bool(), t([0, 0, 0, 0, .5]))
    assert trig.tolist() == [True, False, True, True, False]
    left, f = torch.zeros(1, dtype=torch.long), torch.zeros(1, dtype=torch.bool)
    opened = []
    for i in range(20):
        g, left = fw.window(left, torch.tensor([i == 0]), f)
        opened.append(bool(g))
    assert sum(opened) == 16
    h = torch.zeros(1, 8, 8, dtype=torch.bool)
    for i in range(3):
        h, b = fw.push_block(h, torch.tensor([2]), torch.tensor([True]), 8)
        assert bool(b) == (i == 2)


def test_fast_weight_norm_bound(cfg):
    fw = DeltaFastWeights(cfg.replace(fast_weights={"norm_clip": 1.0}))
    k, _ = _kv()
    W = torch.zeros(2, 16, 16)
    for _ in range(30):
        W = fw.update(W, k, torch.randn(2, 16) * 10, torch.ones(2), torch.ones(2))
    assert W.flatten(1).norm(dim=1).max() <= 1 + 1e-4
    y = torch.zeros(2, 16); y[0, 0] = float("nan")
    W2 = fw.update(W, k, y, torch.ones(2), torch.ones(2))
    assert W2[0].abs().sum() == 0 and int(fw.resets) == 1 and torch.isfinite(W2).all()


def test_per_agent_independence(cfg):
    fw = DeltaFastWeights(cfg)
    k, y = _kv()
    W = fw.update(torch.zeros(2, 16, 16), k, y, torch.full((2,), .3), torch.tensor([1.0, 0.0]))
    assert W[0].abs().sum() > 0 and W[1].abs().sum() == 0


def test_brain_step_shapes_and_finite(cfg, model):
    B = 3
    st, fb = model.init_state(B), Feedback.empty(B)
    mem = MemoryBatch(torch.randn(B, 5, 32), torch.rand(B, 5, 8), torch.rand(B, 5) > .5, torch.zeros(B, 8, dtype=torch.bool))
    with torch.no_grad():
        for t in range(5):
            o, st = model.step(rand_obs(cfg, B, t), fb, st, mem, ScarMatch.empty(B))
            sa = model.veto.act(o.veto)
            st = model.commit(st, sa)
            fb = Feedback.empty(B, valid=True, r_env=1.0 if t % 2 else -1.0, obs_energy=.5)
            assert o.veto.probs.shape == (B, 8) and o.winners.shape == (B, 4) and torch.isfinite(o.aux["q"]).all()
        assert st.W_f.abs().sum() > 0
        st2 = model.reset_rows(st, torch.tensor([True, False, False]))
        assert st2.step.tolist() == [0, 5, 5]


@pytest.mark.parametrize("task", TASKS)
def test_env_contract(cfg, task):
    env = VoxelEnvV2(cfg, task, size=12 if task == "sparse" else 8, length=12)
    env.reset(1)
    for a in list(range(8)) * 2:
        o, fb = env._step(a)
        assert -1 <= fb.r_env[0] <= 1 and torch.isfinite(o.body).all() and o.coord.abs().max() <= 1
        if fb.done[0]:
            break
    assert fb.done[0]


def test_env_rule_flip_hidden(cfg):
    env = VoxelEnvV2(cfg, "flip_move", length=20, flip_at=2)
    env.reset(0)
    env._step(7)
    _, fb = env._step(7)
    assert not env.flipped
    o, _ = env._step(0)
    assert env.flipped and env.perm[0] != 0
    ev = o.raw[0]["last_event"]
    assert ev["action"] == "MOVE_N" and not ev["rule_changed"] and o.raw[0]["rule_revision"] == 0
    assert not fb.done[0]


def test_minecraft_adapter_protocol(cfg):
    a, b = socket.socketpair()
    n = 8 * 8 * 8
    replies = [{"material": [1] * n, "health": 20, "food": 10, "free_ahead": [True] * 4},
               {"material": [1] * n, "health": 18, "food": 10, "reward": 3}]

    def serve():
        for r in replies:
            (ln,) = struct.unpack(">I", b.recv(4)); b.recv(ln)
            b.sendall(frame(json.dumps(r).encode()))
    th = threading.Thread(target=serve); th.start()
    ad = MinecraftAdapter(cfg, sock=a)
    ad.reset(0)
    _, fb = ad._step(0)
    th.join()
    assert float(fb.harm_self) == pytest.approx(0.5) and fb.blocked_air[0] and fb.r_env[0] == 1
    assert torch.isnan(fb.obs_trust[0])
    ad.close(); b.close()


def test_adam8bit_close_to_adamw():
    w = torch.randn(5000) * .1
    p8, p32 = torch.nn.Parameter(w.clone()), torch.nn.Parameter(w.clone())
    o8 = Adam8bit([p8], lr=1e-2); o32 = torch.optim.AdamW([p32], lr=1e-2, betas=(.9, .95), weight_decay=.05)
    g0 = torch.randn(5000)
    for _ in range(2):
        g = g0 + .1 * torch.randn(5000)
        p8.grad, p32.grad = g.clone(), g.clone()
        o8.step(); o32.step()
    d8, d32 = p8 - w, p32 - w
    assert (d8 - d32).abs().mean() < .05 * d32.abs().mean()
    assert lr_factor(0, 10, 100) == .1 and lr_factor(100, 10, 100) == pytest.approx(.1)


def test_window_rotation_covers_all_banks(cfg):
    c = cfg.replace(moe={"layers": 1, "n_banks": 64}, offload={"resident_per_layer": 16, "hot_per_layer": 4})

    class _S(BankStore):
        def _alloc(self):
            self.lo, self.hi = 0, 64
    s = _S(c, allocate=False)
    hist = []
    for w in range(20):
        dem = torch.zeros(1, 64); dem[0, (w * 3) % 60:(w * 3) % 60 + 4] = 5
        hist.append(set(s.select(dem)[0].tolist())); s.window += 1
        assert len(hist[-1]) == 16
    for i in range(len(hist) - 5):
        assert len(set().union(*hist[i:i + 5])) == 64


@pytest.mark.parametrize("store", ["ram", "mmap"])
def test_writeback_roundtrip(cfg, tmp_path, store, monkeypatch):
    # Stand-in for the optimizer: plumbing only, no learning.
    monkeypatch.setattr(bank_store, "adam8_update", lambda w, *a: w.fill_(0.25))
    c = cfg.replace(offload={"resident_per_layer": 2, "master_store": store, "mmap_dir": str(tmp_path)})
    m = QixiV2(c, allocate_banks=False, with_ema=False)
    s = BankStore(c).attach(m)
    before = s.master.clone()
    ids = s.rotate()
    y, r, _ = m.moe(torch.randn(2, 4, 32), torch.zeros(2, 8))
    assert torch.isin(r[:, 0], ids[0]).all()
    y.square().sum().backward()
    s.mark(r); s.step(1e-2)
    s.writeback()
    for l in range(2):
        for e in range(4):
            if e in ids[l] and s.steps[l, e] > 0:
                assert (s.master[l, e] == 0.25).all()
            else:
                assert torch.equal(before[l, e], s.master[l, e])
    assert s.steps.sum() > 0
    bs = m.bank_sets()[0]
    s.release()
    assert bs.w1 is None and not list(bs.parameters())


def test_total_loss_backward(cfg, model):
    model.train()
    batch = collate(transitions(2, 4, "memory"), cfg, model)
    batch.force_open[:] = True
    loss, terms, stats = LossComputer(model)(batch)
    assert {"jepa", "roll", "ens", "rew", "out", "risk", "critic", "act", "self", "nce", "halt", "gw"} <= set(terms)
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(stats["returns"]).all()
    named = dict(model.named_parameters())
    assert all(torch.isfinite(p.grad).all() for p in named.values() if p.grad is not None)
    for n in ("encoder.vox_proj.weight", "fast.key_proj.weight", "self_model.h2.weight", "memory.key_head.weight",
              "memory.rec.weight", "ac.actor_net.inp.weight", "risk.members.0.0.weight"):
        assert named[n].grad is not None, n


def test_collector_and_buffer(cfg, model):
    buf = ReplayBuffer(1000)
    col = Collector(model, buf, length=8)
    eps = col.collect(9, "p2", .5)
    assert len(eps) == 2 and len(buf) == 18
    buf2 = ReplayBuffer(1000); buf2.load_state_dict(buf.state_dict())
    seqs, _ = buf2.sample_seqs(2, 4, np.random.default_rng(0))
    assert collate(seqs, cfg).actions.shape == (2, 4)


def _plumbing_trainer(c, out, mode):
    """Trainer whose optimizers are stubbed, so only bookkeeping and RNG are exercised."""
    t = Trainer(QixiV2(c, allocate_banks=mode == "none"), out)
    for o in t._opts():
        o.step = lambda *a, **k: None
    return t


@pytest.mark.parametrize("mode", ["windowed", "none"])
def test_resume_is_exact(cfg, tmp_path, mode, monkeypatch):
    monkeypatch.setattr(bank_store, "adam8_update", lambda *a: None)
    c = cfg.replace(offload={"mode": mode, "resident_per_layer": 3, "window_steps": 2}, train={"seq_len": 3})
    seqs = transitions(2, 3)
    batch = collate(seqs, c)
    t1 = _plumbing_trainer(c, tmp_path, mode)
    before = {n: p.detach().clone() for n, p in t1.m.core_parameters()}
    t1.step = 2
    t1.val = seqs
    t1.train_step(batch)
    path = t1.save()
    r1 = t1.rng.random()
    l1 = [t1.train_step(batch) for _ in range(2)]
    t2 = _plumbing_trainer(c, tmp_path, mode)
    t2.load()
    assert path is not None and t2.step == 3
    assert phase_of(t2.step, c)[0] == "p2" and "act" in l1[0]
    assert t2.rng.random() == r1
    l2 = [t2.train_step(batch) for _ in range(2)]
    assert l1 == l2 and torch.equal(t1.demand, t2.demand)
    if t1.store is not None:
        assert t1.store.window == t2.store.window == 1
        assert torch.equal(t1.store.resident, t2.store.resident) and torch.equal(t1.store.master, t2.store.master)
    for (n, p), (_, q) in zip(t1.m.core_parameters(), t2.m.core_parameters()):
        assert torch.equal(p, q), n
        assert torch.allclose(before[n], p, atol=1e-6), n
    assert len(t2.validate()["conf"]) == 6

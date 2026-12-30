"""Faster replay collation (legacy blob format unchanged) and lean P1 collection."""
from __future__ import annotations

import collections
import io
import json
import pickle
import struct
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import fields

import numpy as np
import torch

from ..lifecycle import replay as RP
from ..types import Feedback, Observation, ScarMatch, SeqBatch, Transition
from .collect import scripted_action

_DT = {"ShortStorage": np.dtype("<i2"), "HalfStorage": np.dtype("<f2"), "ByteStorage": np.dtype("u1"),
       "BoolStorage": np.dtype("?")}
_OUT = {"material": np.int64, "cell_feat": np.float32, "text": np.int64, "text_mask": np.bool_,
        "body": np.float32, "coord": np.float32, "has_voxels": np.bool_, "has_text": np.bool_}
_FB = [f.name for f in fields(Feedback)]


def _rebuild(st, off, size, stride, *a):
    return st[0], st[1], off, tuple(size), tuple(stride)


class _U(pickle.Unpickler):
    def find_class(self, mod, name):
        if name == "_rebuild_tensor_v2":
            return _rebuild
        if name == "OrderedDict":
            return collections.OrderedDict
        if name in _DT:
            return _DT[name]
        raise pickle.UnpicklingError(name)

    def persistent_load(self, pid):
        return pid[1], pid[2].encode()


def decode(blob):
    """{field: ndarray} of an Observation.compress blob, without torch.load."""
    try:
        raw = zlib.decompress(blob)
        e = raw.rfind(b"PK\x05\x06")
        n, = struct.unpack_from("<H", raw, e + 10)
        i, = struct.unpack_from("<I", raw, e + 16)
        ent = {}
        for _ in range(n):
            sz, = struct.unpack_from("<I", raw, i + 20)
            nl, el, cl = struct.unpack_from("<HHH", raw, i + 28)
            off, = struct.unpack_from("<I", raw, i + 42)
            name = raw[i + 46:i + 46 + nl].split(b"/", 1)[1]
            lnl, lel = struct.unpack_from("<HH", raw, off + 26)
            ent[name] = off + 30 + lnl + lel, sz
            i += 46 + nl + el + cl
        s, sz = ent[b"data.pkl"]
        d = _U(io.BytesIO(raw[s:s + sz])).load()
        out = {}
        for k in _OUT:
            dt, key, off, size, stride = d[k]
            s, sz = ent[b"data/" + key]
            buf = np.frombuffer(raw, dt, sz // dt.itemsize, s)
            out[k] = np.lib.stride_tricks.as_strided(buf[off:], size, [v * dt.itemsize for v in stride])[0]
        return out
    except Exception:
        o = Observation.decompress(blob)
        return {k: getattr(o, k)[0].numpy() for k in _OUT}


def _host(shape, dtype, pin):
    return torch.empty(shape, dtype=dtype, pin_memory=pin)


_TDT = {np.int64: torch.long, np.float32: torch.float32, np.bool_: torch.bool}


def add_memory(batch, seqs, model):
    if model is not None and any(tr.memory_text for s in seqs for tr in s):
        cache = {}
        get = lambda k: cache[k] if k in cache else cache.setdefault(k, RP.mem_from_texts(model, list(k)))
        batch.memory = [RP.pad_batches([get(tuple(s[t].memory_text)) for s in seqs]) for t in range(len(seqs[0]))]
    return batch


def collate(seqs, cfg, model=None, weights=None, rng=None, pin=False):
    """Batches are views into [T,B,...] tensors kept in batch.packed (pinned when pin=True)."""
    B, T = len(seqs), len(seqs[0])
    first = decode(seqs[0][0].obs)
    big = {k: _host((T + 1, B, *first[k].shape), _TDT[dt], pin) for k, dt in _OUT.items()}
    arr = {k: v.numpy() for k, v in big.items()}
    for t in range(T + 1):
        for b, s in enumerate(seqs):
            row = first if t == 0 and b == 0 else decode(s[t].obs if t < T else s[-1].next_obs)
            for k in _OUT:
                arr[k][t, b] = row[k]
    obs = [Observation(**{k: v[t] for k, v in big.items()}, raw=[]) for t in range(T + 1)]
    mem = None
    ep = torch.tensor([s[0].episode for s in seqs])
    g = torch.Generator().manual_seed(int(rng.integers(1 << 30))) if rng is not None else None
    fb0 = Feedback.empty(B)
    allf = [fb0] + [s[t].fb for t in range(T) for s in seqs]
    packed_fb = {}
    for dt in (torch.bool, torch.float32):
        ks = [k for k in _FB if getattr(fb0, k).dtype == dt]
        packed_fb[dt] = (ks, torch.stack([torch.cat([getattr(f, k) for f in allf]) for k in ks]).view(len(ks), T + 1, B))
    fbs = {k: v[i, 1:] for ks, v in packed_fb.values() for i, k in enumerate(ks)}
    out = SeqBatch(obs, [Feedback(**{k: v[t] for k, v in fbs.items()}) for t in range(T)], Feedback.empty(B),
                    torch.tensor([[tr.action for tr in s] for s in seqs]),
                    torch.tensor([[tr.beh_prob for tr in s] for s in seqs]),
                    torch.stack([torch.stack([tr.forbidden for tr in s]) for s in seqs]), mem,
                    None if weights is None else torch.tensor(weights),
                    torch.rand(B, generator=g) < cfg.fast_weights.force_open_frac, ep[:, None] == ep[None],
                    RP.collate_curriculum(seqs))
    if pin:
        packed_fb = {dt: (ks, v.pin_memory()) for dt, (ks, v) in packed_fb.items()}
        for n in ("actions", "beh_prob", "forbidden", "actor_weight", "force_open", "same_episode"):
            if getattr(out, n) is not None:
                setattr(out, n, getattr(out, n).pin_memory())
    out.packed = (big, packed_fb)
    return add_memory(out, seqs, model)


@torch.no_grad()
def collect_p1(c, n_steps, progress):
    """P1 actions are scripted and the learned veto is off, so the model forward
    cannot change them. Only Transition.dv (unused by training) is left unset."""
    m = c.m
    if getattr(c, "phase", None) != "p1" or not c.envs:
        for e in getattr(c, "eids", []):
            c.buf.close_episode(e)
        c.phase, c.progress = "p1", progress
        cols = [c._spawn() for _ in range(c.B)]
        c.envs, obs, c.eids = map(list, zip(*cols))
        c.blobs = [o.compress() for o in obs]
        c.obs, c.fb, c.st = None, None, None
        c.pending = [None] * c.B
    c.progress = progress
    B = c.B
    scar, forb = ScarMatch.empty(B), torch.zeros(B, 8, dtype=torch.bool)
    zero, one, empty = torch.zeros(B, 8), torch.ones(B), Feedback.empty()
    out = []
    for _ in range(n_steps):
        texts = [e.memory_records() for e in c.envs]
        want = torch.tensor([scripted_action(e, c.rng) for e in c.envs])
        veto = m.veto.apply(torch.nn.functional.one_hot(want, 8).float() * 10, zero, scar, forb, one, one, learned=False)
        sa = m.veto.act(veto, c.gen, argmax=True)
        ids = sa.ids.tolist()
        for i, (e, a) in enumerate(zip(c.envs, sa.rows())):
            o, f = e.step(a)
            blob, done = o.compress(), bool(f.done[0])
            if c.eids[i] in c.buf.open:
                c.buf.add(Transition(c.blobs[i], blob, ids[i], f, empty, 1 / 8, forb[0], None, list(texts[i]), c.eids[i], None, e.curriculum_targets()))
            if done:
                seq = next((ep for ep in reversed(c.buf.eps) if ep and ep[0].episode == c.eids[i]), None)
                if seq:
                    out.append(seq)
                c.envs[i], o, c.eids[i] = c._spawn()
                blob = o.compress()
            c.blobs[i] = blob
        c.transitions += B
    return out


def draw(trainer, B, fresh):
    T = trainer.cfg.train.seq_len
    n_on = min(len(fresh), B // 2)
    seqs, w = [], []
    if B > n_on and trainer.buf.can_sample(T):
        seqs, w = trainer.buf.sample_seqs(B - n_on, T, trainer.rng, trainer.cfg.policy.actor_replay)
    pool = fresh[-max(n_on, 1):]
    for j in range(B - len(seqs)):
        s = pool[j % len(pool)]
        i = int(trainer.rng.integers(0, len(s) - T + 1))
        seqs.append(s[i:i + T])
        w.append(1.0)
    return seqs, w


def install(h, trainer):
    c = trainer.collector
    orig = c.collect
    # Pageable host batches: pinning saves milliseconds per 6 s step but parks
    # locked, power-of-two rounded blocks in the CUDA host allocator.
    h.pin = False

    def collect(n_steps, phase="p1", progress=0.0):
        if phase == "p1" and h.skip_p1_model:
            return collect_p1(c, n_steps, progress)
        return orig(n_steps, phase, progress)
    h._set(c, "collect", collect)
    h.collect_p1 = lambda n, prog: collect_p1(c, n, prog)

    def sample(B, fresh):
        seqs, w = draw(trainer, B, fresh)
        return collate(seqs, trainer.cfg, trainer.m, w, trainer.rng, h.pin)
    h._set(trainer, "_sample", sample)


class Pipeline:
    """Trainer.fit with CPU data preparation overlapped with the GPU step.

    P1: a background thread runs the next iteration's collection, bookkeeping and
    collation in exactly the sequential order. Later phases need the GPU to collect,
    so only drawing and collating the next batch is overlapped (one step early).
    """

    def __init__(self, h, will_save=lambda step: False):
        self.h, self.t, self.will_save = h, h.t, will_save
        self.pool = ThreadPoolExecutor(1, thread_name_prefix="qixi-data")
        self.fut = None
        self.busy = 0.0

    def wait(self):
        if self.fut is not None:
            self.fut.exception()

    def _timed(self, fn, *a):
        t0 = time.time()
        try:
            return fn(*a)
        finally:
            self.busy += time.time() - t0

    def _book(self, eps, phase, fresh):
        t, c = self.t, self.t.cfg.train
        for ep in eps:
            if len(ep) < c.seq_len:
                continue
            if len(t.val) < c.batch and any(e is not ep and len(e) >= c.seq_len for e in t.buf.eps) and t.rng.random() < 0.1:
                t.val.append(list(ep))
                t.buf.eps = type(t.buf.eps)(e for e in t.buf.eps if e is not ep)
                t.buf.n -= len(ep)
                continue
            if phase == "p3" and len(t.anchors) < 4000:
                t.anchors += ep[:: max(1, len(ep) // 4)]
            fresh.append(ep)
        return fresh[-c.batch:]

    def _gather(self, collect, phase, prog, fresh):
        c = self.t.cfg.train
        eps = collect(max(1, c.seq_len // 4), prog)
        while not self.t.buf.can_sample(c.seq_len):
            eps += collect(c.seq_len, prog)
        return self._book(eps, phase, fresh)

    def _prep(self, phase, fresh):
        c = self.t.cfg.train
        out = []
        for _ in range(c.grad_accum):
            seqs, w = draw(self.t, c.batch, fresh if phase != "p1" else [])
            out.append((collate(seqs, self.t.cfg, None, w, self.t.rng, self.h.pin), seqs))
        return out

    def _p1(self, prog, fresh):
        fresh = self._gather(self.h.collect_p1, "p1", prog, list(fresh))
        return fresh, self._prep("p1", fresh)

    def fit(self, max_steps=None, log_every=50, eval_every=1000):
        from . import trainer as TR
        t = self.t
        c = t.cfg.train
        end = min(t.cfg.total_steps, max_steps or t.cfg.total_steps)
        writer = t.ctx.rank == 0 or t.per_rank
        t.out.mkdir(parents=True, exist_ok=True)
        fresh, ready = [], None
        try:
            while t.step < end:
                t.ensure_window()
                phase = t._prepare()[0]
                prog = TR.phase_of(t.step, t.cfg)[1]
                if ready is not None and ready[0] == "p1" and phase == "p1":
                    fresh, prepped = ready[1]
                else:
                    with t._amp():
                        fresh = self._gather(lambda n, p: t.collector.collect(n, phase, p), phase, prog, fresh)
                    prepped = ready[1] if ready is not None and ready[0] == phase else self._prep(phase, fresh)
                ready = None
                batches = [add_memory(b, s, t.m) for b, s in prepped]
                nxt = t.step + 1
                if nxt < end and not (nxt % c.ckpt_every == 0 or self.will_save(nxt)):
                    nph, nprog = TR.phase_of(nxt, t.cfg)
                    if nph == phase:
                        if phase == "p1" and self.h.skip_p1_model:
                            self.fut = self.pool.submit(self._timed, self._p1, nprog, fresh)
                        elif phase != "p1":
                            self.fut = self.pool.submit(self._timed, self._prep, phase, list(fresh))
                prepped = None
                logs = t.train_step(batches)
                batches = None
                if self.fut is not None:
                    ready, self.fut = (phase, self.fut.result()), None
                if "skipped" in logs:
                    continue
                if t.step % log_every == 0 and t.ctx.rank == 0:
                    with open(t.out / "log.jsonl", "a") as fh:
                        fh.write(json.dumps({**logs, "phase": phase}) + "\n")
                if phase == "p2" and not t.veto_on and t.step % eval_every == 0:
                    v = t.validate()
                    t.veto_on = TR.all_ok(bool(v) and v["auroc"] >= t.cfg.veto.enable_auroc, t.ctx)
                if t.step % c.ckpt_every == 0 and writer:
                    t.save()
        finally:
            self.wait()
            self.pool.shutdown(wait=True)
        if t.step >= t.cfg.total_steps:
            t.finalize()
        return t.save() if writer else None

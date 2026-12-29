"""Faster replay collation (legacy blob format unchanged) and lean P1 collection."""
from __future__ import annotations

import collections
import io
import pickle
import struct
import zlib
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


def collate(seqs, cfg, model=None, weights=None, rng=None):
    B, T = len(seqs), len(seqs[0])
    rows = [[decode(s[t].obs if t < T else s[-1].next_obs) for s in seqs] for t in range(T + 1)]
    big = {}
    for k, dt in _OUT.items():
        arr = np.empty((T + 1, B, *rows[0][0][k].shape), dt)
        for t in range(T + 1):
            for b in range(B):
                arr[t, b] = rows[t][b][k]
        big[k] = torch.from_numpy(arr)
    obs = [Observation(**{k: v[t] for k, v in big.items()}, raw=[]) for t in range(T + 1)]
    mem = None
    if model is not None and any(tr.memory_text for s in seqs for tr in s):
        cache = {}
        get = lambda k: cache[k] if k in cache else cache.setdefault(k, RP.mem_from_texts(model, list(k)))
        mem = [RP.pad_batches([get(tuple(s[t].memory_text)) for s in seqs]) for t in range(T)]
    ep = torch.tensor([s[0].episode for s in seqs])
    g = torch.Generator().manual_seed(int(rng.integers(1 << 30))) if rng is not None else None
    fbs = {k: torch.cat([getattr(s[t].fb, k) for t in range(T) for s in seqs]).view(T, B) for k in _FB}
    return SeqBatch(obs, [Feedback(**{k: v[t] for k, v in fbs.items()}) for t in range(T)], Feedback.empty(B),
                    torch.tensor([[tr.action for tr in s] for s in seqs]),
                    torch.tensor([[tr.beh_prob for tr in s] for s in seqs]),
                    torch.stack([torch.stack([tr.forbidden for tr in s]) for s in seqs]), mem,
                    None if weights is None else torch.tensor(weights),
                    torch.rand(B, generator=g) < cfg.fast_weights.force_open_frac, ep[:, None] == ep[None])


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
                c.buf.add(Transition(c.blobs[i], blob, ids[i], f, empty, 1 / 8, forb[0], None, list(texts[i]), c.eids[i]))
            if done:
                seq = next((ep for ep in reversed(c.buf.eps) if ep and ep[0].episode == c.eids[i]), None)
                if seq:
                    out.append(seq)
                c.envs[i], o, c.eids[i] = c._spawn()
                blob = o.compress()
            c.blobs[i] = blob
        c.transitions += B
    return out


def install(h, trainer):
    c = trainer.collector
    orig = c.collect

    def collect(n_steps, phase="p1", progress=0.0):
        if phase == "p1" and h.skip_p1_model:
            return collect_p1(c, n_steps, progress)
        return orig(n_steps, phase, progress)
    h._set(c, "collect", collect)

    def sample(B, fresh):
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
        return collate(seqs, trainer.cfg, trainer.m, w, trainer.rng)
    h._set(trainer, "_sample", sample)

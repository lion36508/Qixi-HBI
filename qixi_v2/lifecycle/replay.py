"""Compact replay storage and prioritized sampling (§6.2, §7.3)."""
from __future__ import annotations

from collections import deque
from dataclasses import asdict

import numpy as np
import torch

from ..memory.perceiver import pad_batches
from ..memory.retriever import encode_records
from ..types import Feedback, MemoryBatch, Observation, SeqBatch, Transition, cat_rows


def priority_probs(prio, alpha=0.6, beta=0.4):
    prio = np.asarray(prio, np.float64)
    w = np.power(np.maximum(prio, 1e-8), alpha)
    p = w / w.sum()
    isw = np.power(len(prio) * p, -beta)
    return p, isw / isw.max()


class ReplayBuffer:
    """Ring of contiguous episodes; sequences never cross episode boundaries."""

    def __init__(self, capacity: int):
        self.capacity = capacity
        self.eps: deque[list[Transition]] = deque()
        self.open: dict[int, list] = {}
        self.n = self.total = 0
        self._next = 0
        self.stamp: dict[int, int] = {}

    def __len__(self):
        return self.n

    def new_episode(self) -> int:
        self._next += 1
        ep = []
        self.eps.append(ep)
        self.open[self._next] = ep
        return self._next

    def add(self, tr: Transition):
        self.open[tr.episode].append(tr)
        self.n += 1; self.total += 1
        self.stamp[tr.episode] = self.total
        if bool(tr.fb.done[0]):
            self.open.pop(tr.episode, None)
        while self.n > self.capacity and len(self.eps) > 1:
            old = self.eps.popleft()
            self.n -= len(old)
            if old:
                self.open.pop(old[0].episode, None); self.stamp.pop(old[0].episode, None)

    def discard(self, eid):
        self.eps.remove(self.open.pop(eid))

    def close_episode(self, eid):
        self.open.pop(eid, None)

    def items(self):
        return [t for ep in self.eps for t in ep]

    def recent(self, k, rng):
        pool = []
        for ep in reversed(self.eps):
            pool.extend(ep)
            if len(pool) >= max(k * 8, 64):
                break
        return [pool[i] for i in rng.integers(0, len(pool), k)] if pool and k > 0 else []

    def can_sample(self, T):
        return any(len(ep) >= T for ep in self.eps)

    def sample_seqs(self, B, T, rng, actor_window=20000):
        cand = [ep for ep in self.eps if len(ep) >= T]
        if not cand:
            raise ValueError(f"no episode with {T} transitions")
        lens = np.array([len(ep) - T + 1 for ep in cand], float)
        seqs, weights = [], []
        for i in rng.choice(len(cand), B, p=lens / lens.sum()):
            ep = cand[i]
            s = int(rng.integers(0, len(ep) - T + 1))
            seqs.append(ep[s:s + T])
            age = self.total - self.stamp[ep[0].episode] + len(ep) - s
            weights.append(float(age <= actor_window))
        return seqs, weights

    def state_dict(self):
        return {"eps": [[_ser(t) for t in ep] for ep in self.eps], "total": self.total, "next": self._next,
                "stamp": dict(self.stamp)}

    def load_state_dict(self, d):
        self.eps = deque([_de(t) for t in ep] for ep in d["eps"])
        self.total, self._next, self.stamp = d["total"], d["next"], dict(d["stamp"])
        self.n, self.open = sum(map(len, self.eps)), {}


def _ser(t: Transition):
    return asdict(t)


def _de(d):
    d = dict(d)
    for k in ("fb", "fb_prev"):
        d[k] = Feedback(**d[k]) if d.get(k) is not None else None
    return Transition(**d)


def make_transition(obs, next_obs, a, fb, fb_prev, eid, beh=1.0, forbidden=None, route=None, texts=(), i=0, curriculum=None):
    cpu = lambda f: None if f is None else Feedback(**{k: v[i:i + 1].detach().cpu().clone() for k, v in vars(f).items()})
    prev = cpu(fb_prev) if fb_prev is not None else Feedback.empty()
    return Transition(obs if isinstance(obs, bytes) else obs.compress(i),
                      next_obs if isinstance(next_obs, bytes) else next_obs.compress(i), int(a), cpu(fb), prev,
                      float(beh), torch.zeros(8, dtype=torch.bool) if forbidden is None else forbidden.cpu().clone(),
                      None if route is None else route.cpu().clone(), list(texts), eid, None, curriculum)


def collate_curriculum(seqs):
    if not any(getattr(tr, "curriculum", None) is not None for s in seqs for tr in s):
        return None
    B, T = len(seqs), len(seqs[0])
    mat_props = torch.zeros(B, T, 6, dtype=torch.float32)
    mat_mask = torch.zeros(B, T, dtype=torch.float32)
    self_other = torch.zeros(B, T, dtype=torch.float32)
    self_other_mask = torch.zeros(B, T, dtype=torch.float32)
    cat_id = torch.zeros(B, T, dtype=torch.long)
    cat_mask = torch.zeros(B, T, dtype=torch.float32)
    idk_label = torch.zeros(B, T, dtype=torch.float32)
    idk_mask = torch.zeros(B, T, dtype=torch.float32)
    for b, s in enumerate(seqs):
        for t, tr in enumerate(s):
            c = getattr(tr, "curriculum", None)
            if c is None:
                continue
            mat_props[b, t] = torch.tensor(c["mat_props"], dtype=torch.float32)
            mat_mask[b, t] = float(c["mat_mask"])
            self_other[b, t] = float(c["self_other"])
            self_other_mask[b, t] = float(c["self_other_mask"])
            cat_id[b, t] = int(c["cat_id"])
            cat_mask[b, t] = float(c["cat_mask"])
            idk_label[b, t] = float(c["idk_label"])
            idk_mask[b, t] = float(c["idk_mask"])
    return {
        "mat_props": mat_props, "mat_mask": mat_mask,
        "self_other": self_other, "self_other_mask": self_other_mask,
        "cat_id": cat_id, "cat_mask": cat_mask,
        "idk_label": idk_label, "idk_mask": idk_mask,
    }


def mem_from_texts(model, texts):
    c = encode_records(model.encoder, model.cfg, texts)
    meta = torch.zeros(1, len(texts), 8, device=c.device)
    meta[..., 3] = meta[..., 7] = 1
    return MemoryBatch(c[None], meta, torch.ones(1, len(texts), dtype=torch.bool, device=c.device),
                       torch.zeros(1, 8, dtype=torch.bool, device=c.device))


def collate(seqs, cfg, model=None, weights=None, rng=None) -> SeqBatch:
    B, T = len(seqs), len(seqs[0])
    obs = [cat_rows([Observation.decompress(s[t].obs) for s in seqs]) for t in range(T)]
    obs.append(cat_rows([Observation.decompress(s[-1].next_obs) for s in seqs]))
    mem = None
    if model is not None and any(tr.memory_text for s in seqs for tr in s):
        cache = {}
        get = lambda k: cache[k] if k in cache else cache.setdefault(k, mem_from_texts(model, list(k)))
        mem = [pad_batches([get(tuple(s[t].memory_text)) for s in seqs]) for t in range(T)]
    ep = torch.tensor([s[0].episode for s in seqs])
    g = torch.Generator().manual_seed(int(rng.integers(1 << 30))) if rng is not None else None
    # Recurrent state starts fresh at each sampled window, so the first feedback is invalid.
    return SeqBatch(obs, [cat_rows([s[t].fb for s in seqs]) for t in range(T)], Feedback.empty(B),
                    torch.tensor([[tr.action for tr in s] for s in seqs]),
                    torch.tensor([[tr.beh_prob for tr in s] for s in seqs]),
                    torch.stack([torch.stack([tr.forbidden for tr in s]) for s in seqs]), mem,
                    None if weights is None else torch.tensor(weights),
                    torch.rand(B, generator=g) < cfg.fast_weights.force_open_frac, ep[:, None] == ep[None],
                    collate_curriculum(seqs))


def compose_sleep_batch(mix, scars, replay, anchors, rng):
    n_s, n_r, n_a = mix
    picked = scars.sample(n_s, rng) if scars is not None else []
    recent = replay.recent(n_r + n_s - len(picked), rng)
    anc = [anchors[i] for i in rng.integers(0, len(anchors), n_a)] if anchors and n_a else []
    return picked, recent, anc

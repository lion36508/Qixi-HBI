"""Background memory retrieval with an immune gate (§8.5)."""
from __future__ import annotations

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import torch

from src.qixi.actions import ACTION_TO_ID

from ..cognition.veto import shield_mask
from ..types import MemoryBatch, encode_bytes
from .store import V2MemoryStore, content_text, rule_forbids


class ImmuneGate:
    """Diagonal Mahalanobis gate ported from v1 EvolutionaryPriorCore."""

    def __init__(self, dim, limit=6.0, warmup=16):
        self.mean, self.var = torch.zeros(dim), torch.ones(dim)
        self.limit, self.warmup, self.n = limit, warmup, 0

    def __call__(self, x):
        x = x.detach().float().cpu()
        finite = torch.isfinite(x).all(-1)
        xc = torch.nan_to_num(x, 0.0, 0.0, 0.0)
        dist = ((xc - self.mean).pow(2) / (self.var + 1e-4)).mean(-1).sqrt()
        ok = finite & ((dist <= self.limit) | (self.n < self.warmup))
        if bool(ok.any()):
            clean = xc[ok]
            for row in clean:
                self.n += 1
                a = max(0.01, 1 / self.n)
                diff = row - self.mean
                self.mean += a * diff
                self.var = (1 - a) * self.var + a * diff.pow(2) if self.n > 1 else self.var
        return ok


def record_text(rec: dict, limit: int = 1024) -> bytes:
    return f"{rec['subject']}: {content_text(rec['content'])}".encode()[:limit]


@torch.no_grad()
def encode_records(encoder, cfg, texts: list) -> torch.Tensor:
    dev = encoder.pos.device
    if not texts:
        return torch.zeros(0, cfg.model.d_model, device=dev)
    pairs = [encode_bytes(cfg, t) for t in texts]
    return encoder.encode_text(torch.stack([p[0] for p in pairs]).to(dev), torch.stack([p[1] for p in pairs]).to(dev)).float()


class MemoryRetriever:
    """poll() returns the latest completed MemoryBatch for one agent (B=1).

    Text encoding runs on the caller's thread so the GPU model is never touched
    from the worker; only SQLite work happens in the background.
    """

    def __init__(self, cfg, encoder, db_path=None, forbidden=(), background=True, encoder_version="mem-key-v1"):
        self.cfg, self.c, self.encoder = cfg, cfg.memory, encoder
        self.path, self.ev = db_path, encoder_version
        self.shield = shield_mask(set(forbidden) or None)
        self.gate = ImmuneGate(cfg.model.d_model, self.c.immune_max)
        self.pool = ThreadPoolExecutor(1, thread_name_prefix="qixi-mem") if background else None
        self._stores: dict[int, V2MemoryStore] = {}
        self.fixed_records: list[str] | None = None   # benchmark / collection hook
        self.reset()

    def reset(self):
        self.cache = MemoryBatch.empty(1, self.cfg.model.d_model)
        self.cache.forbidden = self.shield[None].clone()
        self.future, self.age, self.last_coord, self.seen = None, 10 ** 9, None, None
        self.records: list[dict] = []
        self._rules: list[dict] = []

    def _store(self):
        tid = threading.get_ident()
        if tid not in self._stores and self.path is not None:
            self._stores[tid] = V2MemoryStore(self.path, self.ev)
        return self._stores.get(tid)

    def _fetch(self, raw, key):
        s = self._store()
        recs = s.retrieve(raw)
        if key is not None:
            have = {r["id"] for r in recs}
            recs += [r for r in s.by_key(key, 8) if r["id"] not in have]
        return True, recs[:self.c.max_records], s.rules(raw)

    def _forbidden(self, raw):
        mask = self.shield.clone()
        for r in self._rules:
            name = rule_forbids(r, raw)
            if name:
                mask[ACTION_TO_ID[name]] = True
        return mask[None]

    def _build(self, recs, texts, raw):
        content = encode_records(self.encoder, self.cfg, texts)
        now = time.time()
        meta = torch.zeros(len(texts), 8)
        for i, r in enumerate(recs):
            meta[i] = torch.tensor([r.get("mx", 0), r.get("my", 0), r.get("mz", 0), r.get("confidence", 1.0),
                                    r.get("distance", 0.0), float(r.get("kind") == "rule"),
                                    float(torch.log1p(torch.tensor(max(0.0, now - r.get("created_at", now)))) / 20),
                                    r.get("relevance", 1.0)])
        valid = self.gate(content) if recs else torch.ones(len(texts), dtype=torch.bool)
        self.cache = MemoryBatch(content[None], meta[None].to(content.device), valid[None].to(content.device),
                                 self._forbidden(raw).to(content.device))

    def _db_changed(self):
        s = self._store()
        v = s.version()
        self._dirty = getattr(self, "_dirty", False) or v != getattr(self, "_dv", v)
        self._dv = v
        return self._dirty

    def poll(self, obs, key=None) -> MemoryBatch:
        raw = obs.raw[0] if obs.raw else {}
        if self.path is None or self.fixed_records is not None:
            self._rules = self._rules if self.path is not None else []
            texts = list(self.fixed_records or [])[:self.c.max_records]
            self._build([], texts, raw)
            self.cache.meta[..., 3] = 1.0
            self.cache.meta[..., 7] = 1.0
            return self.cache
        coord = raw.get("position")
        pos = torch.tensor([float(coord.get(a, 0)) for a in "xyz"]) if isinstance(coord, dict) else obs.coord[0].cpu()
        self.age += 1
        due = (self.age >= self.c.refresh_every or self._db_changed()
               or (self.last_coord is not None and float((pos - self.last_coord).norm()) > self.c.refresh_dist))
        if self.future is not None and self.future.done():
            self._accept(self.future.result(), raw)
            self.future = None
        if due and self.future is None:
            self.age, self.last_coord, self._dirty = 0, pos, False
            k = None if key is None else key.detach().float().cpu()
            raw_c = json.loads(json.dumps(raw, default=str)) if raw else {}
            if self.pool is None or self.seen is None:
                # The very first lookup is synchronous so shield rules apply from step 0.
                self._accept(self._fetch(raw_c, k), raw)
            else:
                self.future = self.pool.submit(self._fetch, raw_c, k)
        self.cache.forbidden = self._forbidden(raw).to(self.cache.content.device)
        return self.cache

    def _accept(self, res, raw):
        self.seen, self.records, self._rules = res
        self._build(self.records, [record_text(r, self.c.record_bytes) for r in self.records], raw)

    def close(self):
        if self.pool is not None:
            self.pool.submit(lambda: [st.close() for tt, st in self._stores.items() if tt == threading.get_ident()]).result()
            self.pool.shutdown()
        main = self._stores.get(threading.get_ident())
        if main:
            main.close()
        self._stores.clear()

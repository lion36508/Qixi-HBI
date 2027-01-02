"""Host-owned bank masters, 8-bit moments and residency windows (§8.6)."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch

from ..model.moe import init_bank_weights
from ..ops.packing import pack_weight
from .optim import BLOCK, adam8_update


class BankStore:
    def __init__(self, cfg, device="cpu", candidate_range=None, allocate=True):
        c, self.c = cfg.moe, cfg.offload
        self.cfg = cfg
        self.L, self.E, self.h, self.d = c.layers, c.n_banks, c.bank_hidden, cfg.model.d_model
        self.nw = self.d * self.h
        self.nb = 2 * self.nw + self.h
        self.nblk = math.ceil(self.nb / BLOCK)
        self.device = torch.device(device)
        self.mode = self.c.mode
        self.range = tuple(candidate_range or (0, self.E))
        self.R = self.E if self.mode == "full" else self.c.resident_per_layer
        self.resident = None
        self.sets = None
        self.window = -1
        self.demand = torch.zeros(self.L, self.E)
        self.cursor = [0] * self.L
        self.compute_dtype = torch.float16 if (self.device.type == "cuda" and cfg.train.amp == "fp16") else torch.float32
        self._alloc()
        if allocate:
            self.init_weights()

    def _alloc(self):
        mmap = self.c.master_store == "mmap"
        root = Path(self.c.mmap_dir)
        if mmap:
            root.mkdir(parents=True, exist_ok=True)

        def arr(name, shape, dt):
            if not mmap:
                return torch.zeros(shape, dtype=dt)
            nd = {torch.float32: np.float32, torch.uint8: np.uint8}[dt]
            mm = np.memmap(root / f"{name}_{self.range[0]}.bin", nd, "w+", shape=shape)
            return torch.from_numpy(np.asarray(mm))
        self.lo, self.hi = self.range if self.mode == "ep2" else (0, self.E)
        K = self.hi - self.lo
        self.master = arr("master", (self.L, K, self.nb), torch.float32)
        self.mq = arr("m", (self.L, K, self.nb), torch.uint8)
        self.mmax = arr("mmax", (self.L, K, self.nblk), torch.float32)
        self.vq = arr("v", (self.L, K, self.nb), torch.uint8)
        self.vmax = arr("vmax", (self.L, K, self.nblk), torch.float32)
        self.steps = torch.zeros(self.L, K, dtype=torch.long)

    def init_weights(self):
        for l in range(self.L):
            self.mq[l].fill_(127); self.mmax[l].fill_(1); self.vmax[l].fill_(1)
            for e in range(self.lo, self.hi):
                g = torch.Generator().manual_seed(self.cfg.seed * 100003 + l * 1000 + e)
                w1, w2, gain = init_bank_weights(1, self.d, self.h, g)
                self.master[l, e - self.lo] = torch.cat([w1.view(-1), w2.view(-1), gain.view(-1)])

    def attach(self, model):
        self.sets = model.bank_sets()
        if len(self.sets) != self.L:
            raise ValueError("bank layer mismatch")
        return self

    def split(self, flat):
        n = flat.shape[0]
        return (flat[:, :self.nw].reshape(n, self.h, self.d), flat[:, self.nw:2 * self.nw].reshape(n, self.d, self.h),
                flat[:, 2 * self.nw:].reshape(n, self.h))

    def join(self, w1, w2, g):
        return torch.cat([w1.flatten(1), w2.flatten(1), g.flatten(1)], 1)

    def select(self, demand) -> torch.Tensor:
        cand = list(range(self.lo, self.hi))
        if self.mode == "full":
            return torch.arange(self.E).repeat(self.L, 1)
        self.demand = 0.9 * self.demand + 0.1 * demand.detach().float().cpu()
        hot_n = min(self.c.hot_per_layer, self.R)
        rows = []
        span = math.ceil(max(1, len(cand) - hot_n) / max(1, self.R - hot_n))
        for l in range(self.L):
            age = [int(self.window + 1 - self.last_seen[l, e]) for e in cand]
            rank = sorted(range(len(cand)), key=lambda i: (-age[i], (i - self.cursor[l]) % len(cand)))
            due = [cand[i] for i in rank if age[i] >= span][:self.R] if self.window >= span - 1 else []
            by_demand = sorted(cand, key=lambda e: -float(self.demand[l, e]))
            keep_hot = min(hot_n, self.R - len(due)) if len(due) > self.R - hot_n else hot_n
            hot = by_demand[:keep_hot]
            pick = list(hot)
            for i in rank:
                if len(pick) == self.R:
                    break
                if cand[i] not in pick:
                    pick.append(cand[i])
                    self.cursor[l] = (i + 1) % len(cand)
            rows.append(sorted(pick))
        sel = torch.tensor(rows)
        self.last_seen.scatter_(1, sel, self.window + 1)
        return sel

    @property
    def last_seen(self):
        if not hasattr(self, "_seen"):
            self._seen = torch.full((self.L, self.E), -1, dtype=torch.long)
        return self._seen

    def rotate(self, demand=None) -> torch.Tensor:
        if self.resident is not None:
            self.writeback()
        demand = torch.zeros(self.L, self.E) if demand is None else demand
        sel = self.select(demand)
        self.window += 1
        self.resident = sel
        self.stage = []
        self.touched = torch.zeros(self.L, self.R, dtype=torch.bool)
        for l, bs in enumerate(self.sets):
            loc = sel[l] - self.lo
            w1 = torch.empty(self.R, self.h, self.d, dtype=self.compute_dtype, device=self.device)
            w2 = torch.empty(self.R, self.d, self.h, dtype=self.compute_dtype, device=self.device)
            gn = torch.empty(self.R, self.h, dtype=self.compute_dtype, device=self.device)
            staged = None
            if self.mode != "full":
                staged = [torch.empty(self.R, src.shape[-1], dtype=src.dtype, device=self.device)
                          for src in (self.master, self.mq, self.mmax, self.vq, self.vmax)]
            for i, j in enumerate(loc.tolist()):
                for k, src in enumerate((self.master, self.mq, self.mmax, self.vq, self.vmax) if staged else ()):
                    staged[k][i].copy_(src[l, j], non_blocking=True)
                a, b, c = self.split(self.master[l, j:j + 1])
                w1[i].copy_(a[0]); w2[i].copy_(b[0]); gn[i].copy_(c[0])
            bs.set_resident(sel[l], w1, w2, gn)
            for p in (bs.w1, bs.w2, bs.gain):
                if p.dtype == torch.float16 and self.mode != "full":
                    p.register_post_accumulate_grad_hook(self._accum32)
            self.stage.append(staged)
        return sel

    def mark(self, route):
        """route [..., L, k] global ids that received tokens."""
        r = route.reshape(-1, self.L, route.shape[-1]).cpu()
        for l in range(self.L):
            self.touched[l] |= torch.isin(self.resident[l], r[:, l].unique())

    @staticmethod
    def _accum32(p):
        """Keep windowed bank gradients in FP32 while weights stay FP16."""
        if p.grad is None:
            return
        acc = getattr(p, "acc32", None)
        if acc is None:
            p.acc32 = p.grad.float()
        else:
            acc.add_(p.grad)
        p.grad = None

    def _grads(self, l):
        s = self.sets[l]
        return [getattr(p, "acc32", None) if getattr(p, "acc32", None) is not None else p.grad
                for p in (s.w1, s.w2, s.gain)]

    def grad_sq(self):
        tot = torch.zeros((), device=self.device)
        for l in range(self.L):
            for g in self._grads(l):
                if g is not None:
                    for i in range(len(g)):
                        tot += g[i].float().pow(2).sum()
        return tot

    @torch.no_grad()
    def step(self, lr, unscale=1.0):
        tc = self.cfg.train
        for l, bs in enumerate(self.sets):
            gr = self._grads(l)
            if all(g is None for g in gr):
                continue
            ps = (bs.w1, bs.w2, bs.gain)
            for i in self.touched[l].nonzero().flatten().tolist():
                j = int(self.resident[l, i]) - self.lo
                g = torch.cat([(gi[i] if gi is not None else torch.zeros_like(p[i])).flatten().float()
                               for gi, p in zip(gr, ps)]) * unscale
                self.steps[l, j] += 1
                if self.stage[l] is not None:
                    st = [s[i] for s in self.stage[l]]
                else:
                    st = [s[l, j] for s in (self.master, self.mq, self.mmax, self.vq, self.vmax)]
                adam8_update(st[0], g, *st[1:], int(self.steps[l, j]), lr, tc.betas, tc.weight_decay)
                for p, src in zip(ps, self.split(st[0][None])):
                    p.data[i].copy_(src[0])
        self.zero_grad()

    def zero_grad(self):
        for bs in self.sets:
            for p in (bs.w1, bs.w2, bs.gain):
                if p is not None:
                    p.grad = None
                    p.acc32 = None
        self.touched.zero_()

    def writeback(self):
        if self.resident is None:
            return
        for l, staged in enumerate(self.stage):
            if staged is None:
                continue
            for i, e in enumerate(self.resident[l].tolist()):
                for src, s in zip((self.master, self.mq, self.mmax, self.vq, self.vmax), staged):
                    src[l, e - self.lo].copy_(s[i])

    def release(self):
        self.writeback()
        for bs in self.sets:
            bs.release()
        self.resident, self.stage = None, []

    def pack_layer(self, l):
        out = {"p1": [], "s1": [], "p2": [], "s2": [], "gain": []}
        for j in range(self.hi - self.lo):
            w1, w2, g = self.split(self.master[l, j:j + 1])
            for k, w in (("1", w1[0]), ("2", w2[0])):
                p, s = pack_weight(w, self.cfg.quant.eps)
                out["p" + k].append(p); out["s" + k].append(s)
            out["gain"].append(g[0].half())
        return {k: torch.stack(v) for k, v in out.items()}

    def meta_state(self):
        return {"window": self.window, "demand": self.demand.clone(), "cursor": list(self.cursor),
                "steps": self.steps.clone(), "seen": self.last_seen.clone()}

    def load_meta(self, m):
        self.window, self.demand, self.cursor = m["window"], m["demand"].clone(), list(m["cursor"])
        self.steps, self._seen = m["steps"].clone(), m["seen"].clone()

    def shards(self):
        for l in range(self.L):
            yield f"banks_L{l}_{self.lo}", {n: getattr(self, n)[l] for n in ("master", "mq", "mmax", "vq", "vmax")}

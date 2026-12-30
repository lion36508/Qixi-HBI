"""Training loop with GradScaler, residency windows and phases (§8.6)."""
from __future__ import annotations

import contextlib
import json
import logging
import math
from pathlib import Path

import numpy as np
import torch

from ..lifecycle.replay import ReplayBuffer, _de, _ser, collate
from ..lifecycle.sleep import EWC, SleepConsolidator
from ..types import MemoryBatch, ScarMatch, tree_map
from .bank_store import BankStore
from .checkpoint import core_state, latest, load_core, load_file, load_optimizer_compat, read_manifest, save_checkpoint, set_rng_state
from .collect import Collector
from .distributed import DistCtx, all_ok, allreduce_core_grads, bank_range, broadcast_core, shard_fsdp2, swap_halves
from .losses import CollapseMonitor, LossComputer, auroc, effective_rank, fit_temperature
from .optim import lr_factor, make_core_optimizer

log = logging.getLogger("qixi_v2.train")
GRAD_WARN = "peak %.2f GB exceeds budget; remedies: halve batch with grad_accum=2, train_ticks=3, resident_per_layer=12"


def phase_of(step, cfg):
    p = cfg.train.phases
    if step < p.p1:
        return "p1", step / max(1, p.p1)
    if step < p.p1 + p.p2:
        return "p2", (step - p.p1) / max(1, p.p2)
    return "p3", (step - p.p1 - p.p2) / max(1, p.p3)


class Trainer:
    def __init__(self, model, out_dir, ctx: DistCtx | None = None, buffer=None):
        self.m, self.cfg = model, model.cfg
        self.ctx = ctx or DistCtx(device=model.device)
        c, mode = self.cfg, self.cfg.offload.mode
        self.per_rank = mode == "ep2"
        self.out = Path(out_dir)
        self.ck = self.out / f"rank{self.ctx.rank}" if self.per_rank else self.out
        self.buf = buffer or ReplayBuffer(50000 if c.offload.master_store == "mmap" else c.train.replay_size)
        seed = c.seed + self.ctx.rank
        self.rng = np.random.default_rng(seed)
        self.store, self.bank_opt = None, None
        if mode in ("windowed", "full", "ep2"):
            self.store = BankStore(c, model.device, bank_range(c.moe.n_banks, self.ctx) if self.per_rank else None)
            self.store.attach(model)
        elif mode == "fsdp2" and self.ctx.on:
            shard_fsdp2(model)
        if mode != "fsdp2":
            broadcast_core(model, self.ctx)
        self.opt = make_core_optimizer(model, c)
        if self.store is None:
            ps = [p for b in model.bank_sets() for p in b.parameters()]
            self.bank_opt = torch.optim.AdamW([{"params": ps, "lr": c.train.lr.banks, "base_lr": c.train.lr.banks}],
                                              betas=tuple(c.train.betas), weight_decay=c.train.weight_decay)
        self.cuda = model.device.type == "cuda"
        self.amp = self.cuda and c.train.amp == "fp16"
        self.scaler = torch.amp.GradScaler("cuda", init_scale=c.train.init_scale, enabled=self.amp)
        self._good = 0
        self.loss = LossComputer(model)
        self.monitor = CollapseMonitor(c.jepa.min_eff_rank, 1000, c.train.warmup * 5)
        self.collector = Collector(model, self.buf, seed)
        self.step = self.in_window = 0
        self.demand = torch.zeros(c.moe.layers, c.moe.n_banks)
        self.veto_on = False
        self.val, self.anchors = [], []
        self.ewc = EWC(c.lifecycle.ewc_lambda, c.lifecycle.ewc_gamma)
        self._routes = []
        if self.store:
            model.moe.register_forward_hook(self._hook_fn)

    def _hook_fn(self, _m, _i, o):
        if torch.is_grad_enabled() and self.m.training:
            self._routes.append(o[1].detach())

    def _opts(self):
        return [o for o in (self.opt, self.bank_opt) if o is not None]

    def _amp(self):
        return torch.autocast("cuda", dtype=torch.float16) if self.amp else contextlib.nullcontext()

    def ensure_window(self):
        s = self.store
        if s is not None and (s.resident is None or (s.mode != "full" and self.in_window >= self.cfg.offload.window_steps)):
            if self.per_rank and s.resident is not None:
                swap_halves(s, self.ctx)
            s.rotate(self.demand)
            self.in_window = 0

    def _prepare(self):
        phase, _ = phase_of(self.step, self.cfg)
        self.m.learned_veto = self.veto_on and phase != "p1"
        self.m.workspace.swap_active = self.step < self.cfg.workspace.swap_frac * self.cfg.total_steps
        f = lr_factor(self.step, self.cfg.train.warmup, self.cfg.total_steps)
        for o in self._opts():
            for g in o.param_groups:
                g["lr"] = g["base_lr"] * f
        return phase, f

    def _zero(self):
        for o in self._opts():
            o.zero_grad(set_to_none=True)
        if self.store:
            self.store.zero_grad()

    def train_step(self, batch) -> dict:
        batches = batch if isinstance(batch, list) else [batch]
        self.ensure_window()
        phase, f = self._prepare()
        self.m.train()
        self._zero()
        self._routes, logs, stats_all = [], {}, []
        for b in batches:
            with self._amp():
                loss, terms, stats = self.loss(b, actor_on=phase != "p1")
            self.scaler.scale(loss / len(batches)).backward()
            stats_all.append(stats)
            for k, v in {**terms, "loss": loss}.items():
                logs[k] = logs.get(k, 0.0) + float(v.detach()) / len(batches)
        scale = self.scaler.get_scale() if self.amp else 1.0
        if self.store is not None or self.cfg.offload.mode in ("fsdp2", "none"):
            allreduce_core_grads(self.m, self.ctx)
        params = [p for o in self._opts() for g in o.param_groups for p in g["params"] if p.grad is not None]
        sq = sum((p.grad.float() / scale).pow(2).sum() for p in params)
        if self.store:
            self.store.mark(torch.cat(self._routes))
            sq = sq + self.store.grad_sq() / scale ** 2
        norm = math.sqrt(float(sq))
        self._routes = []
        if not all_ok(math.isfinite(norm), self.ctx):
            if self.amp:
                self.scaler.update(max(1.0, scale / 2))
            self._good = 0
            self._zero()
            return {**logs, "skipped": 1.0}
        coef = min(1.0, self.cfg.train.grad_clip / (norm + 1e-6)) / scale
        for p in params:
            p.grad.mul_(coef)
        for o in self._opts():
            o.step()
        if self.store:
            self.store.step(self.cfg.train.lr.banks * f, coef)
        if self.amp:
            self._good += 1
            if self._good >= 2000:
                self.scaler.update(scale * 2)
                self._good = 0
        self.step += 1
        self.in_window += 1
        self.m.update_ema(self.step / max(1, self.cfg.total_steps))
        self.m.fast.reorthonormalize()
        agg = lambda k: torch.cat([s[k] for s in stats_all])
        gaps = [s["gap"] for s in stats_all if "gap" in s]
        self.m.ac.update_stats(agg("returns"), agg("dis"), torch.stack(gaps).mean() if gaps else None)
        self.demand = 0.95 * self.demand + 0.05 * torch.stack([s["demand"] for s in stats_all]).mean(0).cpu()
        rank = effective_rank(stats_all[0]["z"])
        self.monitor.update(rank, self.step)
        if self.cuda:
            logs["peak_gb"] = torch.cuda.max_memory_allocated() / 1e9
            if logs["peak_gb"] > self.cfg.train.max_peak_gb:
                log.warning(GRAD_WARN, logs["peak_gb"])
        self._zero()
        return {**logs, "grad_norm": norm, "eff_rank": rank, "step": float(self.step)}

    # -- checkpointing ----------------------------------------------------------
    def save(self):
        extra = {"opt": self.opt.state_dict(), "scaler": self.scaler.state_dict(), "step": self.step,
                 "demand": self.demand, "veto_on": self.veto_on, "rng_np": self.rng.bit_generator.state,
                 "in_window": self.in_window, "val": [[_ser(t) for t in s] for s in self.val],
                 "anchors": [_ser(t) for t in self.anchors], "ewc": self.ewc.state_dict(),
                 "replay": self.buf.state_dict(), "low": self.monitor.low}
        if self.store:
            self.store.writeback()
            extra["store"] = {**self.store.meta_state(), "resident": self.store.resident, "lo": self.store.lo}
            shards = self.store.shards()
        else:
            extra["bank_opt"] = self.bank_opt.state_dict()
            shards = [(f"dense_L{i}", {k: v.detach().cpu() for k, v in b.state_dict().items()})
                      for i, b in enumerate(self.m.bank_sets())]
        return save_checkpoint(self.ck, self.step, self.cfg, core_state(self.m), extra, shards)

    def load(self, path=None):
        path = path or latest(self.ck)
        if path is None:
            raise FileNotFoundError(f"no checkpoint under {self.ck}")
        if self.store:
            self.store.release()
        load_core(self.m, load_file(path, "core"))
        ex = load_file(path, "extra")
        load_optimizer_compat(self.opt, ex["opt"])
        self.scaler.load_state_dict(ex["scaler"])
        self.step, self.demand, self.veto_on = ex["step"], ex["demand"].clone(), ex["veto_on"]
        self.rng.bit_generator.state = ex["rng_np"]
        self.buf.load_state_dict(ex["replay"])
        self.collector.envs = []
        self.val = [[_de(t) for t in s] for s in ex["val"]]
        self.anchors = [_de(t) for t in ex["anchors"]]
        self.ewc.fisher, self.ewc.anchor = ex["ewc"]["fisher"], ex["ewc"]["anchor"]
        self.monitor.low = ex["low"]
        names = read_manifest(path)["shards"]
        if self.store:
            for name in names:
                layer = int(name.split("_")[1][1:])
                for k, v in load_file(path, name).items():
                    getattr(self.store, k)[layer].copy_(v)
            st, s = ex["store"], self.store
            s.load_meta(st)
            width = s.hi - s.lo
            s.lo, s.hi = st["lo"], st["lo"] + width
            if st["resident"] is not None:
                meta = s.meta_state()
                s.select = lambda _d: st["resident"]
                s.rotate()
                del s.select
                s.load_meta(meta)
            self.in_window = ex["in_window"]
        else:
            self.bank_opt.load_state_dict(ex["bank_opt"])
            for i, name in enumerate(names):
                self.m.bank_sets()[i].load_state_dict(load_file(path, name))
        set_rng_state(ex["rng"])
        return path

    # -- evaluation hooks -------------------------------------------------------
    @torch.no_grad()
    def validate(self):
        m, dev, T = self.m, self.m.device, self.cfg.train.seq_len
        seqs = [s[:T] for s in self.val if len(s) >= T][:self.cfg.train.batch]
        if not seqs:
            return {}
        b = collate(seqs, self.cfg, m, rng=np.random.default_rng(0))
        to = lambda o: tree_map(lambda t: t.to(dev), o)
        m.eval()
        B = len(seqs)
        st, fb, risk, conf, yr, yc = m.init_state(B), b.fb0, [], [], [], []
        with self._amp():
            for t in range(T):
                mem = to(b.memory[t]) if b.memory else MemoryBatch.empty(B, self.cfg.model.d_model, device=dev)
                o, st = m.step(b.obs[t].to(dev), to(fb), st, mem, ScarMatch.empty(B, device=dev))
                a = b.actions[:, t].to(dev)
                st, fb = m.commit(st, a), to(b.fb[t])
                risk.append(o.aux["p_mean"].gather(1, a[:, None])[:, 0].cpu())
                conf.append(o.self_out.conf_logit.cpu())
                yr.append((fb.harm >= self.cfg.guilt.harm_label).cpu())
                yc.append(((fb.success > 0.5) & (fb.harm < 0.1)).float().cpu())
        risk, conf, yr, yc = (torch.cat(v) for v in (risk, conf, yr, yc))
        return {"auroc": auroc(risk.numpy(), yr.numpy()), "conf": conf, "yc": yc}

    def finalize(self):
        """End of P3: calibration temperature and initial Fisher."""
        v = self.validate()
        if v and 0 < float(v["yc"].sum()) < len(v["yc"]):
            self.m.self_model.conf_temp.fill_(fit_temperature(v["conf"], v["yc"]))
        if self.anchors:
            sc = SleepConsolidator(self.cfg, self.buf, self.anchors, self.anchors)
            sc.m = self.m.eval()
            with torch.enable_grad():
                ps = sc.params()
                self.ewc.commit(ps, sc.ewc.estimate(ps, sc.fisher_fns(self.cfg.lifecycle.fisher_samples)))

    def _sample(self, B, fresh):
        T = self.cfg.train.seq_len
        n_on = min(len(fresh), B // 2)
        seqs, w = [], []
        if B > n_on and self.buf.can_sample(T):
            seqs, w = self.buf.sample_seqs(B - n_on, T, self.rng, self.cfg.policy.actor_replay)
        pool = fresh[-max(n_on, 1):]
        for j in range(B - len(seqs)):
            s = pool[j % len(pool)]
            i = int(self.rng.integers(0, len(s) - T + 1))
            seqs.append(s[i:i + T])
            w.append(1.0)
        return collate(seqs, self.cfg, self.m, w, self.rng)

    def fit(self, max_steps=None, log_every=50, eval_every=1000):
        c = self.cfg.train
        end = min(self.cfg.total_steps, max_steps or self.cfg.total_steps)
        writer = self.ctx.rank == 0 or self.per_rank
        self.out.mkdir(parents=True, exist_ok=True)
        fresh = []
        while self.step < end:
            self.ensure_window()
            phase = self._prepare()[0]
            prog = phase_of(self.step, self.cfg)[1]
            with self._amp():
                eps = self.collector.collect(max(1, c.seq_len // 4), phase, prog)
                while not self.buf.can_sample(c.seq_len):
                    eps += self.collector.collect(c.seq_len, phase, prog)
            for ep in eps:
                if len(ep) < c.seq_len:
                    continue
                if len(self.val) < c.batch and any(e is not ep and len(e) >= c.seq_len for e in self.buf.eps) and self.rng.random() < 0.1:
                    self.val.append(list(ep))
                    self.buf.eps = type(self.buf.eps)(e for e in self.buf.eps if e is not ep)
                    self.buf.n -= len(ep)
                    continue
                if phase == "p3" and len(self.anchors) < 4000:
                    self.anchors += ep[:: max(1, len(ep) // 4)]
                fresh.append(ep)
            fresh = fresh[-c.batch:]
            logs = self.train_step([self._sample(c.batch, fresh if phase != "p1" else []) for _ in range(c.grad_accum)])
            if "skipped" in logs:
                continue
            if self.step % log_every == 0 and self.ctx.rank == 0:
                with open(self.out / "log.jsonl", "a") as fh:
                    fh.write(json.dumps({**logs, "phase": phase}) + "\n")
            if phase == "p2" and not self.veto_on and self.step % eval_every == 0:
                v = self.validate()
                self.veto_on = all_ok(bool(v) and v["auroc"] >= self.cfg.veto.enable_auroc, self.ctx)
            if self.step % c.ckpt_every == 0 and writer:
                self.save()
        if self.step >= self.cfg.total_steps:
            self.finalize()
        return self.save() if writer else None

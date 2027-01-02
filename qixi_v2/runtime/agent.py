"""Closed-loop live agent with an autonomous life cycle (§2.2, §7.2, §9.5)."""
from __future__ import annotations

import queue
import time
from dataclasses import fields, replace

import numpy as np
import torch

from src.qixi.actions import ACTION_TO_ID

from ..lifecycle.controller import LifeCycleController
from ..lifecycle.replay import ReplayBuffer, make_transition
from ..memory.retriever import MemoryRetriever
from ..model.self_model import system_label
from ..types import Feedback, LifeSignals, Mode, Observation, ScarMatch
from .telemetry import LatencyMeter, sync


def transfer(obj, device):
    """Move every tensor field of a dataclass in one packed copy per dtype."""
    groups, kw = {}, {}
    for f in fields(obj):
        v = getattr(obj, f.name)
        if isinstance(v, torch.Tensor):
            groups.setdefault(v.dtype, []).append((f.name, v))
    for items in groups.values():
        flat = torch.cat([v.reshape(-1) for _, v in items]).to(device, non_blocking=True)
        off = 0
        for n, v in items:
            kw[n] = flat[off:off + v.numel()].view(v.shape)
            off += v.numel()
    return replace(obj, **kw)


class Agent:
    def __init__(self, model, scars=None, retriever=None, seed=0, consolidator=None, replay=None,
                 clock=time.monotonic, pace=True, watchdog=True):
        self.m, self.cfg = model.eval(), model.cfg
        self.dev = model.device
        inf = self.cfg.inference
        if self.dev.type == "cpu":
            torch.set_num_threads(inf.cpu_threads)
            model.cap_ticks = min(model.cap_ticks, inf.cpu_max_ticks)
            model.cap_depth = min(model.cap_depth, inf.cpu_max_depth)
        model.learned_veto = True
        self.scars = scars
        self.use_scars = scars is not None
        model.keep_obs = scars is not None
        if scars is not None:
            model.env_id = scars.env_id
        self.retr = retriever or MemoryRetriever(self.cfg, model.encoder, background=False)
        self.gen = torch.Generator(device=self.dev).manual_seed(seed)
        self.life = LifeCycleController(self.cfg, clock)
        self.clock = clock
        self.sleeper = consolidator
        if self.cfg.lifecycle.consolidation and consolidator is None:
            raise ValueError("lifecycle.consolidation needs a SleepConsolidator")
        self._obs = self._pending = None
        self.replay = replay if replay is not None else ReplayBuffer(20000)
        self.pace, self.watchdog = pace, watchdog
        self.events: queue.Queue = queue.Queue()
        self.latency = LatencyMeter()
        self.last_action = None
        self.reset()

    def reset(self):
        self.st = self.m.init_state(1, self.dev)
        self.m.budget_cut = False
        self.retr.reset()
        self.low, self.low_knowledge, self.new_scar = 0, False, False
        self.out = self.last_action = None
        old = self.replay.open.get(getattr(self, "eid", -1))
        if old is not None and not old:
            self.replay.discard(self.eid)
        self.eid = self.replay.new_episode()

    def post_event(self, kind="user"):
        """Thread-safe external event; 'urgent' preempts sleep."""
        self.events.put(kind)

    @torch.no_grad()
    def act(self, obs: Observation, fb: Feedback):
        t0 = time.perf_counter()
        obs_d, fb_d = transfer(obs, self.dev), transfer(fb, self.dev)
        self.new_scar = False
        scar = ScarMatch.empty(1, device=self.dev)
        if self.use_scars:
            la = self.last_action
            if la is not None and bool(la.veto.fallback[0]) and float(fb.harm[0]) < self.cfg.guilt.harm_label:
                self.scars.contradict_match(self.st.key_prev[0], int(la.ids[0]))
            for rec in self.m.assess(fb_d, self.st, obs_d):
                self.scars.write(rec)
                self.new_scar = True
            scar = self.scars.match(self.m.scar_key(obs).to(self.dev))
        key = None if self.out is None else self.out.aux["mem_key"][0]
        mem = self.retr.poll(obs, key)
        mem = transfer(mem, self.dev)
        mc = self.cfg.memory
        mem = replace(mem, forbidden=mem.forbidden.clone())
        shield = mem.forbidden.clone()
        if self.low_knowledge:
            restrict = torch.ones_like(shield)
            restrict[:, [ACTION_TO_ID["INSPECT"], ACTION_TO_ID["REST"]]] = False
            # Skip the restriction if it would leave nothing admissible under last step's verdict.
            if bool(((~restrict) & ~shield & ~self.out.veto.mask).any()):
                mem.forbidden = shield | restrict
        out, st = self.m.step(obs_d, fb_d, self.st, mem, scar)
        if self.low_knowledge and bool(out.veto.fallback[0]) and not torch.equal(mem.forbidden, shield):
            r = out.reg
            out.veto = self.m.veto.apply(out.aux["logits"], out.veto.risk, scar, shield, r.temp, r.tau_eff)
            st.alt_ok_prev = ~shield
        sa = self.m.veto.act(out.veto, self.gen, argmax=self.cfg.policy.eval_argmax)
        self.prev_vitals = self.st.reg.vitals
        self.st = self.m.commit(st, sa)
        self.out, self.last_action = out, sa
        unsure = float(out.reg.u[0]) > mc.low_knowledge_u and not bool(mem.valid.any())
        self.low = self.low + 1 if unsure else 0
        self.low_knowledge = self.low >= mc.low_knowledge_steps
        self.mem_forbidden = shield[0].cpu()
        ms = (time.perf_counter() - t0) * 1000
        self.latency.add(ms)
        if self.watchdog:
            self.m.budget_cut = ms > self.cfg.inference.watchdog_ms
        self.last_ms = ms
        return sa

    def telemetry(self) -> dict:
        r, o = self.out.reg, self.out
        n = int(o.ticks[0])
        return {"mode": self.life.mode.value, "pressure": self.life.pressure, "ticks": n, "regime": system_label(n),
                "ms": self.last_ms, "low_knowledge": self.low_knowledge, "fallback": bool(o.veto.fallback[0]),
                "vitals": r.vitals[0].tolist(), "winners": o.winners[0].tolist(),
                **{k: float(getattr(r, k)[0]) for k in ("F", "distress", "relief", "delta", "ne", "ht", "cort",
                                                         "guilt", "lr", "temp", "depth")}}

    def _drain(self):
        evs = []
        while not self.events.empty():
            evs.append(self.events.get_nowait())
        return evs

    @torch.no_grad()
    def daydream(self, rng=np.random.default_rng(0)):
        """Two imagined rollouts from replay states; no environment action."""
        for tr in self.replay.recent(2, rng):
            o = Observation.decompress(tr.obs).to(self.dev)
            z = self.m.jepa(self.m.encoder(o))
            r = self.st.reg.last
            self.m.planner.imagine(z, self.st.W_f, r.depth, r.gamma)
        if self._obs is not None:
            self.retr.age = 10 ** 9
            self.retr.poll(self._obs, self.out.aux["mem_key"][0] if self.out else None)

    def sleep(self):
        if self.sleeper is None:
            self.life.sleep_done(self.clock())
            return None
        self.sleeper.W_f = self.st.W_f.clone()
        self.sleeper.preempt = lambda: "urgent" in list(self.events.queue)
        self.m.keep_obs = False
        try:
            rep = self.sleeper.run(self.m, self.sleeper.clock() + self.cfg.lifecycle.sleep_max_s)
        finally:
            self.m.keep_obs = self.scars is not None
        if rep.committed:
            self.st.W_f = torch.zeros_like(self.st.W_f)
        self.st.reg = self.m.regulator.on_wake(self.st.reg)
        self.life.sleep_done(self.clock())
        return rep

    def run(self, env, max_steps=None, seed=0, on_step=None, stop_when_idle=False):
        obs, fb, n, over = env.reset(seed), Feedback.empty(), 0, False
        self._obs = obs
        if hasattr(env, "memory_records") and env.memory_records() and self.retr.path is None:
            self.retr.fixed_records = env.memory_records()
        sync(self.dev)
        while max_steps is None or n < max_steps:
            start = self.clock()
            mode = self.life.mode
            evs = [] if mode is Mode.SLEEP else self._drain()
            if mode is Mode.SLEEP:
                self.sleep()
                continue
            if mode is Mode.IDLE:
                self.daydream()
                stim = any(e == "user" or e == "urgent" for e in evs)
                for _ in range(max(1, int(self.cfg.lifecycle.wake_hz / self.cfg.lifecycle.idle_hz))):
                    if stim or stop_when_idle:
                        break
                    w = self.clock()
                    stim = bool(getattr(env, "poll_stimulus", lambda: False)()) or not self.events.empty()
                    if self.pace and not stim:
                        time.sleep(max(0.0, 1 / self.cfg.lifecycle.wake_hz - (self.clock() - w)))
                mode = self.life.tick(self.clock(), LifeSignals(stimulus=stim, replay_items=len(self.replay)))
                if mode is Mode.IDLE:
                    if stop_when_idle:
                        return n
                    n += 0 if max_steps is None else 1
                elif mode is Mode.WAKE and over:
                    obs, fb, over = env.reset(seed + n), Feedback.empty(), False
                    self.reset()
                continue
            if self.retr.fixed_records is not None and hasattr(env, "memory_records"):
                self.retr.fixed_records = env.memory_records() or self.retr.fixed_records
            sa = self.act(obs, fb)
            a = int(sa.ids[0])
            r = self.out.reg
            nxt, fb_n = env.step(sa)
            if self.cfg.lifecycle.consolidation:
                tr = make_transition(obs, nxt, a, fb_n, None, self.eid, float(sa.veto.probs[0, a]), self.mem_forbidden)
                if self._pending is not None and self._pending.episode == self.eid:
                    self._pending.dv = (r.vitals - self.prev_vitals)[0].cpu()
                if self.eid in self.replay.open:
                    self.replay.add(tr)
                self._pending = tr
            done = bool(fb_n.done[0])
            over = done and not getattr(env, "has_next_episode", True)
            sig = LifeSignals(ne=float(r.ne[0]), cort=float(r.cort[0]), distress=float(r.distress[0]),
                              energy=float(r.vitals[0, 0]), user_event=bool(evs),
                              stimulus=getattr(env, "has_stimulus", lambda: float(fb.r_env[0]) != 0)(),
                              vital_change=float((r.vitals - self.prev_vitals).abs().max()), episode_over=over,
                              new_scar=self.new_scar, plastic=bool(self.out.aux["gate"][0]),
                              fallback=bool(sa.veto.fallback[0]), replay_items=len(self.replay))
            if on_step:
                on_step(self, fb_n)
            n += 1
            self.life.tick(self.clock(), sig)
            obs, fb = nxt, fb_n
            if done and not over:
                obs, fb = env.reset(seed + n + 1), Feedback.empty()
                self.reset()
            self._obs = obs
            if self.pace:
                self.life.pace(start)
        return n

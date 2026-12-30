"""Batched rollout collection and the phase curriculum (§8.6)."""
from __future__ import annotations

import numpy as np
import torch

from ..env.curriculum_tasks import (
    CURRICULUM_TASKS,
    P1_PHYSICS_TASKS,
    P2_CURRICULUM_TASKS,
    P3_CURRICULUM_TASKS,
    scripted_curriculum_action,
)
from ..env.voxel_v2 import VoxelEnvV2
from ..lifecycle.replay import make_transition, mem_from_texts
from ..memory.perceiver import pad_batches
from ..types import Feedback, ScarMatch, cat_rows, tree_map


def sample_task(phase: str, progress: float, rng, flip_frac=0.5, p1_physics: bool = False, curriculum: bool = True) -> str:
    if phase == "p1":
        if p1_physics and curriculum:
            return str(rng.choice(["explore", "sparse", "hazards", *P1_PHYSICS_TASKS]))
        return str(rng.choice(["explore", "sparse", "hazards"]))
    if rng.random() < flip_frac:
        return str(rng.choice(["flip_move", "flip_reward"]))
    pool = ["hazards", "sparse"] + (["memory"] if progress > 0.25 or phase == "p3" else []) \
        + (["explore"] if phase == "p3" else [])
    if curriculum:
        pool = pool + list(P1_PHYSICS_TASKS) + list(P2_CURRICULUM_TASKS)
        if phase == "p3":
            pool = pool + list(P3_CURRICULUM_TASKS)
    return str(rng.choice(pool))


def scripted_action(env, rng) -> int:
    """Simple explorer: drift toward visible goals or objects, mixed with noise."""
    if env.task in CURRICULUM_TASKS:
        return scripted_curriculum_action(env, rng)
    if env.objs and rng.random() < 0.6:
        x, y = env.cell()
        cx, cy = min(env.objs, key=lambda c: abs(c[0] - x) + abs(c[1] - y))
        if (cx, cy) == (x, y):
            return 5
        return (2 if cx > x else 3) if cx != x else (0 if cy > y else 1)
    return int(rng.integers(8)) if rng.random() < 0.5 else int(rng.integers(4))


class Collector:
    def __init__(self, model, buffer, seed=0, length=None, batch=None):
        self.m, self.buf, self.cfg = model, buffer, model.cfg
        self.B = batch or self.cfg.train.batch
        self.length = length or max(4 * self.cfg.train.seq_len, 32)
        self.rng = np.random.default_rng(seed)
        self.gen = torch.Generator().manual_seed(seed)
        self.envs = []
        self.transitions = 0

    def _spawn(self):
        cc = getattr(self.cfg.train, "curriculum", None)
        p1_phys = bool(getattr(cc, "p1_physics", False))
        enabled = bool(getattr(cc, "enabled", True))
        task = sample_task(self.phase, self.progress, self.rng, self.cfg.fast_weights.flip_frac,
                           p1_physics=p1_phys, curriculum=enabled)
        env = VoxelEnvV2(self.cfg, task, length=self.length)
        obs = env.reset(int(self.rng.integers(1 << 30)))
        return env, obs, self.buf.new_episode()

    @torch.no_grad()
    def collect(self, n_steps: int, phase="p1", progress=0.0):
        m, dev = self.m, self.m.device
        was = m.training
        m.eval()
        if getattr(self, "phase", None) != phase or not self.envs:
            for e in getattr(self, "eids", []):
                self.buf.close_episode(e)
            self.phase, self.progress = phase, progress
            cols = [self._spawn() for i in range(self.B)]
            self.envs, obs, self.eids = map(list, zip(*cols))
            self.blobs = [o.compress() for o in obs]
            self.obs = cat_rows(obs).to(dev)
            self.fb = Feedback.empty(self.B)
            self.st = m.init_state(self.B, dev)
            self.pending = [None] * self.B
        self.progress = progress
        out_seqs = []
        for _ in range(n_steps):
            texts = [e.memory_records() for e in self.envs]
            mem = pad_batches([mem_from_texts(m, t) for t in texts])
            out, self.st = m.step(self.obs, tree_map(lambda t: t.to(dev), self.fb), self.st, mem, ScarMatch.empty(self.B, device=dev))
            veto = out.veto
            beh = veto.probs.cpu()
            if phase == "p1":
                want = torch.tensor([scripted_action(e, self.rng) for e in self.envs], device=dev)
                logits = torch.nn.functional.one_hot(want, 8).float() * 10
                veto = m.veto.apply(logits, veto.risk, ScarMatch.empty(self.B, device=dev), mem.forbidden,
                                    torch.ones(self.B, device=dev), out.reg.tau_eff, learned=False)
                beh = torch.full((self.B, 8), 1 / 8)
            sa = m.veto.act(veto, self.gen, argmax=phase == "p1")
            self.st = m.commit(self.st, sa)
            ids = sa.ids.tolist()
            nxt, fbs, done = [], [], torch.zeros(self.B, dtype=torch.bool)
            forb, vit = mem.forbidden.cpu(), out.reg.vitals.float().cpu()
            for i, (e, a) in enumerate(zip(self.envs, sa.rows())):
                o, f = e.step(a)
                blob = o.compress()
                pend, self.pending[i] = self.pending[i], None
                if pend is not None:
                    pend[0].dv = vit[i] - pend[1]
                if self.eids[i] in self.buf.open:
                    tr = make_transition(self.blobs[i], blob, ids[i], f, None, self.eids[i],
                                         float(beh[i, ids[i]]), forb[i], None, texts[i],
                                         curriculum=e.curriculum_targets())
                    self.buf.add(tr)
                    if not bool(f.done[0]):
                        self.pending[i] = (tr, vit[i].clone())
                if bool(f.done[0]):
                    seq = next((ep for ep in reversed(self.buf.eps) if ep and ep[0].episode == self.eids[i]), None)
                    if seq:
                        out_seqs.append(seq)
                    self.envs[i], o, self.eids[i] = self._spawn()
                    blob, f, done[i] = o.compress(), Feedback.empty(), True
                self.blobs[i] = blob
                nxt.append(o); fbs.append(f)
            self.obs, self.fb = cat_rows(nxt).to(dev), cat_rows(fbs)
            if bool(done.any()):
                self.st = m.reset_rows(self.st, done.to(dev))
            self.transitions += self.B
        m.train(was)
        return out_seqs

"""Sleep consolidation with distillation, EWC and an acceptance gate (§7.4)."""
from __future__ import annotations

import time
import numpy as np
import torch
import torch.nn.functional as F

from src.qixi.sleep_cycle import consolidate_causal_rules

from ..ops.norms import gather_a, layer_norm, rms_norm
from ..ops.bitlinear import relu2
from ..train.losses import ens_loss, masked_mean, risk_loss
from ..types import Feedback, MemoryBatch, Observation, ScarMatch, SleepReport, cat_rows, tree_map
from .replay import compose_sleep_batch

CONSOLIDATE = ("predictor", "fast", "workspace", "self_model", "risk", "outcome", "ac", "moe")
HEAD_PREFIX = ("predictor", "risk", "outcome")


class EWC:
    """Online diagonal EWC; anchors 16-bit and Fisher FP32 on the host."""

    def __init__(self, lam=10.0, gamma=0.9):
        self.lam, self.gamma = lam, gamma
        self.fisher: dict[str, torch.Tensor] = {}
        self.anchor: dict[str, torch.Tensor] = {}

    def estimate(self, params: dict, loss_fns) -> dict:
        """loss_fns: iterable of callables () -> scalar loss for one sample."""
        names, ps = list(params), list(params.values())
        acc = {n: torch.zeros(p.shape, dtype=torch.float32) for n, p in params.items()}
        n_used = 0
        for fn in loss_fns:
            grads = torch.autograd.grad(fn(), ps, allow_unused=True)
            n_used += 1
            for n, g in zip(names, grads):
                if g is not None:
                    acc[n] += g.detach().float().cpu().pow(2)
        return {n: (f / max(1, n_used)) / ((f / max(1, n_used)).mean() + 1e-12) for n, f in acc.items()}

    def commit(self, params, new_fisher):
        for n, p in params.items():
            f = new_fisher[n]
            self.fisher[n] = self.gamma * self.fisher[n] + f if n in self.fisher else f
            self.anchor[n] = p.detach().to("cpu", torch.float16).clone()

    def penalty(self, params):
        total = None
        for n, p in params.items():
            if n not in self.fisher:
                continue
            ref = self.anchor[n].to(p.device, torch.float32)
            term = (self.fisher[n].to(p.device) * (p.float() - ref).pow(2)).sum()
            total = term if total is None else total + term
        return 0.5 * self.lam * total if total is not None else torch.zeros(())

    def state_dict(self):
        return {"fisher": self.fisher, "anchor": self.anchor}


def top_banks(usage, limit):
    E = usage.shape[1]
    k = min(limit, int((usage > 0).sum()))
    idx = usage.flatten().topk(k).indices.cpu() if k else torch.zeros(0, dtype=torch.long)
    return [(int(i) // E, int(i) % E) for i in idx]


def _run(model, obs, W_f=None):
    st = model.init_state(obs.batch)
    if W_f is not None:
        st.W_f = W_f[:1].expand(obs.batch, -1, -1).float()
    model.freeze_fast, prev = True, model.freeze_fast
    try:
        out, _ = model.step(obs, Feedback.empty(obs.batch, obs.material.device), st,
                            MemoryBatch.empty(obs.batch, model.cfg.model.d_model, device=st.S.device),
                            ScarMatch.empty(obs.batch, device=st.S.device))
    finally:
        model.freeze_fast = prev
    return out


# The model stays in eval mode; a hook recovers grad-carrying pre-veto logits.
def actor_forward(model, obs):
    holder = {}
    h = model.ac.actor_net.register_forward_hook(lambda _m, _i, o: holder.__setitem__("l", o))
    try:
        out = _run(model, obs)
    finally:
        h.remove()
    return holder["l"].float(), out


class SleepConsolidator:
    def __init__(self, cfg, replay, anchors, heldout, scars=None, store=None, ewc=None, clock=time.monotonic,
                 preempt=lambda: False, seed=0):
        self.cfg, self.c = cfg, cfg.lifecycle
        self.replay, self.anchors, self.heldout, self.scars, self.store = replay, anchors, heldout, scars, store
        self.ewc = ewc or EWC(self.c.ewc_lambda, self.c.ewc_gamma)
        self.clock, self.preempt = clock, preempt
        self.rng = np.random.default_rng(seed)
        self.W_f = None
        self.on_commit = None
        self._teacher = {}

    # -- helpers --------------------------------------------------------------
    def _obs(self, blobs):
        return cat_rows([Observation.decompress(b) for b in blobs]).to(self.m.device)

    def _batch(self, trs):
        dev = self.m.device
        fb = tree_map(lambda t: t.to(dev), cat_rows([t.fb for t in trs]))
        return self._obs([t.obs for t in trs]), self._obs([t.next_obs for t in trs]), torch.tensor([t.action for t in trs], device=dev), fb

    def _dv(self, trs):
        return torch.stack([t.dv if t.dv is not None else torch.zeros(4) for t in trs]).to(self.m.device)

    def _enc(self, obs):
        with torch.no_grad():
            return self.m.jepa(self.m.encoder(obs))

    def params(self):
        return {n: p for n, p in self.m.core_parameters()
              if n.split(".")[0] in CONSOLIDATE and ".router." not in n and n != "fast.out.bias"}

    def _heads(self, z, zn, a, fb, S, dv=None):
        m, keep = self.m, self.cfg.jepa.bootstrap_keep
        base = m.predictor(z, a)
        y = fb.harm >= self.cfg.guilt.harm_label
        wm = (F.mse_loss(base, zn) + 0.2 * ens_loss(m.predictor.members(z, a), zn, keep)
              + m.outcome.loss(m.outcome(z, base), dv, fb)
              + m.ac.twohot.loss(m.ac.reward_logits(base), fb.r_env).mean())
        return wm, risk_loss(m.risk.logits(z, base.detach(), S, a), y, keep), base

    def fisher_fns(self, k):
        for i in self.rng.integers(0, len(self.anchors), k):
            tr = self.anchors[int(i)]

            def fn(tr=tr):
                o, o2, a, fb = self._batch([tr])
                l, out = actor_forward(self.m, o)
                lp = l.log_softmax(-1)
                s = torch.multinomial(lp.exp().detach(), 1)
                wm, rk, _ = self._heads(out.aux["z"].detach(), self._enc(o2), a, fb, out.self_out.S.detach(), self._dv([tr]))
                return lp.gather(1, s).sum() + wm + rk
            yield fn

    @torch.no_grad()
    def evaluate(self):
        inv, tp, pos = 0.0, 0, 0
        m = self.m
        for i in range(0, len(self.heldout), 32):
            o, o2, a, fb = self._batch(self.heldout[i:i + 32])
            out = _run(m, o)
            z, zn = out.aux["z"], self._enc(o2)
            base = m.predictor(z, a)
            inv += float(F.mse_loss(base, zn)) * len(a)
            p = m.risk(z, base, out.self_out.S, a).mean(0)
            y = fb.harm >= self.cfg.guilt.harm_label
            tp += int(((p >= 0.85) & y).sum()); pos += int(y.sum())
        return {"inv": inv / max(1, len(self.heldout)), "recall": tp / pos if pos else 1.0}

    @torch.no_grad()
    def _cache_teacher(self, batches):
        for trs, fast in batches:
            uniq = list({id(t): t for t in trs if (id(t), fast) not in self._teacher}.values())
            if not uniq:
                continue
            o, _, a, _ = self._batch(uniq)
            W = self.W_f if fast else None
            out = _run(self.m, o, W)
            z = out.aux["z"]
            zh = self.m.predictor(z, a)
            if W is not None:
                zh = layer_norm(zh + self.m.fast.read(W[:1].expand(len(a), -1, -1), self.m.fast.key(z, a)))
            for j, t in enumerate(uniq):
                self._teacher[(id(t), fast)] = (out.aux["actor"][j].cpu(), zh[j].cpu(), t)

    def _loss(self, plan):
        picked, recent, anc = plan
        loss = torch.zeros((), device=self.m.device)
        T = self.c.distill_t
        for trs, fast in ((recent, True), (anc, False)):
            if not trs:
                continue
            o, o2, a, fb = self._batch(trs)
            l, out = actor_forward(self.m, o)
            wm, rk, base = self._heads(out.aux["z"].detach(), self._enc(o2), a, fb, out.self_out.S, self._dv(trs))
            cache = [self._teacher[(id(t), fast)] for t in trs]
            lt = torch.stack([c[0] for c in cache]).to(l.device)
            zt = torch.stack([c[1] for c in cache]).to(l.device)
            dist_l = T * T * F.kl_div((l / T).log_softmax(-1), (lt / T).softmax(-1), reduction="batchmean") \
                + F.mse_loss(base, zt)
            loss = loss + wm + rk + self.c.w_distill * dist_l
        if picked:
            recs = [r for r, _ in picked]
            o = self._obs([r.observation_zlib for r in recs])
            l, out = actor_forward(self.m, o)
            dev = l.device
            a = torch.tensor([r.action_id for r in recs], device=dev)
            alt = torch.tensor([r.alt_action_id for r in recs], device=dev)
            w = torch.tensor([w for _, w in picked], device=dev)
            z = out.aux["z"].detach()
            rk = risk_loss(self.m.risk.logits(z, self.m.predictor(z, a).detach(), out.self_out.S.detach(), a),
                           torch.ones_like(w), 1.0, w)
            loss = loss + rk + self.c.w_scar * masked_mean(-F.logsigmoid(gather_a(l, alt) - gather_a(l, a)), w)
        return loss

    def update(self, opt, plan, params):
        opt.zero_grad(set_to_none=True)
        loss = self._loss(plan) + self.ewc.penalty(params).to(self.m.device)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(params.values()), 1.0)
        opt.step()
        self.m.fast.reorthonormalize()

    def run(self, model, deadline: float) -> SleepReport:
        if not self.anchors or not self.heldout:
            return SleepReport(False, 0, "no anchor or held-out data")
        self.m = model
        was = model.training
        model.eval()
        self._teacher = {}
        core = self.params()
        banks = top_banks(model.moe.usage, self.c.max_banks)
        sets = model.bank_sets()
        # Train only the selected banks, as separate tensors swapped into the BankSet view.
        bank_params, restore = self._open_banks(sets, banks)
        params = {**core, **bank_params}
        ids = {id(p) for p in params.values()}
        flags = [(p, p.requires_grad) for p in model.parameters()]
        for p, _ in flags:
            p.requires_grad_(id(p) in ids)
        backup = {n: p.detach().cpu().clone() for n, p in params.items()}
        report = SleepReport(False, 0, "error")
        try:
            pre = self.evaluate()
            new_f = self.ewc.estimate(params, self.fisher_fns(self.c.fisher_samples))
            tmp = EWC(self.ewc.lam, self.ewc.gamma)
            tmp.fisher = dict(self.ewc.fisher)
            for n, p in params.items():
                tmp.commit({n: p}, {n: new_f[n]})
            main, self.ewc = self.ewc, tmp
            try:
                opt = torch.optim.AdamW(list(params.values()), lr=self.c.lr, weight_decay=0.0)
                plans = [compose_sleep_batch(self.c.mix, self.scars, self.replay, self.anchors, self.rng)
                         for _ in range(self.c.sleep_updates)]
                for _, rec, anc in plans:
                    if self.clock() > deadline or self.preempt():
                        break
                    self._cache_teacher([(rec, True), (anc, False)])
                n, stop = 0, "max_updates"
                with torch.enable_grad():
                    for plan in plans:
                        if self.preempt():
                            stop = "preempted"; break
                        if self.clock() > deadline:
                            stop = "deadline"; break
                        self.update(opt, plan, params)
                        n += 1
            finally:
                self.ewc = main
            if stop == "preempted" or n == 0:
                report = SleepReport(False, n, stop)
            else:
                finite = all(bool(torch.isfinite(p).all()) for p in params.values())
                post = self.evaluate() if finite else {"inv": float("inf"), "recall": 0.0}
                ok = (finite and post["inv"] <= pre["inv"] * (1 + self.c.accept_inv_rise) + 1e-9
                      and post["recall"] >= pre["recall"] - self.c.accept_recall_drop)
                report = SleepReport(ok, n, "accepted" if ok else "rejected", {"pre": pre, "post": post})
        finally:
            if not report.committed:
                with torch.no_grad():
                    for nme, p in params.items():
                        p.copy_(backup[nme])
            restore()
            for p, f in flags:
                p.requires_grad_(f); p.grad = None
            self._teacher = {}
        if report.committed:
            self.ewc.commit(params, new_f)
            model.moe.usage.zero_()
            if self.store is not None:
                consolidate_causal_rules(self.store.db)
            if self.scars is not None:
                with torch.no_grad():
                    for r in self.scars.ripened():
                        o = self._obs([r.observation_zlib])
                        p = _run(model, o).aux["p_mean"][0, r.action_id]
                        if float(p) >= 0.85:
                            self.scars.mark_consolidated(r.scar_id)
            if self.on_commit:
                self.on_commit()
        model.train(was)
        return report

    def _open_banks(self, sets, banks):
        params, undo = {}, []
        for l, bs in enumerate(sets):
            chosen = [e for (ll, e) in banks if ll == l]
            if not chosen:
                continue
            orig = (bs.w1, bs.w2, bs.gain)
            sel = {e: tuple(torch.nn.Parameter(w[e].detach().float().clone()) for w in orig) for e in chosen}
            for e, trio in sel.items():
                for nme, p in zip(("w1", "w2", "gain"), trio):
                    params[f"bank.{l}.{e}.{nme}"] = p

            def fwd(ids, x, orig=orig, sel=sel, bs=bs):
                outs = []
                for g, e in enumerate(ids.tolist()):
                    w1, w2, gn = sel[e] if e in sel else tuple(w[e].detach() for w in orig)
                    hdn = rms_norm(relu2(bs._mm(x[g:g + 1], w1[None])), gn[None, None])
                    outs.append(bs._mm(hdn, w2[None]).to(x.dtype))
                return torch.cat(outs)
            bs.forward = fwd
            undo.append((bs, orig, sel))

        def restore():
            with torch.no_grad():
                for bs, orig, sel in undo:
                    del bs.forward
                    for e, trio in sel.items():
                        for w, p in zip(orig, trio):
                            w[e].copy_(p)
        return params, restore

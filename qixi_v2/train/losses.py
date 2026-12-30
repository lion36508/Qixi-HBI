"""Loss terms and the weighted total (§8.6)."""
from __future__ import annotations

import math
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

from ..cognition.policy import lambda_returns, masked_policy
from ..types import MemoryBatch, ScarMatch, tree_map
from ..model.self_model import geometric_prior, halt_kl
from ..ops.norms import fp32_shield, gather_a, grad_scale, layer_norm, symlog


def vicreg_terms(Z, gamma=1.0):
    Z = Z.float().reshape(-1, Z.shape[-1])
    n, d = Z.shape
    if n < 2:
        return Z.sum() * 0, Z.sum() * 0
    Zc = Z - Z.mean(0)
    var = F.relu(gamma - torch.sqrt(Zc.var(0) + 1e-4)).mean()
    cov = (Zc.t() @ Zc) / (n - 1)
    return var, (cov.pow(2).sum() - cov.diagonal().pow(2).sum()) / d


def jepa_loss(z, z_hat, z_tgt, c):
    with fp32_shield(z):
        inv = F.mse_loss(z_hat.float(), z_tgt.float().detach())
        v1, c1 = vicreg_terms(z, c.var_gamma)
        v2, c2 = vicreg_terms(z_hat, c.var_gamma)
        return c.w_inv * inv + c.w_var * 0.5 * (v1 + v2) + c.w_cov * 0.5 * (c1 + c2), inv


def effective_rank(Z) -> float:
    Z = Z.detach().float().cpu().reshape(-1, Z.shape[-1])
    s = torch.linalg.svdvals(Z - Z.mean(0)).pow(2)
    if float(s.sum()) < 1e-12:
        return 0.0
    p = s / s.sum()
    return float(torch.exp(-(p * p.clamp_min(1e-12).log()).sum()))


class CollapseMonitor:
    def __init__(self, min_rank, patience=1000, warmup=1000):
        self.min_rank, self.patience, self.warmup, self.low = min_rank, patience, warmup, 0

    def update(self, rank, step):
        self.low = self.low + 1 if step >= self.warmup and rank < self.min_rank else 0
        if self.low >= self.patience:
            raise RuntimeError(f"representation collapse: effective rank {rank:.1f} < {self.min_rank} "
                               f"for {self.low} steps")


def boot_mask(shape, keep, device):
    return torch.rand(shape, device=device) < keep


def masked_mean(x, m):
    m = m.float()
    return (x * m).sum() / m.sum().clamp_min(1)


def ens_loss(members, tgt, keep):
    """members [3,...,d]; returns unscaled masked MSE (the 5x is applied by the caller)."""
    se = (members.float() - tgt.float().detach()).pow(2).mean(-1)
    return masked_mean(se, boot_mask(se.shape, keep, se.device))


def risk_loss(logits, y, keep, w=None):
    l = F.binary_cross_entropy_with_logits(logits, y.float().expand_as(logits), reduction="none")
    m = boot_mask(l.shape, keep, l.device).float()
    if w is not None:
        m = m * w
    return masked_mean(l, m)


def nce_loss(k1, k2, temp=0.07, same=None):
    s = k1 @ k2.t() / temp
    eye = torch.eye(len(k1), dtype=torch.bool, device=k1.device)
    if same is not None:
        s = s.masked_fill(same & ~eye, -1e4)
    lab = torch.arange(len(k1), device=k1.device)
    return 0.5 * (F.cross_entropy(s, lab) + F.cross_entropy(s.t(), lab))


def actor_terms(logits, ok, a, adv, beh, cfg, alpha):
    """logits [...,A]; per-element loss and entropy gap."""
    c = cfg.policy
    lp, p, ent = masked_policy(logits, ok, c.unimix)
    while a.dim() < lp.dim() - 1:
        a, adv, beh = a[..., None], adv[..., None], beh[..., None]
    shape = lp.shape[:-1]
    idx = a.expand(shape)[..., None]
    lpa = lp.gather(-1, idx)[..., 0]
    rho = (p.gather(-1, idx)[..., 0].detach() / beh.clamp_min(1e-8)).clamp(max=1.0)
    taken_ok = ok.gather(-1, idx)[..., 0].float()
    loss = -(rho * adv.detach() * lpa) * taken_ok - alpha * ent
    target = c.target_entropy * ok.float().sum(-1).clamp_min(1).log()
    return loss, (target - ent).detach()


def auroc(scores, labels) -> float:
    s, y = np.asarray(scores, float), np.asarray(labels, bool)
    npos, nneg = y.sum(), (~y).sum()
    if npos == 0 or nneg == 0:
        return float("nan")
    _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    ranks = (np.cumsum(cnt) - (cnt - 1) / 2)[inv]
    return float((ranks[y].sum() - npos * (npos + 1) / 2) / (npos * nneg))


def fit_temperature(logits, labels) -> float:
    l = torch.as_tensor(logits, dtype=torch.float32).detach().cpu()
    y = torch.as_tensor(labels, dtype=torch.float32).cpu()
    with torch.enable_grad():
        lt = torch.zeros((), requires_grad=True)
        opt = torch.optim.LBFGS([lt], lr=0.1, max_iter=50)

        def closure():
            opt.zero_grad()
            loss = F.binary_cross_entropy_with_logits(l / lt.clamp(-3, 3).exp(), y)
            loss.backward()
            return loss
        opt.step(closure)
    return math.exp(max(-3.0, min(3.0, float(lt.detach()))))


def total_loss(terms: dict, cfg):
    w, m = cfg.train.loss_w, cfg.moe
    weights = {"jepa": w.jepa, "roll": w.jepa, "ens": w.ens, "rew": w.rew, "out": w.out, "risk": w.risk,
               "critic": w.critic, "act": w.act, "self": getattr(w, "self"), "nce": w.nce,
               "valence": getattr(w, "valence", 0.1), "mat_prop": getattr(w, "mat_prop", 0.1),
               "self_other": getattr(w, "self_other", 0.1), "category": getattr(w, "category", 0.1),
               "idk": getattr(w, "idk", 0.1),
               "bal": m.w_balance, "zl": m.w_z, "halt": cfg.self_model.halt_kl,
               "gw": cfg.workspace.balance_weight, "spk": cfg.lattice.spike_weight}
    return sum(weights[k] * v for k, v in terms.items() if k in weights)


class LossComputer:
    """Unrolls a SeqBatch through QixiV2 and returns (total, terms, stats)."""

    def __init__(self, model):
        self.m, self.cfg = model, model.cfg

    def __call__(self, batch, actor_on=True):
        m, cfg = self.m, self.cfg
        dev = m.device
        to = lambda o: tree_map(lambda t: t.to(dev), o)
        obs = [o.to(dev) for o in batch.obs]
        fbs = [to(f) for f in batch.fb]
        acts, beh, forb = batch.actions.to(dev), batch.beh_prob.to(dev), batch.forbidden.to(dev)
        B, T = acts.shape
        st = m.init_state(B, dev)
        if batch.force_open is not None:
            st.force_open = batch.force_open.to(dev)
        fb_in = to(batch.fb0)
        tg = [m.target(o) for o in obs[1:]]
        aux, rewards, rbase = [], [], []
        for t in range(T):
            mem = to(batch.memory[t]) if batch.memory else MemoryBatch.empty(B, cfg.model.d_model, device=dev)
            keep = (torch.rand(B, 1, device=dev) >= cfg.memory.dropout)
            mem = replace(mem, valid=mem.valid & keep, forbidden=forb[:, t])
            out, st = m.step(obs[t], fb_in, st, mem, ScarMatch.empty(B, device=dev))
            aux.append(out.aux); rewards.append(out.aux["reward"]); rbase.append(out.aux["r_base"])
            st = m.commit(st, acts[:, t])
            fb_in = fbs[t]
        with torch.no_grad():
            zT = m.jepa(m.encoder(obs[T]))
            eT = (st.z_hat_prev - zT).pow(2).sum(-1) / (zT.pow(2).sum(-1) + 1e-6)
            rs, vitT, barT, _ = m.regulator.observe(st.reg, fb_in, eT)
            gT = m._regret(fb_in, st)[0]
            pc = cfg.policy
            rbT = fb_in.r_env + pc.w_homeo * (st.reg.F_prev - m.regulator.free_energy(vitT, barT)) - pc.w_guilt * gT
            rT = rbT + pc.beta_cur * (1 - st.reg.last.cort) * m.regulator.learn_gate(rs) * st.cur_prev
        r = torch.stack(rewards[1:] + [rT], 1).float()
        rb = torch.stack(rbase[1:] + [rbT], 1).float()
        S = lambda k: torch.stack([a[k] for a in aux], 1 if aux[0][k].dim() else 0)
        z, tgt, Self = S("z"), torch.stack(tg, 1), S("S")
        vit = S("vitals")
        dv = torch.cat([vit[:, 1:], vitT[:, None]], 1) - vit
        flat = lambda k: torch.stack([getattr(f, k) for f in fbs], 1)
        harm = torch.maximum(flat("harm_self"), flat("harm_partner"))
        cont = (~flat("done")).float()
        jc = cfg.jepa

        base = m.predictor(z, acts)
        # Meta-training signal: the fast-corrected forecast, executed action only.
        pred = layer_norm(base + gather_a(S("r_all").flatten(0, 1), acts.flatten()).view_as(base))
        terms = {}
        terms["jepa"], inv = jepa_loss(z, pred, tgt, jc)

        # multi-step rollout
        H = min(jc.rollout, T)
        starts = T - H + 1
        zr, rl, alive = z[:, :starts], 0.0, torch.ones(B, starts, device=dev)
        for h in range(H):
            zr = m.predictor(zr, acts[:, h:h + starts])
            rl = rl + jc.w_inv * masked_mean((zr - tgt[:, h:h + starts]).pow(2).mean(-1), alive)
            alive = alive * cont[:, h:h + starts]
        terms["roll"] = rl / H

        mem_out = m.predictor.members(z, acts)
        terms["ens"] = 5 * ens_loss(mem_out, tgt, jc.bootstrap_keep)

        # Fast outcome readout supervision.
        with torch.no_grad():
            o_tgt = symlog(flat("r_env")) - symlog(m.ac.pred_reward(base))
        o_pred = m.fast.outcome(gather_a(S("r_all").flatten(0, 1), acts.flatten()).view_as(base))
        terms["rew"] = m.ac.twohot.loss(m.ac.reward_logits(pred), rb).mean() + 0.1 * F.smooth_l1_loss(o_pred[..., 0], o_tgt)

        fb_all = SimpleNamespace(**{k: flat(k) for k in ("harm_partner", "obstruction", "success", "done")})
        terms["out"] = m.outcome.loss(m.outcome(z, base), dv, fb_all)
        terms["risk"] = risk_loss(m.risk.logits(z, base.detach(), Self.detach(), acts),
                                  harm >= cfg.guilt.harm_label, jc.bootstrap_keep)

        zin = grad_scale(z, cfg.policy.z_grad_scale)
        znext = torch.cat([zin[:, 1:], zT[:, None]], 1)
        with torch.no_grad():
            v_slow_n = m.ac.twohot.decode(m.slow_critic(znext.detach()))
            v_slow = m.ac.twohot.decode(m.slow_critic(z.detach()))
            R = lambda_returns(r, cont, v_slow_n, v_slow_n[:, -1], cfg.policy.gamma_train, cfg.policy.lam)
        vl = m.ac.value_logits(zin)
        terms["critic"] = (m.ac.twohot.loss(vl, R) + m.ac.twohot.loss(vl, v_slow)).mean()
        adv = (R - m.ac.twohot.decode(vl.detach())) / m.ac.ret_scale

        stats = {}
        with fp32_shield(z):
            ph = S("p_halt")
            al, gap = actor_terms(S("tick_logits"), (~forb)[:, :, None].expand_as(S("tick_logits")), acts, adv, beh,
                                  cfg, m.ac.alpha.detach())
            if actor_on:
                aw = torch.ones(B, device=dev) if batch.actor_weight is None else batch.actor_weight.to(dev)
                terms["act"] = masked_mean((ph * al).sum(-1), aw[:, None].expand(B, T))
                stats["gap"] = (ph * gap).sum(-1).detach().mean()
            sm = cfg.self_model
            prior = geometric_prior(sm.prior_hazard - sm.prior_u_gain * S("u_prev").flatten(), ph.shape[-1],
                                    S("tcap").flatten()).view_as(ph)
            terms["halt"] = halt_kl(ph, prior).mean()

            selfl = F.binary_cross_entropy_with_logits(
                S("conf_logit"), ((flat("success") > 0.5) & (harm < 0.1)).float())
            if T > 1:
                ia = acts[:, :-1]
                selfl = selfl + F.cross_entropy(S("inv")[:, 1:].flatten(0, 1), ia.flatten()) \
                    + F.binary_cross_entropy_with_logits(S("agency_logit")[:, 1:], S("y_g")[:, 1:])
            if ph.shape[-1] > 1:
                idx = S("tick_idx")[:, :, 1:]
                y = F.one_hot(idx, cfg.workspace.n_modules).float().sum(-2) / cfg.workspace.top_k
                fl = -(y * S("tick_focus")[:, :, :-1].log_softmax(-1)).sum(-1)
                live = torch.arange(2, ph.shape[-1] + 1, device=dev) <= S("tcap")[..., None]
                selfl = selfl + masked_mean(fl, live)
            terms["self"] = selfl
            if T > 1 and B > 1:
                off = int(torch.randint(1, min(8, T - 1) + 1, ()))
                i0 = int(torch.randint(0, T - off, ()))
                same = None if batch.same_episode is None else batch.same_episode.to(dev)
                terms["nce"] = nce_loss(m.memory.key(z[:, i0]), m.memory.key(z[:, i0 + off]), cfg.memory.nce_temp, same)
            # Measurable internal valence head (active in P2/P3 when actor_on=True)
            if actor_on and hasattr(m, "curriculum"):
                val_tgt = m.curriculum.valence_target(R, v_slow, S("F_prev") - S("F"), harm)
                val_pred = S("valence")
                terms["valence"] = F.mse_loss(val_pred.float(), val_tgt.float())
                stats["valence_pred"] = val_pred.detach()
                stats["valence_tgt"] = val_tgt.detach()
            # Static TPU path: all cores execute the same probes without host synchronization.
            static_curr = getattr(self, "static_curriculum", False) and hasattr(m, "curriculum")
            if static_curr and batch.curriculum is None:
                static_curr = bool(getattr(getattr(cfg.train, "curriculum", None), "enabled", True))
            if static_curr:
                zf, Sf = z.detach().float(), Self.detach().float()
                if batch.curriculum is None:
                    zeros = torch.zeros(B, T, dtype=torch.float32, device=dev)
                    cb = {
                        "mat_props": torch.zeros(B, T, 6, dtype=torch.float32, device=dev),
                        "cat_id": torch.zeros(B, T, dtype=torch.long, device=dev),
                        "self_other": zeros, "idk_label": zeros,
                        "mat_mask": zeros, "self_other_mask": zeros, "cat_mask": zeros, "idk_mask": zeros,
                    }
                else:
                    cb = {k: v.to(dev) for k, v in batch.curriculum.items()}
                mp = m.curriculum.mat_prop_logits(zf)
                terms["mat_prop"] = masked_mean(
                    F.binary_cross_entropy_with_logits(mp, cb["mat_props"].float(), reduction="none").mean(-1),
                    cb["mat_mask"])
                so = m.curriculum.self_other_logits(zf, Sf)
                terms["self_other"] = masked_mean(
                    F.binary_cross_entropy_with_logits(so, cb["self_other"].float(), reduction="none"),
                    cb["self_other_mask"])
                cat = m.curriculum.category_logits(zf)
                terms["category"] = masked_mean(
                    F.cross_entropy(cat.reshape(-1, cat.shape[-1]), cb["cat_id"].reshape(-1), reduction="none").view(B, T),
                    cb["cat_mask"])
                idk = m.curriculum.idk_logits(zf, Sf)
                terms["idk"] = masked_mean(
                    F.binary_cross_entropy_with_logits(idk, cb["idk_label"].float(), reduction="none"),
                    cb["idk_mask"])
                stats["curriculum_active"] = torch.stack([
                    (cb[k].sum() > 0).float()
                    for k in ("mat_mask", "self_other_mask", "cat_mask", "idk_mask")
                ])
            # Grounded curriculum probes (active only when batch carries curriculum targets)
            elif batch.curriculum is not None and hasattr(m, "curriculum"):
                cb = {k: v.to(dev) for k, v in batch.curriculum.items()}
                zf, Sf = z.detach().float(), Self.detach().float()
                if float(cb["mat_mask"].sum()) > 0:
                    mp_logits = m.curriculum.mat_prop_logits(zf)
                    mp_bce = F.binary_cross_entropy_with_logits(mp_logits, cb["mat_props"].float(), reduction="none").mean(-1)
                    terms["mat_prop"] = masked_mean(mp_bce, cb["mat_mask"])
                if float(cb["self_other_mask"].sum()) > 0:
                    so_logits = m.curriculum.self_other_logits(zf, Sf)
                    so_bce = F.binary_cross_entropy_with_logits(so_logits, cb["self_other"].float(), reduction="none")
                    terms["self_other"] = masked_mean(so_bce, cb["self_other_mask"])
                if float(cb["cat_mask"].sum()) > 0:
                    cat_logits = m.curriculum.category_logits(zf)
                    cat_ce = F.cross_entropy(cat_logits.reshape(-1, cat_logits.shape[-1]), cb["cat_id"].reshape(-1), reduction="none").view(B, T)
                    terms["category"] = masked_mean(cat_ce, cb["cat_mask"])
                if float(cb["idk_mask"].sum()) > 0:
                    idk_logits = m.curriculum.idk_logits(zf, Sf)
                    idk_bce = F.binary_cross_entropy_with_logits(idk_logits, cb["idk_label"].float(), reduction="none")
                    terms["idk"] = masked_mean(idk_bce, cb["idk_mask"])
        for k in ("gw", "bal", "zl"):
            terms[k] = torch.stack([a[k].float() for a in aux]).mean()
        terms["spk"] = (S("spk").mean() - cfg.lattice.spike_target) ** 2
        dis = mem_out.detach().var(0, unbiased=False).mean(-1)
        stats.update(returns=R, dis=dis, demand=torch.stack([a["demand"] for a in aux]).mean(0),
                     z=z.detach(), inv=inv.detach())
        return total_loss(terms, cfg), terms, stats

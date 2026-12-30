"""Accelerated training path for QixiV2 (opt-in; the stock modules are untouched).

install(trainer) swaps in:
  * fused ternary blocks and a batched MoE (fast_ops, fast_moe),
  * an unrolled loss that batches every time-independent computation over T,
  * a leaner 8-bit bank optimizer,
  * a faster replay collate.
Parameters, optimizer state and checkpoints keep exactly the stock layout.
"""
from __future__ import annotations

import math
from dataclasses import fields, replace
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

from ..cognition.guilt import RiskHeadEnsemble, imagined_risk
from ..cognition.homeostasis import prediction_error
from ..cognition.policy import lambda_returns, mix_logits, plan_actions
from ..model import moe as MO
from ..model.lattice import from_grid, to_grid
from ..model.self_model import geometric_prior, halt_kl, ponder_distribution
from ..ops import bitlinear as BL
from ..ops.norms import RMSNorm, apply_linear, gather_a, grad_scale, layer_norm, symlog, where_rows
from ..ops.spikes import spike
from ..types import Feedback, Imagination, MemoryBatch, Observation, ScarMatch, tree_map
from . import fast_data, fast_optim
from . import losses as LS
from .fast_moe import make_plan, routed
from .fast_ops import F32, S, bit, block, compute_dtype, multi, no_ac, rms

OBS_F = [f.name for f in fields(Observation) if f.name != "raw"]
FB_F = [f.name for f in fields(Feedback)]


def _stack_obs(obs, dev):
    return Observation(**{k: torch.cat([getattr(o, k) for o in obs]).to(dev) for k in OBS_F}, raw=[])


def _stack_fb(fbs, dev):
    """[T,B] feedback; bools and floats travel in two transfers."""
    out = {}
    for dt in (torch.bool, F32):
        ks = [k for k in FB_F if getattr(fbs[0], k).dtype == dt]
        v = torch.stack([torch.stack([getattr(f, k) for f in fbs]) for k in ks]).to(dev)
        out.update(zip(ks, v.unbind(0)))
    return out


class Fast:
    def __init__(self, trainer, keep_gb=10.0, recompute=False, skip_p1_model=True):
        self.t, self.m, self.cfg = trainer, trainer.m, trainer.cfg
        self.undo = []
        self.skip_p1_model = skip_p1_model
        S.cache = {}
        S.keep_limit = keep_gb * 1e9
        S.force_recompute = recompute
        m = self.m
        if not self.cfg.quant.ternary or trainer.store is None or trainer.store.mode == "full":
            raise ValueError("fast path needs ternary weights and a windowed bank store")
        for mod in m.modules():
            if isinstance(mod, BL.BitResidualBlock):
                self._set(mod, "forward", lambda x, b=mod: block(b, x, True))
                self._set(mod, "delta", lambda x, b=mod: block(b, x, False))
            elif isinstance(mod, BL.BitLinear):
                self._set(mod, "forward", lambda x, b=mod: bit(b, x))
            elif isinstance(mod, RMSNorm):
                self._set(mod, "forward", lambda x, b=mod: rms(b, x))
        for layer in m.moe.layers:
            self._set(layer, "forward", lambda x, r, l=layer: self._layer_generic(l, x, r))
        self._set(m.planner, "imagine", self._imagine_generic)
        self._set(m.fast, "extend_target", self._extend)
        fast_optim.install(self, trainer)
        fast_data.install(self, trainer)
        self.stock_loss = trainer.loss
        self._set(trainer, "loss", self.loss)
        orig = trainer.train_step

        def train_step(b):
            self.clear()
            try:
                return orig(b)
            finally:
                self.clear()
        self._set(trainer, "train_step", train_step)
        ocol = trainer.collector.collect

        def collect(*a, **k):
            self.clear()
            try:
                return ocol(*a, **k)
            finally:
                self.clear()
        self._set(trainer.collector, "collect", collect)
        self.consts = {}

    # ------------------------------------------------------------ plumbing
    def _set(self, obj, name, val):
        had = name in obj.__dict__
        self.undo.append((obj, name, had, obj.__dict__.get(name)))
        setattr(obj, name, val)

    def clear(self):
        S.cache.clear()
        self.consts.clear()

    def uninstall(self):
        self.clear()
        fast_optim.restore(self.t.store)
        for obj, name, had, old in reversed(self.undo):
            if had:
                setattr(obj, name, old)
            else:
                obj.__dict__.pop(name, None)
        self.undo = []

    def _c(self, key, fn):
        v = self.consts.get(key)
        if v is None:
            v = self.consts[key] = fn()
        return v

    # ------------------------------------------------------------ pieces
    def _extend(self, y, o_err):
        f = self.m.fast
        with no_ac(y):
            pinv = self._c("pinv", lambda: torch.linalg.pinv(f.out.weight.detach().float()).t())
            return y.float() + (o_err.float() - f.outcome(y)) @ pinv

    def _attn(self, a, x):
        B, K, d = x.shape
        y = rms(a.norm, x)
        qkv = multi((a.q, a.k, a.v), y)
        q, k, v = qkv.view(B, K, 3, a.h, d // a.h).permute(2, 0, 3, 1, 4).unbind(0)
        return a.o(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, K, d))

    def _router(self, layer, x):
        with no_ac(x):
            return F.linear(x.float().mean(1), layer.router.proj.weight, layer.router.proj.bias)

    def _plan_for(self, bs, route):
        host = route.cpu().numpy()
        lut = self._lut(bs)
        return make_plan(lut[host], len(bs.w1), route.device)

    def _lut(self, bs):
        lut = getattr(bs, "_lut", None)
        if lut is None or lut[0] is not bs.resident:
            arr = np.zeros(bs.E, np.int64)
            ids = bs.resident.cpu().numpy()
            arr[ids] = np.arange(len(ids))
            lut = bs._lut = (bs.resident, arr)
        return lut[1]

    def _layer_generic(self, l, x, route):
        """Drop-in CorticalMoELayer.forward (collection and evaluation)."""
        x = x + self._attn(l.attn, x).to(x.dtype)
        o = self._router(l, x)
        r = o.masked_fill(~l.banks.eligible_mask, float("-inf"))
        if route is None:
            route = r.topk(l.c.top_k, -1).indices
        gates = r.gather(1, route).softmax(-1)
        bal, zl, dem = MO.balance_losses(o, l.c.top_k)
        sh = block(l.shared, x, False)
        y = routed(x, gates, l.banks, self._plan_for(l.banks, route), l.norm.weight)
        return x + sh.to(x.dtype) + y.to(x.dtype), route, bal, zl, dem

    # ------------------------------------------------------------ planner
    def _rollout(self, z, W_f, depth, gamma, H):
        m, pl = self.m, self.m.planner
        B, dz = z.shape
        A, dev = m.A, z.device
        acts = self._c(("acts", H), lambda: plan_actions(A, H, dev))[None].expand(B, A, H)
        cur = z[:, None].expand(B, A, dz)
        cur_c = m.ac.curiosity(self._disagree(cur, acts[:, :, 0]))
        zs, ins = [], []
        for h in range(H):
            base = pl.pred(cur, acts[:, :, h])
            res = pl.fast.read(W_f, pl.fast.key(cur, acts[:, :, h]))
            nxt = layer_norm(base + res)
            if h == 0:
                z_base, fast_out = base, pl.fast.outcome(res)
            ins.append(cur); zs.append(nxt)
            cur = nxt
        Z, I = torch.stack(zs, 2), torch.stack(ins, 2)
        rew = m.ac.pred_reward(Z)
        cont = torch.sigmoid(m.outcome(I, Z)[..., m.outcome.CONT])
        hs = torch.arange(H, device=dev)
        live = (depth[:, None, None] > hs).expand(B, A, H)
        g = gamma.float()[:, None]
        surv = [torch.ones(B, A, device=dev)]
        q = torch.zeros(B, A, device=dev)
        for h in range(H):
            lv = live[:, :, h]
            q = q + (g ** h) * surv[-1] * rew[:, :, h] * lv
            surv.append(torch.where(lv, surv[-1] * cont[:, :, h], surv[-1]))
        final = Z.gather(2, (depth - 1)[:, None, None, None].expand(B, A, 1, dz))[:, :, 0]
        q = q + (g ** depth[:, None].float()) * surv[-1] * m.ac.value(final)
        return Imagination(Z, q, torch.stack(surv, 2), cur_c, I, acts, live, final, z_base, fast_out)

    @torch.no_grad()
    def _imagine_generic(self, z, W_f, depth, gamma):
        depth = depth.clamp(1, self.m.planner.max_depth)
        return self._rollout(z, W_f, depth, gamma, int(depth.max()))

    def _disagree(self, z, a):
        pr = self.m.predictor
        dt = compute_dtype(z)
        with no_ac(z):
            def build():
                return (torch.stack([h[0].weight for h in pr.heads]).to(dt),
                        torch.stack([h[2].weight for h in pr.heads]).to(dt))
            w1, w2 = self._c(("ens", dt), build)
            inp = torch.cat([z.to(dt), pr.act(a).to(dt)], -1).reshape(-1, 2 * z.shape[-1])
            inp = inp[None].expand(len(w1), -1, -1)
            o = torch.bmm(F.gelu(torch.bmm(inp, w1.transpose(1, 2))), w2.transpose(1, 2))
            mem = layer_norm(z.float() + o.float().view(len(w1), *z.shape))
            return mem.var(0, unbiased=False).mean(-1)

    # ------------------------------------------------------------ risk (no grad)
    def _risk_w(self):
        def build():
            ms = self.m.risk.members
            dz, ds = self.cfg.model.d_latent, self.cfg.model.d_self
            w = torch.stack([mm[0].weight for mm in ms]).float()          # [M,h,D]
            b = torch.stack([mm[0].bias for mm in ms]).float()
            wa = w[:, :, 2 * dz + ds:].transpose(1, 2) + b[:, None]       # [M,A,h]
            return (w[:, :, :2 * dz].transpose(1, 2).contiguous(), w[:, :, 2 * dz:2 * dz + ds].transpose(1, 2).contiguous(),
                    wa, torch.stack([mm[2].weight for mm in ms]).float().transpose(1, 2).contiguous(),
                    torch.stack([mm[2].bias for mm in ms]).float()[:, :, None])
        return self._c("risk", build)

    def _risk_pre(self, img):
        with no_ac(img.z):
            wz, _, wa, _, _ = self._risk_w()
            B, A, H, dz = img.z.shape
            x = torch.cat([img.z_in.float(), img.z.float()], -1).reshape(1, -1, 2 * dz).expand(len(wz), -1, -1)
            pre = torch.bmm(x, wz).view(len(wz), B, A, H, -1)
            idx = img.actions[0].reshape(-1)
            return pre + wa[:, idx].view(len(wz), 1, A, H, -1)

    def _risk_p(self, pre, Sv):
        with no_ac(Sv):
            _, ws, _, w2, b2 = self._risk_w()
            M, B, A, H, h = pre.shape
            s = torch.bmm(Sv.float()[None].expand(M, -1, -1), ws)
            hid = F.gelu(pre + s[:, :, None, None]).view(M, -1, h)
            return torch.sigmoid(torch.baddbmm(b2, hid, w2).view(M, B, A, H))

    # ------------------------------------------------------------ self model
    def _self(self, Sv, Gm, phi, frac, ne):
        sm = self.m.self_model
        with no_ac(Sv):
            Sv = Sv.float()
            h = torch.tanh(sm.compress(Gm))
            cand = torch.tanh(sm.up2(F.gelu(sm.up1(torch.cat([h, phi, Sv], -1)))))
            Sv = (1 - sm.c.alpha) * Sv + sm.c.alpha * cand
            M = sm.focus.out_features
            o = multi((sm.focus, sm.bias_head, sm.conf, sm.agency), Sv, F32)
            fl, bias, cl, al = o[:, :M], o[:, M:2 * M], o[:, 2 * M], o[:, 2 * M + 1]
            conf, agency = torch.sigmoid(cl / sm.conf_temp), torch.sigmoid(al)
            inp = torch.cat([Sv, conf[:, None], agency[:, None], frac[:, None], ne[:, None]], -1)
            hazard = torch.sigmoid(sm.h2(F.gelu(sm.h1(inp)))[:, 0])
            return Sv, bias, conf, agency, hazard, cl, al, fl

    # ------------------------------------------------------------ workspace
    def _compete(self, C, Cc, valid, Sv, bias, Gm, G_prev, idx_prev):
        ws = self.m.workspace
        c = ws.c
        B, M, d = C.shape
        ctx = apply_linear(ws.ctx, Sv) + Gm.to(C.dtype)
        h = F.gelu(Cc + F.linear(ctx.to(C.dtype), ws.s1.weight[:, d:])[:, None])
        s = apply_linear(ws.s2, h)[..., 0].float() + bias
        if c.noise_std > 0:
            s = s + torch.randn_like(s) * c.noise_std
        s = s.masked_fill(~valid, float("-inf"))
        top = s.topk(min(ws.K + 1, M), dim=1)
        idx = top.indices[:, :ws.K]
        if ws.swap_active:
            runner = top.indices[:, ws.K]
            swap = (torch.rand(B, device=C.device) < c.swap_prob) & valid.gather(1, runner[:, None])[:, 0]
            idx = torch.cat([idx[:, :-1], torch.where(swap, runner, idx[:, -1])[:, None]], 1)
        gate = 2 * torch.sigmoid(s.gather(1, idx))
        has = torch.isfinite(top.values[:, ws.K])
        v3 = top.values[:, ws.K - 1]
        v4 = torch.where(has, top.values[:, ws.K], v3.detach())
        xi = torch.where(has, torch.sigmoid((v3 - v4) / c.boundary_temp), 0.5)
        gate = torch.cat([gate[:, :-1], gate[:, -1:] * (1 + xi - xi.detach())[:, None]], 1)
        ar = self._c(("ar", B), lambda: torch.arange(B, device=C.device)[:, None])
        G = gate[..., None].to(C.dtype) * C[ar, idx] + ws.emb_slot.to(C.dtype)
        if idx_prev is not None:
            same = idx[:, :, None] == idx_prev[:, None, :]
            carried = G_prev[ar, same.float().argmax(-1)].to(G.dtype)
            G = torch.where(same.any(-1, keepdim=True), carried, G)
        return G, idx, s

    # ------------------------------------------------------------ loss
    def loss(self, batch, actor_on=True):
        m, cfg, t_ = self.m, self.cfg, self.t
        ws = m.workspace
        if ws.forced_idx is not None or ws.K >= ws.M or m.phi_override or m.budget_cut or m.freeze_fast \
                or m.keep_obs or not m.training or not torch.is_grad_enabled():
            return self.stock_loss(batch, actor_on)
        dev = m.device
        mv = lambda v: v.to(dev, non_blocking=True)
        acts, beh, forb = mv(batch.actions), mv(batch.beh_prob), mv(batch.forbidden)
        B, T = acts.shape
        A, L, k = m.A, cfg.moe.layers, cfg.moe.top_k
        N = cfg.self_model.train_ticks
        d, dz = cfg.model.d_model, cfg.model.d_latent
        packed = getattr(batch, "packed", None)
        if packed:
            fbd = {kk: v for ks, vs in packed[1].values() for kk, v in zip(ks, mv(vs).unbind(0))}
        else:
            fbd = _stack_fb([batch.fb0] + list(batch.fb), dev)
        fbin = [Feedback(**{kk: v[i] for kk, v in fbd.items()}) for i in range(T + 1)]

        # time-independent front end, batched over T
        obs = Observation(**{kk: mv(v).flatten(0, 1) for kk, v in packed[0].items()}, raw=[]) if packed             else _stack_obs(batch.obs, dev)
        tail = lambda n: Observation(**{kk: getattr(obs, kk)[n:] for kk in OBS_F}, raw=[])
        seg = lambda i, j: Observation(**{kk: getattr(obs, kk)[i:j] for kk in OBS_F}, raw=[])
        step_ = max(B, (256 // B) * B)   # bound the encoder's transient memory
        chunks = lambda i, j: [seg(u, min(u + step_, j)) for u in range(i, j, step_)]
        x_all = torch.cat([m.encoder(o_) for o_ in chunks(0, T * B)])
        z_all = m.jepa(x_all)
        with torch.no_grad():
            tgt = torch.cat([m.target(o_) for o_ in chunks(B, (T + 1) * B)]).view(T, B, dz).transpose(0, 1)
            zT = m.jepa(m.encoder(tail(T * B)))
        zd_all = z_all.detach()
        lat = m.lattice
        cur_all = apply_linear(lat.w_in, x_all + lat.region.to(x_all.dtype))
        sens_all = ws.sensory_pool(x_all)
        with torch.no_grad():
            v_all = m.ac.value(zd_all)
            zn_all = F.normalize(zd_all, dim=-1)
        with no_ac(x_all):
            beta = (0.5 + 0.49 * torch.sigmoid(lat.theta_beta.float()))[None, :, None, None, None]
            lg = lat.gain.float()[None, :, None, None, None]
            kern = lat.conv.new_zeros(lat.C, lat.C, 27).float().index_copy(2, lat.taps, lat.conv.float()).view(lat.C, lat.C, 3, 3, 3)
            wsh = lat.w_short.float().t()[None]
        rd = lat.c.rate_decay

        to = lambda o: tree_map(lambda v: v.to(dev), o)
        if not batch.memory:
            Mem0, sup0 = m.memory(MemoryBatch.empty(1, d, device=dev))
            mpool0 = m.memory.pool(Mem0).expand(B, -1)
            sup0 = sup0.float().expand(B)
            cvalid0 = torch.ones(B, 8, dtype=torch.bool, device=dev)
            cvalid0[:, 2] = False
            cvalid0[:, 7] = False

        st = m.init_state(B, dev)
        force = batch.force_open.to(dev) if batch.force_open is not None else st.force_open
        U, Spk, Rq = st.volt, st.spikes, st.rate
        Sv, q_prev, z_prev, z_hat, z_base = st.S, st.q_prev, st.z_prev, st.z_hat_prev, st.z_base_prev
        a_prev, v_prev, himg, hstd, alt_ok = st.a_prev, st.v_prev, st.harm_imag_prev, st.harm_std_prev, st.alt_ok_prev
        W_f, left, hist, reg_s = st.W_f, st.plastic_left, st.block_hist, st.reg
        pm_prev, r_hat, cur_prev, pol_ent, g_emp = st.p_mean_prev, st.r_hat_prev, st.cur_prev, st.pol_ent, st.g_emp
        recent = []
        scar = ScarMatch.empty(B, device=dev)
        ar = torch.arange(B, device=dev)
        arows = torch.arange(A, device=dev).expand(B, A)
        zeros = torch.zeros(B, device=dev)
        fracs = [torch.full((B,), n / 6, device=dev) for n in range(1, N + 1)]
        sets = [l.banks for l in m.moe.layers]
        luts = [self._lut(b) for b in sets]
        elig = np.stack([b.eligible_mask.cpu().numpy() for b in sets])
        route_h = np.broadcast_to(np.arange(k), (B, L, k)).copy()
        age = np.full(B, 10 ** 6)
        route, plans = None, None
        touched = np.zeros((L, len(sets[0].w1)), bool)
        scale = m.ac.ret_scale
        vc, pc, fc = cfg.veto, cfg.policy, m.moe.film_scale
        rec = {kk: [] for kk in ("reward", "r_base", "vit", "S", "r_all", "tick_logits", "haz", "tcap", "idx", "foc",
                                 "inv", "y_g", "conf", "agency", "u", "F_delta", "valence", "spk", "gw_s", "gw_i", "o")}
        for t in range(T):
            fb = fbin[t]
            forb_t = forb[:, t]
            sl = slice(t * B, (t + 1) * B)
            x, z, zd = x_all[sl], z_all[sl], zd_all[sl]
            keep = torch.rand(B, 1, device=dev) >= cfg.memory.dropout
            valid = fb.valid
            vf = valid.float()
            prev = reg_s.last
            err = prediction_error(z_hat, zd)
            rs, vit, bar, sz = m.regulator.observe(reg_s, fb, err)
            harm = fb.harm.float().clamp(0, 1) * vf
            guilt, _ = m.guilt.regret(harm, a_prev, himg, alt_ok)
            harm_ev = harm >= cfg.guilt.harm_label
            p_prev = pm_prev[ar, a_prev]
            hist, blocked = m.fast.push_block(hist, a_prev, fb.blocked_air & valid, A)
            trig = m.fast.trigger(sz, reg_s.n_obs, blocked, fb.r_env - r_hat, harm_ev, p_prev) & valid
            gate, nleft = m.fast.window(left, trig, force & valid)
            left = torch.where(valid, nleft, left)
            key = m.fast.key(z_prev, a_prev)
            o_err = torch.stack([symlog(fb.r_env) - symlog(r_hat), harm - p_prev], -1)
            target = self._extend(zd - z_base, o_err)
            W_f = where_rows(valid, m.fast.update(W_f, key, target, prev.lr, gate), W_f)

            # lattice
            cur = rms(lat.norm_in, cur_all[sl] + q_prev[:, None].to(x.dtype))
            with no_ac(x):
                I = to_grid(cur.float(), lat.C, lat.grid, lat.n)
                rates = []
                for _ in range(lat.c.micro_steps):
                    fl_ = Spk.flatten(2)
                    msg = torch.zeros_like(fl_).index_add(2, lat.dst, fl_[:, :, lat.src] * wsh).view_as(Spk)
                    pre = beta * U + (I + lg * (F.conv3d(Spk, kern, padding=1) + msg))
                    Spk = spike(pre, lat.c.threshold, lat.c.surrogate_slope)
                    U = pre - Spk * lat.c.threshold
                    Rq = rd * Rq + (1 - rd) * Spk
                    rates.append(Spk.mean())
                feat = from_grid(Rq + 0.1 * torch.tanh(U), lat.n)
                rec["spk"].append(torch.stack(rates).mean())
            Y = x + rms(lat.norm_out, apply_linear(lat.w_out, feat)).to(x.dtype)

            if batch.memory:
                mem = to(batch.memory[t])
                mem = replace(mem, valid=mem.valid & keep, forbidden=forb_t)
                Mem, support = m.memory(mem)
                mpool, support = m.memory.pool(Mem), support.float()
                cvalid = torch.ones(B, 8, dtype=torch.bool, device=dev)
                cvalid[:, 2] = mem.valid.any(1)
                cvalid[:, 7] = False
            else:
                mpool, support, cvalid = mpool0, sup0, cvalid0

            cap = prev.tick_cap.clamp(max=m.cap_ticks)
            depth = prev.depth.clamp(max=m.cap_depth).clamp(1, m.planner.max_depth)
            with torch.no_grad():
                img = self._rollout(zd, W_f, depth, prev.gamma, int(depth.max()))
                rpre = self._risk_pre(img)
                rho_pre = imagined_risk(self._risk_p(rpre, Sv), img.surv, img.fast_out[..., 1], img.valid, vc.unc_k, vc.fast_gain)
                pre_mask = m.veto.mask(rho_pre, scar.hit, forb_t, prev.tau_eff)
                best = img.q.masked_fill(pre_mask, float("-inf")).argmax(1)
                best = torch.where(pre_mask.all(1), rho_pre.argmin(1), best)
                zn = zn_all[sl]
                if t:
                    mx = (torch.stack(recent[-16:], 1) @ zn[..., None])[..., 0].amax(1)
                    nov = (1 - (mx.clamp_min(0) if t < 16 else mx)).clamp(0, 2)
                else:
                    nov = torch.ones(B, device=dev)
                recent.append(zn)
            inv = m.self_model.inverse_logits(Sv, (zd - z_prev) * vf[:, None])
            y_g = (inv.argmax(-1) == a_prev).float()
            g_emp = torch.where(valid, 0.9 * g_emp + 0.1 * y_g, g_emp)

            r_all = m.fast.read(W_f, m.fast.key(zd[:, None].expand(-1, A, -1), arows))
            C = ws.encode([sens_all[sl], lat.pool(Y), mpool, z, img.final[ar, best], m.fast.context(r_all), prev.vec,
                           torch.cat([rho_pre, scar.score, img.curiosity], -1)])
            Cc = F.linear(C, ws.s1.weight[:, :d], ws.s1.bias)

            hold = age < cfg.moe.route_hold_steps
            for i in range(L):
                hold &= elig[i][route_h[:, i]].all(1)
            all_hold = bool(hold.all())
            phi0 = torch.cat([torch.stack([img.curiosity.mean(1), pol_ent, 1 - prev.u, g_emp, bar, sz / 10], 1).float(), vit], 1)
            rmax = rho_pre.amax(1)
            tcap = cap.clamp(max=N)
            G, Gm, idx = None, zeros[:, None].expand(B, d), None
            bias = m.self_model.bias(Sv)
            ne = prev.ne.float()
            qs, Ss, haz, idxs, focs, confs, ags, cls, als = [], [], [], [], [], [], [], [], []
            for n in range(N):
                G_in, idx_n, scores = self._compete(C, Cc, cvalid, Sv, bias, Gm, G, idx)
                Gf = G_in.float()
                Gin_m = Gf.mean(1)
                with torch.no_grad():
                    dG = (Gin_m - Gm).norm(dim=-1) / (Gin_m.norm(dim=-1) + 1e-6)
                    phi = torch.cat([phi0, torch.stack([nov, fracs[n], support, rmax, dG, zeros], 1)], 1)
                Sv, bias, conf, agency, hz, cl, al, fl = self._self(Sv, Gin_m, phi, fracs[n], ne)
                sc, shf = apply_linear(m.moe.film, Sv)[:, None].to(G_in.dtype).chunk(2, -1)
                h = G_in * (1 + fc * torch.tanh(sc)) + fc * torch.tanh(shf)
                fresh = n == 0 and not all_hold
                if fresh:
                    new_plans = []
                for i, l in enumerate(m.moe.layers):
                    h = h + self._attn(l.attn, h).to(h.dtype)
                    o = self._router(l, h)
                    rec["o"].append(o)
                    r = o.masked_fill(~l.banks.eligible_mask, float("-inf"))
                    if fresh:
                        nh = r.detach().topk(k, -1).indices.cpu().numpy()
                        route_h[:, i] = np.where(hold[:, None], route_h[:, i], nh)
                        new_plans.append(make_plan(luts[i][route_h[:, i]], len(sets[i].w1), dev))
                        touched[i, new_plans[-1].touched] = True
                        ri = torch.from_numpy(route_h[:, i].copy()).to(dev)
                    else:
                        ri = route[:, i]
                    gates = r.gather(1, ri).softmax(-1)
                    shd = block(l.shared, h, False)
                    y = routed(h, gates, l.banks, new_plans[i] if fresh else plans[i], l.norm.weight)
                    h = h + shd.to(h.dtype) + y.to(h.dtype)
                if fresh:
                    plans = new_plans
                    route = torch.from_numpy(route_h.copy()).to(dev)
                G, idx = rms(m.moe.norm, h).float(), idx_n
                Gm = G.mean(1)
                rec["gw_s"].append(scores); rec["gw_i"].append(idx)
                qs.append(Gm); Ss.append(Sv); haz.append(hz); idxs.append(idx); focs.append(fl)
                confs.append(conf.detach()); ags.append(agency.detach()); cls.append(cl); als.append(al)
            pick = (tcap - 1)[:, None]
            sel = lambda vs: torch.stack(vs, 1).gather(1, pick)[:, 0]
            Qs, Sst = torch.stack(qs, 1), torch.stack(Ss, 1)
            q = Qs[ar, tcap - 1]
            with torch.no_grad():
                u = 1 - sel(confs)
                v_now = v_all[sl]
                Fe = m.regulator.free_energy(vit, bar)
                r_base = (fb.r_env + pc.w_homeo * (reg_s.F_prev - Fe) - pc.w_guilt * guilt) * vf
                r_cur = m.regulator.learn_gate(rs) * cur_prev
                reward = (r_base + pc.beta_cur * (1 - prev.cort) * r_cur) * vf
                cont = (~fb.done).float()
                rs, reg = m.regulator.modulate(rs, reward, torch.where(valid, v_prev, v_now), v_now,
                                               torch.where(valid, cont, torch.ones_like(cont)), u, sel(ags), guilt,
                                               blocked.float(), scale)
                p_all = self._risk_p(rpre, Sv)
                p1 = p_all[..., 0]
                pm_prev, hstd = RiskHeadEnsemble.stats(p1)
                himg = m.risk.imagined_harm(p1)
                r_fast = m.fast.outcome(r_all)[..., 0]
                r_hat_all = m.ac.pred_reward(img.z_base)
            tl = m.ac.actor(Qs, Sst, reg.vec[:, None].expand(B, N, -1))
            if t < T - 1:
                with torch.no_grad():
                    rho = imagined_risk(p_all, img.surv, img.fast_out[..., 1], img.valid, vc.unc_k, vc.fast_gain)
                    logits = mix_logits(cfg, tl[ar, tcap - 1].detach(), img.q, scale, img.curiosity, reg.cort, r_fast)
                    pr_ = m.veto.apply(logits, rho, scar, forb_t, reg.temp, reg.tau_eff, learned=m.learned_veto).probs
                    pol_ent = -(pr_ * pr_.clamp_min(1e-12).log()).sum(-1) / math.log(A)
            val_pred = m.curriculum.valence(Sv, zd, reg.vec)
            for kk, v in (("reward", reward), ("r_base", r_base), ("vit", vit), ("S", Sv), ("r_all", r_all),
                          ("tick_logits", tl), ("haz", torch.stack(haz, 1)), ("tcap", tcap),
                          ("idx", torch.stack(idxs, 1)), ("foc", torch.stack(focs, 1)), ("inv", inv), ("y_g", y_g),
                          ("conf", sel(cls)), ("agency", sel(als)), ("u", prev.u),
                          ("F_delta", reg_s.F_prev - Fe), ("valence", val_pred)):
                rec[kk].append(v)
            a = acts[:, t]
            q_prev, z_prev, v_prev, a_prev, alt_ok = q, zd, v_now, a, ~forb_t
            z_hat, z_base = img.z[ar, a, 0], img.z_base[ar, a]
            r_hat, cur_prev = r_hat_all[ar, a], img.curiosity[ar, a]
            age = np.where(hold, age + 1, 1)
            reg_s = replace(rs, last_ticks=tcap, last_action=a)

        t_.store.touched |= torch.from_numpy(touched)
        t_._routes.append(route)
        return self._terms(batch, actor_on, rec, z_all.view(T, B, dz).transpose(0, 1), tgt, zT, acts, beh, forb,
                           {kk: v[1:] for kk, v in fbd.items()}, fbin[T],
                           (z_hat, reg_s, a_prev, himg, alt_ok, cur_prev))

    def _terms(self, batch, actor_on, rec, z, tgt, zT, acts, beh, forb, fbd, fbT, carry):
        m, cfg = self.m, self.cfg
        dev = z.device
        B, T = acts.shape
        z_hat, reg_s, a_prev, himg, alt_ok, cur_prev = carry
        pc, jc = cfg.policy, cfg.jepa
        with torch.no_grad():
            eT = (z_hat - zT).pow(2).sum(-1) / (zT.pow(2).sum(-1) + 1e-6)
            rs, vitT, barT, _ = m.regulator.observe(reg_s, fbT, eT)
            gT = m.guilt.regret(fbT.harm.float().clamp(0, 1) * fbT.valid, a_prev, himg, alt_ok)[0]
            rbT = fbT.r_env + pc.w_homeo * (reg_s.F_prev - m.regulator.free_energy(vitT, barT)) - pc.w_guilt * gT
            rT = rbT + pc.beta_cur * (1 - reg_s.last.cort) * m.regulator.learn_gate(rs) * cur_prev
        r = torch.stack(rec["reward"][1:] + [rT], 1).float()
        rb = torch.stack(rec["r_base"][1:] + [rbT], 1).float()
        St = lambda kk: torch.stack(rec[kk], 1)
        Self, vit = St("S"), St("vit")
        dv = torch.cat([vit[:, 1:], vitT[:, None]], 1) - vit
        flat = lambda kk: fbd[kk].t()
        harm = torch.maximum(flat("harm_self"), flat("harm_partner"))
        cont = (~flat("done")).float()

        base = m.predictor(z, acts)
        ra = gather_a(St("r_all").flatten(0, 1), acts.flatten()).view_as(base)
        pred = layer_norm(base + ra)
        terms = {}
        terms["jepa"], inv = LS.jepa_loss(z, pred, tgt, jc)
        H = min(jc.rollout, T)
        starts = T - H + 1
        zr, rl, alive = z[:, :starts], 0.0, torch.ones(B, starts, device=dev)
        for h in range(H):
            zr = m.predictor(zr, acts[:, h:h + starts])
            rl = rl + jc.w_inv * LS.masked_mean((zr - tgt[:, h:h + starts]).pow(2).mean(-1), alive)
            alive = alive * cont[:, h:h + starts]
        terms["roll"] = rl / H
        mem_out = m.predictor.members(z, acts)
        terms["ens"] = 5 * LS.ens_loss(mem_out, tgt, jc.bootstrap_keep)
        with torch.no_grad():
            o_tgt = symlog(flat("r_env")) - symlog(m.ac.pred_reward(base))
        o_pred = m.fast.outcome(ra)
        terms["rew"] = m.ac.twohot.loss(m.ac.reward_logits(pred), rb).mean() + 0.1 * F.smooth_l1_loss(o_pred[..., 0], o_tgt)
        fb_all = SimpleNamespace(**{kk: flat(kk) for kk in ("harm_partner", "obstruction", "success", "done")})
        terms["out"] = m.outcome.loss(m.outcome(z, base), dv, fb_all)
        terms["risk"] = LS.risk_loss(m.risk.logits(z, base.detach(), Self.detach(), acts),
                                     harm >= cfg.guilt.harm_label, jc.bootstrap_keep)
        zin = grad_scale(z, pc.z_grad_scale)
        znext = torch.cat([zin[:, 1:], zT[:, None]], 1)
        with torch.no_grad():
            vs = m.ac.twohot.decode(m.slow_critic(torch.cat([znext.detach(), z.detach()], 1)))
            v_slow_n, v_slow = vs[:, :T], vs[:, T:]
            R = lambda_returns(r, cont, v_slow_n, v_slow_n[:, -1], pc.gamma_train, pc.lam)
        vl = m.ac.value_logits(zin)
        terms["critic"] = (m.ac.twohot.loss(vl, R) + m.ac.twohot.loss(vl, v_slow)).mean()
        adv = (R - m.ac.twohot.decode(vl.detach())) / m.ac.ret_scale
        stats = {}
        tcap = St("tcap")
        with no_ac(z):
            ph = ponder_distribution(St("haz").flatten(0, 1), tcap.flatten()).view(B, T, -1)
            tl = St("tick_logits")
            al, gap = LS.actor_terms(tl, (~forb)[:, :, None].expand_as(tl), acts, adv, beh, cfg, m.ac.alpha.detach())
            if actor_on:
                aw = torch.ones(B, device=dev) if batch.actor_weight is None else batch.actor_weight.to(dev)
                terms["act"] = LS.masked_mean((ph * al).sum(-1), aw[:, None].expand(B, T))
                stats["gap"] = (ph * gap).sum(-1).detach().mean()
            sm = cfg.self_model
            prior = geometric_prior(sm.prior_hazard - sm.prior_u_gain * St("u").flatten(), ph.shape[-1],
                                    tcap.flatten()).view_as(ph)
            terms["halt"] = halt_kl(ph, prior).mean()
            selfl = F.binary_cross_entropy_with_logits(St("conf"), ((flat("success") > 0.5) & (harm < 0.1)).float())
            if T > 1:
                selfl = selfl + F.cross_entropy(St("inv")[:, 1:].flatten(0, 1), acts[:, :-1].flatten()) \
                    + F.binary_cross_entropy_with_logits(St("agency")[:, 1:], St("y_g")[:, 1:])
            if ph.shape[-1] > 1:
                idx = St("idx")[:, :, 1:]
                y = F.one_hot(idx, cfg.workspace.n_modules).float().sum(-2) / cfg.workspace.top_k
                fl = -(y * St("foc")[:, :, :-1].log_softmax(-1)).sum(-1)
                live = torch.arange(2, ph.shape[-1] + 1, device=dev) <= tcap[..., None]
                selfl = selfl + LS.masked_mean(fl, live)
            terms["self"] = selfl
            if T > 1 and B > 1:
                off = int(torch.randint(1, min(8, T - 1) + 1, ()))
                i0 = int(torch.randint(0, T - off, ()))
                same = None if batch.same_episode is None else batch.same_episode.to(dev)
                terms["nce"] = LS.nce_loss(m.memory.key(z[:, i0]), m.memory.key(z[:, i0 + off]), cfg.memory.nce_temp, same)
            if actor_on and hasattr(m, "curriculum"):
                val_tgt = m.curriculum.valence_target(R, v_slow, St("F_delta"), harm)
                val_pred = St("valence")
                terms["valence"] = F.mse_loss(val_pred.float(), val_tgt.float())
                stats["valence_pred"] = val_pred.detach()
                stats["valence_tgt"] = val_tgt.detach()
            if batch.curriculum is not None and hasattr(m, "curriculum"):
                cb = {k: v.to(dev) for k, v in batch.curriculum.items()}
                zf, Sf = z.detach().float(), Self.detach().float()
                if float(cb["mat_mask"].sum()) > 0:
                    mp_logits = m.curriculum.mat_prop_logits(zf)
                    mp_bce = F.binary_cross_entropy_with_logits(mp_logits, cb["mat_props"].float(), reduction="none").mean(-1)
                    terms["mat_prop"] = LS.masked_mean(mp_bce, cb["mat_mask"])
                if float(cb["self_other_mask"].sum()) > 0:
                    so_logits = m.curriculum.self_other_logits(zf, Sf)
                    so_bce = F.binary_cross_entropy_with_logits(so_logits, cb["self_other"].float(), reduction="none")
                    terms["self_other"] = LS.masked_mean(so_bce, cb["self_other_mask"])
                if float(cb["cat_mask"].sum()) > 0:
                    cat_logits = m.curriculum.category_logits(zf)
                    cat_ce = F.cross_entropy(cat_logits.reshape(-1, cat_logits.shape[-1]), cb["cat_id"].reshape(-1), reduction="none").view(B, T)
                    terms["category"] = LS.masked_mean(cat_ce, cb["cat_mask"])
                if float(cb["idk_mask"].sum()) > 0:
                    idk_logits = m.curriculum.idk_logits(zf, Sf)
                    idk_bce = F.binary_cross_entropy_with_logits(idk_logits, cb["idk_label"].float(), reduction="none")
                    terms["idk"] = LS.masked_mean(idk_bce, cb["idk_mask"])

        # balance terms for every (t, tick[, layer]) at once
        M, E, k = cfg.workspace.n_modules, cfg.moe.n_banks, cfg.moe.top_k
        gs, gi = torch.stack(rec["gw_s"]), torch.stack(rec["gw_i"])
        f = torch.zeros(len(gs), M, device=dev).scatter_add_(1, gi.flatten(1), torch.ones_like(gi.flatten(1), dtype=F32))
        terms["gw"] = (M * (f / (gi.shape[1] * gi.shape[2]) * gs.softmax(-1).mean(1)).sum(-1)).mean()
        o = torch.stack(rec["o"]).float()
        top = o.detach().topk(k, -1).indices.flatten(1)
        f = torch.zeros(len(o), E, device=dev).scatter_add_(1, top, torch.ones_like(top, dtype=F32)) / (B * k)
        terms["bal"] = (E * (f * o.softmax(-1).mean(1)).sum(-1)).mean()
        terms["zl"] = o.logsumexp(-1).pow(2).mean()
        terms["spk"] = (torch.stack(rec["spk"]).mean() - cfg.lattice.spike_target) ** 2
        dis = mem_out.detach().var(0, unbiased=False).mean(-1)
        stats.update(returns=R, dis=dis, demand=f.view(-1, cfg.moe.layers, E).mean(0), z=z.detach(), inv=inv.detach())
        return LS.total_loss(terms, cfg), terms, stats


def install(trainer, **kw):
    return Fast(trainer, **kw)

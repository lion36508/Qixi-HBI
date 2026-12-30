"""QixiV2: one environment step (§2.2)."""
from __future__ import annotations

import math
from dataclasses import replace

import torch
import torch.nn.functional as F
from torch import nn

from ..cognition.guilt import GuiltEngine, OutcomeHead, RiskHeadEnsemble, imagined_risk
from ..cognition.homeostasis import HomeostaticRegulator, prediction_error
from ..cognition.policy import ActorCritic, Planner, mix_logits
from ..cognition.veto import HardVeto, SafeAction
from ..memory.perceiver import PerceiverMemory
from ..memory.scars import ScarKey
from ..ops.norms import gather_a, symlog, where_rows
from ..types import BrainState, StepOut, tree_map
from .encoder import SensorEncoder
from .fast_weights import DeltaFastWeights
from .jepa import JEPAEncoder, JEPAPredictor, ema_copy, ema_tau, ema_update
from .lattice import CorticalLattice3D
from .moe import BankSet, CorticalMoE
from .self_model import SelfModel, ponder_distribution
from .curriculum_heads import CurriculumHeads
from .workspace import GlobalWorkspace

SHIELD = ("self_model", "regulator", "risk", "outcome", "curriculum")
RECENT = 16


class QixiV2(nn.Module):
    def __init__(self, cfg, allocate_banks: bool = True, with_ema: bool = True):
        super().__init__()
        self.cfg = cfg
        self.A = cfg.model.n_actions
        self.encoder = SensorEncoder(cfg)
        self.jepa = JEPAEncoder(cfg)
        self.predictor = JEPAPredictor(cfg)
        self.lattice = CorticalLattice3D(cfg)
        self.memory = PerceiverMemory(cfg)
        self.fast = DeltaFastWeights(cfg)
        self.fast.bind_actions(self.predictor.act)
        self.workspace = GlobalWorkspace(cfg)
        self.self_model = SelfModel(cfg)
        self.moe = CorticalMoE(cfg, allocate_banks)
        self.risk = RiskHeadEnsemble(cfg)
        self.outcome = OutcomeHead(cfg)
        self.ac = ActorCritic(cfg)
        self.regulator = HomeostaticRegulator(cfg)
        self.guilt = GuiltEngine(cfg)
        self.veto = HardVeto(cfg.veto)
        self.planner = Planner(self.predictor, self.outcome, self.ac, self.fast, cfg.homeostasis.clamp.depth[1])
        with torch.device("cpu"):
            self.scar_key = ScarKey(cfg.scars.key_seed)
        if with_ema:
            self.target_encoder, self.target_jepa = ema_copy(self.encoder), ema_copy(self.jepa)
            self.slow_critic = ema_copy(self.ac.critic)
        # Registered last for bit-exact legacy weight init & tail-append optimizer compat.
        self.curriculum = CurriculumHeads(cfg)
        self.learned_veto = True
        self.keep_obs = False          # store compressed observations for scar writing
        self.env_id = ""
        self.cap_ticks = cfg.self_model.max_ticks
        self.cap_depth = cfg.homeostasis.clamp.depth[1]
        self.budget_cut = False        # watchdog
        self.freeze_fast = False       # ablation hook
        self.phi_override: dict[int, float] = {}

    # ------------------------------------------------------------------ utils
    @property
    def device(self):
        return self.self_model.conf.weight.device

    def core_parameters(self):
        skip = {id(p) for b in self.bank_sets() for p in b.parameters()}
        skip |= {id(p) for n in ("target_encoder", "target_jepa", "slow_critic") if hasattr(self, n)
                 for p in getattr(self, n).parameters()}
        return [(n, p) for n, p in self.named_parameters() if id(p) not in skip]

    def bank_sets(self):
        return [m for m in self.modules() if isinstance(m, BankSet)]

    def half_core(self):
        """Cast the non-shield core to FP16 for inference."""
        for name, mod in self.named_children():
            if name not in SHIELD:
                for sub in mod.modules():
                    for k, p in sub._parameters.items():
                        if p is not None:
                            p.data = p.data.half()
        return self

    def update_ema(self, progress: float) -> None:
        tau = ema_tau(progress, *self.cfg.jepa.ema)
        ema_update(self.target_encoder, self.encoder, tau)
        ema_update(self.target_jepa, self.jepa, tau)
        ema_update(self.slow_critic, self.ac.critic, self.cfg.policy.slow_critic)

    @torch.no_grad()
    def target(self, obs):
        return self.target_jepa(self.target_encoder(obs)).float()

    # ------------------------------------------------------------------ state
    def init_state(self, B: int, device=None) -> BrainState:
        dev = device or self.device
        m, moe, A = self.cfg.model, self.cfg.moe, self.A
        dz = m.d_latent
        z = lambda *s, dt=torch.float32: torch.zeros(B, *s, dtype=dt, device=dev)
        L = torch.long
        reg = self.regulator.init_state(B, dev)
        return BrainState(
            *self.lattice.init_state(B, dev), S=z(m.d_self), q_prev=z(m.d_model), z_prev=z(dz), z_hat_prev=z(dz),
            z_base_prev=z(dz), a_prev=z(dt=L), v_prev=z(), harm_imag_prev=z(A), harm_std_prev=z(A),
            alt_ok_prev=torch.ones(B, A, dtype=torch.bool, device=dev), key_prev=z(256), W_f=z(dz, dz),
            plastic_left=z(dt=L), block_hist=z(self.cfg.fast_weights.block_window, A, dt=torch.bool),
            route=torch.arange(moe.top_k, device=dev).expand(B, moe.layers, -1).clone(),
            route_age=torch.full((B,), 10 ** 6, device=dev), reg=reg, step=z(dt=L), p_mean_prev=z(A),
            r_hat_prev=z(), cur_prev=z(), pol_ent=torch.ones(B, device=dev), g_emp=torch.full((B,), 0.5, device=dev),
            recent_z=z(RECENT, dz), coord_prev=z(3), vitals_prev=reg.vitals.clone(), force_open=z(dt=torch.bool),
            pending_hat=z(A, dz), pending_base=z(A, dz), pending_r=z(A), pending_cur=z(A),
            obs_prev=[{"episode": "", "blob": b""} for _ in range(B)])

    def reset_rows(self, st: BrainState, rows) -> BrainState:
        fresh = self.init_state(len(rows), rows.device)
        def mix(a, b):
            if isinstance(a, torch.Tensor):
                return where_rows(rows, b, a)
            return replace(a, **{k: mix(v, getattr(b, k)) for k, v in vars(a).items() if k != "obs_prev"})
        out = mix(st, fresh)
        out.obs_prev = [fresh.obs_prev[i] if r else st.obs_prev[i] for i, r in enumerate(rows.tolist())]
        return out

    @staticmethod
    def detach_state(st):
        return tree_map(lambda t: t.detach(), st)

    def commit(self, st: BrainState, action) -> BrainState:
        """Record the executed action so the next step can assess its outcome."""
        a = (action.ids if isinstance(action, SafeAction) else action).to(st.a_prev.device)
        return replace(st, a_prev=a, z_hat_prev=gather_a(st.pending_hat, a), z_base_prev=gather_a(st.pending_base, a),
                       r_hat_prev=gather_a(st.pending_r, a), cur_prev=gather_a(st.pending_cur, a),
                       reg=replace(st.reg, last_action=a))

    # ------------------------------------------------------------------ guilt
    def _regret(self, fb, st):
        harm = fb.harm.float().clamp(0, 1) * fb.valid
        regret, alt = self.guilt.regret(harm, st.a_prev, st.harm_imag_prev, st.alt_ok_prev)
        return regret, alt, *self.guilt.cf_values(alt, st.harm_imag_prev, st.harm_std_prev)

    @torch.no_grad()
    def assess(self, fb, st, obs=None) -> list:
        """Scar records for the outcome of a_{t-1}; call before ScarStore.match.

        Passing the new observation lets the record carry the post-outcome free energy.
        """
        from ..types import ScarRecord
        regret, alt, cf, sd = self._regret(fb, st)
        rows = (self.guilt.should_write(regret, sd) & fb.valid & (alt >= 0)).nonzero().flatten().tolist()
        if not rows:
            return []
        err = prediction_error(st.z_hat_prev, self.jepa(self.encoder(obs))) if obs is not None \
            else torch.zeros_like(regret)
        _, v, bar, _ = self.regulator.observe(st.reg, fb, err)
        Fe = self.regulator.free_energy(v, bar)
        out = []
        for i in rows:
            memo = st.obs_prev[i]
            f = lambda k: float(getattr(fb, k)[i])
            out.append(ScarRecord(
                self.env_id, memo["episode"], max(0, int(st.step[i]) - 1), int(st.a_prev[i]), int(alt[i]),
                min(1.0, max(0.0, f("harm_self"))), min(1.0, max(0.0, f("harm_partner"))), float(cf[i]), float(sd[i]),
                float(regret[i]), float(Fe[i]), tuple(st.coord_prev[i].tolist()), st.key_prev[i].cpu(),
                st.z_prev[i].float().cpu(), v[i].cpu(), memo["blob"],
                {"r_env": f("r_env"), "success": f("success"), "done": f("done"),
                 "obstruction": f("obstruction")}))
        return out

    def _risk(self, img, S):
        B, A, H, _ = img.z.shape
        p = self.risk(img.z_in, img.z, S[:, None, None, :].expand(B, A, H, -1), img.actions)
        c = self.cfg.veto
        return imagined_risk(p, img.surv, img.fast_out[..., 1], img.valid, c.unc_k, c.fast_gain), p[..., 0]

    # ------------------------------------------------------------------ step
    def step(self, obs, fb, st: BrainState, mem, scar):
        cfg, A = self.cfg, self.A
        B, dev = obs.batch, st.S.device
        train = self.training
        valid = fb.valid
        vf = valid.float()
        prev = st.reg.last

        # 1. encode
        x = self.encoder(obs)
        z = self.jepa(x)

        # 2. surprise, vitals, fast weights
        err = prediction_error(st.z_hat_prev, z.detach())
        reg_s, vit, bar, sz = self.regulator.observe(st.reg, fb, err)
        guilt, _, _, _ = self._regret(fb, st)
        harm = fb.harm.float().clamp(0, 1) * vf
        harm_ev = harm >= cfg.guilt.harm_label
        p_prev = gather_a(st.p_mean_prev, st.a_prev)
        hist, blocked = self.fast.push_block(st.block_hist, st.a_prev, fb.blocked_air & valid, A)
        trig = self.fast.trigger(sz, st.reg.n_obs, blocked, fb.r_env - st.r_hat_prev, harm_ev, p_prev) & valid
        gate, left = self.fast.window(st.plastic_left, trig, st.force_open & valid)
        if self.freeze_fast:
            gate = torch.zeros_like(gate)
        key = self.fast.key(st.z_prev.detach(), st.a_prev)
        o_err = torch.stack([symlog(fb.r_env) - symlog(st.r_hat_prev), harm - p_prev], -1)
        target = self.fast.extend_target(z.detach() - st.z_base_prev, o_err)
        W_f = where_rows(valid, self.fast.update(st.W_f, key, target, prev.lr, gate), st.W_f)
        if self.freeze_fast:
            W_f = st.W_f

        # 3. memory and lattice
        Y, (U, Spk, Rq), spk_rate = self.lattice(x, st.q_prev, st)
        Mem, support = self.memory(mem)
        has_mem = mem.valid.any(1)

        # 4. imagination
        cap, depth = prev.tick_cap.clamp(max=self.cap_ticks), prev.depth.clamp(max=self.cap_depth)
        if self.budget_cut:
            cap, depth = torch.ones_like(cap), torch.ones_like(depth)
        img = self.planner.imagine(z.detach(), W_f, depth, prev.gamma)
        with torch.no_grad():
            rho_pre, _ = self._risk(img, st.S)
            pre_mask = self.veto.mask(rho_pre, scar.hit, mem.forbidden, prev.tau_eff)
            best = img.q.masked_fill(pre_mask, float("-inf")).argmax(1)
            best = torch.where(pre_mask.all(1), rho_pre.argmin(1), best)
            nov = (1 - (F.normalize(st.recent_z, dim=-1) @ F.normalize(z, dim=-1)[..., None])[..., 0].amax(1))
            nov = torch.where(st.step > 0, nov.clamp(0, 2), torch.ones_like(nov))
        dz_ = (z.detach() - st.z_prev) * vf[:, None]
        inv = self.self_model.inverse_logits(st.S, dz_)
        y_g = (inv.argmax(-1) == st.a_prev).float()
        g_emp = torch.where(valid, 0.9 * st.g_emp + 0.1 * y_g, st.g_emp)

        r_all = self.fast.read(W_f, self.fast.key(z.detach()[:, None].expand(-1, A, -1),
                                                  torch.arange(A, device=dev).expand(B, A)))
        C = self.workspace.encode([
            self.workspace.sensory_pool(x), self.lattice.pool(Y), self.memory.pool(Mem), z,
            gather_a(img.final, best), self.fast.context(r_all), prev.vec,
            torch.cat([rho_pre, scar.score, img.curiosity], -1)])
        cvalid = torch.ones(B, 8, dtype=torch.bool, device=dev)
        cvalid[:, 2] = has_mem
        cvalid[:, 7] = (scar.score > 0).any(1)

        # 5. deliberation
        hold = (st.route_age < cfg.moe.route_hold_steps)
        if not train:
            hold = hold & (sz <= cfg.moe.reroute_z)
        for i, bs in enumerate(self.bank_sets()):
            if bs.eligible_mask is not None:
                hold = hold & bs.eligible_mask[st.route[:, i]].all(1)
        N = cfg.self_model.train_ticks if train else (1 if self.budget_cut else self.cap_ticks)
        phi0 = [img.curiosity.mean(1), st.pol_ent, 1 - prev.u, g_emp, bar, sz / 10]
        S, G, idx = st.S, torch.zeros(B, cfg.workspace.top_k, cfg.model.d_model, device=dev), None
        bias = self.self_model.bias(S)
        route = st.route
        q = torch.zeros(B, cfg.model.d_model, device=dev)
        alive = torch.ones(B, dtype=torch.bool, device=dev)
        remain = torch.ones(B, device=dev)
        ticks = torch.zeros(B, dtype=torch.long, device=dev)
        out_self = None
        qs, haz, idxs, focs, gw_l, bal_l, z_l, dem = [], [], [], [], [], [], [], []
        tcap = cap.clamp(max=N)
        executed, win_final = 0, idx
        for n in range(1, N + 1):
            executed = n
            G_in, idx_n, scores = self.workspace.compete(C, cvalid, S, bias, G, idx)
            dG = (G_in.float().mean(1) - G.float().mean(1)).norm(dim=-1) / (G_in.float().mean(1).norm(dim=-1) + 1e-6)
            frac = torch.full((B,), n / 6, device=dev)
            phi = torch.cat([torch.stack(phi0, 1).float(), vit,
                             torch.stack([nov, frac, support.float(), rho_pre.amax(1), dG.detach(), torch.zeros_like(dG)], 1)], 1)
            for k_, v_ in self.phi_override.items():
                phi[:, k_] = v_
            so = self.self_model(S, G_in, phi, frac, prev.ne)
            if n == 1:
                if not bool(hold.all()):
                    G_out, route_new, ml = self.moe(G_in, so.S, None)
                    if bool(hold.any()):
                        route = where_rows(hold, st.route, route_new)
                        G_out, _, ml = self.moe(G_in, so.S, route)
                    else:
                        route = route_new
                else:
                    G_out, _, ml = self.moe(G_in, so.S, route)
            else:
                G_out, _, ml = self.moe(G_in, so.S, route)
            G_out = G_out.float()
            gw_l.append(self.workspace.balance_loss(scores, idx_n))
            bal_l.append(ml["bal"]); z_l.append(ml["z"]); dem.append(ml["demand"])
            if train:
                S, G, idx, bias = so.S, G_out, idx_n, so.bias
                qs.append((G.mean(1), S)); haz.append(so.hazard); idxs.append(idx); focs.append(so.focus_logit)
                take = tcap == n
                q = where_rows(take, qs[-1][0], q)
                out_self = so if out_self is None else _select(take, so, out_self)
                win_final = idx if n == 1 else where_rows(take, idx, win_final)
                ticks = tcap
                continue
            first = n == 1
            S = so.S if first else where_rows(alive, so.S, S)
            G = G_out if first else where_rows(alive, G_out, G)
            idx = idx_n if first else where_rows(alive, idx_n, idx)
            bias = so.bias
            q = G.mean(1)
            out_self = so if first else _select(alive, so, out_self)
            ticks = torch.where(alive, n, ticks)
            remain = remain * (1 - so.hazard)
            alive = alive & ((1 - remain) < cfg.self_model.halt_threshold) & (tcap > n)
            if not bool(alive.any()):   # single host sync per tick
                break
        if not train:
            win_final = idx

        # 6. regulation
        u = 1 - out_self.conf.detach()
        scale = self.ac.ret_scale
        with torch.no_grad():
            v_now = self.ac.value(z)
            Fe = self.regulator.free_energy(vit, bar)
            r_base = (fb.r_env + cfg.policy.w_homeo * (st.reg.F_prev - Fe) - cfg.policy.w_guilt * guilt) * vf
            r_cur = self.regulator.learn_gate(reg_s) * st.cur_prev
            reward = (r_base + cfg.policy.beta_cur * (1 - prev.cort) * r_cur) * vf
            cont = (~fb.done).float()
            reg_s, reg = self.regulator.modulate(reg_s, reward, torch.where(valid, st.v_prev, v_now), v_now,
                                                 torch.where(valid, cont, torch.ones_like(cont)), u,
                                                 out_self.agency, guilt, blocked.float(), scale)
            rho, p1 = self._risk(img, S)
            p_mean, p_std = RiskHeadEnsemble.stats(p1)

        # 7. logits and veto
        actor = self.ac.actor(q, S, reg.vec)
        r_fast = self.fast.outcome(r_all)[..., 0]
        logits = mix_logits(cfg, actor, img.q, scale, img.curiosity, reg.cort, r_fast)
        veto = self.veto.apply(logits, rho, scar, mem.forbidden, reg.temp, reg.tau_eff, learned=self.learned_veto)
        ent = -(veto.probs * veto.probs.clamp_min(1e-12).log()).sum(-1) / math.log(A)
        with torch.no_grad():
            r_hat = self.ac.pred_reward(img.z_base)

        # 8. carry
        reg_s = replace(reg_s, last_ticks=ticks)
        memo = st.obs_prev
        if self.keep_obs:
            memo = [{"episode": str((obs.raw[i] if i < len(obs.raw) else {}).get("episode_id") or ""),
                     "blob": obs.compress(i)} for i in range(B)]
        recent = torch.cat([st.recent_z[:, 1:], z.detach()[:, None]], 1)
        new = BrainState(
            U, Spk, Rq, S, q, z.detach(), st.z_hat_prev, st.z_base_prev, st.a_prev, v_now,
            self.risk.imagined_harm(p1), p_std, ~mem.forbidden,
            self.scar_key(obs) if self.keep_obs else st.key_prev, W_f, torch.where(valid, left, st.plastic_left),
            hist, route, torch.where(hold, st.route_age + 1, torch.ones_like(st.route_age)), reg_s, st.step + 1,
            p_mean, st.r_hat_prev, st.cur_prev, ent, g_emp, recent, obs.coord.float(), vit, st.force_open,
            img.z[:, :, 0], img.z_base, r_hat, img.curiosity, memo)

        val_pred = self.curriculum.valence(S, z.detach(), reg.vec)
        cons_w = self.curriculum.consolidation_weight(val_pred, reg.surprise_z)
        aux = {"z": z, "q": q, "actor": actor.detach(), "logits": logits.detach(), "risk": rho,
               "p_mean": p_mean, "reward": reward, "r_base": r_base, "gate": gate, "route": route,
               "allowed_ext": ~mem.forbidden, "mem_key": self.memory.key(z.detach()), "F": Fe,
               "F_prev": st.reg.F_prev, "reg_vec": reg.vec.detach(),
               "valence": val_pred, "consolidation_weight": cons_w, "spike": spk_rate.detach()}
        if train:
            aux.update({
                "tick_logits": torch.stack([self.ac.actor(qi, si, reg.vec) for qi, si in qs], 1),
                "p_halt": ponder_distribution(torch.stack(haz, 1), tcap), "tcap": tcap,
                "tick_idx": torch.stack(idxs, 1), "tick_focus": torch.stack(focs, 1),
                "inv": inv, "y_g": y_g, "S": S, "vitals": vit,
                "conf_logit": out_self.conf_logit, "agency_logit": out_self.agency_logit, "u_prev": prev.u,
                "r_all": r_all, "gw": torch.stack(gw_l).mean(), "bal": torch.stack(bal_l).mean(),
                "zl": torch.stack(z_l).mean(), "demand": torch.stack(dem).mean(0), "spk": spk_rate})
        aux["executed_ticks"] = executed
        return StepOut(veto, reg, out_self, ticks, win_final, aux), new


def _select(cond, a, b):
    return replace(a, **{k: where_rows(cond, v, getattr(b, k)) for k, v in vars(a).items()})

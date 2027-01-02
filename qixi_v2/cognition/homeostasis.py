"""Fixed-coefficient homeostatic regulator and neuromodulators (§4)."""
from __future__ import annotations

from dataclasses import replace

import torch
from torch import Tensor, nn

from src.qixi.actions import REST_ID

from ..ops.norms import fp32_shield
from ..types import Regulation, RegulatorState

SENSOR_MIX = 0.9
ENERGY_DRAIN, ENERGY_PER_TICK, ENERGY_FOOD = 0.002, 0.001, 0.05
STAB_DECAY = 0.9
INTEG_HARM, INTEG_REST, INTEG_REGEN = 0.25, 0.01, 0.002
OVERRIDABLE = ("delta", "ne", "ht", "cort", "distress", "relief", "u", "lr", "temp")


def tick_cap(ne, ht, u, cort, lo=1, hi=6):
    return torch.round(2 + 4 * (0.5 * ne + 0.5 * ht) + 2 * u - 2 * cort).clamp(lo, hi).long()


def controls(cfg, delta, ne, ht, cort, u):
    k = cfg.homeostasis.clamp
    return {
        "lr": (0.1 * (0.5 + 2 * delta.abs() + 1.5 * ne) * (1 - 0.5 * cort)).clamp(*k.lr),
        "temp": (0.7 + 1.3 * ne - 0.3 * cort + 0.2 * ht).clamp(*k.temp),
        "depth": torch.round(1 + 4 * ht + 2 * u - 2 * cort).clamp(*k.depth).long(),
        "gamma": (0.90 + 0.09 * ht).clamp(*k.gamma),
        "tau_eff": (cfg.veto.tau_risk - 0.15 * cort).clamp(min(k.tau_eff[0], cfg.veto.tau_risk), cfg.veto.tau_risk),
        "tick_cap": tick_cap(ne, ht, u, cort, cfg.self_model.min_ticks, cfg.self_model.max_ticks),
    }


def prediction_error(z_hat, z):
    return (z_hat.float() - z.float()).pow(2).sum(-1) / (z.float().pow(2).sum(-1) + 1e-6)


class HomeostaticRegulator(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg, self.c = cfg, cfg.homeostasis
        self.register_buffer("v_star", torch.tensor(self.c.v_star), persistent=False)
        self.register_buffer("v_init", torch.tensor(self.c.v_init), persistent=False)
        self._override: dict[str, float] = {}

    def override(self, name: str, value: float | None) -> None:
        if name not in OVERRIDABLE:
            raise KeyError(f"cannot override {name}; choose from {OVERRIDABLE}")
        if value is None:
            self._override.pop(name, None)
        else:
            self._override[name] = float(value)

    def _o(self, name, x):
        return torch.full_like(x, self._override[name]) if name in self._override else x

    def free_energy(self, v, err_bar):
        return 0.5 * (v - self.v_star.float()).pow(2).sum(-1) + self.c.lambda_f * err_bar

    def _pack(self, v, Fe, D, J, delta, ne, ht, cort, trace, u, g, err, sz, guilt):
        ctl = controls(self.cfg, delta, ne, ht, cort, u)
        ctl["lr"], ctl["temp"] = self._o("lr", ctl["lr"]), self._o("temp", ctl["temp"])
        scalars = [D, J, delta, ne, ht, cort, trace, u, g, Fe, ctl["lr"], ctl["temp"] / 2]
        vec = torch.cat([v, torch.stack(scalars, -1)], -1)
        return Regulation(v, Fe, D, J, delta, ne, ht, cort, err, sz, guilt, vec=vec, u=u, **ctl)

    def init_state(self, B, device=None) -> RegulatorState:
        dev = device or self.v_star.device
        z = torch.zeros(B, device=dev)
        fill = lambda x: torch.full((B,), float(x), device=dev)
        v = self.v_init.float().to(dev).expand(B, 4).clone()
        Fe = 0.5 * (v - self.v_star.float().to(dev)).pow(2).sum(-1)
        mi = self.c.mod_init
        reg = self._pack(v, Fe, (Fe / self.c.distress_scale).clamp(0, 1), z, z, fill(mi.ne), fill(mi.ht),
                         fill(mi.cort), z, fill(0.5), fill(0.5), z, z, z)
        li = torch.zeros(B, dtype=torch.long, device=dev)
        pr = fill(self.c.trust.prior)
        return RegulatorState(v, pr, pr.clone(), z.clone(), z.clone(), li, z.clone(), z.clone(), z.clone(),
                              z.clone(), z.clone(), Fe, z.clone(), li.clone(), li - 1, reg)

    def on_wake(self, rs: RegulatorState) -> RegulatorState:
        return replace(rs, last=replace(rs.last, cort=rs.last.cort * self.c.cort_on_wake))

    def learn_gate(self, rs):
        return torch.sigmoid(20 * (rs.err_slow - rs.err_fast) + 1)

    @torch.no_grad()
    def observe(self, rs, fb, err):
        with fp32_shield(err):
            valid = fb.valid
            err = torch.where(valid, torch.nan_to_num(err.detach().float(), 0.0, 1e3, 0.0), 0.0)
            bar = err / (1 + err)
            stats = valid & (rs.n_obs > 0)
            sz = ((err - rs.mu_e) / (rs.var_e.clamp_min(0).sqrt() + 1e-3)).clamp(*self.c.surprise_clip)
            sz = torch.where(stats, sz, 0.0)
            a, diff = self.c.err_ema, err - rs.mu_e
            first = valid & (rs.n_obs == 0)
            mu = torch.where(first, err, torch.where(stats, rs.mu_e + a * diff, rs.mu_e))
            var = torch.where(first, (0.5 * err).pow(2) + 1e-2,
                              torch.where(stats, (1 - a) * (rs.var_e + a * diff ** 2), rs.var_e))
            ef = torch.where(first, bar, torch.where(valid, 0.7 * rs.err_fast + 0.3 * bar, rs.err_fast))
            es = torch.where(first, bar, torch.where(valid, 0.95 * rs.err_slow + 0.05 * bar, rs.err_slow))

            en, sp, it, _ = rs.vitals.float().unbind(-1)
            drift = (en - ENERGY_DRAIN - ENERGY_PER_TICK * rs.last_ticks.float()).clamp_min(0)
            drift = torch.where(valid, drift, en)
            en_n = torch.where(fb.obs_energy.isnan(), drift + ENERGY_FOOD * fb.food,
                               SENSOR_MIX * fb.obs_energy + (1 - SENSOR_MIX) * drift)
            sp_n = torch.where(valid, STAB_DECAY * sp + (1 - STAB_DECAY) * (1 - bar), sp)
            it_n = it - INTEG_HARM * fb.harm_self + INTEG_REST * (rs.last_action == REST_ID).float() \
                + INTEG_REGEN * valid.float()
            it_n = torch.where(fb.obs_integrity.isnan(), it_n, torch.minimum(fb.obs_integrity, it_n))
            t = self.c.trust
            ba = t.prior + t.decay * (rs.beta_a - t.prior) + t.gain * fb.partner_delta.clamp(min=0)
            bb = t.prior + t.decay * (rs.beta_b - t.prior) + t.loss * (-fb.partner_delta).clamp(min=0)
            mean = ba / (ba + bb)
            tr_n = torch.where(fb.obs_trust.isnan(), mean, 0.5 * mean + 0.5 * fb.obs_trust)
            v = torch.stack([en_n, sp_n, it_n, tr_n], -1).float().clamp(0, 1)
            rs = replace(rs, vitals=v, beta_a=ba, beta_b=bb, mu_e=mu, var_e=var, n_obs=rs.n_obs + valid.long(),
                         err=err, err_bar=bar, surprise_z=sz, err_fast=ef, err_slow=es)
            return rs, v, bar, sz

    @torch.no_grad()
    def modulate(self, rs, reward, v_prev, v_now, cont, u, g, guilt, blocked, ret_scale):
        with fp32_shield(rs.vitals):
            f = lambda x: x.detach().float()
            reward, v_prev, v_now, cont, u, g, guilt, blocked = map(f, (reward, v_prev, v_now, cont, u, g, guilt, blocked))
            u = self._o("u", u)
            prev, gc = rs.last, self.cfg.guilt
            Fe = self.free_energy(rs.vitals, rs.err_bar)
            dF = Fe - rs.F_prev
            D = self._o("distress", (Fe / self.c.distress_scale + self.c.distress_rise * dF.clamp(min=0)).clamp(0, 1))
            J = self._o("relief", ((-dF).clamp(min=0) / self.c.relief_scale).clamp(0, 1))
            delta = self._o("delta", torch.tanh((reward + prev.gamma * cont * v_now - v_prev) / f(ret_scale).to(Fe.device)))
            dec = self.c.mod_decay
            ema = lambda old, new, k: k * old + (1 - k) * new
            x_ne = (0.4 * (rs.surprise_z - 1).clamp(min=0) / 2 + 0.3 * u + 0.3 * blocked).clamp(0, 1)
            ne = self._o("ne", ema(prev.ne, x_ne, dec.ne))
            x_ht = (0.5 * rs.vitals[:, 1] + 0.3 * (1 - D) + 0.2 * J).clamp(0, 1)
            ht = self._o("ht", ema(prev.ht, x_ht, dec.ht))
            x_c = (0.7 * D + 0.3 * guilt + 0.3 * (guilt >= gc.threshold).float()).clamp(0, 1)
            cort = self._o("cort", ema(prev.cort, x_c, dec.cort))
            trace = torch.maximum(guilt, gc.trace_decay * rs.guilt_trace)
            reg = self._pack(rs.vitals, Fe, D, J, delta, ne, ht, cort, trace, u, g, rs.err, rs.surprise_z, guilt)
            return replace(rs, F_prev=Fe, guilt_trace=trace, last=reg), reg

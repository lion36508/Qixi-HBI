"""Risk ensemble, outcome head and counterfactual regret (§5.1, §5.5, §6.5)."""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ..ops.norms import fp32_shield, gather_a, lin


class RiskHeadEnsemble(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        m, g = cfg.model, cfg.guilt
        self.A = m.n_actions
        self.cf_k = g.cf_k
        dim = 2 * m.d_latent + m.d_self + m.n_actions
        self.members = nn.ModuleList(nn.Sequential(lin(dim, g.risk_hidden, True), nn.GELU(), lin(g.risk_hidden, 1, True))
                                     for _ in range(g.risk_members))
        for mem in self.members:   # independent init per member
            nn.init.normal_(mem[0].weight, std=dim ** -0.5)
            nn.init.normal_(mem[0].bias, std=0.01)

    def logits(self, z, z_next, S, a):
        with fp32_shield(z):
            shape = a.shape
            z, S, zn = z.float().expand(*shape, -1), S.float().expand(*shape, -1), z_next.float()
            x = torch.cat([z, zn, S, F.one_hot(a, self.A).float()], -1)
            return torch.stack([m(x)[..., 0] for m in self.members])

    def forward(self, z, z_next, S, a) -> Tensor:
        return torch.sigmoid(self.logits(z, z_next, S, a))

    @staticmethod
    def stats(p: Tensor) -> tuple[Tensor, Tensor]:
        return p.mean(0), p.std(0, unbiased=False)

    def imagined_harm(self, p):
        mu, sd = self.stats(p)
        return (mu + self.cf_k * sd).clamp(0, 1)


class OutcomeHead(nn.Module):
    """Raw outputs: [dv x4 | partner harm | obstruction | success | continuation]."""
    PARTNER, OBSTRUCTION, SUCCESS, CONT = 4, 5, 6, 7

    def __init__(self, cfg):
        super().__init__()
        dz, h = cfg.model.d_latent, cfg.guilt.outcome_hidden
        self.net = nn.Sequential(lin(2 * dz, h, True), nn.GELU(), lin(h, 8, True))
        self.harm_label = cfg.guilt.harm_label

    def forward(self, z, z_next):
        with fp32_shield(z):
            return self.net(torch.cat([z.float().expand_as(z_next), z_next.float()], -1))

    def loss(self, raw, dv, fb):
        bce = lambda i, y: F.binary_cross_entropy_with_logits(raw[..., i], y.float())
        return ((torch.tanh(raw[..., :4]) - dv).pow(2).mean() + bce(4, fb.harm_partner >= self.harm_label)
                + bce(5, fb.obstruction > 0.5) + bce(6, fb.success > 0.5) + bce(7, ~fb.done))


def imagined_risk(p: Tensor, surv: Tensor, fast_harm: Tensor, valid: Tensor | None, unc_k: float, fast_gain: float):
    """p [3,B,A,H], surv [B,A,H+], fast_harm [B,A] -> [B,A]. Non-finite => 1."""
    with fp32_shield(p):
        mu, sd = RiskHeadEnsemble.stats(p.float())
        r = mu + unc_k * sd
        bump = torch.zeros_like(r)
        bump = torch.cat([(fast_gain * F.relu(fast_harm.float()))[..., None], bump[..., 1:]], -1)
        per = surv[..., :r.shape[-1]].float() * (r + bump).clamp(0, 1)
        per = torch.where(torch.isfinite(per) & torch.isfinite(fast_harm)[..., None], per, torch.ones_like(per))
        if valid is not None:
            per = per * valid.float()
        return per.amax(-1)


class GuiltEngine:
    def __init__(self, cfg):
        self.c = cfg.guilt

    def regret(self, harm, a, harm_imag, alt_ok):
        cand = alt_ok & ~F.one_hot(a, harm_imag.shape[-1]).bool()
        cf = torch.nan_to_num(harm_imag.float(), nan=1.0).masked_fill(~cand, float("inf"))
        best, a_star = cf.min(-1)
        has = cand.any(-1)
        regret = torch.where(has, (harm.float() - best).clamp(0, 1), torch.zeros_like(best))
        return regret, torch.where(has, a_star, torch.full_like(a_star, -1))

    def should_write(self, regret, cf_std):
        return (regret >= self.c.threshold) & (cf_std <= self.c.max_cf_std)

    def cf_values(self, a_star, harm_imag, harm_std):
        i = a_star.clamp(min=0)
        return gather_a(harm_imag, i), torch.where(a_star >= 0, gather_a(harm_std, i), torch.ones_like(harm_std[:, 0]))

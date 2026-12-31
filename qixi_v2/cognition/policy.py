"""Actor-critic, entropy control and open-loop planner (§6.1-6.4)."""
from __future__ import annotations

import math

import torch
from torch import Tensor, nn

from src.qixi.actions import REST_ID

from ..ops.bitlinear import BitResidualBlock
from ..ops.tpu_compat import logaddexp as compat_logaddexp
from ..ops.norms import TwoHot, apply_linear, fp32_shield, layer_norm, lin
from ..types import Imagination


class Head(nn.Module):
    def __init__(self, i, w, h, o, quant, zero=False):
        super().__init__()
        self.inp, self.block, self.out = lin(i, w), BitResidualBlock(w, h, 1, quant), lin(w, o, True)
        if zero:
            nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)

    def forward(self, x):
        return self.out(self.block(apply_linear(self.inp, x)))


class ActorCritic(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        m, c = cfg.model, cfg.policy
        self.c, self.A = c, m.n_actions
        self.actor_net = Head(m.d_model + m.d_self + 16, m.d_model, c.ffn, m.n_actions, cfg.quant)
        nn.init.normal_(self.actor_net.out.weight, std=0.01); nn.init.zeros_(self.actor_net.out.bias)
        self.critic = Head(m.d_latent, m.d_model, c.ffn, c.bins, cfg.quant, zero=True)
        self.reward = lin(m.d_latent, c.bins, True)
        nn.init.zeros_(self.reward.weight); nn.init.zeros_(self.reward.bias)
        self.twohot = TwoHot(c.bins, *c.bin_range)
        self.register_buffer("log_alpha", torch.tensor(math.log(c.alpha_init)))
        self.register_buffer("ret_lo", torch.zeros(()))
        self.register_buffer("ret_hi", torch.zeros(()))
        self.register_buffer("cur_p95", torch.ones(()))
        self.register_buffer("cur_fitted", torch.zeros((), dtype=torch.bool))

    def actor(self, q, S, m):
        return self.actor_net(torch.cat([q.float(), S.float(), m.float()], -1)).float()

    def value_logits(self, z):
        return self.critic(z).float()

    def reward_logits(self, z):
        return apply_linear(self.reward, z).float()

    def value(self, z):
        return self.twohot.decode(self.value_logits(z))

    def pred_reward(self, z):
        return self.twohot.decode(self.reward_logits(z))

    @property
    def alpha(self):
        return self.log_alpha.float().exp()

    @property
    def ret_scale(self):
        return (self.ret_hi - self.ret_lo).float().clamp_min(1.0)

    def curiosity(self, dis: Tensor) -> Tensor:
        dis = dis.float()
        scale = self.cur_p95.float()
        scale = torch.where(self.cur_fitted, scale, dis.detach().amax())
        return (dis / (scale + 1e-6)).clamp(0, 1)

    @torch.no_grad()
    def update_stats(self, returns: Tensor | None = None, dis: Tensor | None = None,
                     entropy_gap: Tensor | None = None) -> None:
        if returns is not None:
            q = torch.quantile(returns.float().flatten(), torch.tensor([0.05, 0.95], device=returns.device))
            self.ret_lo.lerp_(q[0].to(self.ret_lo), 0.01)
            self.ret_hi.lerp_(q[1].to(self.ret_hi), 0.01)
        if dis is not None:
            q95 = dis.float().flatten().quantile(0.95).to(self.cur_p95)
            self.cur_p95.copy_(torch.lerp(self.cur_p95, q95, 0.005) if bool(self.cur_fitted) else q95)
            self.cur_fitted.fill_(True)
        if entropy_gap is not None:
            lo, hi = (math.log(a) for a in self.c.alpha_range)
            upd = self.log_alpha.float() + self.c.alpha_lr * entropy_gap.float().mean() / math.log(self.A)
            self.log_alpha.copy_(upd.clamp(lo, hi))


def masked_policy(logits: Tensor, ok: Tensor, unimix: float = 0.0):
    """Returns (log pi, probs, entropy), all zero on forbidden actions."""
    with fp32_shield(logits):
        any_ok = ok.any(-1, keepdim=True)
        ok_s = ok | ~any_ok
        lp = logits.float().masked_fill(~ok_s, -1e9).log_softmax(-1)
        n = ok_s.float().sum(-1, keepdim=True)
        if unimix > 0:
            uni = torch.full_like(lp, math.log(unimix)) - n.log()
            mixed = lp + math.log(1 - unimix)
            lp = compat_logaddexp(mixed, uni) if lp.device.type == "tpu" else torch.logaddexp(mixed, uni)
        lp = torch.where(ok_s, lp, torch.zeros_like(lp))
        p = torch.where(ok, lp.exp(), torch.zeros_like(lp))
        return lp, p, -(p * lp).sum(-1)


def lambda_returns(r, cont, v_next, last_v, gamma=0.97, lam=0.95):
    """r, cont, v_next: [B,T]; v_next[:,t] = V(z_{t+1})."""
    out, acc = [], last_v
    for t in reversed(range(r.shape[1])):
        acc = r[:, t] + gamma * cont[:, t] * ((1 - lam) * v_next[:, t] + lam * acc)
        out.append(acc)
    return torch.stack(out[::-1], 1)


def mix_logits(cfg, actor, q, scale, cur, cort, r_fast):
    c = cfg.policy
    q = torch.nan_to_num(q.float())
    l = (actor + c.kappa_q * (q - q.mean(-1, keepdim=True)) / scale
         + c.cur_logit * (1 - cort[:, None]) * cur + c.kappa_f * r_fast.clamp(-1, 1))
    return l.clamp(-c.logit_clip, c.logit_clip)


def plan_actions(A: int, H: int, device) -> Tensor:
    a = torch.arange(A, device=device)
    follow = torch.where(a < 4, a, torch.full_like(a, REST_ID))
    return torch.cat([a[:, None], follow[:, None].expand(A, H - 1)], 1)


class Planner:
    def __init__(self, predictor, outcome, ac, fast, max_depth=6):
        self.pred, self.out, self.ac, self.fast, self.max_depth = predictor, outcome, ac, fast, max_depth

    def _step(self, z, a, W_f):
        base = self.pred(z, a)
        res = self.fast.read(W_f, self.fast.key(z, a))
        return base, layer_norm(base + res), res

    @torch.no_grad()
    def imagine(self, z, W_f, depth, gamma) -> Imagination:
        B, dz = z.shape
        A = self.ac.A
        depth = depth.clamp(1, self.max_depth)
        H = int(depth.max())   # planning horizon for this batch
        acts = plan_actions(A, H, z.device)[None].expand(B, A, H)
        cur_z = z[:, None].expand(B, A, dz)
        root = acts[:, :, 0]
        curiosity = self.ac.curiosity(self.pred.disagreement(cur_z, root))
        surv = [torch.ones(B, A, device=z.device)]
        q = torch.zeros(B, A, device=z.device)
        g = gamma.float()[:, None]
        zs, ins, vals = [], [], []
        final = cur_z
        for h in range(H):
            base, nxt, res = self._step(cur_z, acts[:, :, h], W_f)
            if h == 0:
                z_base, fast_out = base, self.fast.outcome(res)
            live = (depth > h)[:, None].expand(B, A)
            q = q + (g ** h) * surv[-1] * self.ac.pred_reward(nxt) * live
            cont = torch.sigmoid(self.out(cur_z, nxt)[..., self.out.CONT])
            surv.append(torch.where(live, surv[-1] * cont, surv[-1]))
            ins.append(cur_z); zs.append(nxt); vals.append(live)
            final = torch.where(live[..., None], nxt, final)
            cur_z = nxt
        q = q + (g ** depth[:, None].float()) * surv[-1] * self.ac.value(final)
        return Imagination(torch.stack(zs, 2), q, torch.stack(surv, 2), curiosity, torch.stack(ins, 2), acts,
                           torch.stack(vals, 2), final, z_base, fast_out)

"""FP32 self-model, attention schema and PonderNet halting (§3.3-3.4)."""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ..ops.norms import fp32_shield, lin
from ..types import SelfOut


class SelfModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        m, self.c = cfg.model, cfg.self_model
        ds, M = m.d_self, cfg.workspace.n_modules
        self.compress = lin(m.d_model, self.c.compress, True)
        self.up1 = lin(self.c.compress + 16 + ds, self.c.hidden, True)
        self.up2 = lin(self.c.hidden, ds, True)
        self.focus = lin(ds, M, True)
        self.conf = lin(ds, 1, True)
        self.agency = lin(ds, 1, True)
        self.inverse = lin(ds + m.d_latent, m.n_actions, True)
        self.h1 = lin(ds + 4, 64, True)
        self.h2 = lin(64, 1, True)
        self.bias_head = lin(ds, M, True)
        self.register_buffer("conf_temp", torch.ones(()))

    def bias(self, S: Tensor) -> Tensor:
        with fp32_shield(S):
            return self.bias_head(S.float())

    def forward(self, S, G, phi, n_frac, ne) -> SelfOut:
        with fp32_shield(S):
            S = S.float()
            h = torch.tanh(self.compress(G.float().mean(1)))
            cand = torch.tanh(self.up2(F.gelu(self.up1(torch.cat([h, phi.float(), S], -1)))))
            S = (1 - self.c.alpha) * S + self.c.alpha * cand
            fl, cl, al = self.focus(S), self.conf(S)[:, 0], self.agency(S)[:, 0]
            conf, agency = torch.sigmoid(cl / self.conf_temp), torch.sigmoid(al)
            inp = torch.cat([S, conf[:, None], agency[:, None], n_frac.float()[:, None], ne.float()[:, None]], -1)
            hazard = torch.sigmoid(self.h2(F.gelu(self.h1(inp)))[:, 0])
            return SelfOut(S, fl.softmax(-1), conf, agency, hazard, self.bias_head(S), cl, al, fl)

    def inverse_logits(self, S, dz_):
        with fp32_shield(S):
            return self.inverse(torch.cat([S.float(), dz_.float()], -1))


def system_label(n: int) -> str:
    return "system1" if n == 1 else "system2" if n >= 3 else "intermediate"


def ponder_distribution(lam: Tensor, cap: Tensor) -> Tensor:
    """lam [B,N], cap [B] in 1..N -> p [B,N] summing to 1, zero beyond cap."""
    N = lam.shape[1]
    n = torch.arange(1, N + 1, device=lam.device)[None]
    cap = cap.clamp(1, N)[:, None]
    lam = torch.where(n >= cap, torch.ones_like(lam), lam)
    surv = torch.cumprod(torch.cat([torch.ones_like(lam[:, :1]), 1 - lam[:, :-1]], 1), 1)
    return lam * surv


def geometric_prior(hazard: Tensor, N: int, cap: Tensor) -> Tensor:
    lam = hazard[:, None].expand(-1, N).clamp(1e-3, 1 - 1e-3)
    return ponder_distribution(lam, cap)


def halt_kl(p: Tensor, prior: Tensor) -> Tensor:
    return (p * (torch.log(p.clamp_min(1e-8)) - torch.log(prior.clamp_min(1e-8)))).sum(-1)

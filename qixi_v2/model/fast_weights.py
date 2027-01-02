"""Per-agent delta-rule fast weights and plasticity triggers (§7.1)."""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ..ops.norms import RMSNorm, apply_linear, fp32_shield, lin


class DeltaFastWeights(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.c = cfg.fast_weights
        dz, d = cfg.model.d_latent, cfg.model.d_model
        self.key_proj, self.key_norm = lin(2 * dz, dz), RMSNorm(dz)
        self.out = lin(dz, 2, True)
        nn.init.zeros_(self.out.bias)
        self.out.bias.requires_grad_(False)   # frozen at 0
        self.ctx = lin(dz, d)
        self._act_emb: list = []               # shared predictor embedding, not re-registered
        self.register_buffer("resets", torch.zeros((), dtype=torch.long))
        self.reorthonormalize()

    def bind_actions(self, emb: nn.Embedding) -> None:
        self._act_emb = [emb]

    @torch.no_grad()
    def reorthonormalize(self) -> None:
        w = self.out.weight
        if w.is_meta:
            return
        q, _ = torch.linalg.qr(w.float().cpu().t() if w.dtype == torch.float16 else w.t())
        w.copy_(q.t().to(w))

    def key(self, z: Tensor, a: Tensor) -> Tensor:
        e = self._act_emb[0].weight[a] if self._act_emb else \
            F.one_hot(a, self.key_proj.out_features).to(z.dtype)
        u = F.relu(self.key_norm(apply_linear(self.key_proj, torch.cat([z.to(e.dtype), e], -1)))).float()
        return u / (u.norm(dim=-1, keepdim=True) + 1e-6)

    def read(self, W_f: Tensor, key: Tensor) -> Tensor:
        with fp32_shield(W_f):
            if key.dim() == 2:
                return torch.bmm(W_f.float(), key.float()[..., None])[..., 0]
            return torch.bmm(key.float(), W_f.float().transpose(1, 2))

    def outcome(self, r: Tensor) -> Tensor:
        with fp32_shield(r):
            return F.linear(r.float(), self.out.weight.float(), self.out.bias.float())

    def extend_target(self, y: Tensor, o_err: Tensor) -> Tensor:
        """Minimum-norm correction so that out(y') == o_err."""
        with fp32_shield(y):
            Wo = self.out.weight.float()
            diff = o_err.float() - self.outcome(y)
            return y.float() + diff @ torch.linalg.pinv(Wo.detach()).t()

    def context(self, r_all: Tensor) -> Tensor:
        return apply_linear(self.ctx, r_all.mean(1))

    def update(self, W_f, key, target, lr, gate):
        with fp32_shield(W_f):
            W_f, key, target = W_f.float(), key.float(), target.float()
            eps = target - self.read(W_f, key)
            eps = eps * (self.c.resid_clip / eps.norm(dim=-1, keepdim=True).clamp_min(1e-8)).clamp(max=1.0)
            step = (lr.float() * gate.float())[:, None, None]
            new = (1 - self.c.decay) * W_f + step * eps[:, :, None] * key[:, None, :]
            fro = new.flatten(1).norm(dim=1).clamp_min(1e-8)
            new = new * (self.c.norm_clip / fro).clamp(max=1.0)[:, None, None]
            ok = torch.isfinite(new).flatten(1).all(1)
            self.resets += (~ok).sum()
            return torch.where(ok[:, None, None], new, torch.zeros_like(new))

    def trigger(self, surprise_z, n_obs, blocked, r_err, harm_event, p_prev):
        c = self.c
        return (((surprise_z > c.trigger_z) & (n_obs >= c.warmup)) | blocked
                | (r_err.abs() > c.reward_err) | (harm_event & (p_prev < c.harm_p)))

    def window(self, left: Tensor, trig: Tensor, force: Tensor) -> tuple[Tensor, Tensor]:
        """Returns (gate, remaining after this step)."""
        left = torch.where(trig, torch.full_like(left, self.c.window), left)
        gate = (left > 0) | force
        return gate, (left - 1).clamp_min(0)

    def push_block(self, hist: Tensor, a: Tensor, blocked_air: Tensor, A: int):
        cur = F.one_hot(a, A).bool() & blocked_air[:, None]
        hist = torch.cat([hist[:, 1:], cur[:, None]], 1)
        return hist, (hist.sum(1) >= self.c.block_count).any(1)

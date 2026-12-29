"""Blockwise 8-bit AdamW and parameter groups (§8.6)."""
from __future__ import annotations

import math

import torch
from torch.optim import AdamW

BLOCK = 2048
# Signed logarithmic codebook: dynamic range ~1e-4 of the block absmax.
_M = torch.cat([torch.zeros(1), torch.logspace(-4, 0, 127)])
_M_CODE = torch.cat([-_M[1:].flip(0), _M, torch.ones(1)])        # 256 entries
_V_CODE = torch.cat([torch.zeros(1), torch.logspace(-8, 0, 255)])


class _Codebook:
    def __init__(self, code, lo_ratio, signed):
        self.code, self.lo, self.signed = code, lo_ratio, signed
        self.levels = 127 if signed else 255
        self.cache = {}

    def table(self, dev):
        k = str(dev)
        if k not in self.cache:
            self.cache[k] = self.code.to(dev)
        return self.cache[k]

    def quant(self, x, block=BLOCK):
        n = x.numel()
        x = x.reshape(-1).float()
        pad = (-n) % block
        xb = torch.nn.functional.pad(x, (0, pad)).view(-1, block) if pad else x.view(-1, block)
        amax = xb.abs().amax(1).clamp_min(1e-30)
        r = (xb.abs() / amax[:, None]).clamp_min(1e-38)
        lmin = math.log10(self.lo)
        pos = (r.log10() - lmin) / (-lmin) * (self.levels - 1)
        lvl = torch.where(pos < -0.5, torch.zeros_like(pos), pos.round().clamp(0, self.levels - 1) + 1).to(torch.int16)
        if self.signed:
            lvl = 127 + torch.where(xb < 0, -lvl, lvl)
        return lvl.to(torch.uint8).view(-1)[:n].clone() if pad else lvl.to(torch.uint8).view(-1), amax

    def dequant(self, q, amax, block=BLOCK):
        v = self.table(q.device)[q.long()]
        n = v.numel()
        if n % block:
            v = v * amax.repeat_interleave(block)[:n]
        else:
            v = (v.view(-1, block) * amax[:, None]).view(-1)
        return v


M_BOOK, V_BOOK = _Codebook(_M_CODE, 1e-4, True), _Codebook(_V_CODE, 1e-8, False)


@torch.no_grad()
def adam8_update(master, grad, mq, mmax, vq, vmax, step, lr, betas=(0.9, 0.95), wd=0.05, eps=1e-8,
                 chunk=BLOCK * 512):
    """In-place update of flat master weights. 'step' is 1-based. Memory bounded by chunk."""
    b1, b2 = betas
    m = master.view(-1)
    g = grad.view(-1)
    bc1, bc2 = 1 - b1 ** step, 1 - b2 ** step
    for i in range(0, m.numel(), chunk):
        j = min(i + chunk, m.numel())
        bs = slice(i // BLOCK, (j - 1) // BLOCK + 1)
        gc = g[i:j].to(m.device, torch.float32)
        mo = M_BOOK.dequant(mq[i:j].to(m.device), mmax[bs].to(m.device)).lerp_(gc, 1 - b1)
        vo = V_BOOK.dequant(vq[i:j].to(m.device), vmax[bs].to(m.device)).mul_(b2).addcmul_(gc, gc, value=1 - b2)
        w = m[i:j]
        if wd:
            w.mul_(1 - lr * wd)
        w.addcdiv_(mo / bc1, (vo / bc2).sqrt_().add_(eps), value=-lr)
        mq[i:j], mmax[bs] = (t.to(mq.device) for t in M_BOOK.quant(mo))
        vq[i:j], vmax[bs] = (t.to(vq.device) for t in V_BOOK.quant(vo))


def empty_moments(n, device="cpu"):
    nb = math.ceil(n / BLOCK)
    return (torch.full((n,), 127, dtype=torch.uint8, device=device), torch.ones(nb, device=device),
            torch.zeros(n, dtype=torch.uint8, device=device), torch.ones(nb, device=device))


class Adam8bit(torch.optim.Optimizer):
    def __init__(self, params, lr=6e-4, betas=(0.9, 0.95), weight_decay=0.05, eps=1e-8):
        super().__init__(params, dict(lr=lr, betas=tuple(betas), weight_decay=weight_decay, eps=eps))

    @torch.no_grad()
    def step(self, closure=None):
        for grp in self.param_groups:
            for p in grp["params"]:
                if p.grad is None:
                    continue
                s = self.state[p]
                if not s:
                    s["step"] = 0
                    s["mom"] = list(empty_moments(p.numel(), p.device))
                s["step"] += 1
                adam8_update(p.data, p.grad, *s["mom"], s["step"], grp["lr"], grp["betas"],
                             grp["weight_decay"], grp["eps"])


def make_core_optimizer(model, cfg):
    from ..model.brain import SHIELD
    c = cfg.train
    decay, no_decay, shield = [], [], []
    for n, p in model.core_parameters():
        if not p.requires_grad:
            continue
        if n.split(".")[0] in SHIELD:
            shield.append(p)
        elif p.dim() >= 2:
            decay.append(p)
        else:
            no_decay.append(p)
    groups = [{"params": decay, "lr": c.lr.core, "weight_decay": c.weight_decay},
              {"params": no_decay, "lr": c.lr.core, "weight_decay": 0.0},
              {"params": shield, "lr": c.lr.shield, "weight_decay": 0.0}]
    for g in groups:
        g["base_lr"] = g["lr"]
    cuda = bool(decay) and decay[0].is_cuda
    return AdamW(groups, betas=tuple(c.betas), fused=cuda or None)


def lr_factor(step, warmup, total, floor=0.1):
    if step < warmup:
        return (step + 1) / warmup
    p = min(1.0, (step - warmup) / max(1, total - warmup))
    return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * p))

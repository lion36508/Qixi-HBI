"""Leaner 8-bit bank AdamW."""
from __future__ import annotations

import math

import torch

from ..ops.bitlinear import quantize_weight
from . import fast_moe
from .optim import BLOCK, M_BOOK, V_BOOK


def _deq(book, q, amax):
    v = book.table(q.device).index_select(0, q.reshape(-1).int())
    return (v.view(-1, BLOCK) * amax.reshape(-1, 1)).view(-1)


def _quant(book, x):
    xb = x.view(-1, BLOCK)
    ax = xb.abs()
    amax = ax.amax(1).clamp_min(1e-30)
    lmin = math.log10(book.lo)
    pos = (ax / amax[:, None]).clamp_min_(1e-38).log10_().sub_(lmin).div_(-lmin).mul_(book.levels - 1)
    # pos < -0.5 -> 0, else round(pos).clamp(0, L-1)+1. round(-0.5) == 0, so shifting is exact.
    lvl = pos.round_().clamp_(-1, book.levels - 1).add_(1)
    if book.signed:
        lvl = torch.where(xb < 0, 127 - lvl, 127 + lvl)
    return lvl.to(torch.uint8).view(-1), amax


@torch.no_grad()
def adam8(m, g, mq, mmax, vq, vmax, c1, c2, lr, betas, wd, eps=1e-8):
    """m, g, mq, vq: [G, n] with n % BLOCK == 0; c1, c2: [G,1,1]."""
    b1, b2 = betas
    G, n = m.shape
    gg = g.reshape(-1)
    mo = _deq(M_BOOK, mq, mmax).lerp_(gg, 1 - b1)
    vo = _deq(V_BOOK, vq, vmax).mul_(b2).addcmul_(gg, gg, value=1 - b2)
    if wd:
        m.mul_(1 - lr * wd)
    num = mo.view(G, -1, 1) / c1
    den = (vo.view(G, -1, 1) / c2).sqrt_().add_(eps)
    m.view(G, -1, 1).addcdiv_(num, den, value=-lr)
    q, a = _quant(M_BOOK, mo)
    mq.copy_(q.view(G, n)); mmax.copy_(a.view(G, -1))
    q, a = _quant(V_BOOK, vo)
    vq.copy_(q.view(G, n)); vmax.copy_(a.view(G, -1))


@torch.no_grad()
def requant(s, l, r=slice(None)):
    b = s.sets[l]
    m = s.stage[l][0][r]
    parts = s.split(m)
    for p, src in zip((b.w1, b.w2), parts[:2]):
        dst = p.data[r]
        for i in range(0, len(m), 4):
            dst[i:i + 4] = quantize_weight(src[i:i + 4].to(p.dtype), s.cfg.quant.eps, p.dtype)
    b.gain.data[r].copy_(parts[2])


@torch.no_grad()
def restore(s):
    if s is None or s.resident is None:
        return
    for l, b in enumerate(s.sets):
        for p, src in zip((b.w1, b.w2, b.gain), s.split(s.stage[l][0])):
            p.data.copy_(src)


def _grads(s, l):
    b = s.sets[l]
    return [getattr(p, "acc32", None) if getattr(p, "acc32", None) is not None else p.grad
            for p in (b.w1, b.w2, b.gain)]


def install(h, trainer):
    s = trainer.store
    orot = s.rotate

    def rotate(d=None):
        o = orot(d)
        for l in range(s.L):
            requant(s, l)
        return o

    omark, ozero = s.mark, s.zero_grad

    def mark(r):
        fast_moe.flush()
        return omark(r)

    def zero_grad():
        for _, p_ in fast_moe.PENDING:
            p_.pend = []
        fast_moe.PENDING.clear(); fast_moe._held[0] = 0
        return ozero()

    h._set(s, "mark", mark)
    h._set(s, "zero_grad", zero_grad)

    def grad_sq():
        fast_moe.flush()
        tot = torch.zeros((), device=s.device)
        for l in range(s.L):
            for g in _grads(s, l):
                if g is not None:
                    tot = tot + torch.linalg.vector_norm(g, dtype=torch.float32) ** 2
        return tot

    @torch.no_grad()
    def step(lr, unscale=1.0):
        fast_moe.flush()
        tc = s.cfg.train
        b1, b2 = tc.betas
        N = s.nb
        cut = N - N % BLOCK
        for l, b in enumerate(s.sets):
            ix = s.touched[l].nonzero().flatten().tolist()
            gr = _grads(s, l)
            if not ix or all(g is None for g in gr):
                continue
            ps = (b.w1, b.w2, b.gain)
            gr = [(gi if gi is not None else torch.zeros(p.shape, device=p.device)).flatten(1) for gi, p in zip(gr, ps)]
            st = s.stage[l]
            loc = (s.resident[l] - s.lo)[ix]
            s.steps[l, loc] += 1
            stp = s.steps[l, loc].double()
            c1 = (1 - b1 ** stp).float().to(s.device)[:, None, None]
            c2 = (1 - b2 ** stp).float().to(s.device)[:, None, None]
            k = 0
            while k < len(ix):
                a, c = ix[k], 1
                while k + c < len(ix) and ix[k + c] == a + c and c < 2:
                    c += 1
                r = slice(a, a + c)
                g = torch.cat([gi[r].float() for gi in gr], 1).mul_(unscale)
                cc1, cc2 = c1[k:k + c], c2[k:k + c]
                for u in range(0, cut, BLOCK * 2048):
                    v = min(u + BLOCK * 2048, cut)
                    bs = slice(u // BLOCK, v // BLOCK)
                    adam8(st[0][r, u:v], g[:, u:v], st[1][r, u:v], st[2][r, bs], st[3][r, u:v], st[4][r, bs],
                          cc1, cc2, lr, tc.betas, tc.weight_decay)
                if cut < N:
                    pad = lambda t_, f_=0: F_pad(t_[r, cut:], f_)
                    tm, tg, tmq, tvq = pad(st[0]), F_pad(g[:, cut:]), pad(st[1], 127), pad(st[3])
                    bs = slice(cut // BLOCK, cut // BLOCK + 1)
                    adam8(tm, tg, tmq, st[2][r, bs], tvq, st[4][r, bs], cc1, cc2, lr, tc.betas, tc.weight_decay)
                    st[0][r, cut:] = tm[:, :N - cut]
                    st[1][r, cut:] = tmq[:, :N - cut]
                    st[3][r, cut:] = tvq[:, :N - cut]
                requant(s, l, r)
                k += c
        s.zero_grad()

    h._set(s, "rotate", rotate)
    h._set(s, "grad_sq", grad_sq)
    h._set(s, "step", step)
    if s.resident is not None:
        for l in range(s.L):
            requant(s, l)


def F_pad(t, fill=0):
    return torch.nn.functional.pad(t, (0, BLOCK - t.shape[1]), value=fill)

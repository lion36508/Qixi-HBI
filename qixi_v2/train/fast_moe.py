"""Batched MoE dispatch for the accelerated trainer."""
from __future__ import annotations

import numpy as np
import torch

from .fast_ops import F32, K, accum, dummy, no_ac, should_keep


class Group:
    __slots__ = ("sel", "n", "cap", "src", "off")


class Plan:
    __slots__ = ("groups", "src", "inv", "B", "k", "touched", "pend")


def _tiers(cnt, budget=2.2):
    """Split per-bank counts into (bank_ids, start, cap) passes with bounded padding."""
    live = np.nonzero(cnt)[0]
    if len(live) == 0:
        return []
    lo, hi = int(live[0]), int(live[-1]) + 1
    span = np.arange(lo, hi)
    c = cnt[lo:hi]
    tot, mx = int(c.sum()), int(c.max())
    if mx * len(span) <= budget * tot + len(span):
        return [(span, 0, mx)]
    # Main pass over the span with a capped capacity; overflow goes to later passes.
    best, cap = None, mx
    for C in np.unique(c[c > 0]):
        C = int(C)
        hot = c > C
        cost = C * len(span) + (mx - C) * int(hot.sum()) * 1.5
        if best is None or cost < best:
            best, cap = cost, C
    out = [(span, 0, cap)]
    rest = np.nonzero(cnt > cap)[0]
    start = cap
    while len(rest):
        r = cnt[rest] - start
        m = int(r.max())
        if m * len(rest) <= budget * r.sum() + len(rest) or len(rest) <= 2:
            out.append((rest, start, m))
            break
        best, C2 = None, m
        for C in np.unique(r):
            C = int(C)
            hot = r > C
            cost = C * len(rest) + (m - C) * int(hot.sum()) * 1.5
            if best is None or cost < best:
                best, C2 = cost, C
        out.append((rest, start, C2))
        start += C2
        rest = np.nonzero(cnt > start)[0]
    return out


def make_plan(slots: np.ndarray, R: int, dev):
    """slots [B,k] local bank indices."""
    B, k = slots.shape
    flat = slots.reshape(-1)
    order = np.argsort(flat, kind="stable")
    cnt = np.bincount(flat, minlength=R)
    bounds = np.concatenate([[0], np.cumsum(cnt)])
    srcs, inv = [], np.zeros(B * k, np.int64)
    groups, off = [], 0
    for ids, start, cap in _tiers(cnt):
        g = Group()
        ids = np.asarray(ids)
        g.n, g.cap, g.off = len(ids), cap, off
        g.sel = slice(int(ids[0]), int(ids[-1]) + 1) if ids[-1] - ids[0] + 1 == len(ids) else ids
        col = np.arange(cap)[None] + start
        live = col < cnt[ids][:, None]
        pos = np.where(live, bounds[ids][:, None] + col, 0)
        a = order[pos]
        srcs.append(np.where(live, a // k, B).reshape(-1))
        inv[a[live]] = (off + np.arange(len(ids) * cap).reshape(len(ids), cap))[live]
        off += len(ids) * cap
        groups.append(g)
    p = Plan()
    extra = [g.sel for g in groups if not isinstance(g.sel, slice)]
    blob = np.concatenate(srcs + [inv] + extra)
    t = torch.from_numpy(blob).to(dev)
    p.src, p.inv = t[:off], t[off:off + B * k]
    o = off + B * k
    for g in groups:
        g.src = t[g.off:g.off + g.n * g.cap]
        if not isinstance(g.sel, slice):
            g.sel = t[o:o + g.n]; o += g.n
    p.groups, p.B, p.k, p.touched, p.pend = groups, B, k, np.nonzero(cnt)[0], []
    return p


def _take(w, sel):
    return w[sel] if isinstance(sel, slice) else w.index_select(0, sel)


def _acc(p):
    a = getattr(p, "acc32", None)
    if a is None:
        a = p.acc32 = torch.zeros(p.shape, dtype=F32, device=p.device)
    return a


def _add(a, sel, g):
    if isinstance(sel, slice):
        a[sel].add_(g)
    else:
        a.index_add_(0, sel, g.float())


def _wgrad(a, sel, g, x):
    """a[sel] += g^T x."""
    if g.dtype == F32 and isinstance(sel, slice):
        v = a[sel]
        v.baddbmm_(g.transpose(1, 2), x)
    else:
        _add(a, sel, torch.bmm(g.transpose(1, 2), x))


def _fwd_group(bs, g, xq_all, dt):
    K_ = xq_all.shape[1]
    d = xq_all.shape[2]
    xg = xq_all.index_select(0, g.src).view(g.n, g.cap * K_, d)
    w1, w2 = _take(bs.w1.data, g.sel), _take(bs.w2.data, g.sel)
    gain = _take(bs.gain.data, g.sel).float()[:, None]
    h = torch.bmm(xg, w1.transpose(1, 2))
    hq = K["act_q"](h, gain, bs.q.eps, dt)
    return xg, h, hq, w1, w2, gain, torch.bmm(hq, w2.transpose(1, 2))


PENDING = []          # (bank set, plan) with deferred weight gradients
DEFER = [8, 6e8]      # max calls per plan, max buffered bytes
_held = [0]


def flush(bs=None, p=None):
    keep = []
    for b_, p_ in PENDING:
        if p is not None and p_ is not p:
            keep.append((b_, p_)); continue
        a1, a2 = _acc(b_.w1), _acc(b_.w2)
        for i, g in enumerate(p_.groups):
            xg, gh, hq, gy = (torch.cat(v, 1) if len(v) > 1 else v[0] for v in zip(*[e[i] for e in p_.pend]))
            _wgrad(a1, g.sel, gh, xg)
            _wgrad(a2, g.sel, gy, hq)
        p_.pend = []
    PENDING[:] = keep
    if not keep:
        _held[0] = 0


def _prep(x, dt, eps, gain):
    xq = K["q"](x, eps, dt) if gain is None else K["rms_q"](x, gain.data, eps, dt)
    return torch.cat([xq, xq.new_zeros(1, *xq.shape[1:])])


def _combine(ys, p, gates, Kd, d):
    y = ys[0].view(-1, Kd, d) if len(ys) == 1 else torch.cat([v.view(-1, Kd, d) for v in ys])
    y = y.index_select(0, p.inv).view(p.B, p.k, Kd, d)
    return (y.float() * gates[:, :, None, None]).sum(1), y


class _Routed(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, gates, _d, bs, p, dt, gain):
        with no_ac(x):
            Kd, d = x.shape[1:]
            xq = _prep(x, dt, bs.q.eps, gain)
            keep = should_keep(x)
            saved, ys = [], []
            for g in p.groups:
                _, h, hq, _, _, _, y = _fwd_group(bs, g, xq, dt)
                ys.append(y)
                if keep:
                    saved += [h, hq]
            gates = gates.float()
            out, y = _combine(ys, p, gates, Kd, d)
            ctx.bs, ctx.p, ctx.dt, ctx.keep, ctx.xdt, ctx.gain = bs, p, dt, keep, x.dtype, gain
            ctx.save_for_backward(xq, gates, y, x if gain is not None else xq, *saved)
            return out.to(x.dtype)

    @staticmethod
    def backward(ctx, go):
        xq, gates, y, x, *saved = ctx.saved_tensors
        bs, p, dt = ctx.bs, ctx.p, ctx.dt
        Kd, d = xq.shape[1:]
        go = go.float()
        gg = torch.einsum("bkd,bnkd->bn", go, y.float()) if ctx.needs_input_grad[1] else None
        gy = (go[:, None] * gates[:, :, None, None]).to(dt).view(-1, Kd, d)
        tot = p.src.shape[0]
        buf = gy.new_zeros(tot, Kd, d).index_copy_(0, p.inv, gy)
        gx_all = torch.zeros(p.B + 1, Kd, d, device=go.device)
        ag = _acc(bs.gain)
        entry = []
        for i, g in enumerate(p.groups):
            gy_g = buf[g.off:g.off + g.n * g.cap].view(g.n, g.cap * Kd, d)
            xg = xq.index_select(0, g.src).view(g.n, g.cap * Kd, d)
            w1, w2 = _take(bs.w1.data, g.sel), _take(bs.w2.data, g.sel)
            gain = _take(bs.gain.data, g.sel).float()[:, None]
            if ctx.keep:
                h, hq = saved[2 * i], saved[2 * i + 1]
            else:
                h = torch.bmm(xg, w1.transpose(1, 2))
                hq = K["act_q"](h, gain, bs.q.eps, dt)
            gh, ggn = K["act_q_bwd"](torch.bmm(gy_g, w2), h, gain, (1,))
            _add(ag, g.sel, ggn)
            gh = gh.to(dt)
            if gx_all is not None:
                gx_all.index_add_(0, g.src, torch.bmm(gh, w1).view(-1, Kd, d).float())
            entry.append((xg, gh, hq, gy_g))
            _held[0] += 2 * (xg.numel() + hq.numel()) * xg.element_size()
        if not p.pend:
            PENDING.append((bs, p))
        p.pend.append(entry)
        if len(p.pend) >= DEFER[0]:
            flush(bs, p)
        if _held[0] > DEFER[1]:
            flush()
        gx = None
        if gx_all is not None:
            gx = gx_all[:p.B]
            if ctx.gain is not None:
                gx, ggn = K["rms_q_bwd"](gx.to(ctx.xdt), x, ctx.gain.data)
                accum(ctx.gain, ggn)
            gx = gx.to(ctx.xdt)
        return gx, gg, None, None, None, None, None


def routed(x, gates, bs, p, gain=None):
    """Routed banks; with 'gain' the input RMSNorm is fused in."""
    dt = bs.w1.dtype
    if not torch.is_grad_enabled():
        with no_ac(x):
            xq = _prep(x, dt, bs.q.eps, gain)
            ys = [_fwd_group(bs, g, xq, dt)[-1] for g in p.groups]
            return _combine(ys, p, gates.float(), x.shape[1], x.shape[2])[0].to(x.dtype)
    return _Routed.apply(x, gates, dummy(x.device), bs, p, dt, gain)

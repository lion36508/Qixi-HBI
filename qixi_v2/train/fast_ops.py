"""Fused training kernels for the accelerated trainer (same math as the stock ops).

Each hot chain (RMSNorm -> int8 activation -> ternary matmul -> ...) runs inside one
autograd.Function with a hand-written backward. Weight gradients are accumulated in
place, which removes most of the small kernels and autograd nodes of the eager path.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from ..ops.bitlinear import quantize_weight

F32 = torch.float32


class State:
    """Per-process state of the accelerated path."""
    dt = F32                 # compute dtype for this forward
    cache: dict = {}
    dummy = None
    keep_limit = 0.0         # bytes; above this, fused ops recompute instead of saving
    force_recompute = False
    used: dict = {}


S = State()


def no_ac(x):
    return torch.autocast(x.device.type, enabled=False)


def compute_dtype(x):
    dev = x.device.type
    if torch.is_autocast_enabled(dev):
        return torch.get_autocast_dtype(dev)
    return F32


def dummy(dev):
    d = S.dummy
    if d is None or d.device != dev:
        d = S.dummy = torch.zeros((), device=dev, requires_grad=True)
    return d


def should_keep(x):
    if S.force_recompute:
        return False
    if S.keep_limit and x.is_cuda:
        return torch.cuda.memory_allocated(x.device) < S.keep_limit
    return True


def accum(p, g):
    if not p.requires_grad:
        return
    if p.grad is None:
        p.grad = g.to(p.dtype, copy=True)
    else:
        p.grad.add_(g)


def wq(lin, dt):
    """Cached ternary weight of a BitLinear."""
    w = lin.weight
    k = (id(w), dt, "q")
    c = S.cache.get(k)
    if c is None:
        with torch.no_grad():
            c = S.cache[k] = quantize_weight(w, lin.eps, dt) if lin.ternary else w.detach().to(dt)
    return c


def wc(w, dt):
    """Cached cast copy of a plain weight."""
    if w.dtype == dt:
        return w.data
    k = (id(w), dt, "c")
    c = S.cache.get(k)
    if c is None:
        c = S.cache[k] = w.detach().to(dt)
    return c


# ---------------------------------------------------------------- elementwise chains
def _q(x, eps):
    s = torch.linalg.vector_norm(x, float("inf"), -1, keepdim=True).clamp_min_(eps).reciprocal_().mul_(127.0)
    return (x * s).round_().div_(s)


def _rms(x, eps=1e-6):
    r = torch.rsqrt((x * x).mean(-1, keepdim=True).add_(eps))
    return x * r, r


def _rms_bwd(g, n, r):
    return (g - n * (g * n).mean(-1, keepdim=True)).mul_(r)


def k_q(x, eps, dt):
    return _q(x.float(), eps).to(dt)


def k_rms_q(x, gain, eps, dt):
    """RMSNorm(x) -> x.dtype -> int8 -> dt."""
    n, _ = _rms(x.float())
    y = n.mul_(gain)
    if x.dtype != F32:
        y = y.to(x.dtype).float()
    return _q(y, eps).to(dt)


def k_rms_q_bwd(g, x, gain):
    n, r = _rms(x.float())
    g = g.float()
    return _rms_bwd(g * gain, n, r), (g * n).reshape(-1, g.shape[-1]).sum(0)


def k_act_q(h, gain, eps, dt):
    """ReLU^2 -> RMSNorm -> int8. gain broadcasts against h."""
    a = F.relu(h)
    a = a * a
    n, _ = _rms(a.float())
    y = n.mul_(gain)
    if h.dtype != F32:
        y = y.to(h.dtype).float()
    return _q(y, eps).to(dt)


def k_act_q_bwd(g, h, gain, dims):
    p = F.relu(h)
    a = (p * p).float()
    n, r = _rms(a)
    g = g.float()
    return _rms_bwd(g * gain, n, r).mul_(p).mul_(2), (g * n).sum(dims)


def k_rms(x, gain):
    n, _ = _rms(x.float())
    return n.mul_(gain).to(x.dtype)


def k_rms_bwd(g, x, gain):
    n, r = _rms(x.float())
    g = g.float()
    return _rms_bwd(g * gain, n, r).to(x.dtype), (g * n).reshape(-1, g.shape[-1]).sum(0)


K = {"q": k_q, "rms_q": k_rms_q, "rms_q_bwd": k_rms_q_bwd, "act_q": k_act_q, "act_q_bwd": k_act_q_bwd,
     "rms": k_rms, "rms_bwd": k_rms_bwd}
EAGER = dict(K)


def _mm_wgrad(g, x):
    return g.reshape(-1, g.shape[-1]).t() @ x.reshape(-1, x.shape[-1])


# ---------------------------------------------------------------- single BitLinear
class _Bit(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, _d, lin, dt):
        with no_ac(x):
            xq = K["q"](x, lin.eps, dt)
            w = wq(lin, dt)
            ctx.save_for_backward(xq, w)
            ctx.lin, ctx.xdt = lin, x.dtype
            return F.linear(xq, w)

    @staticmethod
    def backward(ctx, g):
        xq, w = ctx.saved_tensors
        g = g.to(w.dtype)
        if ctx.lin.weight.requires_grad:
            accum(ctx.lin.weight, _mm_wgrad(g, xq))
        gx = (g @ w).to(ctx.xdt) if ctx.needs_input_grad[0] else None
        return gx, None, None, None


def bit(lin, x):
    dt = compute_dtype(x)
    if not torch.is_grad_enabled():
        with no_ac(x):
            return F.linear(K["q"](x, lin.eps, dt), wq(lin, dt))
    return _Bit.apply(x, dummy(x.device), lin, dt)


# ---------------------------------------------------------------- BitResidualBlock
def _blk_fwd(b, x, dt):
    eps = b.fc1.eps
    xq = K["rms_q"](x, b.norm1.weight.data, eps, dt)
    h = F.linear(xq, wq(b.fc1, dt))
    hq = K["act_q"](h, b.norm2.weight.data, eps, dt)
    return xq, h, hq, F.linear(hq, wq(b.fc2, dt))


class _Block(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, _d, b, dt, residual):
        with no_ac(x):
            xq, h, hq, y = _blk_fwd(b, x, dt)
            ctx.b, ctx.dt, ctx.res, ctx.keep = b, dt, residual, should_keep(x)
            ctx.save_for_backward(*((x, xq, h, hq) if ctx.keep else (x,)))
            if b.scale != 1.0:
                y = y * b.scale
            return x + y.to(x.dtype) if residual else y

    @staticmethod
    def backward(ctx, g):
        b, dt = ctx.b, ctx.dt
        eps = b.fc1.eps
        if ctx.keep:
            x, xq, h, hq = ctx.saved_tensors
        else:
            (x,) = ctx.saved_tensors
            xq = K["rms_q"](x, b.norm1.weight.data, eps, dt)
            h = F.linear(xq, wq(b.fc1, dt))
            hq = K["act_q"](h, b.norm2.weight.data, eps, dt)
        w1, w2 = wq(b.fc1, dt), wq(b.fc2, dt)
        gy = (g if b.scale == 1.0 else g * b.scale).to(dt)
        accum(b.fc2.weight, _mm_wgrad(gy, hq))
        gh, gg2 = K["act_q_bwd"](gy @ w2, h, b.norm2.weight.data, tuple(range(h.dim() - 1)))
        accum(b.norm2.weight, gg2)
        gh = gh.to(dt)
        accum(b.fc1.weight, _mm_wgrad(gh, xq))
        gx, gg1 = K["rms_q_bwd"](gh @ w1, x, b.norm1.weight.data)
        accum(b.norm1.weight, gg1)
        if not ctx.needs_input_grad[0]:
            return None, None, None, None, None
        gx = gx.to(x.dtype)
        return (gx + g if ctx.res else gx), None, None, None, None


def block(b, x, residual=True):
    dt = compute_dtype(x)
    if not torch.is_grad_enabled():
        with no_ac(x):
            y = _blk_fwd(b, x, dt)[3]
            if b.scale != 1.0:
                y = y * b.scale
            return x + y.to(x.dtype) if residual else y
    return _Block.apply(x, dummy(x.device), b, dt, residual)


# ---------------------------------------------------------------- fused multi-output Linear
def cat_w(key, ws, dt):
    k = (key, dt, "cat")
    c = S.cache.get(k)
    if c is None:
        c = S.cache[k] = torch.cat([w.detach() for w in ws]).to(dt)
    return c


class _Multi(torch.autograd.Function):
    """y = x @ cat(ws).T (+ bias)."""

    @staticmethod
    def forward(ctx, x, _d, ws, bs, key, dt):
        with no_ac(x):
            w = cat_w(key, ws, dt)
            xc = x.to(dt)
            ctx.save_for_backward(xc, w)
            ctx.ws, ctx.bs, ctx.xdt = ws, bs, x.dtype
            return F.linear(xc, w, None if bs is None else cat_w(key + ("b",), bs, dt))

    @staticmethod
    def backward(ctx, g):
        xc, w = ctx.saved_tensors
        g = g.to(w.dtype)
        gw = _mm_wgrad(g, xc)
        o = 0
        for p in ctx.ws:
            accum(p, gw[o:o + len(p)]); o += len(p)
        if ctx.bs is not None:
            gb = g.reshape(-1, g.shape[-1]).sum(0, dtype=F32)
            o = 0
            for p in ctx.bs:
                accum(p, gb[o:o + len(p)]); o += len(p)
        gx = (g @ w).to(ctx.xdt) if ctx.needs_input_grad[0] else None
        return gx, None, None, None, None, None


def multi(layers, x, dt=None):
    dt = dt or compute_dtype(x)
    ws = [l.weight for l in layers]
    bs = [l.bias for l in layers] if layers[0].bias is not None else None
    key = (id(ws[0]), len(ws))
    if not torch.is_grad_enabled():
        with no_ac(x):
            return F.linear(x.to(dt), cat_w(key, ws, dt), None if bs is None else cat_w(key + ("b",), bs, dt))
    return _Multi.apply(x, dummy(x.device), ws, bs, key, dt)


class _RMS(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, _d, gain):
        ctx.save_for_backward(x)
        ctx.gain = gain
        return K["rms"](x, gain.data)

    @staticmethod
    def backward(ctx, g):
        (x,) = ctx.saved_tensors
        gx, gg = K["rms_bwd"](g, x, ctx.gain.data)
        accum(ctx.gain, gg)
        return (gx if ctx.needs_input_grad[0] else None), None, None


def rms(norm, x):
    if not torch.is_grad_enabled():
        return K["rms"](x, norm.weight.data)
    return _RMS.apply(x, dummy(x.device), norm.weight)

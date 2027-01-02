"""Cortical MoE thought block with per-sample sticky routing (§8.2)."""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from ..ops.bitlinear import BitResidualBlock, bit_matmul, relu2
from ..ops.grouped_gemm import grouped_execute
from ..ops.norms import RMSNorm, apply_linear, fp32_shield, lin, rms_norm
from ..ops.packing import pack_weight


def balance_losses(logits: Tensor, k: int) -> tuple[Tensor, Tensor, Tensor]:
    """Returns (L_bal, L_z, unrestricted demand [E])."""
    o = logits.float()
    B, E = o.shape
    p = o.softmax(-1)
    f = F.one_hot(o.topk(k, -1).indices, E).float().sum((0, 1)) / (B * k)
    return E * (f * p.mean(0)).sum(), o.logsumexp(-1).pow(2).mean(), f


def restrict(o: Tensor, eligible: Tensor | None) -> Tensor:
    return o if eligible is None else o.masked_fill(~eligible, float("-inf"))


class Router(nn.Module):
    def __init__(self, d, E, k):
        super().__init__()
        self.proj, self.k = lin(d, E, True), k

    def logits(self, x):
        with fp32_shield(x):
            return apply_linear(self.proj, x.float().mean(1)).float()


def init_bank_weights(n, d, h, gen=None):
    """[n,h,d], [n,d,h], [n,h]."""
    w1 = (torch.rand(n, h, d, generator=gen) * 2 - 1) / math.sqrt(d)
    w2 = (torch.rand(n, d, h, generator=gen) * 2 - 1) / math.sqrt(h)
    return w1, w2, torch.ones(n, h)


class BankSet(nn.Module):
    """Holds the banks currently on device for one layer."""

    def __init__(self, E, d, h, quant, allocate=True):
        super().__init__()
        self.E, self.d, self.h, self.q = E, d, h, quant
        self.mode = "dense"
        self.kernel = None
        self.executed: list[Tensor] | None = None   # test hook
        self.slot = None
        self.eligible_mask = None
        if allocate:
            w1, w2, g = init_bank_weights(E, d, h) if torch.empty(0).device.type != "meta" else \
                (torch.empty(E, h, d), torch.empty(E, d, h), torch.empty(E, h))
            self.w1, self.w2, self.gain = nn.Parameter(w1), nn.Parameter(w2), nn.Parameter(g)
        else:
            self.mode = "offloaded"
            self.w1 = self.w2 = self.gain = None

    def set_resident(self, ids: Tensor, w1, w2, gain):
        dev = w1.device
        self.mode = "offloaded"
        self.w1, self.w2, self.gain = (nn.Parameter(t) for t in (w1, w2, gain))
        self.resident = ids.to(dev)
        self.slot = torch.zeros(self.E, dtype=torch.long, device=dev)
        self.slot[self.resident] = torch.arange(len(ids), device=dev)
        self.eligible_mask = torch.zeros(self.E, dtype=torch.bool, device=dev)
        self.eligible_mask[self.resident] = True

    def release(self):
        if self.mode == "offloaded":
            self.w1 = self.w2 = self.gain = None
            self.slot = self.eligible_mask = None

    @torch.no_grad()
    def to_packed(self):
        out = {"p1": [], "s1": [], "p2": [], "s2": []}
        for w, i in ((self.w1, "1"), (self.w2, "2")):
            for e in range(len(w)):
                p, s = pack_weight(w[e], self.q.eps)
                out["p" + i].append(p.cpu()); out["s" + i].append(s.cpu())
        res = {k: torch.stack(v) for k, v in out.items()}
        res["gain"] = self.gain.detach().cpu().half()
        return res

    def set_packed(self, blob: dict, kernel, device="cpu"):
        for n in ("w1", "w2", "gain"):
            self.__dict__.pop(n, None)
            self._parameters.pop(n, None)
            self._buffers.pop(n, None)
        self.mode, self.kernel, self.slot, self.eligible_mask = "packed", kernel, None, None
        for k in ("p1", "s1", "p2", "s2", "gain"):
            self.register_buffer(k, blob[k].to(device), persistent=False)

    def _mm(self, x, w):
        return bit_matmul(x, w, self.q.eps) if self.q.ternary else torch.bmm(x.to(w.dtype), w.transpose(1, 2))

    def forward(self, ids: Tensor, x: Tensor) -> Tensor:
        if self.executed is not None:
            self.executed.append(ids.detach().cpu())
        if self.mode == "packed":
            hdn = rms_norm(relu2(self.kernel(x, self.p1, self.s1, ids)), self.gain[ids][:, None].to(x.dtype))
            return self.kernel(hdn, self.p2, self.s2, ids)
        if self.w1 is None:
            raise RuntimeError("no banks resident; call BankStore.rotate first")
        loc = ids if self.slot is None else self.slot[ids]
        if len(loc) == 1:  # avoid a copy in the per-bank path
            i = int(loc)
            hdn = rms_norm(relu2(self._mm(x, self.w1[i:i + 1])), self.gain[i:i + 1, None])
            return self._mm(hdn, self.w2[i:i + 1])
        hdn = rms_norm(relu2(self._mm(x, self.w1[loc])), self.gain[loc][:, None])
        return self._mm(hdn, self.w2[loc])


class SlotAttention(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.h = heads
        self.norm = RMSNorm(d)
        self.q, self.k, self.v, self.o = lin(d, d), lin(d, d), lin(d, d), lin(d, d)

    def forward(self, x):
        B, K, d = x.shape
        y = self.norm(x)
        q, k, v = (apply_linear(f, y).view(B, K, self.h, d // self.h).transpose(1, 2) for f in (self.q, self.k, self.v))
        return self.o(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, K, d))


class CorticalMoELayer(nn.Module):
    def __init__(self, cfg, allocate=True):
        super().__init__()
        c, d = cfg.moe, cfg.model.d_model
        self.c = c
        self.attn = SlotAttention(d, c.heads)
        self.shared = BitResidualBlock(d, c.shared_hidden, 1, cfg.quant)
        self.norm = RMSNorm(d)
        self.router = Router(d, c.n_banks, c.top_k)
        self.banks = BankSet(c.n_banks, d, c.bank_hidden, cfg.quant, allocate)

    def forward(self, x, route):
        x = x + self.attn(x).to(x.dtype)
        o = self.router.logits(x)
        r = restrict(o, self.banks.eligible_mask)
        if route is None:
            route = r.topk(self.c.top_k, -1).indices
        gates = r.gather(1, route).softmax(-1)
        bal, zl, demand = balance_losses(o, self.c.top_k)
        shared = self.shared.delta(x)
        routed = grouped_execute(self.norm(x), route, gates, self.c.n_banks, self.banks, self.c.bmm_chunk)
        return x + shared.to(x.dtype) + routed.to(x.dtype), route, bal, zl, demand


class CorticalMoE(nn.Module):
    def __init__(self, cfg, allocate_banks=True):
        super().__init__()
        d = cfg.model.d_model
        self.film_scale = cfg.moe.film_scale
        self.ckpt = cfg.train.checkpointing
        self.film = lin(cfg.model.d_self, 2 * d, True)
        self.layers = nn.ModuleList(CorticalMoELayer(cfg, allocate_banks) for _ in range(cfg.moe.layers))
        self.norm = RMSNorm(d)
        self.register_buffer("usage", torch.zeros(cfg.moe.layers, cfg.moe.n_banks), persistent=False)

    def forward(self, G, S, route=None):
        sc, sh = apply_linear(self.film, S.float())[:, None].to(G.dtype).chunk(2, -1)
        f = self.film_scale
        x = G * (1 + f * torch.tanh(sc)) + f * torch.tanh(sh)
        routes, bals, zs, dem = [], [], [], []
        for i, layer in enumerate(self.layers):
            r = None if route is None else route[:, i]
            if self.ckpt and torch.is_grad_enabled() and self.training:
                x, r, b, z, dm = checkpoint(layer, x, r, use_reentrant=False)
            else:
                x, r, b, z, dm = layer(x, r)
            routes.append(r); bals.append(b); zs.append(z); dem.append(dm)
            if not torch.is_grad_enabled():
                self.usage[i].index_add_(0, r.reshape(-1), torch.ones(r.numel(), device=self.usage.device))
        return self.norm(x), torch.stack(routes, 1), {
            "bal": torch.stack(bals).mean(), "z": torch.stack(zs).mean(), "demand": torch.stack(dem).detach()}

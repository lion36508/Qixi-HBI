"""Persistent 3D cortical LIF lattice with cross-zone shortcuts (§2.3)."""
from __future__ import annotations

import itertools
import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from src.qixi.thought_core import _shortcut_pairs, _zone_for_voxel

from ..ops.norms import AttnPool, RMSNorm, apply_linear, fp32_shield, lin
from ..ops.spikes import spike

REGION_GRIDS = {2: (1, 1, 2), 4: (1, 2, 2), 8: (2, 2, 2)}


def region_grid(n: int) -> tuple[int, int, int]:
    return REGION_GRIDS[n]


def to_grid(t: Tensor, C: int, grid, n: int) -> Tensor:
    r = region_grid(n)
    b = [g // k for g, k in zip(grid, r)]
    return t.reshape(t.shape[0], *r, C, *b).permute(0, 4, 1, 5, 2, 6, 3, 7).reshape(-1, C, *grid)


def from_grid(v: Tensor, n: int) -> Tensor:
    C, *grid = v.shape[1:]
    r = region_grid(n)
    b = [g // k for g, k in zip(grid, r)]
    v = v.reshape(-1, C, r[0], b[0], r[1], b[1], r[2], b[2]).permute(0, 2, 4, 6, 1, 3, 5, 7)
    return v.reshape(-1, n, C * math.prod(b))


class CorticalLattice3D(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        m, self.c = cfg.model, cfg.lattice
        d, C = m.d_model, m.channels
        self.C, self.grid, self.n = C, tuple(m.grid), m.n_regions
        self.w_in, self.w_out = lin(d, d), lin(d, d)
        self.norm_in, self.norm_out = RMSNorm(d), RMSNorm(d)
        self.region = nn.Parameter(torch.randn(self.n, d) * 0.02)
        self.conv = nn.Parameter(torch.randn(C, C, 7) * (0.5 / math.sqrt(7 * C)))
        taps = [(1, 1, 1)] + [p for p in itertools.product(range(3), repeat=3) if sum(abs(i - 1) for i in p) == 1]
        self.register_buffer("taps", torch.tensor([a * 9 + b * 3 + c for a, b, c in taps]), persistent=False)
        src, dst = _shortcut_pairs(self.grid, self.c.white_matter_fraction)
        self.register_buffer("src", torch.tensor(src, dtype=torch.long), persistent=False)
        self.register_buffer("dst", torch.tensor(dst, dtype=torch.long), persistent=False)
        H, W = self.grid[1], self.grid[2]
        self.register_buffer("zones", torch.tensor([_zone_for_voxel(i, k, self.grid)
                                                    for i in range(self.grid[0]) for _ in range(H) for k in range(W)]),
                             persistent=False)
        self.w_short = nn.Parameter(torch.randn(len(src), C) * 0.5)
        self.theta_beta = nn.Parameter(torch.full((C,), 1.5))
        self.gain = nn.Parameter(torch.ones(C))
        self.pool = AttnPool(d)

    def init_state(self, B, device):
        return tuple(torch.zeros(B, self.C, *self.grid, device=device) for _ in range(3))

    def forward(self, x: Tensor, q_prev: Tensor, st):
        cur = self.norm_in(apply_linear(self.w_in, x + self.region.to(x.dtype)) + q_prev[:, None].to(x.dtype))
        with fp32_shield(x):
            I = to_grid(cur.float(), self.C, self.grid, self.n)
            U, S, Q = (s.float() for s in (st.volt, st.spikes, st.rate))
            beta = (0.5 + 0.49 * torch.sigmoid(self.theta_beta.float()))[None, :, None, None, None]
            g = self.gain.float()[None, :, None, None, None]
            kern = self.conv.new_zeros(self.C, self.C, 27).float().index_copy(2, self.taps, self.conv.float())
            kern = kern.view(self.C, self.C, 3, 3, 3)
            ws = (self.w_short.float().t())[None]
            rates = []
            for _ in range(self.c.micro_steps):
                flat = S.flatten(2)
                msg = torch.zeros_like(flat).index_add(2, self.dst, flat[:, :, self.src] * ws).view_as(S)
                drive = I + g * (F.conv3d(S, kern, padding=1) + msg)
                pre = beta * U + drive
                S = spike(pre, self.c.threshold, self.c.surrogate_slope)
                U = pre - S * self.c.threshold
                rd = self.c.rate_decay
                Q = rd * Q + (1 - rd) * S
                rates.append(S.mean())
            feat = from_grid(Q + 0.1 * torch.tanh(U), self.n)
            rate = torch.stack(rates).mean()
        return x + self.norm_out(apply_linear(self.w_out, feat)).to(x.dtype), (U, S, Q), rate

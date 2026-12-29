"""Fused packed ternary GEMV in Triton for M_tok <= 16."""
from __future__ import annotations

import torch

MAX_TOKENS = 16

try:
    import triton
    import triton.language as tl
    HAVE_TRITON = True
except ImportError:  # pragma: no cover
    HAVE_TRITON = False

if HAVE_TRITON:
    @triton.jit
    def _gemv(X, W, IDS, SX, SW, Y, T, O, I, BLOCK_O: tl.constexpr, BLOCK_B: tl.constexpr):
        row = tl.program_id(0) * BLOCK_O + tl.arange(0, BLOCK_O)
        gt = tl.program_id(1)
        g = gt // T
        bank = tl.load(IDS + g)
        rmask = row < O
        nb = I // 4
        acc = tl.zeros((BLOCK_O,), dtype=tl.int32)
        for b0 in range(0, nb, BLOCK_B):
            cb = b0 + tl.arange(0, BLOCK_B)
            cmask = cb < nb
            packed = tl.load(W + (bank * O + row[:, None].to(tl.int64)) * nb + cb[None, :],
                             mask=rmask[:, None] & cmask[None, :], other=0x55).to(tl.int32)
            for j in tl.static_range(4):
                xv = tl.load(X + gt * I + cb * 4 + j, mask=cmask, other=0).to(tl.int32)
                w = ((packed >> (2 * j)) & 3) - 1
                acc += tl.sum(w * xv[None, :], axis=1)
        y = acc.to(tl.float32) * tl.load(SW + bank) / tl.load(SX + gt)
        tl.store(Y + gt * O + row, y, mask=rmask)


def available() -> bool:
    return HAVE_TRITON and torch.cuda.is_available()


def gemv(xq: torch.Tensor, sx: torch.Tensor, packed: torch.Tensor, sw: torch.Tensor, ids: torch.Tensor):
    G, T, I = xq.shape
    O = packed.shape[1]
    y = torch.empty(G, T, O, device=xq.device, dtype=torch.float32)
    _gemv[(triton.cdiv(O, 32), G * T)](xq.contiguous(), packed, ids.long().contiguous(), sx.contiguous(),
                                       sw, y, T, O, I, BLOCK_O=32, BLOCK_B=32)
    return y

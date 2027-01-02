"""Gather / grouped execution / scatter over selected banks only (§8.2)."""
from __future__ import annotations

from typing import Callable

import torch
from torch import Tensor

# bank_fn(ids [G], x [G,T,d]) -> [G,T,d]
BankFn = Callable[[Tensor, Tensor], Tensor]


def grouped_execute(x: Tensor, route: Tensor, gates: Tensor, n_banks: int, bank_fn: BankFn,
                    chunk: int = 8) -> Tensor:
    B, K, d = x.shape
    k = route.shape[1]
    if B == 1:
        # One bmm of shape [k, K, d] per projection; indices stay on device.
        y = bank_fn(route[0], x.expand(k, K, d))
        return (y * gates[0].to(y.dtype)[:, None, None]).sum(0, keepdim=True)

    flat = route.reshape(-1)
    order = torch.argsort(flat, stable=True)
    sorted_ids = flat[order]
    bounds = torch.searchsorted(sorted_ids, torch.arange(n_banks + 1, device=x.device))
    counts = bounds[1:] - bounds[:-1]
    touched = counts.nonzero().flatten()
    cnt_host = counts[touched].tolist()
    start_host = bounds[touched].tolist()
    ids_host = touched.tolist()
    sample_idx = order // k
    g_sorted = gates.reshape(-1)[order]

    out = torch.zeros(B, K, d, device=x.device, dtype=torch.float32)

    def emit(seg: slice | Tensor, y: Tensor):
        y = y.float() * g_sorted[seg].float()[:, None, None]
        out.index_add_(0, sample_idx[seg], y)

    waste = max(cnt_host) * len(cnt_host) / (B * k)
    if waste > 2:
        for i, s, c in zip(ids_host, start_host, cnt_host):
            seg = slice(s, s + c)
            y = bank_fn(torch.tensor([i], device=x.device), x[sample_idx[seg]].reshape(1, c * K, d)).reshape(c, K, d)
            emit(seg, y)
        return out.to(x.dtype)

    for c0 in range(0, len(ids_host), chunk):
        cs, ss = cnt_host[c0:c0 + chunk], start_host[c0:c0 + chunk]
        cap = max(cs)
        starts = torch.tensor(ss, device=x.device)
        cnts = torch.tensor(cs, device=x.device)
        col = torch.arange(cap, device=x.device)[None]
        live = col < cnts[:, None]
        pos = torch.where(live, starts[:, None] + col, starts[:, None])
        xg = x[sample_idx[pos.reshape(-1)]].reshape(len(cs), cap * K, d)
        y = bank_fn(touched[c0:c0 + chunk], xg).reshape(-1, K, d)
        m = live.reshape(-1)
        emit(pos.reshape(-1)[m], y[m])
    return out.to(x.dtype)


def dense_reference(x: Tensor, route: Tensor, gates: Tensor, bank_fn: BankFn) -> Tensor:
    """Per-sample reference used only by tests."""
    rows = []
    for b in range(x.shape[0]):
        y = bank_fn(route[b], x[b:b + 1].expand(route.shape[1], -1, -1))
        rows.append((y.float() * gates[b].float()[:, None, None]).sum(0))
    return torch.stack(rows).to(x.dtype)

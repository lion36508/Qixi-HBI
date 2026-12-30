"""Static-shape, lossless capacity-padded MoE dispatch for TPU/XLA (zero token dropping)."""
from __future__ import annotations

from typing import Callable

import torch
import torch.nn.functional as F
from torch import Tensor

BankFn = Callable[[Tensor, Tensor], Tensor]


def _dispatch_pass(
    x_pad: Tensor,
    flat_route: Tensor,
    slot: Tensor,
    token_sample: Tensor,
    bank_ids: Tensor,
    bank_fn: BankFn,
    n_local: int,
    cap: int,
    bank_offset: int,
    B: int,
    K: int,
    d: int,
) -> Tensor:
    """Execute one static-shape padded pass for tokens whose slot is in [0, cap)."""
    local_route = flat_route - bank_offset
    in_local = (local_route >= 0) & (local_route < n_local)
    in_pass = in_local & (slot >= 0) & (slot < cap)

    dummy_slot = n_local * cap
    safe_route = local_route.clamp(0, n_local - 1)
    safe_slot_in_bank = slot.clamp(0, cap - 1)
    flat_slot = safe_route * cap + safe_slot_in_bank
    target = torch.where(in_pass, flat_slot, torch.full_like(flat_slot, dummy_slot))

    # Build static gather index [n_local * cap] initialized to dummy zero-row B.
    src_buf = torch.full((dummy_slot + 1,), B, dtype=torch.long, device=x_pad.device)
    src_buf = src_buf.scatter(0, target, torch.where(in_pass, token_sample, torch.full_like(token_sample, B)))
    src_idx = src_buf[:dummy_slot]

    # Gather [n_local, cap * K, d], run bank_fn (preserves ternary layers untouched), scatter back.
    xg = x_pad.index_select(0, src_idx).view(n_local, cap * K, d)
    yg = bank_fn(bank_ids, xg).view(dummy_slot, K, d)
    yg_pad = torch.cat([yg, yg.new_zeros(1, K, d)], dim=0)
    y_tok = yg_pad.index_select(0, target)
    return y_tok


def static_padded_execute(
    x: Tensor,
    route: Tensor,
    gates: Tensor,
    n_banks: int,
    bank_fn: BankFn,
    capacity: int | None = None,
    bank_offset: int = 0,
    local_banks: int | None = None,
) -> Tensor:
    """Exact, lossless, static-shape MoE dispatch.

    - Zero token dropping: default capacity = B covers the exact worst case for
      top-k routing (every sample selects distinct banks, so any bank receives at
      most B tokens). When a smaller explicit capacity is given, overflow tokens
      are processed in extra passes so no token is ever dropped.
    - No host syncs (.tolist(), .nonzero()) on the default full-capacity path.
    - Supports Expert Parallelism via (bank_offset, local_banks): each shard
      computes its exact partial contribution for banks in
      [bank_offset, bank_offset + local_banks). Summing across all shards equals
      the full unsharded MoE output and gradients.
    """
    B, K, d = x.shape
    k = route.shape[1]
    N = B * k
    n_local = n_banks if local_banks is None else local_banks
    cap = B if capacity is None else int(capacity)
    if cap < 1:
        raise ValueError(f"capacity must be >= 1, got {cap}")

    flat_route = route.reshape(N).to(torch.long)
    # Compute per-bank slot index for each token using pure static tensor ops.
    oh = F.one_hot(flat_route, n_banks).to(torch.int32)          # [N, E]
    pos = torch.cumsum(oh, dim=0) - 1                            # [N, E]
    slot = (pos * oh).sum(dim=-1).to(torch.long)                 # [N]

    token_sample = torch.arange(N, device=x.device, dtype=torch.long) // k
    x_pad = torch.cat([x, x.new_zeros(1, K, d)], dim=0)          # [B+1, K, d]
    bank_ids = torch.arange(n_local, device=x.device, dtype=torch.long)

    y_tok = _dispatch_pass(
        x_pad, flat_route, slot, token_sample, bank_ids, bank_fn,
        n_local, cap, bank_offset, B, K, d,
    )

    # Lossless overflow handling when caller explicitly sets capacity < worst-case.
    # For default capacity=None (cap == B) with distinct top-k routes, slot < B is
    # guaranteed; if k > 1 and duplicate bank ids could ever occur, check only
    # when capacity < N. To stay 100% static (zero host sync) on the standard
    # capacity=None path, we only enter the overflow loop when capacity is set < B.
    if capacity is not None and cap < N:
        rem_slot = slot - cap
        local_route = flat_route - bank_offset
        in_local = (local_route >= 0) & (local_route < n_local)
        while bool(((rem_slot >= 0) & in_local).any().item()):
            y_tok = y_tok + _dispatch_pass(
                x_pad, flat_route, rem_slot, token_sample, bank_ids, bank_fn,
                n_local, cap, bank_offset, B, K, d,
            )
            rem_slot = rem_slot - cap

    y_tok = y_tok.view(B, k, K, d)
    out = (y_tok.float() * gates.float()[:, :, None, None]).sum(dim=1)
    return out.to(x.dtype)


class _AllGather(torch.autograd.Function):
    """Differentiable all-gather along dim=0 using user-supplied collective fns."""

    @staticmethod
    def forward(ctx, x, all_gather_fn, reduce_scatter_fn, rank, world):
        ctx.reduce_scatter_fn = reduce_scatter_fn
        ctx.rank = rank
        ctx.world = world
        ctx.local_b = x.shape[0]
        return all_gather_fn(x)

    @staticmethod
    def backward(ctx, go):
        if ctx.reduce_scatter_fn is not None:
            gx = ctx.reduce_scatter_fn(go)
        else:
            b = ctx.local_b
            gx = go[ctx.rank * b:(ctx.rank + 1) * b]
        return gx, None, None, None, None


class _ReduceScatter(torch.autograd.Function):
    """Differentiable reduce-scatter (SUM) along dim=0."""

    @staticmethod
    def forward(ctx, x, all_gather_fn, reduce_scatter_fn):
        ctx.all_gather_fn = all_gather_fn
        return reduce_scatter_fn(x)

    @staticmethod
    def backward(ctx, go):
        return ctx.all_gather_fn(go), None, None


def ep_static_padded_execute(
    x: Tensor,
    route: Tensor,
    gates: Tensor,
    n_banks: int,
    bank_fn: BankFn,
    *,
    capacity: int | None = None,
    rank: int = 0,
    world: int = 1,
    all_gather_fn=None,
    reduce_scatter_fn=None,
) -> Tensor:
    """Data+Expert parallel static-shape MoE dispatch across 'world' TPU cores.

    Each core owns n_banks // world banks. With world == 1, runs locally with
    no collectives. With world > 1, gathers (x, route, gates) across cores,
    executes local banks statically with zero token dropping, and reduce-scatters
    the partial outputs back to each core's local batch.
    """
    if world <= 1:
        return static_padded_execute(x, route, gates, n_banks, bank_fn, capacity=capacity)
    if n_banks % world != 0:
        raise ValueError(f"n_banks ({n_banks}) must divide world ({world})")
    local_banks = n_banks // world
    bank_offset = rank * local_banks
    if all_gather_fn is None or reduce_scatter_fn is None:
        raise ValueError("all_gather_fn and reduce_scatter_fn are required when world > 1")

    x_all = _AllGather.apply(x, all_gather_fn, reduce_scatter_fn, rank, world)
    with torch.no_grad():
        route_all = all_gather_fn(route)
    gates_all = _AllGather.apply(gates, all_gather_fn, reduce_scatter_fn, rank, world)

    partial = static_padded_execute(
        x_all, route_all, gates_all, n_banks, bank_fn,
        capacity=capacity, bank_offset=bank_offset, local_banks=local_banks,
    )
    return _ReduceScatter.apply(partial, all_gather_fn, reduce_scatter_fn)


def install_tpu_moe(
    model,
    *,
    capacity: int | None = None,
    rank: int = 0,
    world: int = 1,
    all_gather_fn=None,
    reduce_scatter_fn=None,
):
    """Patch model.moe layers in-place to use lossless static-shape TPU MoE dispatch.

    Leaves global CorticalMoELayer class and GPU path completely unchanged.
    """
    import types
    from ..model import moe as MO

    for layer in model.moe.layers:
        def _fwd(self, x, route, _cap=capacity, _r=rank, _w=world, _ag=all_gather_fn, _rs=reduce_scatter_fn):
            x = x + self.attn(x).to(x.dtype)
            o = self.router.logits(x)
            r = MO.restrict(o, self.banks.eligible_mask)
            if route is None:
                route = r.topk(self.c.top_k, -1).indices
            gates = r.gather(1, route).softmax(-1)
            bal, zl, demand = MO.balance_losses(o, self.c.top_k)
            shared = self.shared.delta(x)
            routed = ep_static_padded_execute(
                self.norm(x), route, gates, self.c.n_banks, self.banks,
                capacity=_cap, rank=_r, world=_w,
                all_gather_fn=_ag, reduce_scatter_fn=_rs,
            )
            return x + shared.to(x.dtype) + routed.to(x.dtype), route, bal, zl, demand

        layer.forward = types.MethodType(_fwd, layer)
    return model

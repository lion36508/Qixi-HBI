"""Optional 2xT4 data/expert parallelism (§9.6)."""
from __future__ import annotations

import os
from dataclasses import dataclass

import torch
import torch.distributed as dist


@dataclass
class DistCtx:
    rank: int = 0
    world: int = 1
    device: torch.device = torch.device("cpu")

    @property
    def on(self):
        return self.world > 1


def init_distributed(device="cuda") -> DistCtx:
    world = int(os.environ.get("WORLD_SIZE", 1))
    if world <= 1:
        return DistCtx(device=torch.device(device))
    local = int(os.environ.get("LOCAL_RANK", 0))
    cuda = str(device).startswith("cuda")
    dist.init_process_group("nccl" if cuda else "gloo")
    if cuda:
        torch.cuda.set_device(local)
    return DistCtx(dist.get_rank(), world, torch.device(f"cuda:{local}" if cuda else "cpu"))


def bank_range(E, ctx: DistCtx):
    """The half of the banks owned by this rank (§9.6 ep2)."""
    if E % ctx.world:
        raise ValueError("n_banks must divide the number of ranks")
    k = E // ctx.world
    return ctx.rank * k, (ctx.rank + 1) * k


def broadcast_core(model, ctx):
    if ctx.on:
        for t in list(model.state_dict().values()):
            dist.broadcast(t, 0)


def allreduce_core_grads(model, ctx):
    """Manual gradient averaging. The thought block is invoked many times per
    loss with varying active subsets, which fits plain DDP hooks poorly."""
    if not ctx.on:
        return
    ps = [p for _, p in model.core_parameters() if p.requires_grad]
    used = torch.tensor([float(p.grad is not None) for p in ps], device=ctx.device)
    dist.all_reduce(used)
    for p, u in zip(ps, used.tolist()):
        if u:
            if p.grad is None:
                p.grad = torch.zeros_like(p)
            dist.all_reduce(p.grad)
            p.grad /= ctx.world


def all_ok(flag: bool, ctx) -> bool:
    if not ctx.on:
        return flag
    t = torch.tensor([float(flag)], device=ctx.device)
    dist.all_reduce(t, op=dist.ReduceOp.MIN)
    return bool(t.item())


def swap_halves(store, ctx):
    """Exchange owned bank halves between the two ranks."""
    if ctx.world != 2:
        return
    lo, hi = store.lo, store.hi
    other = 1 - ctx.rank
    store.release()
    for src in (store.master, store.mq, store.mmax, store.vq, store.vmax, store.steps):
        for row in src.view(src.shape[0], -1):
            send = row.to(ctx.device).clone()
            recv = torch.empty_like(send)
            reqs = dist.batch_isend_irecv([dist.P2POp(dist.isend, send, other), dist.P2POp(dist.irecv, recv, other)])
            for r in reqs:
                r.wait()
            row.copy_(recv)
    width = hi - lo
    store.lo = 0 if lo else width
    store.hi = store.lo + width


def shard_fsdp2(model):
    from torch.distributed.fsdp import CPUOffloadPolicy, MixedPrecisionPolicy, fully_shard
    mp = MixedPrecisionPolicy(param_dtype=torch.float16, reduce_dtype=torch.float32)
    for layer in model.moe.layers:
        fully_shard(layer, mp_policy=mp, offload_policy=CPUOffloadPolicy(pin_memory=True))
    return model

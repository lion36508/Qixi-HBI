"""CPU fallback for aten ops missing on the native torch_tpu backend.

Usage:
    from qixi_v2.train import tpu_cpu_fallback as fb
    fb.enable()
    ... run training ...
    fb.report()
"""
from __future__ import annotations

import contextlib
import traceback

import torch
from torch.utils._python_dispatch import TorchDispatchMode

try:
    from torch.utils._python_dispatch import _disable_current_modes
except Exception:  # pragma: no cover
    _disable_current_modes = contextlib.nullcontext

try:
    from torch.utils._pytree import tree_flatten, tree_map, tree_unflatten
except Exception:  # pragma: no cover
    from torch.utils.pytree import tree_flatten, tree_map, tree_unflatten

FALLBACK_OPS: set[str] = set()
FALLBACK_COUNTS: dict[str, int] = {}
FALLBACK_ERRORS: dict[str, str] = {}
_MODE = None
_DEPTH = 0


def _is_tpu(t) -> bool:
    return torch.is_tensor(t) and t.device.type == "tpu"


def _msg_chain(e: BaseException) -> str:
    parts, seen = [], set()
    cur = e
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        parts.append(f"{type(cur).__name__}: {cur}")
        cur = cur.__cause__ or cur.__context__
    return " | ".join(parts)


def _is_missing_tpu_op(e: BaseException, args, kwargs) -> bool:
    msg = _msg_chain(e).lower()
    if "not implemented for tpu" in msg or "not implemented for 'tpu'" in msg:
        return True
    if "could not run" in msg and "tpu" in msg and "not implemented" in msg:
        return True
    if isinstance(e, NotImplementedError) and "tpu" in msg:
        leaves = tree_flatten((args, kwargs))[0]
        return any(_is_tpu(x) for x in leaves)
    return False


def _find_tpu_device(leaves):
    for x in leaves:
        if _is_tpu(x):
            return x.device
    return None


def _written_args(func, args, kwargs):
    """Return list of original tensors that this op writes into (in-place / out=)."""
    outs = []
    try:
        schema = func._schema
        flat_named = {}
        for i, a in enumerate(schema.arguments):
            if a.name in kwargs:
                val = kwargs[a.name]
            elif not a.kwarg_only and i < len(args):
                val = args[i]
            else:
                continue
            if a.alias_info is not None and a.alias_info.is_write:
                for t in tree_flatten(val)[0]:
                    if torch.is_tensor(t):
                        outs.append(t)
    except Exception:
        if "out" in kwargs:
            for t in tree_flatten(kwargs["out"])[0]:
                if torch.is_tensor(t):
                    outs.append(t)
        name = getattr(func, "__name__", "")
        if name.endswith("_") and args and torch.is_tensor(args[0]):
            outs.append(args[0])
    return outs


class TpuCpuFallbackMode(TorchDispatchMode):
    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        global _DEPTH
        kwargs = {} if kwargs is None else kwargs
        if _DEPTH:
            return func(*args, **kwargs)
        try:
            _DEPTH += 1
            try:
                return func(*args, **kwargs)
            finally:
                _DEPTH -= 1
        except Exception as e:  # noqa: BLE001
            if not _is_missing_tpu_op(e, args, kwargs):
                raise
            return self._run_on_cpu(func, args, kwargs, e)

    def _run_on_cpu(self, func, args, kwargs, err):
        global _DEPTH
        name = func.name() if hasattr(func, "name") else str(func)
        if name not in FALLBACK_OPS:
            FALLBACK_OPS.add(name)
            FALLBACK_ERRORS[name] = _msg_chain(err)[:300]
            print(f"[op-fallback] {name}", flush=True)
        FALLBACK_COUNTS[name] = FALLBACK_COUNTS.get(name, 0) + 1

        leaves = tree_flatten((args, kwargs))[0]
        dev = _find_tpu_device(leaves)
        written = _written_args(func, args, kwargs)

        def to_cpu(x):
            if _is_tpu(x):
                return x.to("cpu")
            return x

        c_args = tree_map(to_cpu, args)
        c_kwargs = tree_map(to_cpu, kwargs)
        _DEPTH += 1
        try:
            with _disable_current_modes():
                res = func(*c_args, **c_kwargs)
        finally:
            _DEPTH -= 1

        if dev is None:
            return res

        # Copy results of in-place / out= ops back into the original TPU tensors.
        if written:
            res_leaves = [t for t in tree_flatten(res)[0] if torch.is_tensor(t)]
            # Map CPU result tensors back: written originals correspond to the mutated outputs.
            cpu_written = []
            for w in written:
                cpu_written.append(w)
            # Find the CPU counterparts by position among leaves is unreliable; instead use
            # the returned tensors, which for in-place/out ops alias the (CPU-copied) outputs.
            srcs = res_leaves if len(res_leaves) >= len(written) else []
            if "out" in c_kwargs:
                srcs = [t for t in tree_flatten(c_kwargs["out"])[0] if torch.is_tensor(t)]
            elif len(written) == 1 and res_leaves:
                srcs = res_leaves[:1]
            if len(srcs) != len(written):
                # fall back: pair in order of CPU-copied written tensors
                srcs = []
                cw_args = tree_flatten((c_args, c_kwargs))[0]
                ow = [i for i, x in enumerate(leaves) if any(x is w for w in written)]
                srcs = [cw_args[i] for i in ow]
            with _disable_current_modes():
                for dst, src in zip(written, srcs):
                    if _is_tpu(dst) and torch.is_tensor(src):
                        dst.copy_(src.to(device=dst.device))
            # Return originals (on TPU) in place of CPU outputs.
            if torch.is_tensor(res) and len(written) == 1:
                return written[0]
            if isinstance(res, (list, tuple)) and len(res) == len(written) and all(
                torch.is_tensor(r) for r in res
            ):
                return type(res)(written)
            return res

        def to_tpu(x):
            if torch.is_tensor(x) and x.device.type == "cpu":
                return x.to(dev)
            return x

        with _disable_current_modes():
            return tree_map(to_tpu, res)


def enable():
    global _MODE
    if _MODE is None:
        _MODE = TpuCpuFallbackMode()
        _MODE.__enter__()
    return _MODE


def disable():
    global _MODE
    if _MODE is not None:
        _MODE.__exit__(None, None, None)
        _MODE = None


def report(prefix="[op-fallback]"):
    print(f"{prefix} total distinct ops: {len(FALLBACK_OPS)}", flush=True)
    for op in sorted(FALLBACK_OPS):
        print(f"{prefix} {op}  (count={FALLBACK_COUNTS.get(op, 0)})", flush=True)
    return sorted(FALLBACK_OPS)

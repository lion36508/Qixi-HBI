"""Kernel selection with a parity self-test and automatic fallback (§8.3)."""
from __future__ import annotations

import logging
import time
import warnings
from pathlib import Path
from typing import Callable

import torch
from torch import Tensor

from ..bitlinear import act_scale
from ..packing import dequantize, pack_weight
from . import triton_gemv

log = logging.getLogger(__name__)
HERE = Path(__file__).resolve().parent


def dequant_fp16(x: Tensor, packed: Tensor, scale: Tensor, ids: Tensor, dtype=None) -> Tensor:
    """Unpack only the selected banks and run a dense bmm."""
    dtype = dtype or (torch.float16 if x.is_cuda else torch.float32)
    w = dequantize(packed[ids], scale[ids], dtype)
    s = act_scale(x)
    xq = ((x.float() * s).round().clamp(-128, 127) / s).to(dtype)
    return torch.bmm(xq, w.transpose(1, 2)).to(x.dtype)


def _int_kernel(fn: Callable, max_tokens: int | None = None) -> Callable:
    def run(x, packed, scale, ids):
        if max_tokens is not None and x.shape[1] > max_tokens:
            return dequant_fp16(x, packed, scale, ids)
        s = act_scale(x)
        xq = (x.float() * s).round().clamp(-128, 127).to(torch.int8)
        return fn(xq.contiguous(), s.reshape(-1).float().contiguous(), packed, scale.float().contiguous(),
                  ids.long().contiguous()).to(x.dtype)
    return run


def _load_cuda():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    from torch.utils.cpp_extension import load
    return _int_kernel(load(name="qixi_ternary_sm75", sources=[str(HERE / "ternary_sm75.cu")],
                            extra_cuda_cflags=["-O3", "-arch=sm_75"], verbose=False).gemv)


def _load_cpu():
    from torch.utils.cpp_extension import load
    return _int_kernel(load(name="qixi_ternary_cpu", sources=[str(HERE / "ternary_cpu.cpp")],
                            extra_cflags=["-O3", "-march=native"], verbose=False).gemv)


def _load_triton():
    if not triton_gemv.available():
        raise RuntimeError("Triton or CUDA unavailable")
    return _int_kernel(triton_gemv.gemv, triton_gemv.MAX_TOKENS)


LOADERS: dict[str, Callable[[], Callable]] = {
    "triton_gemv": _load_triton, "cuda_ext": _load_cuda, "cpu_int8": _load_cpu,
}


def _probe(device):
    g = torch.Generator().manual_seed(0)
    w = torch.randn(3, 96, 128, generator=g)
    x = torch.randn(2, 4, 128, generator=g)
    p, s = pack_weight(w)
    return [t.to(device) for t in (x, p, s, torch.tensor([2, 0]))]


def parity_ok(kernel: Callable, device="cpu", tol: float = 2e-2) -> bool:
    args = _probe(device)
    ref = dequant_fp16(*args, dtype=torch.float32)
    try:
        got = kernel(*args).float()
    except Exception as exc:  # unsupported instruction, compile failure, ...
        log.warning("kernel self-test raised: %s", exc)
        return False
    return got.shape == ref.shape and torch.allclose(got, ref, atol=tol * ref.abs().max().item(), rtol=tol)


def time_kernel(kernel: Callable, args, reps: int = 20) -> float:
    cuda = args[0].is_cuda
    kernel(*args)
    if cuda:
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(reps):
        kernel(*args)
    if cuda:
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) / reps


def select_kernel(name: str = "auto", device="cpu", probe=None) -> tuple[str, Callable]:
    """Return (name, fn). 'auto' adopts a fused kernel only if measurably faster."""
    device = torch.device(device)
    if name == "dequant_fp16":
        return name, dequant_fp16
    candidates = [name] if name != "auto" else (["triton_gemv"] if device.type == "cuda" else [])
    for cand in candidates:
        try:
            fn = LOADERS[cand]()
        except Exception as exc:
            warnings.warn(f"kernel {cand} unavailable ({exc}); using dequant fallback")
            continue
        if not parity_ok(fn, device):
            warnings.warn(f"kernel {cand} failed parity self-test; using dequant fallback")
            continue
        if name == "auto":
            args = probe or _probe(device)
            if time_kernel(fn, args) >= time_kernel(dequant_fp16, args):
                continue
        return cand, fn
    return "dequant_fp16", dequant_fp16

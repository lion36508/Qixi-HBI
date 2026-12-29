"""2-bit ternary packing and the packed checkpoint container (§8.3)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor

from .bitlinear import ternary_codes

PACK_FORMAT = "qixi_v2_packed/1"


def pack_codes(codes: Tensor) -> Tensor:
    """int codes in {-1,0,1} [..., in] -> uint8 [..., in/4], LSB first."""
    n = codes.shape[-1]
    if n % 64:
        raise ValueError(f"packed input dim must be a multiple of 64, got {n}")
    c = (codes.to(torch.int16) + 1).to(torch.uint8).reshape(*codes.shape[:-1], n // 4, 4)
    return c[..., 0] | (c[..., 1] << 2) | (c[..., 2] << 4) | (c[..., 3] << 6)


def unpack_codes(packed: Tensor, check: bool = False) -> Tensor:
    c = torch.stack([(packed >> s) & 3 for s in (0, 2, 4, 6)], -1).flatten(-2)
    if check and bool((c == 3).any()):
        raise ValueError("invalid ternary code 3 in packed tensor")
    return c.to(torch.int8) - 1


def pack_weight(w: Tensor, eps: float = 1e-5) -> tuple[Tensor, Tensor]:
    """[G,out,in] or [out,in] -> (packed, per-matrix fp32 scale)."""
    codes, s = ternary_codes(w.detach(), eps)
    return pack_codes(codes), s[..., 0, 0].float()


def dequantize(packed: Tensor, scale: Tensor, dtype=torch.float16) -> Tensor:
    return unpack_codes(packed).to(dtype) * scale.to(dtype)[..., None, None]


@dataclass
class PackedModel:
    config: dict
    core: dict
    banks: list   # per layer: dict(p1, s1, p2, s2, gain)
    meta: dict

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({"format": PACK_FORMAT, "config": self.config, "core": self.core,
                    "banks": self.banks, "meta": self.meta}, path)

    @classmethod
    def load(cls, path: str | Path) -> "PackedModel":
        d = torch.load(path, map_location="cpu", weights_only=True)
        if d.get("format") != PACK_FORMAT:
            raise ValueError(f"not a packed QIXI v2 checkpoint: {path}")
        for b in d["banks"]:
            for k in ("p1", "p2"):
                unpack_codes(b[k][:1], check=True)
        return cls(d["config"], d["core"], d["banks"], d["meta"])

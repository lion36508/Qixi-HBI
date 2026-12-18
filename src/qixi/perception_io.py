"""Structured world-sensor bytes, secondary UTF-8 byte patches and 3D frames."""
from __future__ import annotations

import math

import torch
from torch import nn

from .ops_3d_lowbit import BudgetedMLP


class BytePatchPerception(nn.Module):
    """Map four-byte world/language patches and aligned 3D reference frames to d_model."""

    def __init__(self, d_model: int = 2048, budget: int = 60_000_000) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.byte_embedding = nn.Embedding(256, self.d_model)
        self.frame_projection = nn.Linear(6, self.d_model, bias=False)
        fixed = 256 * self.d_model + 6 * self.d_model
        self.context = BudgetedMLP(self.d_model, int(budget) - fixed, depth=2)

    @staticmethod
    def encode_bytes(payloads: list[bytes], *, device: torch.device | str = "cpu",
                     max_patches: int = 64) -> torch.Tensor:
        """Pack raw world-sensor bytes into LongTensor[B,T,4]."""
        if isinstance(max_patches, bool) or not isinstance(max_patches, int):
            raise ValueError("max_patches must be an integer in [1,64]")
        if not 1 <= max_patches <= 64:
            raise ValueError("max_patches must be in [1,64]")
        encoded = []
        for payload in payloads:
            if not isinstance(payload, bytes):
                raise TypeError("binary sensor payloads must be bytes")
            raw = payload[:max_patches * 4]
            if not raw:
                raw = b"\\x00"
            padded = raw + (b"\\x00" * ((-len(raw)) % 4))
            chunks = [
                list(padded[index:index + 4])
                for index in range(0, len(padded), 4)
            ]
            chunks = chunks[:max_patches]
            chunks += [[0, 0, 0, 0]] * (max_patches - len(chunks))
            encoded.append(chunks)
        return torch.tensor(encoded, dtype=torch.long, device=device)

    @staticmethod
    def encode_utf8(texts: list[str], *, device: torch.device | str = "cpu",
                    max_patches: int = 64) -> torch.Tensor:
        """Return LongTensor[B,T,4], without BPE tokenization."""
        encoded = []
        for text in texts:
            raw = text.encode("utf-8")[:max_patches * 4]
            if not raw:
                raw = b"\x00"
            padded = raw + (b"\x00" * ((-len(raw)) % 4))
            chunks = [list(padded[i:i + 4]) for i in range(0, len(padded), 4)]
            chunks = chunks[:max_patches]
            chunks += [[0, 0, 0, 0]] * (max_patches - len(chunks))
            encoded.append(chunks)
        return torch.tensor(encoded, dtype=torch.long, device=device)

    def forward(self, byte_patches: torch.Tensor, frames: torch.Tensor) -> torch.Tensor:
        if byte_patches.ndim != 3 or byte_patches.shape[-1] != 4:
            raise ValueError("byte_patches must have shape [B,T,4]")
        if frames.shape != (*byte_patches.shape[:2], 6):
            raise ValueError("frames must have shape [B,T,6]")
        byte_state = self.byte_embedding(byte_patches).mean(dim=2)
        frame_state = self.frame_projection(frames.to(dtype=byte_state.dtype))
        return self.context(byte_state + frame_state)

    def encode_slots(self, byte_patches: torch.Tensor, frames: torch.Tensor,
                     *, slots: int) -> torch.Tensor:
        """Encode ``slots`` records of P patches each into [B,slots,d_model].

        External memory used to serialize every retrieved record into one
        8-patch (32-byte) text prefix: a keyhole. Now each record owns a
        slot of P patches (trainer/runtime use P=32, i.e. 128 content bytes
        per record, 1024 bytes over 8 slots). Patches are pooled before the
        context MLP, so context compute stays at ``slots`` tokens; a fixed
        sinusoidal modulation per patch position keeps patch order from
        collapsing into a pure bag of bytes. This is a positional
        projection, not attention: order information is preserved only
        linearly. All-zero (empty) slots encode to exactly zero.
        """
        if byte_patches.ndim != 3 or byte_patches.shape[-1] != 4:
            raise ValueError("byte_patches must have shape [B,T,4]")
        if frames.shape != (*byte_patches.shape[:2], 6):
            raise ValueError("frames must have shape [B,T,6]")
        batch, total, _ = byte_patches.shape
        slots = int(slots)
        if slots < 1 or total % slots:
            raise ValueError("patch count must be a positive multiple of slots")
        per_slot = total // slots
        patches = byte_patches.reshape(batch, slots, per_slot, 4)
        byte_state = self.byte_embedding(patches).mean(dim=3)
        frame_state = self.frame_projection(
            frames.reshape(batch, slots, per_slot, 6).to(dtype=byte_state.dtype)
        )
        token = byte_state + frame_state
        if per_slot > 1:
            positions = torch.arange(
                1, per_slot + 1, device=token.device, dtype=torch.float32
            ).view(1, 1, per_slot, 1)
            dims = torch.arange(
                1, self.d_model + 1, device=token.device, dtype=torch.float32
            ).view(1, 1, 1, self.d_model)
            modulation = 1.0 + 0.5 * torch.sin(
                2.0 * math.pi * positions * dims / self.d_model
            )
            token = token * modulation.to(dtype=token.dtype)
        pooled = token.sum(dim=2) / math.sqrt(per_slot)
        present = patches.abs().sum(dim=(2, 3)).gt(0).to(dtype=pooled.dtype)
        return self.context(pooled * present.unsqueeze(-1))

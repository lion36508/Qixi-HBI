"""Adapter for an external Minecraft 1.20.4 client bridge.

The bridge itself is not part of this repository. Wire format: 4-byte big-endian
length followed by UTF-8 JSON.

  -> {"op": "reset", "seed": int} | {"op": "step", "action": str} | {"op": "poll"}
  <- {"material": [D*H*W ints], "rgb": [3*D*H*W floats 0..1], "occupancy": [...], "light": [...],
      "position": [x, y, z], "health": 0..20, "food": 0..20, "reward": float, "text": str,
      "done": bool, "success": bool, "fatal": bool, "stimulus": bool,
      "partner_trust": optional 0..1, "harm_partner": optional, "partner_delta": optional,
      "free_ahead": [4 bools for N,S,E,W]}
"""
from __future__ import annotations

import json
import math
import socket
import struct

import torch

from src.qixi.actions import ACTION_NAMES
from src.qixi.runtime import _public_observation_view

from ..types import Feedback, encode_bytes, zeros_obs
from .base import BaseAdapter, cell_offsets, clip1, frame, harm_from_health

MAX_MSG = 8 << 20


class MinecraftAdapter(BaseAdapter):
    env_id = "minecraft-1.20.4"

    def __init__(self, cfg, address="/tmp/qixi_minecraft.sock", sock=None, timeout=10.0):
        self.cfg = cfg
        self.shape = tuple(cfg.encoder.vox_shape)
        self.n = math.prod(self.shape)
        self.offsets = cell_offsets(self.shape)
        if sock is None:
            if isinstance(address, str):
                sock = socket.socket(socket.AF_UNIX)
            else:
                if address[0] not in ("127.0.0.1", "localhost", "::1"):
                    raise ValueError("the Minecraft bridge must be local")
                sock = socket.socket()
            sock.settimeout(timeout)
            sock.connect(address)
        self.sock = sock
        self.prev = {}

    def _recv(self, n):
        buf = bytearray()
        while len(buf) < n:
            chunk = self.sock.recv(n - len(buf))
            if not chunk:
                raise ConnectionError("bridge closed the connection")
            buf += chunk
        return bytes(buf)

    def _call(self, **msg) -> dict:
        self.sock.sendall(frame(json.dumps(msg).encode()))
        (n,) = struct.unpack(">I", self._recv(4))
        if n > MAX_MSG:
            raise ValueError("bridge message too large")
        out = json.loads(self._recv(n))
        if not isinstance(out, dict) or "error" in out:
            raise RuntimeError(f"bridge error: {out.get('error') if isinstance(out, dict) else out}")
        return out

    def _arr(self, m, k, n, default=0.0):
        v = m.get(k)
        if v is None:
            return torch.full((n,), default)
        if len(v) != n:
            raise ValueError(f"{k}: expected {n} values, got {len(v)}")
        return torch.nan_to_num(torch.tensor(v, dtype=torch.float32))

    def _obs(self, m):
        D, H, W = self.shape
        o = zeros_obs(self.cfg)
        o.has_voxels[0] = "material" in m
        o.material[0] = self._arr(m, "material", self.n).long().clamp(0, self.cfg.encoder.n_materials - 1).view(D, H, W)
        f = o.cell_feat[0]
        f[:3] = self._arr(m, "rgb", 3 * self.n).clamp(0, 1).view(3, D, H, W)
        f[3:6] = self.offsets
        f[6] = self._arr(m, "occupancy", self.n).clamp(0, 1).view(D, H, W)
        f[7] = self._arr(m, "light", self.n, 1.0).clamp(0, 1).view(D, H, W)
        pos = [float(v) for v in m.get("position", (0, 0, 0))]
        hp, fd = float(m.get("health", 20)) / 20, float(m.get("food", 20)) / 20
        body = [hp, fd] + [float(v) for v in (m.get("body") or [])][:30]
        o.body[0, :len(body)] = torch.nan_to_num(torch.tensor(body))
        o.coord[0] = torch.tanh(torch.tensor(pos) / 256)
        if m.get("text"):
            o.text[0], o.text_mask[0] = encode_bytes(self.cfg, str(m["text"]))
            o.has_text[0] = True
        o.raw = [_public_observation_view({"position": dict(zip("xyz", pos)), "energy": fd, "stability": hp,
                                           "objects": m.get("objects") or [], "episode_id": m.get("episode_id")})]
        return o

    def reset(self, seed=0):
        self.prev = self._call(op="reset", seed=int(seed))
        return self._obs(self.prev)

    def poll_stimulus(self):
        return bool(self._call(op="poll").get("stimulus"))

    def _step(self, a):
        m, p = self._call(op="step", action=ACTION_NAMES[a]), self.prev
        self.prev = m
        hp0, hp1 = float(p.get("health", 20)) / 20, float(m.get("health", 20)) / 20
        harm = 1.0 if m.get("fatal") or hp1 <= 0 else harm_from_health(max(0.0, hp0 - hp1))
        disp = math.dist(p.get("position", (0, 0, 0)), m.get("position", (0, 0, 0)))
        free = p.get("free_ahead") or [False] * 4
        fb = Feedback.empty(
            valid=True, done=bool(m.get("done")) or hp1 <= 0, r_env=clip1(m.get("reward", 0.0)),
            obs_energy=min(1, max(0, float(m.get("food", 20)) / 20)), obs_integrity=min(1, max(0, hp1)),
            obs_trust=m.get("partner_trust"), food=float(m.get("food", 20) > p.get("food", 20)),
            harm_self=harm, harm_partner=min(1, max(0, float(m.get("harm_partner", 0)))),
            partner_delta=clip1(m.get("partner_delta", 0.0)), success=float(bool(m.get("success"))),
            obstruction=float(a < 4 and disp < 0.1), blocked_air=a < 4 and disp < 0.1 and bool(free[a]))
        return self._obs(m), fb

    def close(self):
        self.sock.close()

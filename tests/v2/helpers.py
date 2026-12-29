import numpy as np
import torch

from qixi_v2.config import tiny_config
from qixi_v2.env.voxel_v2 import VoxelEnvV2
from qixi_v2.lifecycle.replay import make_transition
from qixi_v2.types import ScarRecord, encode_bytes, zeros_obs


def rand_obs(cfg, B=2, seed=None):
    g = torch.Generator().manual_seed(seed) if seed is not None else None
    o = zeros_obs(cfg, B)
    o.material = torch.randint(0, cfg.encoder.n_materials, o.material.shape, generator=g)
    o.cell_feat = torch.rand(o.cell_feat.shape, generator=g)
    o.body = torch.randn(o.body.shape, generator=g)
    for i in range(B):
        o.text[i], o.text_mask[i] = encode_bytes(cfg, f"obs {seed} {i}")
        o.has_text[i] = True
        o.raw[i] = {"episode_id": f"ep{i}"}
    return o


_CACHE = {}


def transitions(n_eps=3, T=4, task="flip_move"):
    key = (n_eps, T, task)
    if key not in _CACHE:
        cfg = tiny_config()
        out = []
        rng = np.random.default_rng(0)
        for e in range(n_eps):
            env = VoxelEnvV2(cfg, task, length=T, flip_at=2)
            obs, seq = env.reset(e), []
            for t in range(T):
                a = int(rng.integers(8)) if task != "hazards" else e % 4
                obs2, fb = env._step(a)
                tr = make_transition(obs, obs2, a, fb, None, e + 1, texts=env.memory_records())
                tr.dv = torch.zeros(4)
                if t == 1:
                    tr.fb.harm_self.fill_(1.0)
                seq.append(tr)
                obs = obs2
            out.append(seq)
        _CACHE[key] = out
    return [list(s) for s in _CACHE[key]]


def scar(cfg, seed=0, a=1, alt=7, step=3):
    g = torch.Generator().manual_seed(seed)
    return ScarRecord("env", "ep", step, a, alt, 1.0, 0.0, 0.1, 0.05, 0.9, 0.3, (0.1, 0.2, 0.3),
                      torch.nn.functional.normalize(torch.randn(256, generator=g), dim=0),
                      torch.randn(512, generator=g), torch.ones(4) * 0.5, rand_obs(cfg, 1, seed).compress(), {"x": 1})

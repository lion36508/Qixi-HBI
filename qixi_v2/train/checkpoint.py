"""Atomic, sharded checkpoints keeping the latest two (§8.6, §9.4)."""
from __future__ import annotations

import json
import random
import shutil
from pathlib import Path

import numpy as np
import torch


def core_state(model):
    return {k: v for k, v in model.state_dict().items() if ".banks." not in k}


OPTIONAL_HEAD_PREFIXES = ("curriculum.",)


def load_core(model, state, strict=True, allow_new_heads=True):
    res = model.load_state_dict(state, strict=False)
    missing = [k for k in res.missing_keys if ".banks." not in k]
    if allow_new_heads:
        fresh = [k for k in missing if k.startswith(OPTIONAL_HEAD_PREFIXES)]
        missing = [k for k in missing if not k.startswith(OPTIONAL_HEAD_PREFIXES)]
    else:
        fresh = []
    if strict and (missing or res.unexpected_keys):
        raise RuntimeError(f"state mismatch: missing={missing[:5]} unexpected={res.unexpected_keys[:5]}")
    return {"fresh_heads": fresh}


def load_optimizer_compat(opt, saved_state):
    """Load AdamW state dict; if new tail params (e.g. curriculum heads) were added,
    restore all existing parameter moments bit-for-bit and leave new params fresh."""
    try:
        opt.load_state_dict(saved_state)
        return {"partial": False}
    except ValueError:
        saved_groups = saved_state.get("param_groups", [])
        if len(saved_groups) != len(opt.param_groups):
            raise
        old_state = saved_state.get("state", {})
        restored = 0
        for cur_g, old_g in zip(opt.param_groups, saved_groups):
            old_ids = old_g["params"]
            cur_params = cur_g["params"]
            if len(old_ids) > len(cur_params):
                raise ValueError(f"saved group has {len(old_ids)} params > current {len(cur_params)}")
            for idx, (old_pid, p) in enumerate(zip(old_ids, cur_params)):
                st = old_state.get(old_pid)
                if st is None:
                    continue
                for v in st.values():
                    if torch.is_tensor(v) and v.dim() > 0 and v.shape != p.shape:
                        raise ValueError(f"optimizer state shape mismatch at idx {idx}: {v.shape} vs {p.shape}")
                opt.state[p] = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in st.items()}
                restored += 1
        return {"partial": True, "restored": restored}


def rng_state():
    np_s = np.random.get_state()
    return {"py": random.getstate(), "np": [np_s[0], np_s[1].tolist(), *np_s[2:]], "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def set_rng_state(r):
    torch.set_rng_state(r["torch"].cpu())
    random.setstate(r["py"])
    n = r["np"]
    np.random.set_state((n[0], np.array(n[1], dtype=np.uint32), *n[2:]))
    if r["cuda"] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([s.cpu() for s in r["cuda"]])


def _own_storage(v):
    """A view would serialize its whole backing storage (4x bloat for bank layers).
    Re-wrap contiguous CPU views in a storage of their own instead of copying them."""
    if not torch.is_tensor(v) or v.untyped_storage().nbytes() <= v.numel() * v.element_size():
        return v
    if v.device.type == "cpu" and v.is_contiguous() and not v.requires_grad and v.numel() \
            and v.dtype not in (torch.bfloat16,):
        try:
            w = torch.from_numpy(v.numpy())
            if w.dtype == v.dtype and w.untyped_storage().nbytes() == v.numel() * v.element_size():
                return w
        except (TypeError, RuntimeError):
            pass
    return v.clone()


def save_checkpoint(root, step, cfg, core, extra, shards=(), keep=2) -> Path:
    root = Path(root)
    final, tmp = root / f"step_{step:08d}", root / f".tmp_{step:08d}"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    torch.save(core, tmp / "core.pt")
    torch.save({"rng": rng_state(), **extra}, tmp / "extra.pt")
    names = []
    for name, data in shards:
        data = {k: _own_storage(v) for k, v in data.items()}
        torch.save(data, tmp / f"{name}.pt")
        names.append(name)
    (tmp / "manifest.json").write_text(json.dumps({"step": step, "config": cfg.to_dict(), "shards": names}))
    shutil.rmtree(final, ignore_errors=True)
    tmp.rename(final)
    for old in sorted(root.glob("step_*"))[:-keep]:
        shutil.rmtree(old)
    return final


def latest(root):
    found = sorted(p for p in Path(root).glob("step_*") if (p / "manifest.json").exists())
    return found[-1] if found else None


def read_manifest(path):
    return json.loads((Path(path) / "manifest.json").read_text())


def load_file(path, name, device="cpu"):
    return torch.load(Path(path) / f"{name}.pt", map_location=device, weights_only=False, mmap=True)

"""Export packed ternary banks and load models for inference.

python -m qixi_v2.scripts.export_packed CKPT_DIR [CKPT_DIR ...] -o model.packed.pt
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import torch

from ..config import config_from_dict
from ..model.brain import SHIELD, QixiV2
from ..ops.kernels.dispatch import select_kernel
from ..ops.packing import PackedModel, pack_weight
from ..train.checkpoint import core_state, load_core, load_file, read_manifest

EMA = ("target_encoder", "target_jepa", "slow_critic")


def _infer_core(state, half=True):
    out = {}
    for k, v in state.items():
        top = k.split(".")[0]
        if top in EMA:
            continue
        cast = half and top not in SHIELD and v.is_floating_point() and v.dim() > 0
        out[k] = (v.detach().half() if cast else v.detach()).cpu().clone()
    return out


def _version(core):
    h = hashlib.sha256()
    for k in sorted(core):
        if k.startswith("predictor") or k.startswith("jepa."):
            h.update(core[k].float().flatten()[:256].numpy().tobytes())
    return "v2:" + h.hexdigest()[:16]


def pack_model(model, half=False) -> PackedModel:
    core = _infer_core(core_state(model), half)
    return PackedModel(model.cfg.to_dict(), core, [b.to_packed() for b in model.bank_sets()], {"version": _version(core)})


def pack_checkpoints(paths, half=True) -> PackedModel:
    man = read_manifest(paths[0])
    cfg = config_from_dict(man["config"])
    core = _infer_core(load_file(paths[0], "core"), half)
    d, h = cfg.model.d_model, cfg.moe.bank_hidden
    layers = {i: [] for i in range(cfg.moe.layers)}
    for p in paths:
        for name in read_manifest(p)["shards"]:
            data = load_file(p, name)
            if name.startswith("dense_"):
                i, lo = int(name.split("_L")[1]), 0
                trip = zip(data["w1"], data["w2"], data["gain"])
            else:
                _, li, lo = name.split("_")
                i, lo, nw = int(li[1:]), int(lo), d * h
                trip = ((r[:nw].view(h, d), r[nw:2 * nw].view(d, h), r[2 * nw:]) for r in data["master"])
            cols = {k: [] for k in ("p1", "s1", "p2", "s2", "gain")}
            for w1, w2, g in trip:
                for k, w in (("1", w1), ("2", w2)):
                    pk, s = pack_weight(w, cfg.quant.eps)
                    cols["p" + k].append(pk); cols["s" + k].append(s)
                cols["gain"].append(g.half().clone())
            layers[i].append((lo, {k: torch.stack(v) for k, v in cols.items()}))
    banks = []
    for i in sorted(layers):
        parts = [x for _, x in sorted(layers[i], key=lambda t: t[0])]
        merged = {k: torch.cat([x[k] for x in parts]) for k in parts[0]}
        if len(merged["p1"]) != cfg.moe.n_banks:
            raise ValueError("incomplete bank shards; pass every rank's checkpoint")
        banks.append(merged)
    return PackedModel(cfg.to_dict(), core, banks, {"version": _version(core), "step": man["step"]})


def load_packed(packed, device="cpu", kernel=None) -> QixiV2:
    if not isinstance(packed, PackedModel):
        packed = PackedModel.load(packed)
    cfg = config_from_dict(packed.config)
    device = torch.device(device)
    model = QixiV2(cfg, allocate_banks=False, with_ema=False)
    load_core(model, packed.core)
    model.to(device)
    if device.type == "cuda":
        model.half_core()
    b0 = {k: v[:2].to(device) for k, v in packed.banks[0].items()}
    probe = (torch.randn(2, cfg.workspace.top_k, cfg.model.d_model, device=device), b0["p1"], b0["s1"],
             torch.arange(2, device=device))
    name, fn = select_kernel(kernel or cfg.inference.kernel, device, probe)
    for bs, blob in zip(model.bank_sets(), packed.banks):
        bs.set_packed(blob, fn, device)
    model.kernel_name, model.version = name, packed.meta.get("version", "v2")
    return model.eval()


def load_trainable(path, device="cpu"):
    """Dense FP32 model from a single-rank checkpoint (needed for live consolidation)."""
    man = read_manifest(path)
    cfg = config_from_dict(man["config"])
    model = QixiV2(cfg, with_ema=False)
    load_core(model, {k: v for k, v in load_file(path, "core").items() if k.split(".")[0] not in EMA})
    d, h, nw = cfg.model.d_model, cfg.moe.bank_hidden, cfg.model.d_model * cfg.moe.bank_hidden
    with torch.no_grad():
        for name in man["shards"]:
            data = load_file(path, name)
            i = int(name.split("_")[1][1:])
            bs = model.bank_sets()[i]
            if name.startswith("dense_"):
                bs.load_state_dict(data)
            else:
                M = data["master"]
                bs.w1.copy_(M[:, :nw].reshape(-1, h, d)); bs.w2.copy_(M[:, nw:2 * nw].reshape(-1, d, h))
                bs.gain.copy_(M[:, 2 * nw:])
    return model.to(device).eval(), load_file(path, "extra")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("checkpoints", nargs="+")
    ap.add_argument("-o", "--out", required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--fp32-core", action="store_true")
    a = ap.parse_args(argv)
    name, _ = select_kernel("auto", a.device)
    pm = pack_checkpoints(a.checkpoints, not a.fp32_core)
    pm.meta["kernel_at_export"] = name
    pm.save(a.out)
    PackedModel.load(a.out)
    print(f"wrote {a.out} ({Path(a.out).stat().st_size / 1e9:.2f} GB), kernel={name}")


if __name__ == "__main__":
    main()

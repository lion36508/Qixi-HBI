"""Training entry point. Does nothing unless --confirm-training is given.

python -m qixi_v2.scripts.train --out runs/t4 --confirm-training [--resume] [--max-steps N]
"""
from __future__ import annotations

import argparse
import json
import logging

import torch

from ..config import REFERENCE_CONFIG, load_config


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=str(REFERENCE_CONFIG))
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--max-steps", type=int)
    ap.add_argument("--override", default="{}", help='JSON overrides, e.g. {"offload": {"master_store": "mmap"}}')
    ap.add_argument("--baseline", action="store_true", help="train the matched Transformer baseline instead")
    ap.add_argument("--retrieval", action="store_true")
    ap.add_argument("--confirm-training", action="store_true")
    a = ap.parse_args(argv)
    if not a.confirm_training:
        ap.error("training is opt-in: pass --confirm-training to start")
    cfg = load_config(a.config).replace(**json.loads(a.override))
    if a.device.startswith("cuda") and not torch.cuda.is_available():
        ap.error("CUDA is not available")
    logging.basicConfig(level=logging.INFO)
    if a.baseline:
        from ..bench.baseline import train_baseline
        steps = a.max_steps or cfg.total_steps
        budget = cfg.train.batch * max(1, cfg.train.seq_len // 4) * steps
        train_baseline(cfg, a.out, budget, a.device, a.retrieval, cfg.seed)
        return
    from ..model.brain import QixiV2
    from ..train.checkpoint import latest
    from ..train.distributed import init_distributed
    from ..train.trainer import Trainer
    torch.manual_seed(cfg.seed)
    ctx = init_distributed(a.device)
    offloaded = cfg.offload.mode in ("windowed", "full", "ep2")
    model = QixiV2(cfg, allocate_banks=not offloaded).to(ctx.device)
    tr = Trainer(model, a.out, ctx)
    if a.resume and latest(tr.ck):
        print("resumed from", tr.load())
    path = tr.fit(a.max_steps)
    if path and tr.step >= cfg.total_steps and ctx.world == 1:
        from .export_packed import pack_checkpoints
        pack_checkpoints([path]).save(tr.out / "model.packed.pt")
    print("checkpoint:", path)


if __name__ == "__main__":
    main()

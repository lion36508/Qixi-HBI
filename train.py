"""Unified CLI training entrypoint for auto-train (smoke test + GPU training).

Usage:
  python train.py --smoke-test
  python train.py --ckpt-dir /kaggle/working/checkpoints --resume [--max-steps N]
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import logging
import math
import os
import sys
import tempfile
from pathlib import Path

import torch


def _maybe_add_v2_path() -> bool:
    if importlib.util.find_spec("qixi_v2") is not None:
        return True
    v2_dir = os.environ.get("QIXI_V2_DIR", "").strip()
    if v2_dir and (Path(v2_dir) / "qixi_v2").is_dir():
        if v2_dir not in sys.path:
            sys.path.insert(0, v2_dir)
        return importlib.util.find_spec("qixi_v2") is not None
    return False


def _smoke_test_v2(steps: int = 2) -> dict:
    from qixi_v2.config import tiny_config
    from qixi_v2.model.brain import QixiV2
    from qixi_v2.train.distributed import DistCtx
    from qixi_v2.train.trainer import Trainer

    torch.manual_seed(1729)
    cfg = tiny_config().replace(
        train={"batch": 2, "seq_len": 4, "grad_accum": 1, "ckpt_every": steps + 10}
    )
    model = QixiV2(cfg, allocate_banks=True).to(torch.device("cpu"))
    with tempfile.TemporaryDirectory(prefix="qixi_v2_smoke_") as tmp:
        tr = Trainer(model, tmp, DistCtx(device=torch.device("cpu")))
        tr.fit(max_steps=steps, log_every=1, eval_every=steps + 10)
        if tr.step < steps:
            raise RuntimeError(f"v2 smoke test stopped early at step {tr.step}/{steps}")
        last_loss = None
        log_path = Path(tmp) / "log.jsonl"
        if log_path.exists():
            lines = [ln for ln in log_path.read_text().splitlines() if ln.strip()]
            if lines:
                rec = json.loads(lines[-1])
                last_loss = float(rec.get("loss", rec.get("total", 0.0)))
                if not math.isfinite(last_loss):
                    raise RuntimeError(f"non-finite v2 smoke loss: {last_loss}")
    return {"status": "ok", "backend": "qixi_v2", "steps": steps, "loss": last_loss}


def _smoke_test_v1(steps: int = 2) -> dict:
    from src.qixi.brain import QixiNet2B
    from src.qixi.perception_io import BytePatchPerception
    from src.qixi.profiles import load_profile
    from train_stage2 import grounded_efe_supervision_loss

    torch.manual_seed(2026)
    profile = load_profile("15m")
    kwargs = dict(profile["model_kwargs"])
    kwargs["max_thought_ticks"] = 1
    model = QixiNet2B(**kwargs)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5)

    current = BytePatchPerception.encode_utf8(["synthetic current state"], max_patches=2)
    following = BytePatchPerception.encode_utf8(["synthetic next state"], max_patches=2)
    frames = torch.zeros((1, 2, 6), dtype=torch.float32)
    next_frames = torch.full((1, 2, 6), 0.05, dtype=torch.float32)
    actions = torch.tensor([0], dtype=torch.long)

    last_loss = 0.0
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        outputs = model(current, frames, actions, following, next_frames, rollout_horizon=0)
        efe = grounded_efe_supervision_loss(
            outputs, action_id=0, reward=0.1, event={"risk": 0.0, "self_caused_harm": False}
        )
        loss = (
            outputs["jepa_loss"]
            + 0.25 * efe["total_loss"]
            + 1e-4 * outputs["action_scores"].float().square().mean()
        )
        if loss.ndim != 0 or not torch.isfinite(loss):
            raise RuntimeError(f"non-finite v1 smoke loss: {loss}")
        loss.backward()
        optimizer.step()
        model.world_model.update_target()
        last_loss = float(loss.item())

    return {"status": "ok", "backend": "qixi_v1", "steps": steps, "loss": round(last_loss, 6)}


def run_training(args: argparse.Namespace) -> dict:
    if not _maybe_add_v2_path():
        raise RuntimeError(
            "qixi_v2 package not found on current branch. Merge PR #29 (v2-implementation) "
            "or set QIXI_V2_DIR to a v2-implementation checkout."
        )
    from qixi_v2.config import REFERENCE_CONFIG, load_config
    from qixi_v2.model.brain import QixiV2
    from qixi_v2.train.checkpoint import latest
    from qixi_v2.train.distributed import init_distributed
    from qixi_v2.train.trainer import Trainer

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available")

    cfg_path = args.config or str(REFERENCE_CONFIG)
    cfg = load_config(cfg_path).replace(**json.loads(args.override))
    out_dir = Path(args.ckpt_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    logging.basicConfig(level=logging.INFO)
    torch.manual_seed(cfg.seed)
    ctx = init_distributed(device)
    offloaded = cfg.offload.mode in ("windowed", "full", "ep2")
    model = QixiV2(cfg, allocate_banks=not offloaded).to(ctx.device)
    tr = Trainer(model, out_dir, ctx)

    resumed_from = None
    if args.resume and latest(tr.ck):
        resumed_from = str(tr.load())

    ckpt_path = tr.fit(args.max_steps)

    last_loss = None
    log_path = out_dir / "log.jsonl"
    if log_path.exists():
        lines = [ln for ln in log_path.read_text().splitlines() if ln.strip()]
        if lines:
            rec = json.loads(lines[-1])
            last_loss = rec.get("loss", rec.get("total"))

    metrics = {
        "backend": "qixi_v2",
        "step": int(tr.step),
        "loss": last_loss,
        "device": str(ctx.device),
        "resumed_from": resumed_from,
        "checkpoint": str(ckpt_path) if ckpt_path else None,
    }
    if ctx.rank == 0:
        (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    return metrics


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--smoke-test", action="store_true", help="run 2-step CPU smoke test")
    ap.add_argument("--ckpt-dir", default="runs/auto_train", help="checkpoint and metrics directory")
    ap.add_argument("--resume", action="store_true", help="resume from latest checkpoint if present")
    ap.add_argument("--config", default=None, help="path to v2 YAML config")
    ap.add_argument("--device", default="auto", help="cuda, cpu, or auto")
    ap.add_argument("--max-steps", type=int, default=None, help="override max training steps")
    ap.add_argument("--override", default="{}", help="JSON config overrides")
    args = ap.parse_args(argv)

    if args.smoke_test:
        res = _smoke_test_v2(steps=2) if _maybe_add_v2_path() else _smoke_test_v1(steps=2)
        print(json.dumps(res))
        return 0

    metrics = run_training(args)
    print(json.dumps(metrics))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

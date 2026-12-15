"""Stage-2 closed-loop world training using QIXI-2B and SpatialLifeWorld."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from src.qixi.world import SpatialLifeWorld
from src.qixi2b.brain import QixiNet2B
from src.qixi2b.train_utils import make_synthetic_batch, resolve_device


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True,
                        help="A consolidated QIXI-2B model state_dict checkpoint.")
    parser.add_argument("--backend", choices=["auto", "tpu", "cuda", "xla", "cpu"], default="auto")
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--learning-rate", type=float, default=1e-6)
    parser.add_argument("--output", default="artifacts/qixi_2b/stage2")
    args = parser.parse_args()
    device = resolve_device(args.backend)
    if device.type == "cpu":
        raise RuntimeError("Full QIXI-2B stage-2 optimization is not intended for CPU.")
    model = QixiNet2B()
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    state = checkpoint.get("model", checkpoint)
    model.load_state_dict(state, strict=True)
    model.to(device).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    world = SpatialLifeWorld()
    action_names = ["MOVE_N", "MOVE_S", "MOVE_E", "MOVE_W",
                    "INSPECT", "TEST", "HELP_PARTNER", "REST"]
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / "world_episodes.jsonl"

    with log_path.open("w", encoding="utf-8") as stream:
        for step in range(1, args.steps + 1):
            batch = make_synthetic_batch(device, 1, 2)
            patches, frames, action_ids, next_patches, next_frames = batch
            # Model policy selects a candidate; the hard simulator action allowlist applies.
            with torch.no_grad():
                estimate = model(patches, frames, action_ids)
                selected = int(estimate["action_probabilities"].argmax(dim=-1)[0].cpu())
            requested = action_names[selected]
            event = world.step(requested)
            # A compact consistency loss trains latent prediction on transitions.
            optimizer.zero_grad(set_to_none=True)
            outputs = model(patches, frames, action_ids, next_patches, next_frames)
            loss = outputs["jepa_loss"] + 1e-4 * outputs["action_scores"].float().square().mean()
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite stage-2 loss at step {step}")
            loss.backward()
            optimizer.step()
            model.world_model.update_target()
            stream.write(json.dumps({"step": step, "requested_action": requested,
                                     "event": event, "loss": float(loss.detach().cpu())},
                                    ensure_ascii=False) + "\n")
    torch.save({"model": model.state_dict(), "steps": args.steps},
               output_dir / "qixi2b-stage2.pt")
    print(json.dumps({"steps": args.steps, "world": world.snapshot(),
                      "checkpoint": str(output_dir / "qixi2b-stage2.pt")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

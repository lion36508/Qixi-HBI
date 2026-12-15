"""Stage-2 closed-loop training on observed SpatialLifeWorld transitions."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch

from src.qixi.world import SpatialLifeWorld
from src.qixi2b.brain import QixiNet2B
from src.qixi2b.perception_io import BytePatchPerception
from src.qixi2b.train_utils import move_runtime_buffers, resolve_device, save_rank_checkpoint
from train_stage1 import _wrap_distributed


ACTION_NAMES = ["MOVE_N", "MOVE_S", "MOVE_E", "MOVE_W",
                "INSPECT", "TEST", "HELP_PARTNER", "REST"]


def transition_reward(before: dict, after: dict, event: dict) -> float:
    """Bounded scalar utility from observed world deltas, never hidden-rule access."""
    reward = (
        4.0 * (float(after["energy"]) - float(before["energy"]))
        + 2.0 * (float(after["stability"]) - float(before["stability"]))
        + 2.0 * (float(after["partner_trust"]) - float(before["partner_trust"]))
    )
    if event.get("self_caused_harm"):
        reward -= 1.0
    if event.get("obstruction"):
        reward -= 0.1
    if event.get("inspected"):
        reward += 0.05
    return max(-1.0, min(1.0, reward))


def encode_observation(observation: dict, device: torch.device):
    description = json.dumps({
        "position": observation.get("position", {}),
        "objects": observation.get("objects", []),
        "energy": observation.get("energy", 0.0),
        "partner": observation.get("partner", {}),
    }, sort_keys=True)
    patches = BytePatchPerception.encode_utf8([description], device=device, max_patches=8)
    position = observation.get("position", {})
    partner = observation.get("partner", {})
    frame = torch.tensor([[
        float(position.get("x", 0)) / 8.0,
        float(position.get("y", 0)) / 8.0,
        float(observation.get("energy", 0.0)),
        float(partner.get("trust", 0.0)),
        float(observation.get("step", 0)) / 1000.0,
        float(len(observation.get("objects", []))) / 8.0,
    ]], dtype=torch.float32, device=device).unsqueeze(1)
    # Every four-byte patch receives the same current reference frame.
    # This keeps [B,T,6] aligned with the byte patch sequence [B,T,4].
    frame = frame.expand(-1, patches.shape[1], -1).contiguous()
    return patches, frame



def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True,
                        help="Rank-local stage-1 checkpoint file or a directory of rank checkpoint files.")
    parser.add_argument("--backend", choices=["auto", "tpu", "cuda", "xla", "cpu"], default="auto")
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--learning-rate", type=float, default=1e-6)
    parser.add_argument("--output", default="artifacts/qixi_2b/stage2")
    args = parser.parse_args()

    device = resolve_device(args.backend)
    if device.type == "cpu":
        raise RuntimeError("Full QIXI-2B stage-2 optimization is not intended for CPU.")
    rank = int(os.environ.get("RANK", "0"))
    checkpoint_path = Path(args.checkpoint)
    if checkpoint_path.is_dir():
        candidates = sorted(checkpoint_path.glob(f"stage1-rank-{rank:02d}-step-*.pt"))
        if not candidates:
            raise FileNotFoundError(f"No rank-{rank} checkpoint found in {checkpoint_path}")
        checkpoint_path = candidates[-1]
    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)

    model = QixiNet2B()
    move_runtime_buffers(model, device)
    model = _wrap_distributed(model, device)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state = checkpoint.get("model", checkpoint)
    model.load_state_dict(state, strict=True)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    world = SpatialLifeWorld()
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / f"world_episodes_rank_{rank:02d}.jsonl"

    with log_path.open("w", encoding="utf-8") as stream:
        reward_baseline = 0.0
        for step in range(1, args.steps + 1):
            current_observation = world.observe()
            current_patches, current_frames = encode_observation(current_observation, device)
            with torch.no_grad():
                policy = model(
                    current_patches, current_frames,
                    torch.zeros((1,), dtype=torch.long, device=device)
                )
                action_distribution = torch.distributions.Categorical(
                    probs=policy["action_probabilities"].float()
                )
                selected = int(action_distribution.sample()[0].cpu())
            action_name = ACTION_NAMES[selected]
            before_state = world.state()
            event = world.step(action_name)
            after_state = world.state()
            reward = transition_reward(before_state, after_state, event)
            advantage = reward - reward_baseline
            reward_baseline = 0.95 * reward_baseline + 0.05 * reward

            next_observation = world.observe()
            next_patches, next_frames = encode_observation(next_observation, device)
            action_ids = torch.tensor([selected], dtype=torch.long, device=device)

            optimizer.zero_grad(set_to_none=True)
            outputs = model(current_patches, current_frames, action_ids,
                            next_patches, next_frames)
            jepa_loss = outputs["jepa_loss"]
            if jepa_loss is None:
                raise RuntimeError("stage-2 transition loss requires a next-state target")
            selected_probability = outputs["action_probabilities"][0, selected].clamp_min(1e-8)
            policy_loss = -selected_probability.log() * torch.tensor(
                advantage, dtype=selected_probability.dtype, device=device
            )
            loss = jepa_loss + 0.1 * policy_loss + 1e-4 * outputs["action_scores"].float().square().mean()
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite stage-2 loss at step {step}")
            loss.backward()
            optimizer.step()
            model.world_model.update_target()
            stream.write(json.dumps({
                "step": step, "action": action_name, "reward": reward,
                "advantage": advantage, "event": event,
                "jepa_loss": float(jepa_loss.detach().cpu()),
                "policy_loss": float(policy_loss.detach().cpu()),
                "loss": float(loss.detach().cpu()),
            }, ensure_ascii=False) + "\n")
            if step % 20 == 0:
                torch.save({"model": model.state_dict(), "step": step},
                           output_dir / f"qixi2b-stage2-rank-{rank:02d}-step-{step:08d}.pt")

    save_rank_checkpoint(model, optimizer, output_dir, args.steps, rank)
    print(json.dumps({"rank": rank, "steps": args.steps, "world": world.snapshot(),
                      "checkpoint_directory": str(output_dir)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

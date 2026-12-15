"""Stage-2 closed-loop training on observed SpatialLifeWorld transitions."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch

from src.qixi.world import SpatialLifeWorld, WorldObject
from src.qixi2b.brain import QixiNet2B
from src.qixi2b.profiles import load_profile
from src.qixi2b.episode_engine import DynamicEpisodeEngine
from src.qixi2b.sleep_cycle import consolidate_causal_rules
from src.qixi2b.perception_io import BytePatchPerception
from src.qixi2b.train_utils import (
    load_dcp_model_checkpoint, move_runtime_buffers, resolve_device,
    save_dcp_model_checkpoint,
)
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
        "episode_id": observation.get("episode_id"),
        "goal": observation.get("goal"),
        "rule_revision": observation.get("rule_revision", 0),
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



def encode_memory_records(records: list[dict], device: torch.device):
    """Turn retrieved 3D SQLite records into raw byte/frame inputs for the model."""
    if not records:
        return None, None
    serialized = [
        {
            "kind": item["kind"], "subject": item["subject"],
            "content": item["content"], "confidence": item["confidence"],
            "coordinates": item["coordinates"],
        }
        for item in records[:16]
    ]
    description = json.dumps(serialized, sort_keys=True, ensure_ascii=False)
    patches = BytePatchPerception.encode_utf8(
        [description], device=device, max_patches=8
    )
    first = records[0]
    coords = first["coordinates"]
    frame = torch.tensor([[
        float(coords[0]), float(coords[1]), float(coords[2]),
        float(first["confidence"]), min(1.0, float(first["distance"])),
        1.0 if first["kind"] == "rule" else 0.0,
    ]], dtype=torch.float32, device=device).unsqueeze(1)
    frame = frame.expand(-1, patches.shape[1], -1).contiguous()
    return patches, frame


def unwrap_qixi_brain(model):
    """Access non-module SQLite controller methods under FSDP1 or FSDP2."""
    return getattr(model, "module", model)


def retrieve_memory_for_observation(model: QixiNet2B, observation: dict) -> list[dict]:
    """Retrieve facts plus rules relevant to this exact dynamic episode."""
    brain = unwrap_qixi_brain(model)
    if brain.permanent_store is None:
        return []
    energy = float(observation.get("energy", 0.0))
    center = (max(-1.0, min(1.0, 2.0 * energy - 1.0)), 0.0, -0.8)
    rules = brain.retrieve_permanent_memory(
        center, radius=1.5, top_k=12, kind="rule"
    )
    episode_id = str(observation.get("episode_id", ""))
    rules = [
        item for item in rules
        if item.get("verified") is True and (
            item.get("content", {}).get("conditions", {}).get("scope") == "global"
            or (
                item.get("content", {}).get("conditions", {}).get("episode_id") == episode_id
                and (
                    item.get("content", {}).get("conditions", {}).get("rule_revision")
                    == int(observation.get("rule_revision", 0))
                    or (
                        item.get("content", {}).get("conditions", {}).get("rule_revision") is None
                        and int(observation.get("rule_revision", 0)) == 0
                    )
                )
            )
        )
    ]
    facts = brain.retrieve_permanent_memory(
        center, radius=1.25, top_k=6, kind="fact"
    )
    return rules[:8] + facts[:8]


_ACTION_TO_ID = {name: index for index, name in enumerate(ACTION_NAMES)}


def apply_causal_memory_shield(
    probabilities: torch.Tensor,
    records: list[dict],
    observation: dict,
) -> torch.Tensor:
    """Mask an action only when a verified, in-scope causal rule forbids it."""
    if probabilities.ndim != 2 or probabilities.shape[-1] != len(ACTION_NAMES):
        raise ValueError("action probabilities must have shape [batch,8]")
    allowed = torch.ones_like(probabilities)
    episode_id = str(observation.get("episode_id", ""))
    visible_ids = {
        str(item.get("id"))
        for item in observation.get("objects", [])
        if item.get("id") is not None
    }
    visible_objects = observation.get("objects", [])
    for record in records:
        if record.get("kind") != "rule" or record.get("verified") is not True:
            continue
        content = record.get("content", {})
        conditions = content.get("conditions", {}) if isinstance(content, dict) else {}
        effects = content.get("effects", {}) if isinstance(content, dict) else {}
        if effects.get("outcome") != "harmful":
            continue
        scope = conditions.get("scope")
        if scope == "episode":
            if conditions.get("episode_id") != episode_id:
                continue
        elif scope != "global":
            continue
        object_id = conditions.get("object_id")
        if object_id is not None and str(object_id) not in visible_ids:
            continue
        if scope == "episode":
            rule_revision = conditions.get("rule_revision")
            current_revision = int(observation.get("rule_revision", 0))
            if rule_revision is None:
                if current_revision != 0:
                    continue
            elif int(rule_revision) != current_revision:
                continue
        distance_band = conditions.get("distance_band")
        if distance_band:
            nearest = min(
                visible_objects, key=lambda item: float(item.get("distance", 1e9)),
                default=None,
            )
            observed_band = (
                "near" if nearest is not None and float(nearest.get("distance", 1e9)) <= 1.0
                else "far" if nearest is not None else "unknown"
            )
            if observed_band != distance_band:
                continue
        forbidden = str(effects.get("forbid_action", ""))
        action_id = _ACTION_TO_ID.get(forbidden)
        if action_id is not None:
            allowed[:, action_id] = 0.0
    masked = probabilities * allowed
    totals = masked.sum(dim=-1, keepdim=True)
    original_totals = probabilities.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    return torch.where(totals > 0, masked / totals.clamp_min(1e-8),
                       probabilities / original_totals)


def save_world_resume(path: str | Path, world: SpatialLifeWorld, *,
                     step: int, reward_baseline: float,
                     affect_state: torch.Tensor | None = None) -> None:
    """Atomically persist simulator state separately from model/optimizer weights."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    state = {
        "step": int(step),
        "reward_baseline": float(reward_baseline),
        "affect_state": (
            affect_state.detach().to(device="cpu", dtype=torch.float32).tolist()
            if affect_state is not None else None
        ),
        "width": world.width,
        "height": world.height,
        "position": list(world.position),
        "object_position": [world.object.x, world.object.y],
        "partner_position": list(world.partner_position),
        "hidden_rule": world.hidden_rule,
        "flip_at": world.flip_at,
        "step_count": world.step_count,
        "energy": world.energy,
        "partner_trust": world.partner_trust,
        "stability": world.stability,
        "inspected": sorted(world.inspected),
        "episode_id": getattr(world, "episode_id", "qixi-legacy"),
        "episode_index": int(getattr(world, "episode_index", 0)),
        "goal": getattr(world, "goal", "legacy_episode"),
        "object_id": world.object.object_id,
        "object_features": dict(world.object.features),
        "rule_revision": int(getattr(world, "rule_revision", 0)),
        "rule_flipped": bool(getattr(world, "rule_flipped", False)),
        "episode_seed": getattr(world, "episode_seed", None),
        "episode_length": getattr(world, "episode_length", None),
    }
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(json.dumps(state, sort_keys=True), encoding="utf-8")
    temporary.replace(destination)


def load_world_resume(
    path: str | Path,
    *,
    expected_step: int,
    return_affect: bool = False,
    device: torch.device | str = "cpu",
) -> tuple[SpatialLifeWorld, float] | tuple[SpatialLifeWorld, float, torch.Tensor]:
    """Restore world and reward baseline, refusing mismatched checkpoint epochs."""
    source = Path(path)
    data = json.loads(source.read_text(encoding="utf-8"))
    if int(data["step"]) != int(expected_step):
        raise ValueError(
            f"world-state checkpoint step {data['step']} does not match "
            f"model/optimizer checkpoint step {expected_step}"
        )
    world = SpatialLifeWorld(
        width=int(data["width"]), height=int(data["height"]),
        start=tuple(map(int, data["position"])),
        object_position=tuple(map(int, data["object_position"])),
        partner_position=tuple(map(int, data["partner_position"])),
        initial_rule=str(data["hidden_rule"]), flip_at=int(data["flip_at"]),
        energy=float(data["energy"]),
    )
    world.object = WorldObject(
        object_id=str(data.get("object_id", world.object.object_id)),
        x=int(data["object_position"][0]),
        y=int(data["object_position"][1]),
        features=dict(data.get("object_features", world.object.features)),
    )
    world.episode_id = str(data.get("episode_id", "qixi-episode-legacy"))
    world.episode_index = int(data.get("episode_index", 0))
    world.goal = str(data.get("goal", "legacy_episode"))
    world.step_count = int(data["step_count"])
    legacy_flipped = (
        str(data["hidden_rule"]) == "safe"
        and world.step_count >= world.flip_at
    )
    world.rule_revision = int(data.get("rule_revision", 1 if legacy_flipped else 0))
    world.rule_flipped = bool(data.get("rule_flipped", world.step_count >= world.flip_at))
    if data.get("episode_seed") is not None:
        world.episode_seed = int(data["episode_seed"])
    if data.get("episode_length") is not None:
        world.episode_length = int(data["episode_length"])
    world.partner_trust = float(data["partner_trust"])
    world.stability = float(data["stability"])
    world.inspected = set(map(str, data["inspected"]))
    baseline = float(data["reward_baseline"])
    if not return_affect:
        return world, baseline
    affect_data = data.get("affect_state")
    affect = (
        torch.zeros((1, 7), dtype=torch.float32, device=device)
        if affect_data is None else
        torch.tensor(affect_data, dtype=torch.float32, device=device)
    )
    if affect.shape != (1, 7) or not torch.isfinite(affect).all():
        raise ValueError("world sidecar affect_state must be a finite [1,7] tensor")
    return world, baseline, affect


def resolve_stage2_checkpoint(
    checkpoint: str | None,
    *,
    init_from_scratch: bool,
) -> Path | None:
    """Resolve an exclusive checkpoint-vs-random-initialization choice."""
    if bool(checkpoint) == bool(init_from_scratch):
        raise ValueError(
            "pass exactly one of --checkpoint PATH or --init-from-scratch"
        )
    if init_from_scratch:
        return None
    path = Path(str(checkpoint))
    if not path.exists():
        raise FileNotFoundError(path)
    return path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", choices=["15m", "50m", "2b"], default="2b",
                        help="Model parameter profile; use the same profile when resuming a checkpoint.")
    parser.add_argument("--checkpoint", default=None,
                        help="Optional Stage-1/Stage-2 PyTorch Distributed Checkpoint directory.")
    parser.add_argument("--init-from-scratch", action="store_true",
                        help="Start world-first online learning from random weights without a Stage-1 corpus/checkpoint.")
    parser.add_argument("--backend", choices=["auto", "tpu", "cuda", "cpu"], default="auto")
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--checkpoint-every", type=int, default=1000)
    parser.add_argument("--learning-rate", type=float, default=1e-6)
    parser.add_argument("--rollout-horizon", type=int, default=3,
                        help="Candidate-action JEPA planning horizon (1..5; default 3).")
    parser.add_argument("--episode-length", type=int, default=32,
                        help="World steps per independently generated hidden-rule episode.")
    parser.add_argument("--episode-seed", type=int, default=1729,
                        help="Seed for reproducible dynamic world episodes.")
    parser.add_argument("--output", default=None,
                        help="Checkpoint directory; defaults to artifacts/qixi_<profile>/stage2.")
    args = parser.parse_args()
    args.output = args.output or f"artifacts/qixi_{args.profile}/stage2"

    device = resolve_device(args.backend)
    if device.type == "cpu":
        raise RuntimeError("Full QIXI-2B stage-2 optimization is not intended for CPU.")
    if device.type == "xla":
        raise RuntimeError("The legacy PyTorch/XLA training path is not wired in this release; use TorchTPU.")
    if args.steps < 1 or args.checkpoint_every < 1:
        raise ValueError("--steps and --checkpoint-every must be positive")
    if not 1 <= args.rollout_horizon <= 5:
        raise ValueError("--rollout-horizon must be between 1 and 5")
    if args.episode_length < 2:
        raise ValueError("--episode-length must be at least 2")
    rank = int(os.environ.get("RANK", "0"))
    checkpoint_path = resolve_stage2_checkpoint(
        args.checkpoint, init_from_scratch=args.init_from_scratch
    )
    output_dir = Path(args.output)
    if checkpoint_path is None:
        # A random-weight run must never inherit an unrelated SQLite archive,
        # previous sidecar, or stale DCP checkpoint from an older experiment.
        output_dir.mkdir(parents=True, exist_ok=True)
        if any(output_dir.iterdir()):
            raise FileExistsError(
                f"fresh --init-from-scratch requires an empty output directory: {output_dir}; "
                "choose a new --output path"
            )

    selected_profile = load_profile(args.profile)
    model = QixiNet2B(**selected_profile["model_kwargs"])
    move_runtime_buffers(model, device)
    model = _wrap_distributed(model, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    start_step = (
        0 if checkpoint_path is None
        else load_dcp_model_checkpoint(model, checkpoint_path, optimizer)
    )
    # Keep the stage-two learning-rate override while restoring Adam moments.
    for group in optimizer.param_groups:
        group["lr"] = args.learning_rate
    target_step = start_step + args.steps
    model.train()
    output_dir.mkdir(parents=True, exist_ok=True)
    def world_resume_path_for(step: int) -> Path:
        return output_dir / f"world_state_rank_{rank:02d}_step-{int(step):08d}.json"

    episode_engine = DynamicEpisodeEngine(
        seed=args.episode_seed, episode_length=args.episode_length
    )
    affect_state = torch.zeros((1, 7), dtype=torch.float32, device=device)
    if start_step > 0:
        world_resume_path = world_resume_path_for(start_step)
        if world_resume_path.exists():
            world, reward_baseline, affect_state = load_world_resume(
                world_resume_path, expected_step=start_step,
                return_affect=True, device=device,
            )
            episode_engine.resume_after(world)
        else:
            existing_sidecars = list(output_dir.glob(
                f"world_state_rank_{rank:02d}_step-*.json"
            ))
            if existing_sidecars:
                raise FileNotFoundError(
                    f"no world sidecar matches DCP step {start_step}; "
                    f"found {len(existing_sidecars)} sidecar(s) in {output_dir}"
                )
            # First stage-two run may begin from a stage-one data checkpoint.
            # Stage one has no embodied world state, so initialize a new world.
            world, reward_baseline = episode_engine.next_episode(), 0.0
    else:
        world, reward_baseline = episode_engine.next_episode(), 0.0
    # Keep one SQLite store per worker to avoid local-file write contention.
    # This store is external to the neural state_dict and follows the worker.
    brain = unwrap_qixi_brain(model)
    brain.connect_permanent_memory(output_dir / f"semantic_memory_rank_{rank:02d}.sqlite3")
    log_path = output_dir / f"world_episodes_rank_{rank:02d}.jsonl"

    last_checkpoint = None
    log_mode = "a" if start_step > 0 else "w"
    with log_path.open(log_mode, encoding="utf-8") as stream:
        for step in range(start_step + 1, target_step + 1):
            current_observation = world.observe()
            current_observation["episode_id"] = world.episode_id
            current_observation["goal"] = world.goal
            current_patches, current_frames = encode_observation(current_observation, device)
            retrieved = retrieve_memory_for_observation(model, current_observation)
            memory_patches, memory_frames = encode_memory_records(retrieved, device)
            with torch.no_grad():
                policy = model(
                    current_patches, current_frames,
                    torch.zeros((1,), dtype=torch.long, device=device),
                    external_memory_byte_patches=memory_patches,
                    external_memory_frames=memory_frames,
                    previous_affect=affect_state,
                    affect_dt=1.0,
                    rollout_horizon=args.rollout_horizon,
                )
                policy_probabilities = apply_causal_memory_shield(
                    policy["action_probabilities"], retrieved, current_observation
                )
                action_distribution = torch.distributions.Categorical(
                    probs=policy_probabilities.float()
                )
                selected = int(action_distribution.sample()[0].cpu())
            action_name = ACTION_NAMES[selected]
            before_state = world.state()
            event = world.step(action_name)
            after_state = world.state()
            reward = transition_reward(before_state, after_state, event)
            # Record action/outcome evidence in external SQLite. Object tests
            # remain scoped to this episode; invariant actions can consolidate
            # across episodes without leaking hidden object rules.
            if action_name in {"TEST", "REST", "HELP_PARTNER"}:
                nearest_object = min(
                    current_observation.get("objects", []),
                    key=lambda item: float(item.get("distance", 1e9)),
                    default=None,
                )
                conditions = {}
                subject = "agent"
                if action_name == "TEST":
                    distance = (
                        float(nearest_object.get("distance", 1e9))
                        if nearest_object is not None else 1e9
                    )
                    conditions = {
                        "object_id": nearest_object.get("id") if nearest_object else None,
                        "distance_band": "near" if distance <= 1.0 else "far" if nearest_object else "unknown",
                        "rule_revision": int(event.get(
                            "rule_revision", current_observation.get("rule_revision", 0)
                        )),
                    }
                    subject = str(conditions["object_id"] or "unknown-object")
                brain.permanent_store.record_causal_intervention(
                    f"{world.episode_id}:{world.step_count}:{action_name}",
                    episode_id=world.episode_id,
                    subject=subject,
                    action=action_name,
                    conditions=conditions,
                    energy_delta=float(after_state["energy"]) - float(before_state["energy"]),
                    stability_delta=float(after_state["stability"]) - float(before_state["stability"]),
                    trust_delta=float(after_state["partner_trust"]) - float(before_state["partner_trust"]),
                    self_caused_harm=bool(event.get("self_caused_harm")),
                )
            # Store the lived transition outside the neural weights. A single
            # observation is deliberately written with modest confidence.
            energy_after = float(after_state["energy"])
            certainty = -0.1 if event.get("self_caused_harm") else 0.0
            brain.write_permanent_fact(
                f"world-step-{step}-{action_name}",
                {"before": before_state, "action": action_name,
                 "event": event, "after": after_state},
                confidence=0.55, mx=2.0 * energy_after - 1.0,
                my=certainty, mz=-0.8,
            )
            advantage = reward - reward_baseline
            reward_baseline = 0.95 * reward_baseline + 0.05 * reward

            next_observation = world.observe()
            next_observation["episode_id"] = world.episode_id
            next_observation["goal"] = world.goal
            next_patches, next_frames = encode_observation(next_observation, device)
            action_ids = torch.tensor([selected], dtype=torch.long, device=device)

            optimizer.zero_grad(set_to_none=True)
            outputs = model(
                current_patches, current_frames, action_ids,
                next_patches, next_frames,
                external_memory_byte_patches=memory_patches,
                external_memory_frames=memory_frames,
                previous_affect=affect_state,
                affect_dt=1.0,
                harm_signal=1.0 if event.get("self_caused_harm") else 0.0,
            )
            jepa_loss = outputs["jepa_loss"]
            if jepa_loss is None:
                raise RuntimeError("stage-2 transition loss requires a next-state target")
            train_probabilities = apply_causal_memory_shield(
                outputs["action_probabilities"], retrieved, current_observation
            )
            selected_probability = train_probabilities[0, selected].clamp_min(1e-8)
            policy_loss = -selected_probability.log() * torch.tensor(
                advantage, dtype=selected_probability.dtype, device=device
            )
            loss = jepa_loss + 0.1 * policy_loss + 1e-4 * outputs["action_scores"].float().square().mean()
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite stage-2 loss at step {step}")
            loss.backward()
            optimizer.step()
            model.world_model.update_target()
            affect_state = outputs["affect"].detach()
            stream.write(json.dumps({
                "step": step, "action": action_name, "reward": reward,
                "advantage": advantage, "event": event,
                "jepa_loss": float(jepa_loss.detach().cpu()),
                "policy_loss": float(policy_loss.detach().cpu()),
                "loss": float(loss.detach().cpu()),
                "affect": affect_state[0].detach().cpu().tolist(),
                "thought_ticks": int(outputs["thought_ticks"][0].detach().cpu()),
                "surprise_score": (
                    float(outputs["surprise_score"][0].detach().cpu())
                    if outputs["surprise_score"] is not None else None
                ),
            }, ensure_ascii=False) + "\n")
            if world.step_count >= args.episode_length:
                sleep_summary = consolidate_causal_rules(
                    brain.permanent_store, min_support=2, min_confidence=0.8
                )
                stream.write(json.dumps({
                    "event": "sleep_causal_consolidation",
                    "step": step,
                    "episode_id": world.episode_id,
                    **sleep_summary,
                }, ensure_ascii=False) + "\n")
                world = episode_engine.next_episode()
                reward_baseline = 0.0
                affect_state = torch.zeros((1, 7), dtype=torch.float32, device=device)
            if step % args.checkpoint_every == 0:
                last_checkpoint = save_dcp_model_checkpoint(
                    model, output_dir, step, optimizer
                )
                save_world_resume(
                    world_resume_path_for(step), world, step=step,
                    reward_baseline=reward_baseline,
                    affect_state=affect_state,
                )

    final_checkpoint = last_checkpoint
    if final_checkpoint is None or target_step % args.checkpoint_every != 0:
        final_checkpoint = save_dcp_model_checkpoint(model, output_dir, target_step, optimizer)
    save_world_resume(
        world_resume_path_for(target_step), world, step=target_step,
        reward_baseline=reward_baseline,
        affect_state=affect_state,
    )
    memory_stats = brain.permanent_store.stats() if brain.permanent_store else {}
    brain.close_permanent_memory()
    print(json.dumps({"rank": rank, "steps_this_run": args.steps,
                      "total_step": target_step, "world": world.snapshot(),
                      "checkpoint_directory": str(final_checkpoint),
                      "checkpoint_format": "pytorch-dcp",
                      "external_memory": memory_stats}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

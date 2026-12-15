"""Stage-2 closed-loop training on observed SpatialLifeWorld transitions."""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

import torch
from torch.nn import functional as F

from src.spatial_world import SpatialLifeWorld, WorldObject
from src.qixi2b.brain import QixiNet2B
from src.qixi2b.actions import ACTION_NAMES
from src.qixi2b.profiles import load_profile
from src.qixi2b.episode_engine import DynamicEpisodeEngine
from src.qixi2b.sleep_cycle import consolidate_causal_rules
from src.qixi2b.runtime import (
    apply_verified_memory_shield,
    appraisal_signals_from_event,
    encode_agent_observation,
    encode_memory_records as encode_runtime_memory_records,
    retrieve_verified_memory,
)
from src.qixi2b.train_utils import (
    load_dcp_model_checkpoint, move_runtime_buffers, resolve_device,
    save_dcp_model_checkpoint,
)
from train_stage1 import _wrap_distributed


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


def grounded_efe_supervision_loss(
    outputs: dict,
    action_id: int,
    reward: float,
    event: dict,
) -> dict[str, torch.Tensor]:
    """Supervise the selected action's EFE heads from observed transition data.

    Targets: observed utility for preference, binary adverse-event occurrence
    for risk, detached JEPA prediction surprise for ambiguity, and successful
    inspection for epistemic value. Fractional event risk remains severity
    metadata, not a fractional binary-classifier target.
    """
    if not isinstance(event, dict):
        raise TypeError("event must be a dictionary")
    if isinstance(action_id, bool) or not isinstance(action_id, int):
        raise ValueError("action_id must be an integer in [0,7]")
    if not 0 <= action_id < len(ACTION_NAMES):
        raise ValueError("action_id must be an integer in [0,7]")

    if isinstance(reward, bool):
        raise ValueError("reward target must be finite")
    try:
        reward_value = float(reward)
    except (TypeError, ValueError) as exc:
        raise ValueError("reward target must be finite") from exc
    if not math.isfinite(reward_value):
        raise ValueError("reward target must be finite")
    raw_risk = event.get("risk", 0.0)
    if isinstance(raw_risk, bool):
        raise ValueError("event risk target must be finite and in [0,1]")
    try:
        observed_risk = float(0.0 if raw_risk is None else raw_risk)
    except (TypeError, ValueError) as exc:
        raise ValueError("event risk target must be finite and in [0,1]") from exc
    if not math.isfinite(observed_risk) or not 0.0 <= observed_risk <= 1.0:
        raise ValueError("event risk target must be finite and in [0,1]")
    # The risk head predicts the probability of any adverse event. Keep the
    # environment's fractional risk value as severity in the raw event/log,
    # but train the classifier and its calibration metrics on binary outcomes.
    risk_occurred = (
        event.get("self_caused_harm") is True
        or event.get("obstruction") is True
        or event.get("collision") is True
        or observed_risk > 0.0
    )
    risk_target_value = 1.0 if risk_occurred else 0.0
    information_gain = (
        1.0 if event.get("inspected") not in (None, False, "") else 0.0
    )

    def selected_head(name: str) -> torch.Tensor:
        value = outputs.get(name)
        if not isinstance(value, torch.Tensor) or value.shape != (1, len(ACTION_NAMES)):
            raise ValueError(f"outputs[{name!r}] must have shape [1,8]")
        selected = value[0, action_id]
        if not torch.isfinite(selected):
            raise ValueError(f"outputs[{name!r}] selected value must be finite")
        return selected

    risk_logit = selected_head("risk_logits")
    preference_value = selected_head("preference")
    ambiguity_logit = selected_head("ambiguity_logits")
    epistemic_logit = selected_head("epistemic_logits")
    device, dtype = risk_logit.device, risk_logit.dtype

    surprise = outputs.get("surprise_score")
    if surprise is None:
        ambiguity_target = torch.zeros((), device=device, dtype=dtype)
    else:
        if not isinstance(surprise, torch.Tensor) or surprise.numel() != 1:
            raise ValueError("surprise_score must be a scalar or one-element tensor")
        if not torch.isfinite(surprise).all():
            raise ValueError("surprise_score must be finite")
        ambiguity_target = (
            surprise.detach().to(device=device, dtype=dtype)
            .reshape(()).clamp(0.0, 1.0)
        )

    risk_target = torch.tensor(risk_target_value, device=device, dtype=dtype)
    preference_target = torch.tensor(
        max(-1.0, min(1.0, reward_value)), device=device, dtype=dtype
    )
    epistemic_target = torch.tensor(information_gain, device=device, dtype=dtype)

    risk_loss = F.binary_cross_entropy_with_logits(risk_logit, risk_target)
    preference_loss = F.smooth_l1_loss(preference_value, preference_target)
    ambiguity_loss = F.binary_cross_entropy_with_logits(
        ambiguity_logit, ambiguity_target
    )
    epistemic_loss = F.binary_cross_entropy_with_logits(
        epistemic_logit, epistemic_target
    )
    total_loss = (
        0.5 * risk_loss
        + 0.5 * preference_loss
        + 0.25 * ambiguity_loss
        + 0.25 * epistemic_loss
    )
    return {
        "total_loss": total_loss,
        "risk_loss": risk_loss,
        "preference_loss": preference_loss,
        "ambiguity_loss": ambiguity_loss,
        "epistemic_loss": epistemic_loss,
        "risk_target": risk_target.detach(),
        "preference_target": preference_target.detach(),
        "ambiguity_target": ambiguity_target.detach(),
        "epistemic_target": epistemic_target.detach(),
    }


def encode_observation(observation: dict, device: torch.device):
    """Shared runtime/training observation encoding."""
    return encode_agent_observation(observation, device=device, max_patches=8)


def encode_memory_records(records: list[dict], device: torch.device):
    """Shared runtime/training external semantic-memory encoding."""
    return encode_runtime_memory_records(
        records, device=device, max_patches=8
    )



def unwrap_qixi_brain(model):
    """Access non-module SQLite controller methods under FSDP1 or FSDP2."""
    return getattr(model, "module", model)


def retrieve_memory_for_observation(model: QixiNet2B, observation: dict) -> list[dict]:
    """Use the same verified memory filter as standalone inference."""
    brain = unwrap_qixi_brain(model)
    return retrieve_verified_memory(brain.permanent_store, observation)


def apply_causal_memory_shield(
    probabilities: torch.Tensor,
    records: list[dict],
    observation: dict,
) -> torch.Tensor:
    """Shared fail-closed shield retained for Stage-2 training compatibility."""
    masked, _matched = apply_verified_memory_shield(
        probabilities, records, observation
    )
    return masked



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
        "depth": world.depth,
        "position": list(world.position),
        "object_position": [world.object.x, world.object.y, world.object.z],
        "partner_position": list(world.partner_position),
        "terrain_heights": dict(world.terrain_heights),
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
        "last_event_feedback": world.observe().get("last_event", {}),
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
        start=tuple(map(float, data["position"])),
        object_position=tuple(map(float, data["object_position"])),
        partner_position=tuple(map(float, data["partner_position"])),
        terrain_heights={
            str(key): float(value)
            for key, value in data.get("terrain_heights", {}).items()
        },
        initial_rule=str(data["hidden_rule"]), flip_at=int(data["flip_at"]),
        energy=float(data["energy"]),
    )
    world.object = WorldObject(
        object_id=str(data.get("object_id", world.object.object_id)),
        x=int(data["object_position"][0]),
        y=int(data["object_position"][1]),
        features=dict(data.get("object_features", world.object.features)),
        z=float(data["object_position"][2]) if len(data["object_position"]) > 2
          else world.object.z,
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
    feedback = data.get("last_event_feedback", {})
    if isinstance(feedback, dict):
        world.last_event = dict(feedback)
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
    # Checkpoints are recovery points, not persistent fast-memory archives.
    # Clear legacy non-zero memory buffers immediately after any resume.
    if start_step > 0:
        unwrap_qixi_brain(model).memory.clear_transient()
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
                last_event = current_observation.get("last_event", {})
                policy = model(
                    current_patches, current_frames,
                    None,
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
            is_movement_collision = (
                action_name in {"MOVE_N", "MOVE_S", "MOVE_E", "MOVE_W"}
                and bool(event.get("collision"))
            )
            if action_name in {"TEST", "REST", "HELP_PARTNER"} or is_movement_collision:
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
                        "distance_band": "near" if distance <= 1.25 else "far" if nearest_object else "unknown",
                        "rule_revision": int(event.get(
                            "rule_revision", current_observation.get("rule_revision", 0)
                        )),
                    }
                    subject = str(conditions["object_id"] or "unknown-object")
                elif is_movement_collision:
                    conditions = {
                        "collision_type": str(event.get("collision_type", "unknown")),
                        "agent_position": [
                            float(before_state["x"]), float(before_state["y"]),
                            float(before_state["z"]),
                        ],
                        "rule_revision": int(event.get(
                            "rule_revision", current_observation.get("rule_revision", 0)
                        )),
                    }
                    if event.get("collision_type") == "object":
                        collided_id = event.get("collision_with")
                        conditions["object_id"] = (
                            str(collided_id) if collided_id is not None else None
                        )
                        conditions["distance_band"] = "near"
                        subject = str(collided_id or "unknown-object")
                    else:
                        subject = str(event.get("collision_type", "collision"))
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
            appraisal = appraisal_signals_from_event(event)
            outputs = model(
                current_patches, current_frames, action_ids,
                next_patches, next_frames,
                external_memory_byte_patches=memory_patches,
                external_memory_frames=memory_frames,
                previous_affect=affect_state,
                affect_dt=1.0,
                **appraisal,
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
            efe_supervision = grounded_efe_supervision_loss(
                outputs, selected, reward, event
            )
            loss = (
                jepa_loss
                + 0.1 * policy_loss
                + 0.25 * efe_supervision["total_loss"]
                + 1e-4 * outputs["action_scores"].float().square().mean()
            )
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
                "efe_risk_loss": float(efe_supervision["risk_loss"].detach().cpu()),
                "efe_preference_loss": float(efe_supervision["preference_loss"].detach().cpu()),
                "efe_ambiguity_loss": float(efe_supervision["ambiguity_loss"].detach().cpu()),
                "efe_epistemic_loss": float(efe_supervision["epistemic_loss"].detach().cpu()),
                "efe_risk_target": float(efe_supervision["risk_target"].cpu()),
                "efe_preference_target": float(efe_supervision["preference_target"].cpu()),
                "efe_ambiguity_target": float(efe_supervision["ambiguity_target"].cpu()),
                "efe_epistemic_target": float(efe_supervision["epistemic_target"].cpu()),
                "loss": float(loss.detach().cpu()),
                "affect": affect_state[0].detach().cpu().tolist(),
                "thought_ticks": int(outputs["thought_ticks"][0].detach().cpu()),
                "cortical_stages_used": int(
                    outputs["cortical_stages_used"][0].detach().cpu()
                ),
                "cortical_halted": bool(
                    outputs["cortical_halted"][0].detach().cpu()
                ),
                "surprise_score": (
                    float(outputs["surprise_score"][0].detach().cpu())
                    if outputs["surprise_score"] is not None else None
                ),
                "fast_memory_writes": int(
                    outputs["fast_memory_write_count"].detach().cpu().item()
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
                # The repeated intervention evidence has now been offered to
                # Sleep/SQLite; discard episode-local FP32 fast weights before
                # introducing the next hidden-rule episode.
                brain.memory.clear_transient()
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

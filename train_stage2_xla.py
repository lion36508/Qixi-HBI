"""Single-chip TorchTPU Stage-2 training with rotating parameter windows.

This path targets a single TPU device (for example Colab TPU v5e-1). It keeps
all BF16 model weights resident, activates gradients for one parameter window,
stores factored optimizer statistics on CPU, and checkpoints to a mounted hub.
It measures HBM at runtime; it does not hard-code or promise a memory ceiling.
"""
from __future__ import annotations

import argparse
import gc
from contextlib import contextmanager
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import torch
from torch.nn import functional as F

from src.qixi.actions import ACTION_NAMES
from src.qixi.hub_layout import step0_path as hub_step0_path, verify_step0_manifest
from src.qixi.async_memory_writer import AsyncSQLiteExperienceWriter
from src.qixi.brain import QixiNet2B
from src.qixi.evolutionary_priors import PriorState
from src.qixi.permanent_memory import SQLiteSemanticMemory
from src.qixi.profiles import load_profile
from src.qixi.sleep_cycle import consolidate_causal_rules
from src.qixi.train_utils import move_runtime_buffers
from src.voxel_physics_world import (
    BatchedEpisodePrefetcher, VoxelEpisodeEngine, VoxelPhysicsWorld,
)
from src.qixi.xla_training import (
    FactoredAdafactor,
    build_rotation_windows,
    export_optimizer_state,
    import_optimizer_state,
    set_active_window,
)
from train_stage2 import (
    apply_causal_memory_shield,
    encode_memory_records,
    encode_observation,
    grounded_efe_supervision_loss,
    transition_reward,
)


@contextmanager
def static_policy_mode(model: torch.nn.Module):
    """Policy selection under the SAME static graph as training.

    Previously this enabled data-dependent adaptive inference (variable
    ticks/stages + .item() host syncs) inside every training step, forcing
    XLA recompiles and contradicting the fixed-shape claim. Policy forward
    now runs eval-mode but with static_training=True and fixed train_ticks,
    so shapes never change between policy and optimizer forwards.
    """
    was_training = model.training
    thought_core = model.thought_core
    was_static_training = bool(thought_core.static_training)
    model.eval()
    thought_core.static_training = True
    try:
        yield
    finally:
        model.train(was_training)
        thought_core.static_training = was_static_training


# Backwards-compatible alias (old name described the removed behavior).
adaptive_policy_mode = static_policy_mode


class TorchTPURuntimeAdapter:
    """Adapter around supported torch.accelerator APIs for a single TPU."""

    def __init__(self, torch_module: Any = torch) -> None:
        self.torch = torch_module

    def device_type(self) -> str:
        accelerator = self.torch.accelerator.current_accelerator(check_available=True)
        return "" if accelerator is None else str(accelerator.type).upper()

    def global_runtime_device_count(self) -> int:
        return int(self.torch.accelerator.device_count())

    def addressable_device_count(self) -> int:
        return int(self.torch.accelerator.device_count())

    def device(self) -> torch.device:
        return self.torch.device("tpu")

    def mark_step(self) -> None:
        self.torch.accelerator.synchronize()

    def device_hw(self, device: torch.device) -> str:
        return str(self.torch.tpu.get_device_properties(device).name)

    def get_memory_info(self, device: torch.device) -> dict[str, int]:
        free_bytes, total_bytes = self.torch.accelerator.get_memory_info()
        return {
            "bytes_used": max(0, int(total_bytes) - int(free_bytes)),
            "bytes_limit": int(total_bytes),
            "peak_bytes_used": int(self.torch.accelerator.max_memory_allocated()),
        }


def tpu_preflight():
    """Require TorchTPU and one TPU before allocating the QIXI model."""
    try:
        import torch_tpu
    except ImportError as exc:
        raise RuntimeError(
            "TorchTPU is missing. Run Colab Cell 2; it installs torch_tpu==0.2.0. "
            "This runner does not use the legacy XLA package."
        ) from exc
    try:
        runtime = TorchTPURuntimeAdapter(torch)
        device_type = runtime.device_type()
        global_count = runtime.global_runtime_device_count()
        local_count = runtime.addressable_device_count()
    except Exception as exc:
        raise RuntimeError(
            "TorchTPU could not initialize. Select Runtime > Change runtime type > TPU, "
            "reconnect, and rerun Cell 2. No QIXI model has been allocated."
        ) from exc
    if device_type != "TPU":
        raise RuntimeError(
            f"Expected a TPU runtime, detected {device_type or 'no accelerator'}. "
            "Select Runtime > Change runtime type > TPU, reconnect, then rerun Cell 2."
        )
    if global_count != 1 or local_count != 1:
        raise RuntimeError(
            f"Expected exactly one TPU device, got local={local_count}, global={global_count}."
        )
    device = runtime.device()
    if device.type != "tpu":
        raise RuntimeError(f"TorchTPU returned unexpected device {device!s}.")
    return torch_tpu, runtime, None, runtime, device


def cast_model_for_single_tpu(model: torch.nn.Module) -> None:
    """Use BF16 for the resident network and FP32 for the compact prior controller."""
    for name, parameter in model.named_parameters():
        dtype = (
            torch.float32
            if name.startswith("planner_affect.priors.")
            else torch.bfloat16
        )
        if parameter.dtype != dtype:
            parameter.data = parameter.data.to(dtype=dtype)
        parameter.grad = None


def _cpu_state_dict(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {
        name: value.detach().cpu().clone()
        for name, value in model.state_dict().items()
    }


def _save_world_sidecar(
    path: Path,
    world: VoxelPhysicsWorld,
    *,
    step: int,
    reward_baseline: float,
    affect_state: torch.Tensor,
    prior_state: PriorState,
) -> None:
    payload = {
        "step": int(step),
        "reward_baseline": float(reward_baseline),
        "affect_state": affect_state.detach().float().cpu().tolist(),
        "prior_state": prior_state.to_dict(),
        "voxel_state": world.sidecar_state(),
    }
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, sort_keys=True, allow_nan=False),
        encoding="utf-8",
    )
    temporary.replace(path)


def _load_world_sidecar(
    path: Path,
    *,
    expected_step: int,
    prior_core,
    device: torch.device,
) -> tuple[VoxelPhysicsWorld, float, torch.Tensor, PriorState]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if int(payload.get("step", -1)) != int(expected_step):
        raise ValueError("world sidecar step does not match the model checkpoint")
    world_data = payload.get("voxel_state")
    if not isinstance(world_data, dict):
        raise ValueError("checkpoint sidecar is missing voxel_state")
    world = VoxelPhysicsWorld(
        episode_seed=int(world_data["episode_seed"]),
        episode_index=int(world_data["episode_index"]),
        episode_length=int(world_data["episode_length"]),
        width=len(world_data["grid"][0][0]),
        height=len(world_data["grid"][0]),
        depth=len(world_data["grid"]),
    )
    world.restore_sidecar_state(world_data)
    affect = torch.as_tensor(
        payload["affect_state"], device=device, dtype=torch.float32
    )
    if affect.shape != (1, 7) or not torch.isfinite(affect).all():
        raise ValueError("checkpoint affect_state must be finite [1,7]")
    prior_state = PriorState.from_dict(
        payload["prior_state"], d_model=prior_core.d_latent,
        device=device, batch_size=1,
    )
    return world, float(payload["reward_baseline"]), affect, prior_state


def _compile_samples(metrics) -> int | None:
    """TorchTPU exposes no stable public scalar equivalent of XLA CompileTime samples."""
    return None


def _memory_telemetry(runtime, device) -> dict[str, float | None]:
    try:
        info = runtime.get_memory_info(device)
        # New PyTorch/XLA releases expose byte counters; older releases used
        # kb_free/kb_total. Report the runtime's allocatable limit, not physical
        # silicon HBM, which has reserved runtime capacity.
        if "bytes_used" in info and "bytes_limit" in info:
            used = float(info["bytes_used"])
            limit = float(info["bytes_limit"])
            peak = float(info.get("peak_bytes_used", used))
        elif "kb_free" in info and "kb_total" in info:
            limit = float(info["kb_total"]) * 1024.0
            used = max(0.0, float(info["kb_total"]) - float(info["kb_free"])) * 1024.0
            peak = used
        else:
            raise KeyError("unrecognized TorchTPU memory info schema")
        return {
            "hbm_used_gib": used / (1024.0 ** 3),
            "hbm_limit_gib": limit / (1024.0 ** 3),
            "hbm_peak_gib": peak / (1024.0 ** 3),
        }
    except Exception:
        return {"hbm_used_gib": None, "hbm_limit_gib": None, "hbm_peak_gib": None}


def _save_checkpoint(
    *,
    model,
    output_dir: Path,
    step: int,
    profile: str,
    window_states: dict[str, dict[str, dict[str, Any]]],
    active_window: str,
    world: VoxelPhysicsWorld,
    reward_baseline: float,
    affect_state: torch.Tensor,
    prior_state: PriorState,
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / f"step-{int(step):08d}.pt"
    temp_path = checkpoint_path.with_suffix(".pt.tmp")
    payload = {
        "format": "qixi-xla-rotating-v1",
        "profile": profile,
        "step": int(step),
        "model": _cpu_state_dict(model),
        "optimizer_states": window_states,
        "active_window": str(active_window),
    }
    torch.save(payload, temp_path)
    temp_path.replace(checkpoint_path)
    sidecar = output_dir / f"world-state-{int(step):08d}.json"
    _save_world_sidecar(
        sidecar, world, step=step, reward_baseline=reward_baseline,
        affect_state=affect_state, prior_state=prior_state,
    )
    latest = {
        "format": "qixi-xla-rotating-v1",
        "profile": profile,
        "step": int(step),
        "checkpoint": checkpoint_path.name,
        "world_sidecar": sidecar.name,
    }
    latest_tmp = output_dir / "latest_state.json.tmp"
    latest_tmp.write_text(json.dumps(latest, indent=2), encoding="utf-8")
    latest_tmp.replace(output_dir / "latest_state.json")
    return checkpoint_path


def _prune_checkpoint_history(output_dir: Path, *, keep_last: int = 2) -> None:
    """Retain the latest and previous full model snapshots after pointer commit."""
    if int(keep_last) < 1:
        raise ValueError("keep_last must be positive")
    checkpoints = sorted(
        output_dir.glob("step-*.pt"),
        key=lambda path: int(path.stem.split("-", 1)[1]),
        reverse=True,
    )
    for obsolete in checkpoints[int(keep_last):]:
        step_name = obsolete.stem.removeprefix("step-")
        obsolete.unlink(missing_ok=True)
        (output_dir / f"world-state-{step_name}.json").unlink(missing_ok=True)


def _load_latest(
    output_dir: Path,
    *,
    profile: str,
    model,
    prior_core,
    device: torch.device,
):
    latest_path = output_dir / "latest_state.json"
    if not latest_path.exists():
        return None
    latest = json.loads(latest_path.read_text(encoding="utf-8"))
    if latest.get("format") != "qixi-xla-rotating-v1":
        raise ValueError("unsupported latest_state.json format")
    if latest.get("profile") != profile:
        raise ValueError(
            f"checkpoint profile {latest.get('profile')!r} does not match {profile!r}"
        )
    checkpoint_path = output_dir / str(latest["checkpoint"])
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if payload.get("format") != "qixi-xla-rotating-v1":
        raise ValueError("unsupported single-TPU checkpoint format")
    if payload.get("profile") != profile:
        raise ValueError("checkpoint profile metadata mismatch")
    if int(payload.get("step", -1)) != int(latest["step"]):
        raise ValueError("checkpoint and latest_state step metadata disagree")
    model.load_state_dict(payload["model"], strict=True)
    world, reward_baseline, affect_state, prior_state = _load_world_sidecar(
        output_dir / str(latest["world_sidecar"]),
        expected_step=int(latest["step"]),
        prior_core=prior_core,
        device=device,
    )
    return (
        int(payload["step"]),
        world,
        reward_baseline,
        affect_state,
        prior_state,
        payload.get("optimizer_states", {}),
        str(payload.get("active_window", "")),
    )


def run(args: argparse.Namespace) -> int:
    torch_tpu, tpu_runtime, tpu_metrics, runtime_info, device = tpu_preflight()
    profile = load_profile(args.profile)
    if args.profile != "2b" and not args.allow_compact:
        raise ValueError("single-chip Colab master defaults to the 2b profile; pass --allow-compact for tests.")
    if (
        args.steps < 1 or args.checkpoint_every_steps < 1
        or args.checkpoint_minutes <= 0 or args.keep_checkpoints < 1
        or args.memory_write_queue < 1
    ):
        raise ValueError("steps/checkpoint intervals/retention must be positive")

    hub = Path(args.hub_dir).expanduser().resolve()
    step0_path = hub_step0_path(hub)
    if not step0_path.is_file():
        raise FileNotFoundError(
            f"Missing Step-0 model {step0_path}; run the notebook's build cell first."
        )
    output_dir = hub / "checkpoints"
    output_dir.mkdir(parents=True, exist_ok=True)
    if not args.resume and any(output_dir.iterdir()):
        raise FileExistsError(
            f"Cannot start a fresh run in non-empty checkpoint folder {output_dir}."
        )

    model = QixiNet2B(**profile["model_kwargs"])
    cast_model_for_single_tpu(model)
    if args.resume and (output_dir / "latest_state.json").exists():
        resumed = _load_latest(
            output_dir, profile=args.profile, model=model,
            prior_core=model.planner_affect.priors, device=torch.device("cpu"),
        )
    else:
        if any(output_dir.iterdir()) and not (output_dir / "latest_state.json").exists():
            raise FileExistsError(
                f"{output_dir} contains partial checkpoint files without latest_state.json; "
                "inspect or move them rather than overwriting."
            )
        verify_step0_manifest(hub)  # SHA-256 gate before trusting Step-0
        initial_payload = torch.load(step0_path, map_location="cpu", weights_only=True)
        if initial_payload.get("profile") != args.profile:
            raise ValueError("Step-0 profile mismatch.")
        model.load_state_dict(initial_payload["model"], strict=True)
        del initial_payload
        resumed = None

    model.to(device)
    if resumed is not None:
        affect_state = affect_state.to(device=device, dtype=torch.float32)
        prior_state = PriorState(**{
            name: getattr(prior_state, name).to(device=device)
            for name in prior_state.__dataclass_fields__
        })
    model.train()
    model.thought_core.static_training = True
    model.thought_core.train_ticks = 4
    move_runtime_buffers(model, device)
    brain = model
    (hub / "memory_vault").mkdir(parents=True, exist_ok=True)
    memory_database = hub / "memory_vault" / "permanent_3d.sqlite3"
    brain.connect_permanent_memory(str(memory_database))
    memory_writer = AsyncSQLiteExperienceWriter(
        memory_database, max_queue=args.memory_write_queue
    )
    import atexit
    atexit.register(
        lambda writer: (
            writer.close() if not writer._closed else None
        ),
        memory_writer,
    )
    episode_engine = VoxelEpisodeEngine(
        seed=args.episode_seed, episode_length=args.episode_length
    )
    if resumed is None:
        start_step = 0
        world = episode_engine.next_episode()
        reward_baseline = 0.0
        affect_state = torch.zeros((1, 7), device=device, dtype=torch.float32)
        prior_state = brain.planner_affect.priors.init_state(1, device, torch.float32)
        window_states: dict[str, dict[str, dict[str, Any]]] = {}
        previous_window = ""
    else:
        (
            start_step, world, reward_baseline, affect_state,
            prior_state, window_states, previous_window,
        ) = resumed
        episode_engine.resume_after(world)

    # The producer generates the next deterministic worlds on a bounded CPU
    # queue. SQLite writes and model inference remain on the main thread.
    prefetcher = BatchedEpisodePrefetcher(episode_engine, max_prefetch=2)
    import atexit
    atexit.register(prefetcher.close)
    world.persist_hidden_laws(brain.permanent_store)
    # Capture BEFORE rotation freezes 5/6 of parameters; the summary must
    # report the model's trainable count, not the final active window's.
    design_trainable_parameters = int(sum(
        parameter.numel() for parameter in model.parameters()
        if parameter.requires_grad
    ))
    windows = build_rotation_windows(model)
    rotation = [(name, entries) for name, entries in windows.items() if entries]
    if not rotation:
        raise RuntimeError("rotation produced no trainable parameter windows")
    target_step = start_step + args.steps
    log_path = hub / "logs" / "tpu-training.jsonl"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_mode = "a" if start_step > 0 else "w"
    checkpoint_interval = float(args.checkpoint_minutes) * 60.0
    last_checkpoint_time = time.monotonic()
    last_checkpoint_path = None
    nan_count = 0
    started = time.monotonic()
    last_report_time = started

    with log_path.open(log_mode, encoding="utf-8") as stream:
        for step in range(start_step + 1, target_step + 1):
            window_index = (step - 1) % len(rotation)
            active_window_name, active_named_parameters = rotation[window_index]
            set_active_window(model, windows, active_window_name)
            active_parameters = [parameter for _, parameter in active_named_parameters]
            optimizer = FactoredAdafactor(active_parameters, lr=args.learning_rate)
            import_optimizer_state(
                optimizer,
                active_named_parameters,
                window_states.get(active_window_name),
            )

            current_observation = world.observe()
            patches, frames = encode_observation(current_observation, device)
            records = [
                *brain.permanent_store.query_3d_neighborhood(
                    tuple(world.position), radius=3.5, top_k=8, kind="rule"
                ),
                *brain.permanent_store.query_3d_neighborhood(
                    tuple(world.position), radius=3.5, top_k=8, kind="fact"
                ),
            ]
            memory_patches, memory_frames = encode_memory_records(records, device)

            # Policy sampling is read-only and uses the same static graph
            # shapes as the optimizer forward (no adaptive early-exit).
            with static_policy_mode(model), torch.no_grad():
                last_event = current_observation.get("last_event", {})
                policy = model(
                    patches, frames, None,
                    external_memory_byte_patches=memory_patches,
                    external_memory_frames=memory_frames,
                    previous_affect=affect_state,
                    affect_dt=1.0,
                    rollout_horizon=0,
                    prior_state=prior_state,
                    update_prior_state=False,
                    # The previous transition was already folded into this
                    # PriorState by the preceding training forward.
                    partner_delta=None,
                    actual_ok=None,
                )
                tpu_runtime.mark_step()
                policy_probabilities = apply_causal_memory_shield(
                    policy["action_probabilities"], records, current_observation
                )
                clean_gate = float((1.0 - policy["disgust"][0]).detach().cpu())
                distribution = torch.distributions.Categorical(
                    probs=policy_probabilities.float()
                )
                selected_action = int(distribution.sample()[0].cpu())

            action_name = ACTION_NAMES[selected_action]
            before_state = world.state()
            event = world.step(action_name)
            after_state = world.state()
            reward = transition_reward(before_state, after_state, event)
            observed_collision = (
                action_name in {"MOVE_N", "MOVE_S", "MOVE_E", "MOVE_W"}
                and bool(event.get("collision"))
            )
            if clean_gate > 0.5 and (
                action_name in {"INSPECT", "TEST", "HELP_PARTNER", "REST"}
                or observed_collision
            ):
                conditions = {
                    "block": str(event.get("inspected_block", event.get("test", "unknown"))),
                    "collision_type": str(event.get("collision_type", "none")),
                    "risk_band": "high" if float(event.get("risk", 0.0)) >= 0.5 else "low",
                }
                memory_writer.record_causal_intervention(
                    event_key=f"{world.episode_id}:{world.step_count}:{action_name}",
                    episode_id=world.episode_id,
                    subject=str(
                        event.get("inspected_block")
                        or event.get("collision_type")
                        or "voxel-world"
                    ),
                    action=action_name,
                    conditions=conditions,
                    energy_delta=float(after_state["energy"]) - float(before_state["energy"]),
                    stability_delta=float(after_state["stability"]) - float(before_state["stability"]),
                    trust_delta=float(after_state["partner_trust"]) - float(before_state["partner_trust"]),
                    self_caused_harm=bool(event.get("self_caused_harm")),
                )
            if clean_gate > 0.5:
                memory_writer.put_fact(
                    f"voxel-step-{step}-{action_name}",
                    {"before": before_state, "action": action_name,
                     "event": event, "after": after_state},
                    confidence=0.55 * clean_gate,
                    mx=2.0 * float(after_state["energy"]) - 1.0,
                    my=-0.1 if event.get("self_caused_harm") else 0.0,
                    mz=-0.8,
                )

            next_observation = world.observe()
            next_patches, next_frames = encode_observation(next_observation, device)
            action_ids = torch.tensor([selected_action], dtype=torch.long, device=device)
            appraisal = {
                "harm_signal": float(bool(event.get("self_caused_harm"))),
                "prosocial_signal": float(bool(event.get("partner_helped"))),
                "success_signal": float(bool(event.get("success"))),
                "obstruction_signal": float(bool(event.get("obstruction"))),
            }
            optimizer.zero_grad(set_to_none=True)
            outputs = model(
                patches, frames, action_ids,
                next_patches, next_frames,
                external_memory_byte_patches=memory_patches,
                external_memory_frames=memory_frames,
                previous_affect=affect_state,
                affect_dt=1.0,
                rollout_horizon=0,
                prior_state=prior_state,
                update_prior_state=True,
                partner_delta=(
                    float(after_state["partner_trust"]) - float(before_state["partner_trust"])
                    if abs(float(after_state["partner_trust"]) - float(before_state["partner_trust"])) > 1e-8
                    else None
                ),
                actual_ok=float(bool(
                    event.get("success") or event.get("partner_helped")
                    or event.get("inspected") or event.get("test") == "energy_increased"
                )),
                **appraisal,
            )
            jepa_loss = outputs["jepa_loss"]
            if jepa_loss is None:
                raise RuntimeError("TorchTPU world training needs a next-state JEPA target")
            train_probabilities = apply_causal_memory_shield(
                outputs["action_probabilities"], records, current_observation
            )
            selected_probability = train_probabilities[0, selected_action].clamp_min(1e-8)
            advantage = reward - reward_baseline
            policy_loss = -selected_probability.log() * torch.tensor(
                advantage, device=device, dtype=selected_probability.dtype
            )
            efe = grounded_efe_supervision_loss(
                outputs, selected_action, reward, event
            )
            loss = (
                jepa_loss
                + 0.10 * policy_loss
                + 0.25 * efe["total_loss"]
                + 0.05 * outputs["calibration_loss"]
                + 0.05 * outputs["allostasis_loss"]
                + 0.05 * outputs["tom_loss"]
                + 1e-4 * outputs["action_scores"].float().square().mean()
                + 0.01 * outputs["router_aux_loss"]
            )
            finite_outputs = (
                loss, outputs["jepa_loss"], outputs["boredom"],
                outputs["disgust"], outputs["safe_eta"],
                outputs["sys1_gate"], outputs["tick_budget"],
            )
            if any(not bool(torch.isfinite(value).all().detach().cpu()) for value in finite_outputs):
                nan_count += 1
                # Weights are still pre-update here. Persist an emergency
                # checkpoint + event record before stopping, so a NaN never
                # silently discards the run.
                memory_writer.flush()
                _save_checkpoint(
                    model=model, output_dir=output_dir,
                    step=max(start_step, step - 1), profile=args.profile,
                    window_states=window_states,
                    active_window=active_window_name,
                    world=world, reward_baseline=reward_baseline,
                    affect_state=affect_state, prior_state=prior_state,
                )
                stream.write(json.dumps({
                    "event": "non_finite_stop", "step": step,
                    "nan_count": nan_count,
                }) + "\n")
                stream.flush()
                raise FloatingPointError(
                    f"non-finite TorchTPU training value at step {step}; "
                    f"emergency checkpoint saved at step {max(start_step, step - 1)}"
                )
            loss.backward()
            optimizer.step()
            tpu_runtime.mark_step()
            window_states[active_window_name] = export_optimizer_state(
                optimizer, active_named_parameters
            )
            del optimizer
            if step % 10 == 0:
                gc.collect()
            model.world_model.update_target()
            tpu_runtime.mark_step()
            prior_state = outputs["next_prior_state"]
            affect_state = outputs["affect"].detach()
            reward_baseline = 0.95 * reward_baseline + 0.05 * reward

            if step % 10 == 0 or step == target_step:
                memory_writer.flush()
                sqlite_stats = brain.permanent_store.stats()
            else:
                sqlite_stats = None

            row = {
                "step": step,
                "active_window": active_window_name,
                "action": action_name,
                "reward": reward,
                "loss": float(loss.detach().cpu()),
                "jepa_loss": float(jepa_loss.detach().cpu()),
                "boredom": float(outputs["boredom"][0].detach().cpu()),
                "learning_progress": float(outputs["learning_progress"][0].detach().cpu()),
                "disgust": float(outputs["disgust"][0].detach().cpu()),
                "safe_eta": float(outputs["safe_eta"][0].detach().cpu()),
                "coupled_bond": float(outputs["coupled_bond"][0].detach().cpu()),
                "calibrated_conf": float(outputs["calibrated_conf"][0].detach().cpu()),
                "sys1_gate": float(outputs["sys1_gate"][0].detach().cpu()),
                "tick_budget": float(outputs["tick_budget"][0].detach().cpu()),
                "thought_ticks": int(outputs["thought_ticks"][0].detach().cpu()),
                "active_spike_pct": float(outputs["active_spike_pct"].detach().cpu()),
                "nan_count": nan_count,
                "causal_rules": (
                    int(sqlite_stats["verified_rules"]) if sqlite_stats is not None else None
                ),
                "causal_edges": (
                    int(sqlite_stats["causal_edges"]) if sqlite_stats is not None else None
                ),
            }
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            stream.flush()

            now = time.monotonic()
            due_by_steps = step % args.checkpoint_every_steps == 0
            due_by_time = now - last_checkpoint_time >= checkpoint_interval
            checkpoint_due = due_by_steps or due_by_time or step == target_step

            if step % 10 == 0 or step == target_step:
                memory = _memory_telemetry(tpu_runtime, device)
                seconds = max(1e-6, now - last_report_time)
                report = {
                    **row,
                    **memory,
                    "tpu_compile_samples": _compile_samples(tpu_metrics),
                    "steps_per_sec": 10.0 / seconds if step % 10 == 0 else 1.0 / seconds,
                }
                print(json.dumps(report, ensure_ascii=False, allow_nan=False), flush=True)
                last_report_time = now

            if world.step_count >= args.episode_length:
                memory_writer.flush()
                sleep = consolidate_causal_rules(
                    brain.permanent_store, min_support=2, min_confidence=0.8
                )
                stream.write(json.dumps({
                    "event": "sleep",
                    "step": step,
                    "episode_id": world.episode_id,
                    "verified_causal_rules": int(
                        brain.permanent_store.stats()["verified_rules"]
                    ),
                    **sleep,
                }, ensure_ascii=False) + "\n")
                stream.flush()
                brain.memory.clear_transient()
                prior_state = brain.planner_affect.priors.reset_episode(prior_state)
                world = prefetcher.get(timeout=120.0)
                world.persist_hidden_laws(brain.permanent_store)
                reward_baseline = 0.0
                affect_state = torch.zeros((1, 7), device=device, dtype=torch.float32)

            # Checkpoint after Sleep/episode rollover so model, recurrent prior
            # state, and the next world sidecar all describe the same boundary.
            if checkpoint_due:
                memory_writer.flush()
                # Commit SQLite evidence before publishing latest_state.json so
                # the model/world pointer never outruns its durable memory vault.
                memory_connection = brain.permanent_store.connection
                memory_connection.commit()
                try:
                    memory_connection.execute("PRAGMA wal_checkpoint(FULL)")
                except Exception:
                    pass
                last_checkpoint_path = _save_checkpoint(
                    model=model, output_dir=output_dir,
                    step=step, profile=args.profile,
                    window_states=window_states,
                    active_window=active_window_name,
                    world=world, reward_baseline=reward_baseline,
                    affect_state=affect_state, prior_state=prior_state,
                )
                _prune_checkpoint_history(
                    output_dir, keep_last=args.keep_checkpoints
                )
                last_checkpoint_time = time.monotonic()

    prefetcher.close()
    memory_writer.close()
    if last_checkpoint_path is None:
        last_checkpoint_path = _save_checkpoint(
            model=model, output_dir=output_dir,
            step=target_step, profile=args.profile,
            window_states=window_states,
            active_window=rotation[(target_step - 1) % len(rotation)][0],
            world=world, reward_baseline=reward_baseline,
            affect_state=affect_state, prior_state=prior_state,
        )
    summary = {
        "device": str(device),
        "runtime_device_type": runtime_info.device_type(),
        "runtime_global_devices": int(runtime_info.global_runtime_device_count()),
        "profile": args.profile,
        "steps_this_run": args.steps,
        "total_step": target_step,
        "checkpoint": str(last_checkpoint_path),
        "model_parameters": int(sum(parameter.numel() for parameter in model.parameters())),
        "trainable_parameters": design_trainable_parameters,
        "memory": _memory_telemetry(tpu_runtime, device),
        "sqlite": brain.permanent_store.stats(),
        "voxel_world": world.snapshot(),
        "elapsed_seconds": time.monotonic() - started,
        "warning": "HBM peak and full convergence must be measured on this live runtime; CI cannot certify them.",
    }
    brain.close_permanent_memory()
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--hub-dir", required=True)
    parser.add_argument("--profile", choices=("15m", "50m", "2b"), default="2b")
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--checkpoint-every-steps", type=int, default=100)
    parser.add_argument("--checkpoint-minutes", type=float, default=15.0)
    parser.add_argument("--keep-checkpoints", type=int, default=2)
    parser.add_argument("--memory-write-queue", type=int, default=256)
    parser.add_argument("--episode-length", type=int, default=32)
    parser.add_argument("--episode-seed", type=int, default=1729)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--allow-compact", action="store_true")
    args = parser.parse_args()
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())

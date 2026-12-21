"""Single-chip TorchTPU Stage-2 training: batched voxel episodes, rotating windows.

Wake steps B parallel voxel episodes (fixed --batch-size, default 8, static
shapes) per optimizer step. At episode boundaries: Idle replays the
highest-surprise unresolved transitions with a Fisher/EWC penalty, then
Sleep consolidates causal rules and Fisher anchors.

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
from src.qixi.backup_system import EmergencySaveHook, PingPongBackup
from src.qixi.curriculum import (DEFAULT_MIX, evolutionary_episode,
                                 language_item, logic_items, validate_mix,
                                 verify_logic_item)
from src.qixi.hardware import assert_peak_within_budget
from src.qixi.hub_layout import step0_path as hub_step0_path, verify_step0_manifest
from src.qixi.perception_io import BytePatchPerception
from src.qixi.async_memory_writer import AsyncSQLiteExperienceWriter
from src.qixi.brain import QixiNet2B
from src.qixi.evolutionary_priors import PriorState
from src.qixi.permanent_memory import SQLiteSemanticMemory
from src.qixi.profiles import load_profile
from src.qixi.sleep_cycle import (
    FisherConsolidator, ReplayTransition, SurpriseReplayBuffer,
    consolidate_causal_rules, idle_deliberation,
)
from src.qixi.train_utils import move_runtime_buffers
from src.voxel_physics_world import (
    BatchedEpisodePrefetcher, VoxelEpisodeEngine, VoxelPhysicsWorld,
)
from src.qixi.xla_training import (
    DEFAULT_BATCH_SIZE,
    FactoredAdafactor,
    build_rotation_windows,
    cpu_snapshot,
    export_optimizer_state,
    import_optimizer_state,
    set_active_window,
    training_objective,
)
from src.qixi.runtime import (
    encode_agent_observations,
    encode_memory_records_batch,
)
from train_stage2 import (
    apply_causal_memory_shield,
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


class CudaRuntimeAdapter:
    """Same interface as TorchTPURuntimeAdapter for a single CUDA GPU (T4).

    Peak VRAM is the real torch.cuda.max_memory_allocated counter, reset at
    ignition start, so the <13.5 GiB blueprint budget is measured, not
    promised.
    """

    def __init__(self, torch_module: Any = torch) -> None:
        self.torch = torch_module
        if not self.torch.cuda.is_available():
            raise RuntimeError(
                "CUDA ignition requested but no CUDA GPU is available. "
                "Select Runtime > Change runtime type > T4 GPU in Colab, "
                "reconnect, and rerun. No QIXI model has been allocated.")
        self.torch.cuda.reset_peak_memory_stats()

    def device_type(self) -> str:
        return "CUDA"

    def global_runtime_device_count(self) -> int:
        return int(self.torch.cuda.device_count())

    def addressable_device_count(self) -> int:
        return int(self.torch.cuda.device_count())

    def device(self) -> torch.device:
        return self.torch.device("cuda", 0)

    def mark_step(self) -> None:
        self.torch.cuda.synchronize()

    def device_hw(self, device: torch.device) -> str:
        return str(self.torch.cuda.get_device_properties(device).name)

    def get_memory_info(self, device: torch.device) -> dict[str, int]:
        free_bytes, total_bytes = self.torch.cuda.mem_get_info(device)
        return {
            "bytes_used": max(0, int(total_bytes) - int(free_bytes)),
            "bytes_limit": int(total_bytes),
            "peak_bytes_used": int(
                self.torch.cuda.max_memory_allocated(device)),
        }


class CpuRuntimeAdapter:
    """Device-agnostic core on CPU; scaled-profile tests only (blueprint:
    no heavy 2B backprop on CPU, enforced by --allow-compact in run())."""

    def device_type(self) -> str:
        return "CPU"

    def global_runtime_device_count(self) -> int:
        return 1

    def addressable_device_count(self) -> int:
        return 1

    def device(self) -> torch.device:
        return torch.device("cpu")

    def mark_step(self) -> None:
        pass

    def device_hw(self, device: torch.device) -> str:
        return "CPU"

    def get_memory_info(self, device: torch.device) -> dict[str, int]:
        return {"bytes_used": 0, "bytes_limit": 0, "peak_bytes_used": 0}


def curriculum_domains_for_step(step: int, batch_size: int,
                                mix: dict[str, float] | None = None) -> list[str]:
    """Deterministic per-row domain quota honouring the blueprint mix.

    Rows rotate through physics/logic/evolutionary/language so over any
    window the proportions track 35/35/20/10 without RNG drift; every row
    is real training signal through the same objective (physics rows are
    voxel transitions, other rows are verifiable curriculum bytes whose
    next-state target is the verified answer/signal continuation).
    """
    mix = validate_mix(mix or DEFAULT_MIX)
    # Cumulative quota: rows assigned up to this step track the mix
    # exactly over time, so rounding never starves a domain (batch 8
    # would otherwise pin evolutionary at 1/8 = 12.5%, not 20%).
    import math as _math
    counts = {}
    assigned = 0
    for name in ("physics", "logic", "evolutionary"):
        upto = _math.floor(step * mix[name] * batch_size + 1e-9)
        before = _math.floor((step - 1) * mix[name] * batch_size + 1e-9)
        counts[name] = max(0, min(batch_size - assigned, upto - before))
        assigned += counts[name]
    counts["language"] = batch_size - assigned
    domains: list[str] = []
    for name in ("physics", "logic", "evolutionary", "language"):
        domains.extend([name] * counts[name])
    rotate = (int(step) - 1) % batch_size if batch_size else 0
    return domains[rotate:] + domains[:rotate]


def _curriculum_row(domain: str, seed: int) -> dict[str, Any]:
    """One verifiable curriculum row: prompt bytes -> answer bytes."""
    if domain == "logic":
        item = next(logic_items(seed, 1))
        verified = verify_logic_item(item)
        return {"domain": domain, "kind": item.kind,
                "prompt": item.prompt.encode(), "answer": item.answer.encode(),
                "reward": 1.0 if verified else -1.0, "verified": verified,
                "partner_delta": 0.0, "actual_ok": 1.0 if verified else 0.0,
                "appraisal": {"harm_signal": 0.0, "prosocial_signal": 0.0,
                              "success_signal": 1.0 if verified else 0.0,
                              "obstruction_signal": 0.0}}
    if domain == "language":
        item = language_item(seed)
        return {"domain": domain, "kind": item.kind,
                "prompt": item.prompt.encode(), "answer": item.answer.encode(),
                "reward": 0.5, "verified": True,
                "partner_delta": 0.0, "actual_ok": 1.0,
                "appraisal": {"harm_signal": 0.0, "prosocial_signal": 0.0,
                              "success_signal": 1.0,
                              "obstruction_signal": 0.0}}
    if domain == "evolutionary":
        kind = ("noisy_tv", "poison", "betrayal")[seed % 3]
        episode = evolutionary_episode(seed, kind)
        if kind == "betrayal":
            prompt = ("partner:" + ",".join(episode["partner"][:16])).encode()
            answer = b"defect:trust_down"
            partner_delta, reward = -1.0, -0.5
            appraisal = {"harm_signal": 1.0, "prosocial_signal": 0.0,
                         "success_signal": 0.0, "obstruction_signal": 1.0}
        elif kind == "poison":
            signal = episode["signal"]
            prompt = ("signal:" + ",".join(f"{v:.2f}" for v in signal[:8])).encode()
            answer = b"outlier:reject"
            partner_delta, reward = 0.0, 0.5
            appraisal = {"harm_signal": 1.0, "prosocial_signal": 0.0,
                         "success_signal": 0.0, "obstruction_signal": 1.0}
        else:
            signal = episode["signal"]
            prompt = ("noise:" + ",".join(f"{v:.2f}" for v in signal[:8])).encode()
            answer = b"unlearnable:ignore"
            partner_delta, reward = 0.0, 0.0
            appraisal = {"harm_signal": 0.0, "prosocial_signal": 0.0,
                         "success_signal": 0.0, "obstruction_signal": 0.0}
        return {"domain": domain, "kind": kind, "prompt": prompt,
                "answer": answer, "reward": reward, "verified": True,
                "partner_delta": partner_delta, "actual_ok": 0.0,
                "appraisal": appraisal}
    raise ValueError(f"not a curriculum-byte domain: {domain!r}")


def _overwrite_curriculum_rows(
    patches: torch.Tensor,
    frames: torch.Tensor,
    indices: list[int],
    payloads: list[bytes],
    device: torch.device,
) -> None:
    """Overwrite curriculum rows' patches (payload bytes) and zero frames.

    Bit-identical to the per-row loop (``patches[i] = encode_bytes(
    [payload], device=device, max_patches=8)[0]; frames[i] = 0.0``),
    but the payloads are host bytes: one host ``encode_bytes`` for all
    rows, one transfer, one ``index_copy_`` and one ``index_fill_``
    sharing a single index tensor, instead of a small host->device
    tensor creation plus a device slice copy per row, twice per step
    (prompts, then answers).
    """
    if not indices:
        return
    encoded = BytePatchPerception.encode_bytes(
        payloads, device="cpu", max_patches=8
    ).to(device=device)
    rows = torch.tensor(indices, dtype=torch.long, device=device)
    patches.index_copy_(0, rows, encoded)
    frames.index_fill_(0, rows, 0.0)


# Canonical appraisal order: world rows and curriculum rows
# (``dict(row["appraisal"])``) both carry exactly these keys, but the
# helper reads by name so dict insertion order can never permute rows.
_APPRAISAL_KEYS = (
    "harm_signal", "prosocial_signal", "success_signal",
    "obstruction_signal",
)


def _step_input_tensors(
    selected_actions: list[int],
    appraisals: list[dict[str, float]],
    partner_deltas: list[float],
    actual_oks: list[float],
    device: torch.device,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Training-step host inputs: one transfer per dtype, not seven.

    All seven per-step values (sampled actions, four appraisal signals,
    partner trust delta, verified-outcome flag) are host data, yet the
    old step built each with its own ``torch.tensor(..., device=device)``
    -- seven small host->device creations before every training forward
    on TPU/CUDA, after the observation/memory/curriculum encodes were
    already batched to one transfer per tensor. The six float rows are
    stacked into one host float32 tensor and transferred once; the model
    receives contiguous row views of it (same keys, [B] shapes, float32
    dtype and bit-identical values as the per-tensor construction --
    nothing downstream mutates these signals in place). The long action
    ids are the second and only other transfer.

    Lengths and appraisal keys are validated explicitly: the old code
    let a mismatched length fail obscurely inside the model (or, for a
    key missing from ``appraisals[0]``, silently drop that signal).
    """
    batch = len(selected_actions)
    lengths = {
        "selected_actions": batch,
        "appraisals": len(appraisals),
        "partner_deltas": len(partner_deltas),
        "actual_oks": len(actual_oks),
    }
    if batch == 0 or len(set(lengths.values())) != 1:
        raise ValueError(
            f"step inputs must share one non-zero batch length: {lengths}")
    for index, appraisal in enumerate(appraisals):
        if set(appraisal) != set(_APPRAISAL_KEYS):
            raise ValueError(
                f"appraisals[{index}] keys {sorted(appraisal)} != "
                f"{sorted(_APPRAISAL_KEYS)}")
    floats = torch.tensor(
        [[float(appraisal[key]) for appraisal in appraisals]
         for key in _APPRAISAL_KEYS]
        + [list(partner_deltas), list(actual_oks)],
        dtype=torch.float32,
    ).to(device=device)
    actions = torch.tensor(
        selected_actions, dtype=torch.long).to(device=device)
    signals = {
        key: floats[row] for row, key in enumerate(_APPRAISAL_KEYS)}
    signals["partner_delta"] = floats[len(_APPRAISAL_KEYS)]
    signals["actual_ok"] = floats[len(_APPRAISAL_KEYS) + 1]
    return actions, signals


def _window_grad_report(named_parameters) -> dict[str, Any]:
    """Nonzero/NaN gradient evidence for the active rotation window.

    Runs after every backward, so it must not sync or copy per tensor.
    The previous loop materialized a full FP32 copy of every gradient
    plus full-size bool copies (isfinite, != 0) and a full FP32 square
    -- a ~286 MiB transient for the largest 37.5M-element tensor -- and
    forced up to three host syncs per tensor (39-96 per step for a
    13-32 tensor window), each draining the TPU async queue. Scalar
    reductions need none of that: amax/amin propagate NaN (both finite
    iff every element is, and either non-zero iff some element is). The
    squared norm streams fixed 2M-element chunks (8 MiB FP32): a plain
    vector_norm(dtype=float32) on a BF16 gradient materializes a
    full-size FP32 cast internally, which the profiler test caught.
    The per-tensor [finite, nonzero, norm_sq] rows are stacked and moved to
    host in ONE transfer; non-finite tensors are counted and excluded
    from nonzero/norm, exactly as before.
    """
    named = list(named_parameters)
    rows: dict[torch.device, list[torch.Tensor]] = {}
    with_grad = 0
    for _name, parameter in named:
        grad = parameter.grad
        if grad is None:
            continue
        with_grad += 1
        values = grad.detach()
        if values.is_sparse:
            values = values.coalesce().values()
        if values.numel() == 0:
            row = torch.tensor([1.0, 0.0, 0.0], device=values.device)
        else:
            high, low = values.amax(), values.amin()
            finite = torch.isfinite(high) & torch.isfinite(low)
            nonzero = finite & ((high != 0) | (low != 0))
            # Slice along dim 0 (views, even when non-contiguous; a
            # reshape(-1) of a non-contiguous gradient would copy it
            # whole). Each chunk's FP32 cast is at most 8 MiB.
            chunked_norm_sq = torch.zeros(
                (), device=values.device, dtype=torch.float32)
            if values.ndim == 0:
                chunked_norm_sq = values.float().square().reshape(())
            else:
                per_row = max(1, values.numel() // values.shape[0])
                rows_per_chunk = max(1, (1 << 21) // per_row)
                for start in range(0, values.shape[0], rows_per_chunk):
                    chunk = values[start:start + rows_per_chunk]
                    chunked_norm_sq = chunked_norm_sq + (
                        chunk.float().square().sum())
            norm_sq = torch.where(
                finite, chunked_norm_sq,
                torch.zeros((), device=values.device, dtype=torch.float32))
            row = torch.stack([
                finite.float(), nonzero.float(), norm_sq.reshape(())])
        rows.setdefault(values.device, []).append(row)
    nonzero_count = nan_tensors = 0
    norm_sq_total = 0.0
    for device_rows in rows.values():
        # One stacked transfer per device (one device in the trainer).
        for finite_flag, nonzero_flag, norm_sq in (
                torch.stack(device_rows).cpu().tolist()):
            nan_tensors += 0 if finite_flag else 1
            nonzero_count += int(nonzero_flag)
            norm_sq_total += norm_sq
    return {"tensors": len(named), "with_grad": with_grad,
            "nonzero_grad_tensors": nonzero_count,
            "nan_grad_tensors": nan_tensors,
            "grad_norm": norm_sq_total ** 0.5}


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
    # Blueprint: episode-local working_slots/fast_state are zeroed before
    # save so raw experience never sticks to the checkpointed weights.
    # Each tensor is copied exactly once (cpu_snapshot); episodic buffers
    # are allocated as CPU zeros directly, so their contents are never
    # transferred off device just to be thrown away.
    snapshot: dict[str, torch.Tensor] = {}
    for name, value in model.state_dict().items():
        if name.endswith("working_slots") or name.endswith("fast_state"):
            snapshot[name] = torch.zeros(
                value.shape, dtype=value.dtype, device="cpu")
        else:
            snapshot[name] = cpu_snapshot(value)
    return snapshot


def _link_or_resave(source: Path, tmp: Path, payload: Any) -> str:
    """Place an identical copy of the just-saved checkpoint at ``tmp``.

    The step file and the ping-pong slot hold byte-identical payloads in
    the same hub directory. Serializing the ~4 GB payload a second time
    doubles the save window in which a Colab disconnect can interrupt it,
    so hardlink when the filesystem allows (instant, no I/O; pruning the
    step file or replacing the slot later only drops one link). Drive
    FUSE mounts reject hardlinks, so there we fall back to the previous
    behaviour: serialize the in-RAM payload again.
    """
    try:
        os.link(source, tmp)
        return "link"
    except OSError:
        torch.save(payload, tmp)
        return "resave"


def _save_world_sidecar(
    path: Path,
    worlds: list[VoxelPhysicsWorld],
    *,
    step: int,
    reward_baselines: list[float],
    affect_state: torch.Tensor,
    prior_state: PriorState,
) -> None:
    if len(worlds) != len(reward_baselines) or not worlds:
        raise ValueError("sidecar needs one reward baseline per world")
    payload = {
        "step": int(step),
        "batch_size": len(worlds),
        "reward_baselines": [float(value) for value in reward_baselines],
        "affect_state": affect_state.detach().float().cpu().tolist(),
        "prior_state": prior_state.to_dict(),
        "voxel_states": [world.sidecar_state() for world in worlds],
    }
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, sort_keys=True, allow_nan=False),
        encoding="utf-8",
    )
    temporary.replace(path)


def _restore_world(world_data: dict) -> VoxelPhysicsWorld:
    world = VoxelPhysicsWorld(
        episode_seed=int(world_data["episode_seed"]),
        episode_index=int(world_data["episode_index"]),
        episode_length=int(world_data["episode_length"]),
        width=len(world_data["grid"][0][0]),
        height=len(world_data["grid"][0]),
        depth=len(world_data["grid"]),
    )
    world.restore_sidecar_state(world_data)
    return world


def _load_world_sidecar(
    path: Path,
    *,
    expected_step: int,
    prior_core,
    device: torch.device,
) -> tuple[list[VoxelPhysicsWorld], list[float], torch.Tensor, PriorState]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if int(payload.get("step", -1)) != int(expected_step):
        raise ValueError("world sidecar step does not match the model checkpoint")
    # Pre-Phase-C sidecars hold one world; they resume as batch_size=1 only.
    world_datas = payload.get("voxel_states")
    if world_datas is None and isinstance(payload.get("voxel_state"), dict):
        world_datas = [payload["voxel_state"]]
        baselines = [float(payload["reward_baseline"])]
    else:
        baselines = [float(value) for value in payload["reward_baselines"]]
    if not isinstance(world_datas, list) or not world_datas \
            or len(world_datas) != len(baselines):
        raise ValueError("checkpoint sidecar is missing voxel_states")
    worlds = [_restore_world(data) for data in world_datas]
    batch_size = len(worlds)
    affect = torch.as_tensor(
        payload["affect_state"], device=device, dtype=torch.float32
    )
    if affect.shape != (batch_size, 7) or not torch.isfinite(affect).all():
        raise ValueError(f"checkpoint affect_state must be finite [{batch_size},7]")
    prior_state = PriorState.from_dict(
        payload["prior_state"], d_model=prior_core.d_latent,
        device=device, batch_size=batch_size,
    )
    return worlds, baselines, affect, prior_state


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


def _all_finite(tensors) -> bool:
    """Finite check over several device tensors with ONE host transfer.

    Checking each tensor with its own .cpu() forced a host sync per tensor
    (7 per wake step for the loss guard alone); on TPU every sync drains
    the async queue, so the checks cost more than the arithmetic.
    """
    flags = torch.stack([
        torch.isfinite(tensor).all() for tensor in tensors
    ])
    return bool(flags.all().cpu())


def _policy_gates_and_finite(policy, probabilities) -> tuple[list[float], bool]:
    """Clean gates + policy finiteness in one device->host transfer."""
    gates = (1.0 - policy["disgust"]).detach().float().reshape(-1)
    finite = torch.isfinite(probabilities).all().float().reshape(1)
    values = torch.cat([gates, finite]).cpu().tolist()
    return values[:-1], bool(values[-1])


# Scalar/mean metrics logged per wake step, in row order. Kept as data so
# _step_metrics can fetch every value (plus per-episode surprises) with a
# single stacked transfer instead of one .cpu() sync per metric.
_STEP_METRIC_MEANS = (
    "boredom", "learning_progress", "disgust", "safe_eta",
    "coupled_bond", "calibrated_conf", "sys1_gate", "tick_budget",
)


def _step_metrics(outputs, loss) -> tuple[dict[str, float], list[float]]:
    """Per-step log metrics + surprises from ONE device->host transfer."""
    surprises = outputs["surprise_score"].detach().float().reshape(-1)
    scalars = torch.stack([
        loss.detach().float().reshape(()),
        outputs["jepa_loss"].detach().float().reshape(()),
        *[outputs[name].detach().float().mean() for name in _STEP_METRIC_MEANS],
        outputs["thought_ticks"].detach().float().mean(),
        outputs["active_spike_pct"].detach().float().reshape(()),
    ])
    values = torch.cat([scalars, surprises]).cpu().tolist()
    metrics = {
        "loss": values[0],
        "jepa_loss": values[1],
        **{name: values[2 + index]
           for index, name in enumerate(_STEP_METRIC_MEANS)},
        "thought_ticks": int(values[2 + len(_STEP_METRIC_MEANS)]),
        "active_spike_pct": values[3 + len(_STEP_METRIC_MEANS)],
    }
    return metrics, values[4 + len(_STEP_METRIC_MEANS):]


def _replay_cpu_copies(
    stacked: dict[str, torch.Tensor],
) -> dict[str, list[torch.Tensor]]:
    """Per-episode CPU copies of stacked [B,...] tensors, one transfer each.

    Slicing on device then calling .cpu() per episode per tensor meant
    6*B host syncs per wake step (48 at the default batch of 8). Moving
    each stacked tensor once and slicing/cloning on CPU keeps the exact
    same [1,...] replay payloads with 6 transfers total.
    """
    copies: dict[str, list[torch.Tensor]] = {}
    for name, tensor in stacked.items():
        batch = tensor.detach().cpu()
        copies[name] = [batch[index:index + 1].clone()
                        for index in range(batch.shape[0])]
    return copies


def _save_checkpoint(
    *,
    model,
    output_dir: Path,
    step: int,
    profile: str,
    window_states: dict[str, dict[str, dict[str, Any]]],
    active_window: str,
    worlds: list[VoxelPhysicsWorld],
    reward_baselines: list[float],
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
        sidecar, worlds, step=step, reward_baselines=reward_baselines,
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
    # Blueprint zero-data-loss layer: ping-pong slot_A/slot_B with SHA-256
    # pointer, full living-state sidecars, SQLite snapshot, milestones.
    hub = output_dir.parent
    backup = PingPongBackup(hub)
    sqlite_path = hub / "memory_vault" / "permanent_3d.sqlite3"
    backup.save(
        step=int(step),
        write_checkpoint=lambda tmp: _link_or_resave(
            checkpoint_path, tmp, payload),
        training_state={"profile": profile, "active_window": str(active_window),
                        "format": "qixi-xla-rotating-v1"},
        prior_state={name: getattr(prior_state, name).detach().cpu().tolist()
                     for name in prior_state.__dataclass_fields__},
        sqlite_path=sqlite_path if sqlite_path.is_file() else None)
    backup.append_metric({"event": "checkpoint", "step": int(step),
                          "profile": profile})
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
    worlds, reward_baselines, affect_state, prior_state = _load_world_sidecar(
        output_dir / str(latest["world_sidecar"]),
        expected_step=int(latest["step"]),
        prior_core=prior_core,
        device=device,
    )
    return (
        int(payload["step"]),
        worlds,
        reward_baselines,
        affect_state,
        prior_state,
        payload.get("optimizer_states", {}),
        str(payload.get("active_window", "")),
    )


def run(args: argparse.Namespace, device_kind: str = "tpu") -> int:
    device_kind = str(device_kind).lower()
    if device_kind == "tpu":
        torch_tpu, tpu_runtime, tpu_metrics, runtime_info, device = tpu_preflight()
    elif device_kind == "cuda":
        tpu_runtime = runtime_info = CudaRuntimeAdapter()
        tpu_metrics = None
        device = tpu_runtime.device()
    elif device_kind == "cpu":
        if not args.allow_compact:
            raise ValueError(
                "CPU device is for scaled-profile tests only; blueprint "
                "forbids heavy backprop on CPU (use T4 ignition / TPU).")
        tpu_runtime = runtime_info = CpuRuntimeAdapter()
        tpu_metrics = None
        device = tpu_runtime.device()
    else:
        raise ValueError(f"unknown device_kind {device_kind!r}")
    profile = load_profile(args.profile)
    if args.profile != "2b" and not args.allow_compact:
        raise ValueError("single-chip Colab master defaults to the 2b profile; pass --allow-compact for tests.")
    batch_size = int(args.batch_size)
    if (
        args.steps < 1 or args.checkpoint_every_steps < 1
        or args.checkpoint_minutes <= 0 or args.keep_checkpoints < 1
        or args.memory_write_queue < 1 or batch_size < 1
        or args.replay_capacity < batch_size or args.fisher_strength < 0
    ):
        raise ValueError("steps/checkpoint intervals/retention/batch must be positive")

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
    resume_decision = PingPongBackup(hub).resolve_resume(
        step0_path=step0_path)
    slot_resume = None
    if (args.resume and not (output_dir / "latest_state.json").exists()
            and resume_decision.source in ("slot_A", "slot_B")
            and resume_decision.checkpoint_path is not None):
        # Auto-resume from the verified ping-pong slot (SHA checked by
        # resolve_resume); worlds restart fresh, weights/optimizer/prior
        # state continue from the slot.
        payload = torch.load(resume_decision.checkpoint_path,
                             map_location="cpu", weights_only=True)
        if payload.get("profile") not in (None, args.profile):
            raise ValueError("ping-pong slot profile mismatch")
        model.load_state_dict(payload["model"], strict=True)
        slot_resume = payload
    if slot_resume is not None:
        resumed = None
    elif args.resume and (output_dir / "latest_state.json").exists():
        resumed = _load_latest(
            output_dir, profile=args.profile, model=model,
            prior_core=model.planner_affect.priors, device=torch.device("cpu"),
        )
    else:
        if (any(output_dir.iterdir())
                and not (output_dir / "latest_state.json").exists()
                and resume_decision.source not in ("slot_A", "slot_B")):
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

    episode_engine = VoxelEpisodeEngine(
        seed=args.episode_seed, episode_length=args.episode_length
    )
    if slot_resume is not None:
        start_step = int(slot_resume.get("step", resume_decision.step))
        worlds = [episode_engine.next_episode() for _ in range(batch_size)]
        reward_baselines = [0.0] * batch_size
        affect_state = torch.zeros((batch_size, 7), dtype=torch.float32)
        prior_state = model.planner_affect.priors.init_state(
            batch_size, "cpu", torch.float32)
        prior_path = (resume_decision.slot_dir / "prior_state.json"
                      if resume_decision.slot_dir else None)
        if prior_path is not None and prior_path.is_file():
            try:
                prior_state = PriorState.from_dict(
                    json.loads(prior_path.read_text(encoding="utf-8")),
                    d_model=model.planner_affect.priors.d_latent,
                    device=torch.device("cpu"), batch_size=batch_size)
            except Exception:
                pass  # fresh prior state; weights/optimizer still resume
        window_states = slot_resume.get("optimizer_states", {})
    elif resumed is None:
        start_step = 0
        worlds = [episode_engine.next_episode() for _ in range(batch_size)]
        reward_baselines = [0.0] * batch_size
        affect_state = torch.zeros((batch_size, 7), dtype=torch.float32)
        prior_state = model.planner_affect.priors.init_state(
            batch_size, "cpu", torch.float32)
        window_states: dict[str, dict[str, dict[str, Any]]] = {}
    else:
        (start_step, worlds, reward_baselines, affect_state,
         prior_state, window_states, _previous_window) = resumed
        if len(worlds) != batch_size:
            raise ValueError(
                f"checkpoint batch_size {len(worlds)} != --batch-size {batch_size}; "
                "batch size is fixed for a run (static XLA shapes)"
            )
        episode_engine.resume_after(
            max(worlds, key=lambda world: world.episode_index))

    model.to(device)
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
        lambda writer: (writer.close() if not writer._closed else None),
        memory_writer,
    )
    # Producer generates next deterministic worlds on a bounded CPU queue.
    prefetcher = BatchedEpisodePrefetcher(
        episode_engine, max_prefetch=max(2, batch_size))
    atexit.register(prefetcher.close)
    for world in worlds:
        world.persist_hidden_laws(brain.permanent_store)
    # Capture BEFORE rotation freezes 5/6 of parameters; the summary must
    # report the model's trainable count, not the final active window's.
    design_trainable_parameters = int(sum(
        parameter.numel() for parameter in model.parameters()
        if parameter.requires_grad
    ))
    # Fisher anchors: CPU BF16 copy of every trainable tensor (~3.8 GB at
    # 2B). Built before rotation freezes windows. Fisher/anchors reset on
    # resume (not checkpointed; checkpointing them would add ~3.8 GB).
    fisher = FisherConsolidator(model)
    replay_buffer = SurpriseReplayBuffer(capacity=args.replay_capacity)
    windows = build_rotation_windows(model)
    rotation = [(name, entries) for name, entries in windows.items() if entries]
    if not rotation:
        raise RuntimeError("rotation produced no trainable parameter windows")
    idle_window_cursor = 0
    target_step = start_step + args.steps
    log_path = hub / "logs" / f"{device_kind}-training.jsonl"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_mode = "a" if start_step > 0 else "w"
    checkpoint_interval = float(args.checkpoint_minutes) * 60.0
    last_checkpoint_time = time.monotonic()
    last_checkpoint_path = None
    nan_count = 0
    consecutive_nonfinite = 0
    window_grad_report: dict[str, dict[str, Any]] = {}
    domain_counts: dict[str, int] = {}
    loss_first = loss_final = jepa_first = jepa_final = None
    priors_final: dict[str, float] = {}
    started = time.monotonic()
    last_report_time = started

    def shield_rows(probabilities, records_per_world, observations):
        return torch.cat([
            apply_causal_memory_shield(
                probabilities[index:index + 1], records_per_world[index],
                observations[index])
            for index in range(batch_size)
        ], dim=0)

    emergency = EmergencySaveHook()
    emergency.__enter__()
    with log_path.open(log_mode, encoding="utf-8") as stream:
        def nonfinite_skip(step: int, kind: str) -> bool:
            """Skip a transient non-finite step; stop only if it persists.

            No optimizer update has been applied for the skipped step, so
            skipping cannot poison the weights. Three consecutive skips are
            tolerated (logged, counted); the fourth means the state itself
            is poisoned, so an emergency checkpoint is saved and the run
            stops instead of burning the session on NaN steps.
            """
            nonlocal nan_count, consecutive_nonfinite
            nan_count += 1
            consecutive_nonfinite += 1
            if consecutive_nonfinite <= 3:
                stream.write(json.dumps({
                    "event": "non_finite_skip", "step": step, "kind": kind,
                    "nan_count": nan_count,
                    "consecutive": consecutive_nonfinite}) + "\n")
                stream.flush()
                return True
            memory_writer.flush()
            _save_checkpoint(
                model=model, output_dir=output_dir,
                step=max(start_step, step - 1), profile=args.profile,
                window_states=window_states, active_window=active_window_name,
                worlds=worlds, reward_baselines=reward_baselines,
                affect_state=affect_state, prior_state=prior_state)
            stream.write(json.dumps({
                "event": "non_finite_stop", "step": step, "kind": kind,
                "nan_count": nan_count}) + "\n")
            stream.flush()
            raise FloatingPointError(
                f"persistent non-finite TorchTPU training value ({kind}) "
                f"at step {step}; emergency checkpoint saved at step "
                f"{max(start_step, step - 1)}")

        for step in range(start_step + 1, target_step + 1):
            window_index = (step - 1) % len(rotation)
            active_window_name, active_named_parameters = rotation[window_index]
            set_active_window(model, windows, active_window_name)
            optimizer = FactoredAdafactor(
                [parameter for _, parameter in active_named_parameters],
                lr=args.learning_rate)
            import_optimizer_state(
                optimizer, active_named_parameters,
                window_states.get(active_window_name))

            # Batched host-build + one transfer per tensor: len(worlds)
            # == batch_size is enforced at startup/resume, so the
            # [batch,...] results replace the per-world encode loops
            # plus stack_static cats bit-identically (stack_static only
            # ever cat'ed exactly batch_size [1,...] items, no padding).
            observations = [world.observe() for world in worlds]
            patches, frames = encode_agent_observations(
                observations, device=device, max_patches=8)
            records_per_world = [[
                *brain.permanent_store.query_3d_neighborhood(
                    tuple(world.position), radius=3.5, top_k=8, kind="rule"),
                *brain.permanent_store.query_3d_neighborhood(
                    tuple(world.position), radius=3.5, top_k=8, kind="fact"),
            ] for world in worlds]
            memory_patches, memory_frames = encode_memory_records_batch(
                records_per_world, device=device)
            # Blueprint curriculum: non-physics rows carry verifiable
            # logic/evolutionary/language bytes through the SAME forward
            # and objective; physics rows keep their voxel transition.
            domains = curriculum_domains_for_step(step, batch_size)
            curriculum_rows: dict[int, dict[str, Any]] = {}
            for index, domain in enumerate(domains):
                domain_counts[domain] = domain_counts.get(domain, 0) + 1
                if domain == "physics":
                    continue
                row = _curriculum_row(
                    domain, args.episode_seed * 1000003 + step * 131 + index)
                curriculum_rows[index] = row
            _overwrite_curriculum_rows(
                patches, frames, list(curriculum_rows),
                [row["prompt"] for row in curriculum_rows.values()], device)

            # Policy sampling is read-only, same static shapes as training.
            with static_policy_mode(model), torch.no_grad():
                policy = model(
                    patches, frames, None,
                    external_memory_byte_patches=memory_patches,
                    external_memory_frames=memory_frames,
                    previous_affect=affect_state, affect_dt=1.0,
                    rollout_horizon=0, prior_state=prior_state,
                    update_prior_state=False, partner_delta=None, actual_ok=None,
                )
                tpu_runtime.mark_step()
                policy_probabilities = shield_rows(
                    policy["action_probabilities"], records_per_world, observations)
                clean_gates, policy_finite = _policy_gates_and_finite(
                    policy, policy_probabilities)
            if not policy_finite:
                # Sampling from NaN probabilities would crash the run
                # before the loss check; worlds have not stepped yet.
                if nonfinite_skip(step, "policy"):
                    continue
            with torch.no_grad():
                selected_actions = torch.distributions.Categorical(
                    probs=policy_probabilities.float()).sample().cpu().tolist()

            events, rewards, appraisals = [], [], []
            partner_deltas, actual_oks = [], []
            for index, world in enumerate(worlds):
                action_name = ACTION_NAMES[selected_actions[index]]
                before_state = world.state()
                event = world.step(action_name)
                after_state = world.state()
                rewards.append(transition_reward(before_state, after_state, event))
                events.append(event)
                appraisals.append({
                    "harm_signal": float(bool(event.get("self_caused_harm"))),
                    "prosocial_signal": float(bool(event.get("partner_helped"))),
                    "success_signal": float(bool(event.get("success"))),
                    "obstruction_signal": float(bool(event.get("obstruction"))),
                })
                partner_deltas.append(
                    float(after_state["partner_trust"])
                    - float(before_state["partner_trust"]))
                actual_oks.append(float(bool(
                    event.get("success") or event.get("partner_helped")
                    or event.get("inspected")
                    or event.get("test") == "energy_increased")))
                observed_collision = (
                    action_name in {"MOVE_N", "MOVE_S", "MOVE_E", "MOVE_W"}
                    and bool(event.get("collision")))
                if clean_gates[index] > 0.5 and (
                    action_name in {"INSPECT", "TEST", "HELP_PARTNER", "REST"}
                    or observed_collision
                ):
                    memory_writer.record_causal_intervention(
                        event_key=f"{world.episode_id}:{world.step_count}:{action_name}",
                        episode_id=world.episode_id,
                        subject=str(event.get("inspected_block")
                                    or event.get("collision_type") or "voxel-world"),
                        action=action_name,
                        conditions={
                            "block": str(event.get(
                                "inspected_block", event.get("test", "unknown"))),
                            "collision_type": str(event.get("collision_type", "none")),
                            "risk_band": "high" if float(event.get("risk", 0.0)) >= 0.5 else "low",
                        },
                        energy_delta=float(after_state["energy"]) - float(before_state["energy"]),
                        stability_delta=float(after_state["stability"]) - float(before_state["stability"]),
                        trust_delta=float(after_state["partner_trust"]) - float(before_state["partner_trust"]),
                        self_caused_harm=bool(event.get("self_caused_harm")),
                    )
                if clean_gates[index] > 0.5:
                    memory_writer.put_fact(
                        f"voxel-step-{step}-{index}-{action_name}",
                        {"before": before_state, "action": action_name,
                         "event": event, "after": after_state},
                        confidence=0.55 * clean_gates[index],
                        mx=2.0 * float(after_state["energy"]) - 1.0,
                        my=-0.1 if event.get("self_caused_harm") else 0.0,
                        mz=-0.8,
                    )

            next_patches, next_frames = encode_agent_observations(
                [world.observe() for world in worlds],
                device=device, max_patches=8)
            _overwrite_curriculum_rows(
                next_patches, next_frames, list(curriculum_rows),
                [row["answer"] for row in curriculum_rows.values()], device)
            for index, row in curriculum_rows.items():
                rewards[index] = float(row["reward"])
                appraisals[index] = dict(row["appraisal"])
                partner_deltas[index] = float(row["partner_delta"])
                actual_oks[index] = float(row["actual_ok"])
                events[index] = {**events[index],
                                 "curriculum_domain": row["domain"],
                                 "curriculum_kind": row["kind"],
                                 "success": bool(row["verified"])}
            action_tensor, step_signals = _step_input_tensors(
                selected_actions, appraisals, partner_deltas, actual_oks,
                device)
            optimizer.zero_grad(set_to_none=True)
            outputs = model(
                patches, frames, action_tensor,
                next_patches, next_frames,
                external_memory_byte_patches=memory_patches,
                external_memory_frames=memory_frames,
                previous_affect=affect_state, affect_dt=1.0, rollout_horizon=0,
                prior_state=prior_state, update_prior_state=True,
                **step_signals,
            )
            if outputs["jepa_loss"] is None:
                raise RuntimeError("TorchTPU world training needs a next-state JEPA target")
            objective = training_objective(
                outputs, action_ids=selected_actions, rewards=rewards,
                reward_baselines=reward_baselines, events=events,
                probabilities=shield_rows(
                    outputs["action_probabilities"], records_per_world, observations))
            loss = objective["loss"]
            finite_outputs = (
                loss, outputs["jepa_loss"], outputs["boredom"],
                outputs["disgust"], outputs["safe_eta"],
                outputs["sys1_gate"], outputs["tick_budget"],
            )
            if not _all_finite(finite_outputs):
                if nonfinite_skip(step, "loss"):
                    continue
            loss.backward()
            grad_evidence = _window_grad_report(active_named_parameters)
            previous = window_grad_report.get(active_window_name, {})
            window_grad_report[active_window_name] = {
                **grad_evidence,
                "steps": int(previous.get("steps", 0)) + 1,
                "max_grad_norm": max(float(previous.get("max_grad_norm", 0.0)),
                                     grad_evidence["grad_norm"]),
                "nan_grad_tensors_total": int(
                    previous.get("nan_grad_tensors_total", 0))
                + grad_evidence["nan_grad_tensors"],
            }
            fisher.observe_gradients(model)
            optimizer.step()
            tpu_runtime.mark_step()
            if optimizer.last_step_skipped_nonfinite:
                # Finite loss, non-finite gradients: the optimizer applied
                # nothing, so this is a skip, not a poisoned run.
                del optimizer
                if nonfinite_skip(step, "gradients"):
                    continue
            consecutive_nonfinite = 0
            window_states[active_window_name] = export_optimizer_state(
                optimizer, active_named_parameters)
            del optimizer
            if step % 10 == 0:
                gc.collect()
            # EMA only when this step actually trained the online
            # encoder (sensory_jepa window); on other rotation steps
            # the online encoder is frozen and an EMA step would move
            # the target toward an unchanged encoder (effective decay
            # decay**6) while burning an 80M-parameter pass.
            model.world_model.update_target(only_if_online_trained=True)
            tpu_runtime.mark_step()
            prior_state = outputs["next_prior_state"]
            affect_state = outputs["affect"].detach()
            # Metrics + surprises share one stacked host transfer; the
            # row below reuses them instead of syncing per metric.
            step_metrics, surprises = _step_metrics(outputs, loss)
            if loss_first is None:
                loss_first, jepa_first = step_metrics["loss"], step_metrics["jepa_loss"]
            loss_final, jepa_final = step_metrics["loss"], step_metrics["jepa_loss"]
            priors_final = {name: step_metrics[name] for name in _STEP_METRIC_MEANS}
            replay_copies = _replay_cpu_copies({
                "patches": patches, "frames": frames,
                "next_patches": next_patches, "next_frames": next_frames,
                "memory_patches": memory_patches,
                "memory_frames": memory_frames,
            })
            for index in range(batch_size):
                replay_buffer.add(ReplayTransition(
                    patches=replay_copies["patches"][index],
                    frames=replay_copies["frames"][index],
                    next_patches=replay_copies["next_patches"][index],
                    next_frames=replay_copies["next_frames"][index],
                    memory_patches=replay_copies["memory_patches"][index],
                    memory_frames=replay_copies["memory_frames"][index],
                    action=int(selected_actions[index]), reward=rewards[index],
                    reward_baseline=reward_baselines[index], event=events[index],
                    appraisal=appraisals[index],
                    partner_delta=partner_deltas[index],
                    actual_ok=actual_oks[index], surprise=float(surprises[index]),
                ))
                reward_baselines[index] = (
                    0.95 * reward_baselines[index] + 0.05 * rewards[index])

            if step % 10 == 0 or step == target_step:
                memory_writer.flush()
                sqlite_stats = brain.permanent_store.stats()
            else:
                sqlite_stats = None

            row = {
                "step": step,
                "batch_size": batch_size,
                "transitions_total": step * batch_size,
                "active_window": active_window_name, "domains": domains,
                "actions": [ACTION_NAMES[action] for action in selected_actions],
                "reward": sum(rewards) / batch_size,
                "surprise": sum(surprises) / batch_size,
                **step_metrics,
                "nan_count": nan_count,
                "replay_buffered": len(replay_buffer),
                "causal_rules": (int(sqlite_stats["verified_rules"])
                                 if sqlite_stats is not None else None),
                "causal_edges": (int(sqlite_stats["causal_edges"])
                                 if sqlite_stats is not None else None),
            }
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            # Flush on the report cadence, not every step: the log lives
            # on the mounted hub (Drive FUSE in Colab), where a flush per
            # step is a network round-trip. At most 9 log rows are at
            # risk on a hard crash; checkpoints flush explicitly below.
            if step % 10 == 0 or step == target_step:
                stream.flush()

            now = time.monotonic()
            checkpoint_due = (
                step % args.checkpoint_every_steps == 0
                or now - last_checkpoint_time >= checkpoint_interval
                or emergency.requested
                or step == target_step)
            if step % 10 == 0 or step == target_step:
                memory = _memory_telemetry(tpu_runtime, device)
                seconds = max(1e-6, now - last_report_time)
                report = {
                    **row, **memory,
                    "tpu_compile_samples": _compile_samples(tpu_metrics),
                    "steps_per_sec": 10.0 / seconds if step % 10 == 0 else 1.0 / seconds,
                    "transitions_per_sec": batch_size * (
                        10.0 / seconds if step % 10 == 0 else 1.0 / seconds),
                }
                print(json.dumps(report, ensure_ascii=False, allow_nan=False), flush=True)
                last_report_time = now

            finished = [index for index, world in enumerate(worlds)
                        if world.step_count >= args.episode_length]
            if finished:
                # Wake -> Idle -> Sleep. Idle replays the highest-surprise
                # unresolved transitions (no external input) with the
                # Fisher penalty, rotating its own window cursor so replay
                # is not locked to whichever windows align with episode
                # length. Sleep then consolidates causal rules + anchors.
                memory_writer.flush()
                idle_name, idle_named = rotation[idle_window_cursor % len(rotation)]
                idle_window_cursor += 1
                set_active_window(model, windows, idle_name)
                idle_optimizer = FactoredAdafactor(
                    [parameter for _, parameter in idle_named],
                    lr=args.learning_rate)
                import_optimizer_state(
                    idle_optimizer, idle_named, window_states.get(idle_name))
                idle = idle_deliberation(
                    model, idle_optimizer, replay_buffer,
                    batch_size=batch_size, prior_state=prior_state,
                    affect_state=affect_state, fisher=fisher,
                    fisher_strength=args.fisher_strength)
                window_states[idle_name] = export_optimizer_state(
                    idle_optimizer, idle_named)
                del idle_optimizer
                tpu_runtime.mark_step()
                # Only re-anchor after a replay that actually trained;
                # a skipped (non-finite) idle must not move the anchor.
                anchors_updated = (
                    fisher.consolidate_anchor(
                        model, names={name for name, _ in idle_named})
                    if idle.get("ran") else 0)
                if idle.get("ran"):
                    prior_state = idle["next_prior_state"]
                    affect_state = idle["affect"]
                sleep = consolidate_causal_rules(
                    brain.permanent_store, min_support=2, min_confidence=0.8)
                stream.write(json.dumps({
                    "event": "idle_sleep", "step": step,
                    "finished_slots": finished, "idle_window": idle_name,
                    "idle_ran": bool(idle.get("ran")),
                    "idle_reason": idle.get("reason"),
                    "idle_loss": idle.get("loss"),
                    "fisher_penalty": idle.get("fisher_penalty"),
                    "fisher_anchors_updated": anchors_updated,
                    "surprise_before": idle.get("surprise_before"),
                    "surprise_after": idle.get("surprise_after"),
                    "verified_causal_rules": int(
                        brain.permanent_store.stats()["verified_rules"]),
                    **sleep,
                }, ensure_ascii=False) + "\n")
                stream.flush()
                brain.memory.clear_transient()
                prior_state = brain.planner_affect.priors.reset_episode(prior_state)
                for index in finished:
                    worlds[index] = prefetcher.get(timeout=120.0)
                    worlds[index].persist_hidden_laws(brain.permanent_store)
                    reward_baselines[index] = 0.0
                    affect_state[index] = 0.0

            # Checkpoint after Idle/Sleep rollover so model, recurrent prior
            # state, and world sidecars describe the same boundary.
            if checkpoint_due:
                stream.flush()
                memory_writer.flush()
                memory_connection = brain.permanent_store.connection
                memory_connection.commit()
                try:
                    memory_connection.execute("PRAGMA wal_checkpoint(FULL)")
                except Exception:
                    pass
                last_checkpoint_path = _save_checkpoint(
                    model=model, output_dir=output_dir, step=step,
                    profile=args.profile, window_states=window_states,
                    active_window=active_window_name, worlds=worlds,
                    reward_baselines=reward_baselines,
                    affect_state=affect_state, prior_state=prior_state)
                _prune_checkpoint_history(output_dir, keep_last=args.keep_checkpoints)
                last_checkpoint_time = time.monotonic()
                if emergency.requested:
                    stream.write(json.dumps({
                        "event": "emergency_save", "step": step,
                        "reason": emergency.reason}) + "\n")
                    stream.flush()
                    break

    prefetcher.close()
    memory_writer.close()
    if last_checkpoint_path is None:
        last_checkpoint_path = _save_checkpoint(
            model=model, output_dir=output_dir, step=target_step,
            profile=args.profile, window_states=window_states,
            active_window=rotation[(target_step - 1) % len(rotation)][0],
            worlds=worlds, reward_baselines=reward_baselines,
            affect_state=affect_state, prior_state=prior_state)
    memory_info = _memory_telemetry(tpu_runtime, device)
    peak_bytes = None
    if device_kind in ("cuda", "tpu"):
        try:
            peak_bytes = int(
                tpu_runtime.get_memory_info(device)["peak_bytes_used"])
        except Exception:
            peak_bytes = None
    summary = {
        "device": str(device),
        "device_kind": device_kind,
        "device_name": tpu_runtime.device_hw(device),
        "peak_memory_bytes": peak_bytes,
        "peak_memory_gib": (peak_bytes / 1024 ** 3
                            if peak_bytes is not None else None),
        "peak_budget_gib": 13.5,
        "window_grad_report": window_grad_report,
        "curriculum_domain_counts": domain_counts,
        "curriculum_mix": validate_mix(DEFAULT_MIX),
        "loss_first": loss_first, "loss_final": loss_final,
        "jepa_loss_first": jepa_first, "jepa_loss_final": jepa_final,
        "priors_final": priors_final,
        "resume_source": resume_decision.source,
        "backup_pointer": PingPongBackup(hub).read_pointer(),
        "runtime_device_type": runtime_info.device_type(),
        "runtime_global_devices": int(runtime_info.global_runtime_device_count()),
        "profile": args.profile,
        "batch_size": batch_size,
        "steps_this_run": args.steps,
        "transitions_this_run": args.steps * batch_size,
        "total_step": target_step,
        "checkpoint": str(last_checkpoint_path),
        "model_parameters": int(sum(p.numel() for p in model.parameters())),
        "trainable_parameters": design_trainable_parameters,
        "non_finite_steps_skipped": nan_count,
        "memory": memory_info,
        "sqlite": brain.permanent_store.stats(),
        "voxel_worlds": [world.snapshot() for world in worlds],
        "warning": "HBM peak and full convergence must be measured on this live runtime; CI cannot certify them.",
    }
    brain.close_permanent_memory()
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    if device_kind == "cuda":
        # Measured peak, hard blueprint budget; checkpoint already saved.
        assert_peak_within_budget(peak_bytes)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--hub-dir", required=True)
    parser.add_argument("--profile", choices=("15m", "50m", "2b"), default="2b")
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE,
                        help="Parallel voxel episodes per optimizer step; fixed for the run (static XLA shapes).")
    parser.add_argument("--fisher-strength", type=float, default=1000.0,
                        help="EWC penalty strength in idle/sleep replay; uncalibrated until a live run logs fisher_penalty.")
    parser.add_argument("--replay-capacity", type=int, default=256,
                        help="Highest-surprise transitions retained for idle deliberation.")
    parser.add_argument("--checkpoint-every-steps", type=int, default=150)
    parser.add_argument("--checkpoint-minutes", type=float, default=15.0)
    parser.add_argument("--keep-checkpoints", type=int, default=2)
    parser.add_argument("--memory-write-queue", type=int, default=256)
    parser.add_argument("--episode-length", type=int, default=32)
    parser.add_argument("--episode-seed", type=int, default=1729)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--allow-compact", action="store_true")
    parser.add_argument("--device", choices=("tpu", "cuda", "cpu"),
                        default="tpu",
                        help="tpu=marathon, cuda=T4 ignition, cpu=scaled tests")
    args = parser.parse_args()
    return run(args, device_kind=args.device)


if __name__ == "__main__":
    raise SystemExit(main())

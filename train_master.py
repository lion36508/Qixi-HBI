"""QIXI-2B master training entrypoint (blueprint 2026-12-19).

One command auto-detects the Colab hardware and selects the mode:
  CPU  -> audit: backup status, resume decision, blueprint exams (no training)
  CUDA -> ignition: real rotating-block training on the Step-0 weights
          (default 100 steps), invoked only with --train; measured peak
          VRAM asserted < 13.5 GiB, per-window grad evidence, curriculum
          batches, ping-pong backup + auto-resume
  TPU  -> marathon: delegates to train_stage2_xla (static shapes, ping-pong
          backup every 15 min / 150 steps, auto-resume or Step-0)

Training never starts implicitly on CPU; --train is the explicit order.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from src.qixi.backup_system import PingPongBackup
from src.qixi.curriculum import DEFAULT_MIX, validate_mix
from src.qixi.exams import run_all_exams
from src.qixi.hardware import (PEAK_MEMORY_BUDGET_BYTES, ROTATION_WINDOWS,
                               STATIC_TRAIN_TICKS, detect_hardware)
from src.qixi.hub_layout import step0_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hub-dir", required=True)
    parser.add_argument("--profile", choices=("15m", "50m", "2b"), default="2b")
    parser.add_argument("--steps", type=int, default=None,
                        help="default: 100 on CUDA ignition, 500 on TPU")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--train", action="store_true",
                        help="explicit order to run training (GPU/TPU only)")
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--episode-seed", type=int, default=1729)
    parser.add_argument("--allow-compact", action="store_true",
                        help="scaled profile (tests); default is full 2b")
    args = parser.parse_args()
    hub = Path(args.hub_dir)

    hardware = detect_hardware()
    backup = PingPongBackup(hub)
    decision = backup.resolve_resume(step0_path=step0_path(hub))
    report = {
        "hardware": hardware.__dict__,
        "peak_memory_budget_gib": PEAK_MEMORY_BUDGET_BYTES / 1024 ** 3,
        "rotation_windows": list(ROTATION_WINDOWS),
        "static_train_ticks": STATIC_TRAIN_TICKS,
        "curriculum_mix": validate_mix(DEFAULT_MIX),
        "backup_status": backup.status(),
        "resume_decision": {"source": decision.source, "step": decision.step,
                            "detail": decision.detail},
        "step0_present": step0_path(hub).is_file(),
    }
    print(json.dumps(report, indent=2, default=str), flush=True)

    if hardware.mode == "audit":
        exams = run_all_exams(hub / "logs" / "exam_work")
        print(json.dumps(exams, indent=2), flush=True)
        if args.train:
            raise SystemExit(
                "CPU runtime: heavy backprop is forbidden by the blueprint; "
                "switch Colab to T4 (ignition) or TPU v5e-1 (marathon).")
        return 0 if exams["all_passed"] else 1

    steps = args.steps if args.steps is not None else (
        100 if hardware.device_kind == "cuda" else 500)
    if steps < 1:
        raise SystemExit("--steps must be positive")
    if not args.train:
        print(f"{hardware.mode} mode ready; pass --train to start "
              f"({steps} steps, profile {args.profile}).", flush=True)
        return 0

    if hardware.device_kind == "tpu":
        command = [sys.executable, "train_stage2_xla.py",
                   "--hub-dir", str(hub), "--profile", args.profile,
                   "--steps", str(steps),
                   "--batch-size", str(args.batch_size),
                   "--checkpoint-every-steps", "150",
                   "--checkpoint-minutes", "15", "--resume",
                   "--device", "tpu"]
        return subprocess.call(command)

    # CUDA ignition (T4): the SAME rotating-block trainer core as the TPU
    # marathon, on the CUDA adapter. Loads Step-0 behind the SHA gate (or
    # auto-resumes the verified ping-pong slot), 6-window rotation,
    # FactoredAdafactor, activation checkpointing, FP32 prior shield,
    # blueprint curriculum batches, measured peak VRAM asserted <13.5 GiB.
    import argparse as _argparse
    from train_stage2_xla import run as _train_run
    ignition_args = _argparse.Namespace(
        hub_dir=str(hub), profile=args.profile, steps=steps,
        batch_size=args.batch_size, fisher_strength=1000.0,
        replay_capacity=256, checkpoint_every_steps=150,
        checkpoint_minutes=15.0, keep_checkpoints=2,
        memory_write_queue=256, episode_length=32,
        episode_seed=args.episode_seed, learning_rate=args.learning_rate,
        resume=True, allow_compact=args.allow_compact)
    print(f"CUDA ignition: {steps} steps, profile {args.profile}, "
          f"batch {args.batch_size} on {hardware.device_name}", flush=True)
    return _train_run(ignition_args, device_kind="cuda")


if __name__ == "__main__":
    raise SystemExit(main())

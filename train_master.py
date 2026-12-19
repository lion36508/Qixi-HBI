"""QIXI-2B master training entrypoint (blueprint 2026-12-19).

One command auto-detects the Colab hardware and selects the mode:
  CPU  -> audit: backup status, resume decision, blueprint exams (no training)
  CUDA -> ignition: scaled forward/backward + adversarial checks, then the
          rotating-block trainer is invoked only with --train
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
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--train", action="store_true",
                        help="explicit order to run training (GPU/TPU only)")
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

    if not args.train:
        print(f"{hardware.mode} mode ready; pass --train to start "
              f"({args.steps} steps, profile {args.profile}).", flush=True)
        return 0

    if hardware.device_kind == "tpu":
        command = [sys.executable, "train_stage2_xla.py",
                   "--hub-dir", str(hub), "--profile", args.profile,
                   "--steps", str(args.steps),
                   "--batch-size", str(args.batch_size),
                   "--checkpoint-every-steps", "150",
                   "--checkpoint-minutes", "15", "--resume"]
        return subprocess.call(command)

    # CUDA ignition: honest scaled check first; full 2B rotating training on
    # T4 reuses the same checkpoint/backup contract via train_stage2_xla's
    # CPU-side state handling once the live ignition proves VRAM headroom.
    raise SystemExit(
        "T4 ignition path: run the master notebook ignition cell (100-200 "
        "steps, VRAM/grad/loss/backup checks) before marathon training; "
        "this entrypoint refuses to silently launch an unproven 2B CUDA run.")


if __name__ == "__main__":
    raise SystemExit(main())

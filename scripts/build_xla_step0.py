"""Build a real BF16 Step-0 bundle for the single-chip Colab TPU workflow."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import time
from collections import Counter
from pathlib import Path

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from src.qixi.brain import QixiNet2B
from src.qixi.permanent_memory import SQLiteSemanticMemory
from src.qixi.profiles import load_profile
from src.qixi.hub_layout import STEP0_FILENAME
from src.voxel_physics_world import VoxelPhysicsWorld


def cast_initial_parameters(model: torch.nn.Module) -> None:
    """BF16 network weights with FP32 evolutionary-prior controller weights."""
    for name, parameter in model.named_parameters():
        dtype = (
            torch.float32
            if name.startswith("planner_affect.priors.")
            else torch.bfloat16
        )
        if parameter.dtype != dtype:
            parameter.data = parameter.data.to(dtype=dtype)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--hub-dir", required=True)
    parser.add_argument("--profile", choices=("15m", "50m", "2b"), default="2b")
    args = parser.parse_args()

    hub = Path(args.hub_dir).expanduser().resolve()
    destination = Path(args.output).expanduser().resolve()
    destination.mkdir(parents=True, exist_ok=True)
    hub.mkdir(parents=True, exist_ok=True)

    profile = load_profile(args.profile)
    budget_ceiling = int(profile["expected_parameters"])
    if args.profile == "2b":
        from verify_2b import verify
        audit = verify()
        audited = int(audit.get("parameter_count", 0))
    else:
        from verify_profiles import verify_profiles
        audit = verify_profiles([args.profile])
        audited = int(audit["profiles"][args.profile]["parameter_count"])
    # Honest count: real layers land under the budget ceiling; never pad to it.
    if audited <= 0 or audited > budget_ceiling:
        raise AssertionError(
            f"meta audit count {audited:,} outside (0, {budget_ceiling:,}] budget"
        )

    model = QixiNet2B(**profile["model_kwargs"])
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    if parameter_count != audited:
        raise AssertionError(
            f"constructed {parameter_count:,} parameters; meta audit said {audited:,}"
        )
    cast_initial_parameters(model)
    dtype_counts = Counter(
        str(parameter.dtype) for parameter in model.parameters()
    )

    # Run a short host-only 3D voxel world check while the neural bundle remains
    # on CPU. The hidden block laws go only to the external SQLite vault.
    memory_dir = hub / "memory_vault"
    memory_dir.mkdir(parents=True, exist_ok=True)
    memory = SQLiteSemanticMemory(memory_dir / "permanent_3d.sqlite3")
    world = VoxelPhysicsWorld(episode_seed=1729, episode_index=0)
    world.persist_hidden_laws(memory)
    actions = ("MOVE_N", "INSPECT", "TEST", "HELP_PARTNER", "REST", "MOVE_E")
    smoke_started = time.monotonic()
    smoke_steps = 0
    while time.monotonic() - smoke_started < 5.0:
        event = world.step(actions[smoke_steps % len(actions)])
        if not all(torch.isfinite(torch.tensor(value)) for value in (
            world.position[0], world.position[1], world.position[2],
            world.energy, world.stability, world.partner_trust,
        )):
            raise FloatingPointError("non-finite voxel-world state during Step-0 smoke")
        if not isinstance(event, dict) or "after" not in event:
            raise AssertionError("voxel-world step did not produce a transition")
        smoke_steps += 1
    memory.close()

    model_path = destination / STEP0_FILENAME
    temporary = model_path.with_name(model_path.name + ".tmp")
    torch.save({
        "format": "qixi-xla-step0-v1",
        "profile": args.profile,
        "parameter_count": parameter_count,
        "model": model.state_dict(),
    }, temporary)
    temporary.replace(model_path)

    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parents[1],
            text=True, stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        commit = "unavailable"
    manifest = {
        "format": "qixi-xla-step0-manifest-v1",
        "profile": args.profile,
        "parameter_count": parameter_count,
        "budget_ceiling": budget_ceiling,
        "weight_dtype_counts": dict(dtype_counts),
        "model_file": model_path.name,
        "model_bytes": model_path.stat().st_size,
        "model_sha256": sha256_file(model_path),
        "source_commit": commit,
        "torch_version": torch.__version__,
        "meta_audit_passed": True,
        "cpu_voxel_smoke_seconds": round(time.monotonic() - smoke_started, 3),
        "cpu_voxel_smoke_steps": smoke_steps,
        "training_performed": False,
        "warning": "Step-0 is randomly initialized, not pretrained or trained.",
    }
    manifest_path = destination / "source_manifest.json"
    manifest_tmp = manifest_path.with_suffix(".json.tmp")
    manifest_tmp.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    manifest_tmp.replace(manifest_path)
    print(json.dumps(manifest, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

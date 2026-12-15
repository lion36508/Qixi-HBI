"""Stage-1 JEPA/byte/memory training entrypoint.

Default operation is a meta-device audit only. Real profile allocation/training
requires an explicitly provisioned multi-device accelerator and --train. This
script does not equate a meta-device shape audit with a training run.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from src.qixi2b.brain import QixiNet2B
from src.qixi2b.profiles import load_profile
from src.qixi2b.ops_3d_lowbit import BudgetedMLP
from src.qixi2b.dataset import JsonlTransitionDataset, collate_transitions



def require_training_data_source(dataset_path: str | None,
                                 allow_synthetic_data: bool) -> None:
    """Prevent accidental optimizer runs on placeholder synthetic batches."""
    if not dataset_path and not allow_synthetic_data:
        raise ValueError(
            "--train requires --dataset; use --allow-synthetic-data only for "
            "an intentional synthetic wiring smoke run"
        )
from src.qixi2b.train_utils import (
    distributed_rank, load_dcp_model_checkpoint, make_synthetic_batch,
    move_runtime_buffers, resolve_device, save_dcp_model_checkpoint,
)
from verify_2b import verify
from verify_profiles import verify_profiles


def _wrap_distributed(model, device: torch.device):
    """Apply the same FSDP2 module hierarchy for TPU and multi-GPU CUDA."""
    import os

    rank, world_size = distributed_rank()
    if world_size <= 1:
        # The compact profiles are explicitly intended for single-GPU smoke
        # and short training runs (e.g. a Colab T4). Keep the 2B profile
        # sharded-only: never materialize it unsharded on one accelerator.
        parameter_budget = int(getattr(model, "total_parameter_budget", 0))
        if device.type == "cuda" and parameter_budget in {15_000_000, 50_000_000}:
            return model
        raise RuntimeError(
            "Single-device training is supported only for compact 15M/50M CUDA "
            "profiles; 2B requires a multi-device FSDP2 process group."
        )
    if not torch.distributed.is_initialized():
        if device.type == "tpu":
            missing = [
                name for name in ("TORCH_TPU_TOPOLOGY", "TORCH_TPU_SLICEBUILDER_ADDRESSES", "WORLD_SIZE")
                if not os.environ.get(name)
            ]
            if missing:
                raise RuntimeError(
                    "TorchTPU topology must be initialized before workers start. "
                    "Run scripts/launch_tpu_stage1.sh (or set): " + ", ".join(missing)
                )
            torch.distributed.init_process_group(backend="tpu_dist")
        elif device.type == "cuda":
            torch.distributed.init_process_group(backend="nccl")
        else:
            raise RuntimeError(f"FSDP2 backend is not configured for device type {device.type!r}")

    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

    mesh = init_device_mesh(device.type, (world_size,))
    mixed_precision = MixedPrecisionPolicy(
        param_dtype=torch.bfloat16,
        reduce_dtype=torch.float32,
        cast_forward_inputs=True,
    )
    # Each inner BudgetedStage is invoked as a module, including the cortical
    # refiner. Sharding each stage avoids all-gathering a complete refiner group.
    for module in model.modules():
        if isinstance(module, BudgetedMLP):
            for stage in module.stages:
                fully_shard(stage, mesh=mesh, mp_policy=mixed_precision)

    # Cortical voxel blocks are also independent nn.Module calls.
    for stage in model.thought_core.voxel_stages:
        fully_shard(stage, mesh=mesh, mp_policy=mixed_precision)

    # Parent groups own remaining parameters (tails, bank/router weights and
    # parameters in other parts that were not assigned to child stage groups).
    fully_shard(model.thought_core, mesh=mesh, mp_policy=mixed_precision)
    fully_shard(model, mesh=mesh, mp_policy=mixed_precision)
    return model


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", choices=["15m", "50m", "2b"], default="2b",
                        help="Model parameter profile; match this when resuming a checkpoint.")
    parser.add_argument("--backend", choices=["auto", "tpu", "cuda", "cpu"], default="auto")
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--sequence-length", type=int, default=8,
                        help="Structured world sensor requires at least eight four-byte patches.")
    parser.add_argument("--output", default=None,
                        help="Checkpoint directory; defaults to artifacts/qixi_<profile>/stage1.")
    parser.add_argument("--resume", default=None,
                        help="Optional DCP checkpoint directory to resume model and AdamW state.")
    parser.add_argument("--checkpoint-every", type=int, default=1000)
    parser.add_argument("--dataset", default=None,
                        help="JSONL transition dataset for optimizer training.")
    parser.add_argument("--allow-synthetic-data", action="store_true",
                        help="Explicitly allow placeholder synthetic batches for wiring smoke tests.")
    parser.add_argument("--train", action="store_true",
                        help="Actually allocate the selected model profile and run the optimizer.")
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    args = parser.parse_args()
    args.output = args.output or f"artifacts/qixi_{args.profile}/stage1"

    if args.train:
        try:
            require_training_data_source(args.dataset, args.allow_synthetic_data)
        except ValueError as exc:
            parser.error(str(exc))
        if args.batch_size < 1 or args.sequence_length < 1:
            parser.error("--batch-size and --sequence-length must be positive")
        if args.steps < 1 or args.checkpoint_every < 1:
            parser.error("--steps and --checkpoint-every must be positive")
        if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
            parser.error("--learning-rate must be a finite positive number")
        # Index the dataset before allocating the multi-billion-parameter model.
        dataset = (
            JsonlTransitionDataset(args.dataset, max_patches=args.sequence_length)
            if args.dataset else None
        )
    else:
        dataset = None

    audit = (
        verify() if args.profile == "2b"
        else verify_profiles([args.profile])
    )
    print(json.dumps({"mode": "meta-audit", **audit}, indent=2))
    if not args.train:
        print("Meta audit complete. No model weights or optimizer state were allocated.")
        return 0

    device = resolve_device(args.backend)
    if device.type == "cpu":
        raise RuntimeError("Full QIXI model training is disabled on CPU; use a provisioned TPU or multi-GPU host.")
    if device.type == "xla":
        raise RuntimeError("The legacy PyTorch/XLA training path is not wired in this release; use TorchTPU.")

    # Build the selected profile before sharding; a resume checkpoint must use
    # the same profile so tensor shapes and optimizer state remain compatible.
    selected_profile = load_profile(args.profile)
    model = QixiNet2B(**selected_profile["model_kwargs"])
    move_runtime_buffers(model, device)
    model = _wrap_distributed(model, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    start_step = 0
    if args.resume:
        start_step = load_dcp_model_checkpoint(model, args.resume, optimizer)
        for group in optimizer.param_groups:
            group["lr"] = args.learning_rate
    if start_step >= args.steps:
        raise ValueError(f"resume checkpoint step {start_step} must be lower than target --steps {args.steps}")
    rank, world_size = distributed_rank()
    model.train()
    loader = None
    sampler = None
    iterator = None
    epoch = 0
    if dataset is not None:
        sampler = DistributedSampler(
            dataset, num_replicas=world_size, rank=rank, shuffle=True, drop_last=False
        )
        loader = DataLoader(
            dataset, batch_size=args.batch_size, sampler=sampler,
            collate_fn=collate_transitions, num_workers=0, drop_last=False
        )
        epoch = start_step // max(1, len(loader))
        sampler.set_epoch(epoch)
        iterator = iter(loader)
        # Resume at the matching batch position inside the shuffled epoch.
        batches_to_skip = start_step % max(1, len(loader))
        for _ in range(batches_to_skip):
            try:
                next(iterator)
            except StopIteration:
                epoch += 1
                sampler.set_epoch(epoch)
                iterator = iter(loader)
                break
        if rank == 0:
            print(json.dumps({"dataset": str(args.dataset), "records": len(dataset),
                              "batch_size": args.batch_size, "sequence_length": args.sequence_length}))

    last_saved_step = start_step
    for step in range(start_step + 1, args.steps + 1):
        if loader is None:
            batch = make_synthetic_batch(device, args.batch_size, args.sequence_length)
        else:
            try:
                batch = next(iterator)
            except StopIteration:
                epoch += 1
                sampler.set_epoch(epoch)
                iterator = iter(loader)
                batch = next(iterator)
            batch = tuple(tensor.to(device) for tensor in batch)
        optimizer.zero_grad(set_to_none=True)
        outputs = model(*batch)
        jepa_loss = outputs["jepa_loss"]
        if jepa_loss is None:
            raise RuntimeError("stage-1 batch must include next-state targets")
        loss = jepa_loss + 1e-4 * outputs["action_scores"].float().square().mean()
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite loss at step {step}")
        loss.backward()
        optimizer.step()
        model.world_model.update_target()
        if step % args.checkpoint_every == 0:
            checkpoint_path = save_dcp_model_checkpoint(
                model, args.output, step, optimizer
            )
            last_saved_step = step
            if rank == 0:
                print(json.dumps({"checkpoint": str(checkpoint_path), "step": step,
                                  "format": "pytorch-dcp"}))
        if rank == 0 and (step == 1 or step % 10 == 0):
            print(json.dumps({"step": step, "loss": float(loss.detach().cpu()),
                              "world_size": world_size, "device": str(device)}))

    if last_saved_step != args.steps:
        checkpoint_path = save_dcp_model_checkpoint(
            model, args.output, args.steps, optimizer
        )
        if rank == 0:
            print(json.dumps({"checkpoint": str(checkpoint_path), "step": args.steps,
                              "format": "pytorch-dcp"}))
    if torch.distributed.is_initialized():
        torch.distributed.barrier()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Checkpoint-save churn: one copy per tensor, one hash, one serialization.

Every save (150 steps / 15 min, plus the final save) used to:
- copy every weight twice (``.cpu().clone()``: on device ``.cpu()`` already
  allocates the CPU copy; episodic buffers were copied then zeroed),
- serialize the ~4 GB payload twice (step file + ping-pong slot), doubling
  the window in which a Colab disconnect interrupts the save,
- SHA-256 the renamed slot file a second time, re-reading ~4 GB from the
  Drive hub even though a rename cannot change bytes.
"""
from __future__ import annotations

import hashlib
import os

import torch
from torch import nn

import src.qixi.backup_system as backup_system
from src.qixi.backup_system import PingPongBackup
from src.qixi.xla_training import cpu_snapshot, export_optimizer_state
from train_stage2_xla import _cpu_state_dict, _link_or_resave


class _Tiny(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(4, 4))
        self.register_buffer("fast_state", torch.ones(8, 8))
        self.register_buffer("working_slots", torch.ones(3, 5))


def test_cpu_state_dict_zeroes_episodic_and_isolates_live() -> None:
    model = _Tiny()
    snapshot = _cpu_state_dict(model)
    assert snapshot["fast_state"].abs().sum() == 0
    assert snapshot["working_slots"].abs().sum() == 0
    assert snapshot["fast_state"].shape == (8, 8)
    assert torch.equal(snapshot["weight"], torch.ones(4, 4))
    with torch.no_grad():
        model.weight.add_(10)
        model.fast_state.add_(10)
    # Snapshot is isolated from later live mutation; live episodic untouched.
    assert torch.equal(snapshot["weight"], torch.ones(4, 4))
    assert model.fast_state.abs().sum() == 11 * 64


def test_cpu_state_dict_clones_each_tensor_at_most_once(monkeypatch) -> None:
    clones = []
    real_clone = torch.Tensor.clone

    def counting_clone(self, *args, **kwargs):
        clones.append(tuple(self.shape))
        return real_clone(self, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "clone", counting_clone)
    _cpu_state_dict(_Tiny())
    # Only the real weight is cloned (CPU snapshot isolation). Episodic
    # buffers are allocated as zeros, never copied. Old code cloned all
    # three tensors, then cloned the episodic two again to zero them.
    assert clones == [(4, 4)]


def test_cpu_snapshot_isolates_cpu_tensor() -> None:
    live = torch.ones(3)
    snapshot = cpu_snapshot(live)
    live.add_(1)
    assert torch.equal(snapshot, torch.ones(3))
    assert snapshot.device.type == "cpu"


def test_export_optimizer_state_isolates_live_state() -> None:
    parameter = nn.Parameter(torch.ones(2, 2))
    row_var = torch.ones(2)

    class _Optimizer:
        state = {parameter: {"row_var": row_var, "step": 7}}

    exported = export_optimizer_state(_Optimizer(), [("w", parameter)])
    row_var.add_(1)
    assert torch.equal(exported["w"]["row_var"], torch.ones(2))
    assert exported["w"]["step"] == 7


def test_backup_save_hashes_checkpoint_once(tmp_path, monkeypatch) -> None:
    hashed = []
    real_sha256 = backup_system._sha256

    def counting_sha256(path):
        hashed.append(path)
        return real_sha256(path)

    monkeypatch.setattr(backup_system, "_sha256", counting_sha256)
    backup = PingPongBackup(tmp_path)
    payload = b"qixi-checkpoint-bytes" * 1024
    pointer = backup.save(
        step=150, write_checkpoint=lambda tmp: tmp.write_bytes(payload))
    # Old code hashed the .tmp, renamed it, then hashed the whole file
    # again. One hash of the written bytes is enough; resume re-verifies.
    assert len(hashed) == 1
    assert pointer["sha256"] == hashlib.sha256(payload).hexdigest()
    slot = tmp_path / "checkpoints" / pointer["slot"] / "checkpoint.pt"
    assert slot.read_bytes() == payload
    decision = backup.resolve_resume()
    assert decision.step == 150
    assert decision.checkpoint_path == slot


def test_link_or_resave_hardlinks_without_reserializing(tmp_path) -> None:
    source = tmp_path / "step-00000150.pt"
    payload = {"model": {"w": torch.ones(4)}}
    torch.save(payload, source)
    tmp = tmp_path / "slot" / "checkpoint.pt.tmp"
    tmp.parent.mkdir()
    assert _link_or_resave(source, tmp, payload) == "link"
    assert os.stat(source).st_ino == os.stat(tmp).st_ino
    # Pruning the step file must not destroy the slot copy.
    source.unlink()
    assert torch.equal(torch.load(tmp)["model"]["w"], torch.ones(4))


def test_link_or_resave_falls_back_when_link_rejected(tmp_path, monkeypatch) -> None:
    # Drive FUSE mounts reject hardlinks; the payload must still land.
    def rejecting_link(src, dst):
        raise OSError("Operation not permitted")

    monkeypatch.setattr(os, "link", rejecting_link)
    source = tmp_path / "step-00000150.pt"
    payload = {"model": {"w": torch.ones(4)}}
    torch.save(payload, source)
    tmp = tmp_path / "checkpoint.pt.tmp"
    assert _link_or_resave(source, tmp, payload) == "resave"
    assert torch.equal(torch.load(tmp)["model"]["w"], torch.ones(4))

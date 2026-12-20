"""Zero-data-loss ping-pong backup for QIXI-2B training (blueprint 2026-12-19).

Layout under the hub:
    checkpoints/slot_A/  checkpoints/slot_B/  checkpoints/latest_pointer.json
    milestones/step_001000.pt ...   logs/metrics.jsonl
    memory_vault/permanent_3d.sqlite3

A save never overwrites the last verified slot: the new state is written to
the *other* slot as ``.tmp`` files, fsynced, size + SHA-256 verified, renamed
into place, and only then is ``latest_pointer.json`` atomically switched. A
crash at 99% of a save leaves the previous slot fully intact; at most the
last backup interval of training is repeated.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import signal
import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

SLOTS = ("slot_A", "slot_B")
POINTER_NAME = "latest_pointer.json"
CHECKPOINT_NAME = "checkpoint.pt"
SIDECAR_NAME = "training_state.json"
PRIOR_NAME = "prior_state.json"
SQLITE_NAME = "permanent_3d.sqlite3"
DEFAULT_INTERVAL_SECONDS = 15 * 60
DEFAULT_INTERVAL_STEPS = 150
DEFAULT_MILESTONE_EVERY = 1000


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _fsync_file(path: Path) -> None:
    fd = os.open(path, os.O_RDWR)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    tmp.replace(path)


def zero_episodic_buffers(state_dict: dict[str, Any]) -> dict[str, Any]:
    """Copy of state_dict with episode-local fast weights/working slots zeroed.

    Raw episode experience must not stick to the weights (blueprint rule);
    the live model is untouched because tensors are cloned before zeroing.
    """
    cleaned: dict[str, Any] = {}
    for name, value in state_dict.items():
        if name.endswith("working_slots") or name.endswith("fast_state"):
            # zeros_like, not clone().zero_(): the episodic contents are
            # discarded, so copying them first is pure waste (fast_state
            # alone is 2048x2048) on every checkpoint save.
            value = value.new_zeros(value.shape)
        cleaned[name] = value
    return cleaned


@dataclass
class BackupTrigger:
    """Fire when 15 minutes OR 150 steps elapsed, whichever comes first."""

    interval_seconds: float = DEFAULT_INTERVAL_SECONDS
    interval_steps: int = DEFAULT_INTERVAL_STEPS
    _last_time: float = field(default_factory=time.monotonic)
    _last_step: int = 0

    def due(self, step: int, *, now: float | None = None) -> bool:
        now = time.monotonic() if now is None else now
        return (
            int(step) - self._last_step >= self.interval_steps
            or now - self._last_time >= self.interval_seconds
        )

    def mark_saved(self, step: int, *, now: float | None = None) -> None:
        self._last_step = int(step)
        self._last_time = time.monotonic() if now is None else now


@dataclass
class ResumeDecision:
    source: str  # "slot_A" | "slot_B" | "step0" | "none"
    step: int
    checkpoint_path: Path | None
    slot_dir: Path | None
    detail: str


class PingPongBackup:
    def __init__(self, hub: str | Path, *,
                 milestone_every: int = DEFAULT_MILESTONE_EVERY) -> None:
        self.hub = Path(hub)
        self.checkpoints = self.hub / "checkpoints"
        self.milestones = self.hub / "milestones"
        self.logs = self.hub / "logs"
        self.vault = self.hub / "memory_vault"
        self.milestone_every = int(milestone_every)
        if self.milestone_every < 1:
            raise ValueError("milestone_every must be positive")

    # -- pointer ---------------------------------------------------------
    def read_pointer(self) -> dict[str, Any] | None:
        path = self.checkpoints / POINTER_NAME
        if not path.is_file():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (ValueError, OSError):
            return None

    def _next_slot(self) -> str:
        pointer = self.read_pointer()
        current = (pointer or {}).get("slot")
        return "slot_B" if current == "slot_A" else "slot_A"

    # -- save ------------------------------------------------------------
    def save(self, *, step: int, write_checkpoint: Callable[[Path], None],
             training_state: dict[str, Any] | None = None,
             prior_state: dict[str, Any] | None = None,
             sqlite_path: str | Path | None = None) -> dict[str, Any]:
        """Atomically save full living state into the idle slot.

        ``write_checkpoint(tmp_path)`` must write the model payload to the
        given ``.tmp`` path (e.g. ``torch.save(payload, tmp_path)``).
        """
        slot = self._next_slot()
        slot_dir = self.checkpoints / slot
        slot_dir.mkdir(parents=True, exist_ok=True)
        self.logs.mkdir(parents=True, exist_ok=True)

        tmp_ckpt = slot_dir / (CHECKPOINT_NAME + ".tmp")
        write_checkpoint(tmp_ckpt)
        _fsync_file(tmp_ckpt)
        size = tmp_ckpt.stat().st_size
        digest = _sha256(tmp_ckpt)
        final_ckpt = slot_dir / CHECKPOINT_NAME
        tmp_ckpt.replace(final_ckpt)
        # Rename cannot change bytes, so re-hashing the renamed file only
        # re-read the whole ~4 GB checkpoint from the (Drive) hub a second
        # time per save. The size check stays, and resolve_resume still
        # SHA-256-verifies the pointer slot before anything loads it.
        if final_ckpt.stat().st_size != size:
            raise IOError(f"checkpoint verify failed after rename in {slot}")

        sidecar = {"step": int(step), **(training_state or {})}
        _atomic_write_bytes(
            slot_dir / SIDECAR_NAME,
            json.dumps(sidecar, indent=2, sort_keys=True).encode())
        if prior_state is not None:
            _atomic_write_bytes(
                slot_dir / PRIOR_NAME,
                json.dumps(prior_state, indent=2, sort_keys=True,
                           default=str).encode())
        if sqlite_path is not None and Path(sqlite_path).is_file():
            self._snapshot_sqlite(Path(sqlite_path), slot_dir / SQLITE_NAME)
            self.vault.mkdir(parents=True, exist_ok=True)
            self._snapshot_sqlite(Path(sqlite_path), self.vault / SQLITE_NAME)

        pointer = {
            "format": "qixi-pingpong-v1",
            "slot": slot,
            "step": int(step),
            "checkpoint": CHECKPOINT_NAME,
            "bytes": size,
            "sha256": digest,
            "saved_at_unix": time.time(),
        }
        _atomic_write_bytes(
            self.checkpoints / POINTER_NAME,
            json.dumps(pointer, indent=2, sort_keys=True).encode())

        if int(step) > 0 and int(step) % self.milestone_every == 0:
            self.milestones.mkdir(parents=True, exist_ok=True)
            target = self.milestones / f"step_{int(step):06d}.pt"
            if not target.exists():  # milestones are never rotated/overwritten
                tmp = target.with_suffix(".pt.tmp")
                shutil.copyfile(final_ckpt, tmp)
                _fsync_file(tmp)
                if _sha256(tmp) != digest:
                    tmp.unlink(missing_ok=True)
                    raise IOError("milestone copy SHA-256 mismatch")
                tmp.replace(target)
        return pointer

    @staticmethod
    def _snapshot_sqlite(source: Path, target: Path) -> None:
        """WAL-checkpoint then use SQLite's online backup into a tmp file."""
        tmp = target.with_suffix(target.suffix + ".tmp")
        tmp.unlink(missing_ok=True)
        src = sqlite3.connect(f"file:{source}?mode=ro", uri=True)
        try:
            try:
                src.execute("PRAGMA wal_checkpoint(FULL)")
            except sqlite3.Error:
                pass
            dst = sqlite3.connect(tmp)
            try:
                src.backup(dst)
                dst.commit()
            finally:
                dst.close()
        finally:
            src.close()
        _fsync_file(tmp)
        tmp.replace(target)

    def append_metric(self, row: dict[str, Any]) -> None:
        self.logs.mkdir(parents=True, exist_ok=True)
        with (self.logs / "metrics.jsonl").open("a", encoding="utf-8") as s:
            s.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            s.flush()
            os.fsync(s.fileno())

    # -- resume ----------------------------------------------------------
    def _verify_slot(self, slot: str) -> tuple[int, Path] | None:
        slot_dir = self.checkpoints / slot
        ckpt = slot_dir / CHECKPOINT_NAME
        sidecar_path = slot_dir / SIDECAR_NAME
        if not ckpt.is_file() or not sidecar_path.is_file():
            return None
        try:
            sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
            step = int(sidecar["step"])
        except (ValueError, KeyError, OSError):
            return None
        pointer = self.read_pointer() or {}
        if pointer.get("slot") == slot and pointer.get("sha256"):
            if _sha256(ckpt) != pointer["sha256"]:
                return None
        return step, ckpt

    def resolve_resume(self, *, step0_path: str | Path | None = None) -> ResumeDecision:
        """Pointer slot first (SHA-verified), then the other slot, then Step-0."""
        pointer = self.read_pointer()
        order = list(SLOTS)
        if pointer and pointer.get("slot") in SLOTS:
            order.remove(pointer["slot"])
            order.insert(0, pointer["slot"])
        for slot in order:
            verified = self._verify_slot(slot)
            if verified is not None:
                step, ckpt = verified
                return ResumeDecision(
                    source=slot, step=step, checkpoint_path=ckpt,
                    slot_dir=self.checkpoints / slot,
                    detail=f"verified {slot} at step {step}")
        if step0_path is not None and Path(step0_path).is_file():
            return ResumeDecision(
                source="step0", step=0, checkpoint_path=Path(step0_path),
                slot_dir=None, detail="no verified slot; start from Step-0")
        return ResumeDecision(source="none", step=0, checkpoint_path=None,
                              slot_dir=None, detail="no checkpoint and no Step-0")

    def status(self) -> dict[str, Any]:
        pointer = self.read_pointer()
        return {
            "pointer": pointer,
            "slots": {slot: (self._verify_slot(slot) or (None, None))[0]
                      for slot in SLOTS},
            "milestones": sorted(p.name for p in self.milestones.glob("step_*.pt"))
            if self.milestones.is_dir() else [],
        }


class EmergencySaveHook:
    """SIGTERM/KeyboardInterrupt -> flag the loop to emergency-save and stop.

    The handler only sets a flag (async-signal-safe); the training loop
    checks ``requested`` each step, finishes the step, saves, and exits.
    """

    def __init__(self) -> None:
        self.requested = False
        self.reason = ""
        self._previous: dict[int, Any] = {}

    def __enter__(self) -> "EmergencySaveHook":
        for sig in (signal.SIGTERM, signal.SIGINT):
            try:
                self._previous[sig] = signal.signal(sig, self._handle)
            except (ValueError, OSError):
                pass  # not main thread; KeyboardInterrupt still propagates
        return self

    def __exit__(self, *exc: Any) -> bool:
        for sig, handler in self._previous.items():
            try:
                signal.signal(sig, handler)
            except (ValueError, OSError):
                pass
        return False

    def _handle(self, signum: int, _frame: Any) -> None:
        self.requested = True
        self.reason = signal.Signals(signum).name

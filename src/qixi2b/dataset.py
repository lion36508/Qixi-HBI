"""Streaming-index JSONL state-transition dataset for QIXI-2B stage-1 training."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset

from .actions import ACTION_TO_ID
from .perception_io import BytePatchPerception
from .runtime import encode_agent_observation


class JsonlTransitionDataset(Dataset):
    """Each line has text, next_text, frame[6], next_frame[6], and action.

    Optional frame sequences may contain one six-value frame (broadcast to all
    byte patches) or exactly max_patches six-value frames.
    """

    def __init__(self, path: str | Path, *, max_patches: int = 8) -> None:
        self.path = Path(path)
        self.max_patches = max(1, int(max_patches))
        self.offsets: list[int] = []
        with self.path.open("rb") as stream:
            while True:
                offset = stream.tell()
                line = stream.readline()
                if not line:
                    break
                if line.strip():
                    self.offsets.append(offset)
        if not self.offsets:
            raise ValueError(f"dataset has no non-empty JSONL records: {self.path}")

    def __len__(self) -> int:
        return len(self.offsets)

    @staticmethod
    def _frame_sequence(value: Any, *, max_patches: int, field: str) -> torch.Tensor:
        tensor = torch.tensor(value, dtype=torch.float32)
        if tensor.ndim == 1 and tensor.shape[0] == 6:
            tensor = tensor.view(1, 6).expand(max_patches, 6).clone()
        elif tensor.ndim == 2 and tensor.shape[1] == 6 and tensor.shape[0] == 1:
            tensor = tensor.expand(max_patches, 6).clone()
        elif tensor.ndim == 2 and tensor.shape == (max_patches, 6):
            tensor = tensor.contiguous()
        else:
            raise ValueError(
                f"{field} must be six floats or a [{max_patches},6] frame sequence"
            )
        if not torch.isfinite(tensor).all():
            raise ValueError(f"{field} contains non-finite coordinates")
        return tensor.clamp(-1.0, 1.0)

    @staticmethod
    def _action_id(value: Any) -> int:
        if isinstance(value, bool):
            raise ValueError("action must be a declared action name or integer id")
        if isinstance(value, str):
            key = value.upper()
            if key not in ACTION_TO_ID:
                raise ValueError(f"unsupported action: {value}")
            return ACTION_TO_ID[key]
        if not isinstance(value, int):
            raise ValueError("action id must be an integer in [0,7]")
        if not 0 <= value < len(ACTION_TO_ID):
            raise ValueError("action id must be in [0,7]")
        return value

    def _encode_state(self, text: str, frame_value: Any, *, field: str):
        """Use the structured 3D sensor for world JSON; retain legacy text fallback."""
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            parsed = None
        if isinstance(parsed, dict) and isinstance(parsed.get("observation"), dict):
            if self.max_patches < 8:
                raise ValueError(
                    f"{field} contains a structured world observation; "
                    "max_patches must be at least 8"
                )
            patches, frames = encode_agent_observation(
                parsed["observation"],
                device=torch.device("cpu"),
                max_patches=self.max_patches,
            )
            return patches[0], frames[0]
        patches = BytePatchPerception.encode_utf8(
            [text], max_patches=self.max_patches
        )[0]
        frames = self._frame_sequence(
            frame_value, max_patches=self.max_patches, field=field
        )
        return patches, frames

    def __getitem__(self, index: int):
        with self.path.open("rb") as stream:
            stream.seek(self.offsets[int(index)])
            raw = stream.readline()
        try:
            record = json.loads(raw)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"invalid JSONL transition at row {index}") from exc

        if not isinstance(record, dict):
            raise ValueError(f"row {index} must be a JSON object")
        for field in ("text", "next_text", "frame", "next_frame", "action"):
            if field not in record:
                raise ValueError(f"row {index} missing required field {field!r}")
        for field in ("text", "next_text"):
            if not isinstance(record[field], str):
                raise ValueError(f"row {index} field {field!r} must be a string")

        patches, frames = self._encode_state(
            record["text"], record["frame"], field="frame"
        )
        next_patches, next_frames = self._encode_state(
            record["next_text"], record["next_frame"], field="next_frame"
        )
        action_id = self._action_id(record["action"])
        return (
            patches, frames, torch.tensor(action_id, dtype=torch.long),
            next_patches, next_frames,
        )


def collate_transitions(batch):
    if not batch:
        raise ValueError("cannot collate an empty transition batch")
    columns = list(zip(*batch))
    return tuple(torch.stack(items, dim=0) for items in columns)

"""Canonical QIXI sensorimotor action vocabulary and stable integer IDs."""
from __future__ import annotations

ACTION_NAMES = (
    "MOVE_N", "MOVE_S", "MOVE_E", "MOVE_W",
    "INSPECT", "TEST", "HELP_PARTNER", "REST",
)
ACTION_TO_ID = {name: index for index, name in enumerate(ACTION_NAMES)}
REST_ID = ACTION_TO_ID["REST"]

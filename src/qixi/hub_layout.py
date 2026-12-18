"""Single source of truth for the Google Drive QIXI_2B_Hub layout.

Owner layout: MyDrive/QIXI_2B_Hub/model_step0_bf16/qixi_2b_step0_bf16.pt
plus source_manifest.json (SHA-256) beside it. Code, notebook and docs must
all use these constants so the paths cannot drift apart again.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

STEP0_DIRNAME = "model_step0_bf16"
STEP0_FILENAME = "qixi_2b_step0_bf16.pt"
STEP0_MANIFEST = "source_manifest.json"


def step0_dir(hub: str | Path) -> Path:
    return Path(hub) / STEP0_DIRNAME


def step0_path(hub: str | Path) -> Path:
    return step0_dir(hub) / STEP0_FILENAME


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_step0_manifest(hub: str | Path) -> dict:
    """Verify Step-0 file against its manifest SHA-256; raise on mismatch."""
    path = step0_path(hub)
    manifest_path = step0_dir(hub) / STEP0_MANIFEST
    if not path.is_file():
        raise FileNotFoundError(f"Missing Step-0 model {path}")
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing Step-0 manifest {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    actual = sha256_file(path)
    if manifest.get("model_sha256") != actual:
        raise ValueError(
            f"Step-0 SHA-256 mismatch: manifest {manifest.get('model_sha256')} "
            f"!= file {actual}; rebuild Step-0, do not train on a corrupt file."
        )
    return manifest

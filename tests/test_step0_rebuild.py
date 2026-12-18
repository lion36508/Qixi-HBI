"""Step-0 rebuild: honest count, owner Drive layout, SHA gate, strict load."""
import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from src.qixi.brain import QixiNet2B
from src.qixi.hub_layout import (
    STEP0_FILENAME,
    step0_path,
    verify_step0_manifest,
)
from src.qixi.profiles import load_profile

ROOT = Path(__file__).resolve().parents[1]


def test_owner_hub_layout_paths():
    hub = Path("/content/drive/MyDrive/QIXI_2B_Hub")
    assert step0_path(hub) == hub / "model_step0_bf16" / "qixi_2b_step0_bf16.pt"
    assert STEP0_FILENAME == "qixi_2b_step0_bf16.pt"


def test_step0_build_scaled_strict_load_and_sha_gate(tmp_path):
    hub = tmp_path / "QIXI_2B_Hub"
    out = hub / "model_step0_bf16"
    result = subprocess.run(
        [sys.executable, "scripts/build_xla_step0.py", "--profile", "15m",
         "--hub-dir", str(hub), "--output", str(out)],
        cwd=ROOT, capture_output=True, text=True, timeout=600,
    )
    assert result.returncode == 0, result.stderr[-2000:]
    manifest = verify_step0_manifest(hub)
    assert manifest["parameter_count"] <= manifest["budget_ceiling"]
    assert manifest["training_performed"] is False

    payload = torch.load(step0_path(hub), map_location="cpu", weights_only=True)
    assert payload["parameter_count"] == manifest["parameter_count"]
    model = QixiNet2B(**load_profile("15m")["model_kwargs"])
    # Cast like the builder (BF16 weights, FP32 priors) then strict-load.
    for name, param in model.named_parameters():
        dtype = torch.float32 if name.startswith("planner_affect.priors.") else torch.bfloat16
        param.data = param.data.to(dtype=dtype)
    model.load_state_dict(payload["model"], strict=True)

    # Corrupt one byte: SHA gate must refuse.
    data = bytearray(step0_path(hub).read_bytes())
    data[-1] ^= 0xFF
    step0_path(hub).write_bytes(bytes(data))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify_step0_manifest(hub)

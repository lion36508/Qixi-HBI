"""Guarded Colab notebook is valid JSON and never contains a hard-coded token."""
from __future__ import annotations

import json
from pathlib import Path


def test_compact_colab_notebook_uses_secret_auth_and_training_opt_in():
    path = Path("notebooks/QIXI_Compact_Colab_TPU.ipynb")
    notebook = json.loads(path.read_text(encoding="utf-8"))
    assert notebook["nbformat"] == 4
    assert len(notebook["cells"]) >= 8
    source = "\n".join(
        line
        for cell in notebook["cells"]
        for line in cell.get("source", [])
    )
    assert "userdata.get(\"GITHUB_TOKEN\")" in source
    assert "RUN_TRAINING = False" in source
    assert "set_tpu_launch_env" in source
    assert "TPU_DEVICE_COUNT == 8" in source
    assert "github_token" in source
    assert "ghp_" not in source
    assert "github_pat_" not in source
    assert "x-access-token:" in source

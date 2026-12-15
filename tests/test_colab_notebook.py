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


def test_legacy_private_repository_notebooks_use_secret_or_hidden_prompt_auth():
    for filename in (
        "QIXI_2B_Zero_to_Build.ipynb",
        "QIXI_HBI_OneClick_Demo.ipynb",
        "QIXI_Compact_Colab_TPU.ipynb",
    ):
        notebook = json.loads(
            (Path("notebooks") / filename).read_text(encoding="utf-8")
        )
        source = "\n".join(
            line
            for cell in notebook["cells"]
            for line in cell.get("source", [])
        )
        assert '"git", "clone"' in source
        assert "GIT_CONFIG_VALUE_0" in source
        assert "AUTHORIZATION: basic" in source
        assert "x-access-token:" in source
        assert "github_token" in source
        assert "ghp_" not in source
        assert "github_pat_" not in source
        assert "https://x-access-token@" not in source


def test_notebook_code_cells_are_valid_python_and_old_tpu_command_is_removed():
    import ast

    for filename in (
        "QIXI_2B_Zero_to_Build.ipynb",
        "QIXI_HBI_OneClick_Demo.ipynb",
        "QIXI_Compact_Colab_TPU.ipynb",
    ):
        notebook = json.loads(
            (Path("notebooks") / filename).read_text(encoding="utf-8")
        )
        for index, cell in enumerate(notebook["cells"]):
            if cell.get("cell_type") == "code":
                ast.parse("".join(cell.get("source", [])),
                          filename=f"{filename}:cell-{index}")

    zero_source = "\n".join(
        line
        for cell in json.loads(
            Path("notebooks/QIXI_2B_Zero_to_Build.ipynb").read_text(encoding="utf-8")
        )["cells"]
        for line in cell.get("source", [])
    )
    assert "--init-from-scratch" in zero_source
    assert "launch_tpu_stage1.sh" in zero_source
    assert "verify_profiles.py" in zero_source
    assert "!git clone" not in zero_source
    assert "torchrun --nproc_per_node=8 train_stage1.py --backend tpu --train --steps 100" not in zero_source

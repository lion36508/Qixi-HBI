"""Notebook structure and embedded Python syntax checks."""
from __future__ import annotations

import ast
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = (
    ROOT / "notebooks" / "QIXI_Colab_T4_15M_50M.ipynb",
    ROOT / "notebooks" / "kaggle" / "QIXI_Kaggle_TPUv5e8_2B.ipynb",
)


def test_accelerator_notebooks_are_valid_json_and_python_cells_parse():
    for path in NOTEBOOKS:
        assert path.is_file(), f"Missing accelerator notebook: {path}"
        notebook = json.loads(path.read_text(encoding="utf-8"))
        assert notebook["nbformat"] == 4
        assert notebook["metadata"]["kernelspec"]["language"] == "python"
        assert notebook["cells"]

        python_cells = 0
        for index, cell in enumerate(notebook["cells"]):
            if cell.get("cell_type") != "code":
                continue
            python_cells += 1
            source = cell.get("source", [])
            source_text = "".join(source) if isinstance(source, list) else str(source)
            ast.parse(source_text, filename=f"{path.name}:cell-{index}")
        assert python_cells >= 5, f"Notebook has too few executable cells: {path}"


def test_kaggle_metadata_targets_an_eight_chip_tpu_without_a_pinned_cpu_image():
    metadata_path = ROOT / "notebooks" / "kaggle" / "kernel-metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    assert metadata["enable_tpu"] == "true"
    assert metadata["machine_shape"] == "TpuV5E8"
    assert metadata["enable_gpu"] == "false"
    assert "docker_image" not in metadata

"""Static contract tests for the single-device Colab master notebook."""
from __future__ import annotations

import ast
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks" / "QIXI_2B_Colab_TPU_Master.ipynb"


def test_colab_master_notebook_is_valid_six_code_cell_workflow():
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    assert notebook["nbformat"] == 4
    cells = notebook["cells"]
    code_cells = [
        cell for cell in cells if cell.get("cell_type") == "code"
    ]
    assert len(code_cells) == 6  # + master-entrypoint + T4 ignition cells
    sources = []
    for index, cell in enumerate(code_cells):
        source = "".join(cell.get("source", []))
        compile(source, f"{NOTEBOOK.name}:cell-{index}", "exec")
        sources.append(source)

    joined = "\n".join(sources)
    assert "drive.mount('/content/drive')" in joined
    assert "QIXI_2B_Hub" in joined
    assert "verify_2b.py" in joined
    assert "scripts/build_xla_step0.py" in joined
    assert "train_stage2_xla.py" in joined
    assert "train_master.py" in joined  # T4 ignition cell (100 steps)
    assert "IGNITION_STEPS = 100" in joined
    assert "torch_tpu==0.2.0" in joined
    assert "torch.accelerator" in joined
    assert "from train_stage2_xla import tpu_preflight" in joined
    assert "torch_xla" not in joined
    assert "pack_lowbit.py" in joined
    assert "answer_from_experience" in joined
    assert "runtime.load_state" in joined
    assert "world_sidecar" in joined
    assert "userdata.get('GITHUB_TOKEN')" not in joined
    assert "Missing Colab Secret GITHUB_TOKEN" not in joined
    assert "anonymous HTTPS" in joined or "GIT_URL" in joined
    assert "https://github.com/lion36508/Qixi-HBI.git" in joined
    assert "subprocess.run(['git', 'clone'" in joined
    assert "cwd=HUB" in joined
    assert "'stash', 'push', '--include-untracked'" in joined
    assert "repo_local_backups" in joined
    assert "backup/colab-sync-" in joined
    assert "target_head" in joined
    assert "'stash', 'list', '--format=%H%x09%s', '-1'" in joined
    assert "stash_parts[1].startswith('On ')" in joined
    assert "'--recurse-submodules'" in joined
    assert "for stash_attempt in range(1, 4)" in joined
    assert "status_after_stash" in joined
    assert "stash_parts[1].endswith(f': {message}')" in joined
    assert "['status', '--porcelain=v1', '--untracked-files=all']" in joined
    assert "local_changes_stashes" in joined
    assert "stash_result.returncode == 0" not in joined
    assert "git_returncode" in joined
    assert "previous_checkout_recovery_branch" in joined
    assert "Git saved backup stash entries" in joined
    assert "Remaining status:" in joined
    assert "Drive repo has local changes; preserve them before updating main." not in joined
    assert "pip', 'install', '-q', '--upgrade', 'torch'" not in joined


def test_readme_colab_badge_points_to_master_notebook():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert (
        "https://colab.research.google.com/github/lion36508/Qixi-HBI/"
        "blob/main/notebooks/QIXI_2B_Colab_TPU_Master.ipynb"
    ) in readme

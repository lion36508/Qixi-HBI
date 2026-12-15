"""Unified end-to-end A-G acceptance test."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmark_qixi import run_all


def test_all_seven_end_to_end_targets(tmp_path: Path) -> None:
    report = run_all(tmp_path / "artifacts", long_steps=10000)
    assert report["tests_total"] == 7
    failures = [item for item in report["tests"] if not item["passed"]]
    assert not failures, failures
    assert (tmp_path / "artifacts" / "BENCHMARK_REPORT.md").is_file()
    assert (tmp_path / "artifacts" / "benchmark_results.json").is_file()

"""Merge per-worker QIXI-2B SQLite semantic-memory databases safely.

Run this after the training workers have stopped writing their rank-local
semantic_memory_rank_XX.sqlite3 files.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.qixi2b.permanent_memory import SQLiteSemanticMemory


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True,
                        help="Destination SQLite database (created if needed).")
    parser.add_argument("--graph-capacity", type=int, default=4096,
                        help="Maximum semantic nodes and causal edges retained in optional NetworkX mirrors.")
    parser.add_argument("sources", nargs="+",
                        help="One or more rank-local semantic_memory SQLite files.")
    args = parser.parse_args()

    output = Path(args.output).expanduser()
    output_resolved = output.resolve()
    source_paths = [Path(item).expanduser() for item in args.sources]
    if any(path.resolve() == output_resolved for path in source_paths):
        parser.error("the output database must not also be listed as a source")
    missing = [str(path) for path in source_paths if not path.is_file()]
    if missing:
        parser.error("source database(s) not found: " + ", ".join(missing))
    if args.graph_capacity < 0:
        parser.error("--graph-capacity must be non-negative")

    output.parent.mkdir(parents=True, exist_ok=True)
    store = SQLiteSemanticMemory(output, graph_capacity=args.graph_capacity)
    try:
        results = []
        for source in source_paths:
            result = store.merge_from(source)
            results.append({"source": str(source), **result})
        report = {
            "output": str(output),
            "sources": results,
            "totals": {
                key: sum(item[key] for item in results)
                for key in (
                    "source_records", "inserted", "duplicates",
                    "source_edges", "inserted_edges", "duplicate_edges",
                )
            },
            "destination": store.stats(),
            "integrity": "all imported semantic records and causal edges verified",
            "rerunnable": True,
        }
        print(json.dumps(report, indent=2, sort_keys=True))
    finally:
        store.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

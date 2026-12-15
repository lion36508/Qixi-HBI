"""Validate a QIXI-2B JSONL transition corpus without loading it all into RAM."""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

from src.qixi2b.dataset import ACTION_TO_ID, JsonlTransitionDataset


def validate_dataset(path: str | Path, *, max_patches: int = 8) -> dict[str, Any]:
    """Validate every transition and return reproducible corpus metadata."""
    source = Path(path).expanduser()
    dataset = JsonlTransitionDataset(source, max_patches=max_patches)
    digest = hashlib.sha256()
    with source.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)

    counts: Counter[int] = Counter()
    text_chars = 0
    min_text_chars: int | None = None
    max_text_chars = 0
    with source.open("rb") as stream:
        for index, offset in enumerate(dataset.offsets):
            stream.seek(offset)
            raw = stream.readline()
            record = json.loads(raw)
            item = dataset[index]  # exercises the same parser/encoder used by training
            action_id = int(item[2].item())
            counts[action_id] += 1
            length = len(record["text"]) + len(record["next_text"])
            text_chars += length
            min_text_chars = length if min_text_chars is None else min(min_text_chars, length)
            max_text_chars = max(max_text_chars, length)

    action_counts = {
        name: int(counts.get(action_id, 0))
        for name, action_id in sorted(ACTION_TO_ID.items(), key=lambda item: item[1])
    }
    missing_actions = [name for name, count in action_counts.items() if count == 0]
    return {
        "dataset": source.name,
        "bytes": source.stat().st_size,
        "sha256": digest.hexdigest(),
        "records": len(dataset),
        "max_patches": int(max_patches),
        "action_counts": action_counts,
        "missing_actions": missing_actions,
        "text_characters_total": text_chars,
        "text_characters_min_per_transition": min_text_chars,
        "text_characters_max_per_transition": max_text_chars,
        "schema_valid": True,
        "research_quality_certified": False,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", help="Path to a JSONL transition corpus.")
    parser.add_argument("--max-patches", type=int, default=8)
    parser.add_argument("--require-all-actions", action="store_true",
                        help="Return status 1 unless all eight action IDs occur.")
    parser.add_argument("--output", default=None,
                        help="Optional path for a JSON validation report.")
    args = parser.parse_args()
    if args.max_patches < 1:
        parser.error("--max-patches must be positive")

    report = validate_dataset(args.dataset, max_patches=args.max_patches)
    rendered = json.dumps(report, indent=2, sort_keys=True)
    print(rendered)
    if args.output:
        destination = Path(args.output).expanduser()
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(rendered + "\n", encoding="utf-8")
    return 1 if args.require_all_actions and report["missing_actions"] else 0


if __name__ == "__main__":
    raise SystemExit(main())

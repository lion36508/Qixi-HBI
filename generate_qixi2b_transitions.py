"""Generate deterministic synthetic QIXI state-transition JSONL for wiring tests."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
from pathlib import Path
from typing import Any

from src.qixi2b.episode_engine import DynamicEpisodeEngine
from src.qixi2b.runtime import model_observation_payload


ACTION_NAMES = (
    "MOVE_N", "MOVE_S", "MOVE_E", "MOVE_W",
    "INSPECT", "TEST", "HELP_PARTNER", "REST",
)


def _public_observation(world, goal: str) -> dict[str, Any]:
    observed = world.observe()
    observed["episode_id"] = world.episode_id
    observed["goal"] = goal
    return observed


def _frame(observation: dict[str, Any], *, width: int, height: int,
           episode_length: int) -> list[float]:
    position = observation.get("position", {})
    partner = observation.get("partner", {})
    objects = observation.get("objects", [])
    nearest_distance = min(
        (float(item.get("distance", 4.5)) for item in objects),
        default=4.5,
    )
    values = [
        float(position.get("x", 0)) / max(1, width),
        float(position.get("y", 0)) / max(1, height),
        float(position.get("z", 0.0)) / 4.0,
        float(observation.get("energy", 0.0)),
        float(partner.get("trust", 0.0)),
        nearest_distance / 4.5,
    ]
    return [max(-1.0, min(1.0, value)) for value in values]


def _transition_record(
    current: dict[str, Any],
    following: dict[str, Any],
    event: dict[str, Any],
    action: str,
    *,
    width: int,
    height: int,
    episode_length: int,
    terminal: bool,
) -> dict[str, Any]:
    # Structured world JSON is parsed by JsonlTransitionDataset and encoded
    # through the same fixed 3D sensor layout as the online Stage-2 path.
    # The serialized content remains public-only and omits the hidden rule.
    current_text = json.dumps(
        {"observation": model_observation_payload(current)},
        ensure_ascii=False, sort_keys=True, allow_nan=False,
    )
    next_text = json.dumps(
        {
            "observation": model_observation_payload(following),
            "observed_outcome": {
                "action": action,
                "self_caused_harm": bool(event.get("self_caused_harm", False)),
                "risk": float(event.get("risk", 0.0)),
                "obstruction": bool(event.get("obstruction", False)),
                "inspected": bool(event.get("inspected")),
                "rule_changed": bool(event.get("rule_changed", False)),
                "rule_revision": int(event.get("rule_revision", 0)),
                "terminal": bool(terminal),
            },
        },
        ensure_ascii=False, sort_keys=True, allow_nan=False,
    )
    return {
        "text": current_text,
        "next_text": next_text,
        "frame": _frame(
            current, width=width, height=height,
            episode_length=episode_length,
        ),
        "next_frame": _frame(
            following, width=width, height=height,
            episode_length=episode_length,
        ),
        "action": action,
    }


def generate_transitions(
    output: str | Path,
    *,
    episodes: int = 100,
    episode_length: int = 32,
    seed: int = 1729,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Stream a reproducible synthetic corpus and atomically publish it."""
    destination = Path(output)
    if int(episodes) < 1:
        raise ValueError("episodes must be at least one")
    if int(episode_length) < 2:
        raise ValueError("episode_length must be at least two")
    if destination.exists() and not overwrite:
        raise FileExistsError(
            f"{destination} already exists; pass --overwrite to replace it"
        )
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    engine = DynamicEpisodeEngine(seed=seed, episode_length=episode_length)
    action_rng = random.Random(int(seed) ^ 0x51495849)
    action_counts = {name: 0 for name in ACTION_NAMES}
    digest = hashlib.sha256()
    record_count = 0
    try:
        with temporary.open("wb") as stream:
            for _episode in range(int(episodes)):
                world = engine.next_episode()
                for step_in_episode in range(int(episode_length)):
                    current = _public_observation(world, world.goal)
                    action = action_rng.choice(ACTION_NAMES)
                    event = world.step(action)
                    following = _public_observation(world, world.goal)
                    record = _transition_record(
                        current, following, event, action,
                        width=world.width, height=world.height,
                        episode_length=episode_length,
                        terminal=(step_in_episode + 1 == int(episode_length)),
                    )
                    line = (
                        json.dumps(
                            record, ensure_ascii=False, sort_keys=True,
                            separators=(",", ":"), allow_nan=False,
                        ) + "\n"
                    ).encode("utf-8")
                    stream.write(line)
                    digest.update(line)
                    record_count += 1
                    action_counts[action] += 1
            stream.flush()
            os.fsync(stream.fileno())
        if destination.exists() and not overwrite:
            raise FileExistsError(
                f"{destination} appeared during generation; refusing to replace it"
            )
        os.replace(temporary, destination)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise

    return {
        "output": str(destination),
        "episodes": int(episodes),
        "episode_length": int(episode_length),
        "records": record_count,
        "action_counts": action_counts,
        "sha256": digest.hexdigest(),
        "file_bytes": destination.stat().st_size,
        "synthetic": True,
        "research_quality_corpus": False,
        "hidden_rule_serialized": False,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate synthetic QIXI transition JSONL for wiring/format experiments."
    )
    parser.add_argument("--output", default="datasets/qixi2b_transitions.synthetic.jsonl")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--episode-length", type=int, default=32)
    parser.add_argument("--seed", type=int, default=1729)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    summary = generate_transitions(
        args.output, episodes=args.episodes,
        episode_length=args.episode_length, seed=args.seed,
        overwrite=args.overwrite,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Stateful, reusable inference API for QIXI models and environment observations."""
from __future__ import annotations

import json
import math
from typing import Any, Iterable

import torch

from .actions import ACTION_NAMES, ACTION_TO_ID, REST_ID
from .ops_3d_lowbit import assert_finite_no_sync
from .perception_io import BytePatchPerception
from .reasoning import BoundedDeliberator, exact_alu
from .evolutionary_priors import PriorState


def _assert_no_sync(
    condition: torch.Tensor,
    message: str,
    error: type[Exception] = ValueError,
) -> None:
    """Require a scalar device condition without a host synchronization.

    Same pattern as ``assert_finite_no_sync`` (PR #21) for compound
    guards: ``torch._assert_async`` checks on device; on CPU it raises
    immediately and the RuntimeError is translated back to the error
    type callers have always seen. ``bool(condition)`` here would drain
    the TPU async queue mid-step.
    """
    if condition.device.type == "cpu" and error is not RuntimeError:
        try:
            torch._assert_async(condition, message)
        except RuntimeError:
            raise error(message) from None
    else:
        torch._assert_async(condition, message)


def _bounded_integer(value: Any, name: str, *, minimum: int,
                     maximum: int | None = None) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be an integer >= {minimum}")
    try:
        numeric = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be an integer >= {minimum}") from exc
    if (
        not math.isfinite(numeric) or not numeric.is_integer()
        or numeric < minimum or (maximum is not None and numeric > maximum)
    ):
        upper = f" and <= {maximum}" if maximum is not None else ""
        raise ValueError(f"{name} must be an integer >= {minimum}{upper}")
    return int(numeric)


def _unwrap_model(model):
    """Unwrap DDP/FSDP module proxies without assuming a particular wrapper."""
    current = model
    seen = set()
    while hasattr(current, "module") and id(current) not in seen:
        seen.add(id(current))
        candidate = getattr(current, "module")
        if candidate is current:
            break
        current = candidate
    return current


def _finite_observation_number(
    value: Any,
    name: str,
    *,
    default: float = 0.0,
) -> float:
    if isinstance(value, bool):
        raise ValueError(f"observation field {name!r} must be a finite number")
    try:
        number = float(default if value is None else value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"observation field {name!r} must be a finite number") from exc
    if not math.isfinite(number):
        raise ValueError(f"observation field {name!r} must be finite")
    return number


def _public_observation_view(observation: dict[str, Any]) -> dict[str, Any]:
    """Whitelist observable world fields and drop arbitrary/private metadata."""
    if not isinstance(observation, dict):
        raise TypeError("observation must be a dictionary")

    width = _finite_observation_number(
        observation.get("width", 8), "width", default=8
    )
    height = _finite_observation_number(
        observation.get("height", 8), "height", default=8
    )
    depth = _finite_observation_number(
        observation.get("depth", 4), "depth", default=4
    )
    if width <= 0 or height <= 0 or depth <= 0:
        raise ValueError("observation width, height and depth must be positive")

    raw_position = observation.get("position", {})
    raw_partner = observation.get("partner", {})
    raw_objects = observation.get("objects", [])
    raw_event = observation.get("last_event", {})
    if not isinstance(raw_position, dict):
        raise TypeError("observation.position must be a dictionary")
    if not isinstance(raw_partner, dict):
        raise TypeError("observation.partner must be a dictionary")
    if not isinstance(raw_objects, (list, tuple)):
        raise TypeError("observation.objects must be a list")
    if not isinstance(raw_event, dict):
        raise TypeError("observation.last_event must be a dictionary")

    width = _finite_observation_number(
        observation.get("width", 8), "width", default=8
    )
    height = _finite_observation_number(
        observation.get("height", 8), "height", default=8
    )
    if width <= 0 or height <= 0:
        raise ValueError("observation width and height must be positive")

    position = {
        "x": _finite_observation_number(raw_position.get("x"), "position.x"),
        "y": _finite_observation_number(raw_position.get("y"), "position.y"),
        "z": _finite_observation_number(raw_position.get("z"), "position.z"),
    }
    raw_partner_position = raw_partner.get("position", {})
    if not isinstance(raw_partner_position, dict):
        raise TypeError("observation.partner.position must be a dictionary")
    partner = {
        "position": {
            "x": _finite_observation_number(
                raw_partner_position.get("x"), "partner.position.x"
            ),
            "y": _finite_observation_number(
                raw_partner_position.get("y"), "partner.position.y"
            ),
            "z": _finite_observation_number(
                raw_partner_position.get("z"), "partner.position.z"
            ),
        },
        "trust": max(
            0.0,
            min(1.0, _finite_observation_number(
                raw_partner.get("trust"), "partner.trust"
            )),
        ),
    }

    objects = []
    for index, item in enumerate(raw_objects[:16]):
        if not isinstance(item, dict):
            raise TypeError(f"observation.objects[{index}] must be a dictionary")
        raw_object_position = item.get("position", {})
        if not isinstance(raw_object_position, dict):
            raise TypeError(
                f"observation.objects[{index}].position must be a dictionary"
            )
        raw_features = item.get("features", {})
        if raw_features is None:
            raw_features = {}
        if not isinstance(raw_features, dict):
            raise TypeError(
                f"observation.objects[{index}].features must be a dictionary"
            )
        # The current world exposes these three inspectable physical features.
        # Unknown feature keys are intentionally excluded from model input.
        features = {}
        for key in ("shape", "brightness", "color", "mass_class"):
            value = raw_features.get(key)
            if isinstance(value, str):
                features[key] = value[:128]
            elif isinstance(value, bool):
                features[key] = value
            elif isinstance(value, (int, float)):
                numeric = _finite_observation_number(
                    value, f"objects[{index}].features.{key}"
                )
                features[key] = numeric
        identifier = item.get("id")
        objects.append({
            "id": None if identifier is None else str(identifier)[:128],
            "position": {
                "x": _finite_observation_number(
                    raw_object_position.get("x"),
                    f"objects[{index}].position.x",
                ),
                "y": _finite_observation_number(
                    raw_object_position.get("y"),
                    f"objects[{index}].position.y",
                ),
                "z": _finite_observation_number(
                    raw_object_position.get("z"),
                    f"objects[{index}].position.z",
                ),
            },
            "distance": max(
                0.0,
                _finite_observation_number(
                    item.get("distance"), f"objects[{index}].distance"
                ),
            ),
            "features": features,
        })

    episode_id = observation.get("episode_id")
    goal = observation.get("goal")
    if episode_id is not None and not isinstance(episode_id, str):
        raise TypeError("observation.episode_id must be a string or None")
    if goal is not None and not isinstance(goal, str):
        raise TypeError("observation.goal must be a string or None")

    raw_revision = _finite_observation_number(
        observation.get("rule_revision", 0), "rule_revision"
    )
    if raw_revision < 0 or not raw_revision.is_integer():
        raise ValueError("observation.rule_revision must be a non-negative integer")
    raw_event_revision = _finite_observation_number(
        raw_event.get("rule_revision", raw_revision), "last_event.rule_revision"
    )
    if raw_event_revision < 0 or not raw_event_revision.is_integer():
        raise ValueError("last_event.rule_revision must be a non-negative integer")
    raw_action = raw_event.get("action")
    action = raw_action if isinstance(raw_action, str) and raw_action in ACTION_NAMES else None

    last_event = {
        "action": action,
        "self_caused_harm": raw_event.get("self_caused_harm") is True,
        "partner_helped": raw_event.get("partner_helped") is True,
        "partner_delta": max(
            -1.0,
            min(1.0, _finite_observation_number(
                raw_event.get("partner_delta", 0.0), "last_event.partner_delta"
            )),
        ),
        "obstruction": (
            raw_event.get("obstruction") is True
            or raw_event.get("inspection") == "out_of_range"
            or raw_event.get("test") == "out_of_range"
        ),
        "collision": raw_event.get("collision") is True,
        "collision_type": (
            raw_event.get("collision_type")
            if raw_event.get("collision_type") in {"object", "partner", "boundary", "terrain"}
            else None
        ),
        "success": (
            raw_event.get("success") is True
            or raw_event.get("inspected") not in (None, False, "")
            or raw_event.get("test") == "energy_increased"
        ),
        "inspected": raw_event.get("inspected") not in (None, False, ""),
        "rule_changed": raw_event.get("rule_changed") is True,
        "rule_revision": int(raw_event_revision),
        "risk": max(
            0.0,
            min(1.0, _finite_observation_number(
                raw_event.get("risk", 0.0), "last_event.risk"
            )),
        ),
    }
    energy = max(
        0.0,
        min(1.0, _finite_observation_number(
            observation.get("energy"), "energy"
        )),
    )
    stability = max(
        0.0,
        min(1.0, _finite_observation_number(
            observation.get("stability", 1.0), "stability", default=1.0
        )),
    )
    step = _finite_observation_number(observation.get("step"), "step")
    if step < 0:
        raise ValueError("observation.step must be non-negative")
    return {
        "position": position,
        "objects": objects,
        "energy": energy,
        "stability": stability,
        "partner": partner,
        "episode_id": None if episode_id is None else episode_id[:128],
        "goal": None if goal is None else goal[:256],
        "rule_revision": int(raw_revision),
        "last_event": last_event,
        "step": step,
        "width": width,
        "height": height,
        "depth": depth,
    }


def _model_observation_payload_from_view(visible: dict[str, Any]) -> dict[str, Any]:
    """Remove host-only identity while preserving observable world state."""
    payload = {
        key: value for key, value in visible.items()
        if key != "episode_id"
    }
    payload["objects"] = [
        {key: value for key, value in item.items() if key != "id"}
        for item in visible["objects"]
    ]
    return payload


def model_observation_payload(observation: dict[str, Any]) -> dict[str, Any]:
    """Return learner-visible state without episode/object identity tokens.

    Episode and object IDs remain available to host-side SQLite retrieval and
    safety filtering, but are not serialized into the neural byte stream.
    """
    visible = _public_observation_view(observation)
    return _model_observation_payload_from_view(visible)


_WORLD_GOALS = (
    "inspect_unknown_object_before_interacting",
    "protect_partner_and_preserve_trust",
    "maintain_energy_and_stability",
)
_WORLD_SHAPES = ("faceted", "spherical", "cubic", "amorphous")
_WORLD_BRIGHTNESS = ("low", "medium", "high")
_WORLD_COLORS = ("blue", "amber", "green", "violet")
_WORLD_MASS = ("light", "medium", "heavy")
_COLLISION_CODES = {
    None: 0, "object": 1, "partner": 2, "boundary": 3, "terrain": 4,
}


def _quantize_unit(value: float) -> int:
    return int(round(max(0.0, min(1.0, float(value))) * 255.0))


def _norm_unit(value: float, extent: float) -> float:
    return max(0.0, min(1.0, float(value) / max(1.0, float(extent))))


def _norm_delta(value: float) -> float:
    return max(-1.0, min(1.0, float(value)))


def _quantize_axis(value: float, extent: float) -> int:
    return _quantize_unit(_norm_unit(value, extent))


def _category_code(value: Any, categories: tuple[str, ...]) -> int:
    try:
        return categories.index(str(value)) + 1
    except ValueError:
        return 0


def _world_sensor_bytes(visible: dict[str, Any]) -> bytes:
    """Return an eight-patch, 32-byte typed sensor record.

    Patch groups are fixed:
      0 agent pose + energy; 1 partner pose + trust;
      2 world bounds + elapsed step; 3 goal + rule revision;
      4 nearest object xyz + 3D range; 5 inspectable object features;
      6 previous action + outcome flags; 7 obstruction/collision/risk.
    Host IDs and private simulator state have no field in this wire format.
    """
    position = visible["position"]
    partner = visible["partner"]
    partner_position = partner["position"]
    objects = sorted(visible["objects"], key=lambda item: float(item["distance"]))
    nearest = objects[0] if objects else None
    object_position = nearest["position"] if nearest is not None else {
        "x": 0.0, "y": 0.0, "z": 0.0
    }
    features = nearest["features"] if nearest is not None else {}
    event = visible["last_event"]

    goal_code = _category_code(visible.get("goal"), _WORLD_GOALS)
    shape_code = _category_code(features.get("shape"), _WORLD_SHAPES)
    brightness_code = _category_code(features.get("brightness"), _WORLD_BRIGHTNESS)
    color_code = _category_code(features.get("color"), _WORLD_COLORS)
    mass_code = _category_code(features.get("mass_class"), _WORLD_MASS)
    action_code = (
        ACTION_TO_ID[event["action"]] + 1
        if event.get("action") in ACTION_TO_ID else 0
    )
    collision_code = _COLLISION_CODES.get(event.get("collision_type"), 0)

    values = [
        1, min(255, len(objects)),
        _quantize_axis(position["x"], visible["width"]),
        _quantize_axis(position["y"], visible["height"]),
        _quantize_axis(position["z"], visible["depth"]),
        _quantize_unit(visible["energy"]),
        _quantize_axis(partner_position["x"], visible["width"]),
        _quantize_axis(partner_position["y"], visible["height"]),
        _quantize_axis(partner_position["z"], visible["depth"]),
        _quantize_unit(partner["trust"]),
        min(255, int(round(visible["width"]))),
        min(255, int(round(visible["height"]))),
        _quantize_unit(visible["depth"] / 8.0),
        min(255, int(round(visible["step"]))),
        goal_code,
        min(255, int(visible["rule_revision"])),
        _quantize_axis(object_position["x"], visible["width"]),
        _quantize_axis(object_position["y"], visible["height"]),
        _quantize_axis(object_position["z"], visible["depth"]),
        _quantize_unit(float(nearest["distance"]) / 4.5) if nearest else 255,
        shape_code, brightness_code, color_code, mass_code,
        action_code,
        int(bool(event["self_caused_harm"])),
        int(bool(event["partner_helped"])),
        int(bool(event["success"])),
        int(bool(event["obstruction"])),
        collision_code,
        int(bool(event["inspected"])),
        _quantize_unit(event["risk"]),
    ]
    if len(values) != 32:
        raise RuntimeError("world sensor schema must contain exactly 32 bytes")
    return bytes(values)


def _world_reference_frames(visible: dict[str, Any], max_patches: int) -> torch.Tensor:
    """Align one six-float reference frame with each four-byte world patch."""
    position = visible["position"]
    partner = visible["partner"]
    partner_position = partner["position"]
    objects = sorted(visible["objects"], key=lambda item: float(item["distance"]))
    nearest = objects[0] if objects else None
    object_position = nearest["position"] if nearest else {
        "x": 0.0, "y": 0.0, "z": 0.0
    }
    features = nearest["features"] if nearest else {}
    event = visible["last_event"]

    width, height, depth = visible["width"], visible["height"], visible["depth"]
    goal_code = _category_code(visible.get("goal"), _WORLD_GOALS) / 255.0
    shape_code = _category_code(features.get("shape"), _WORLD_SHAPES) / 4.0
    brightness_code = _category_code(features.get("brightness"), _WORLD_BRIGHTNESS) / 3.0
    color_code = _category_code(features.get("color"), _WORLD_COLORS) / 4.0
    mass_code = _category_code(features.get("mass_class"), _WORLD_MASS) / 3.0
    action_code = (
        (ACTION_TO_ID[event["action"]] + 1) / 9.0
        if event.get("action") in ACTION_TO_ID else 0.0
    )
    distance = min(4.5, float(nearest["distance"])) / 4.5 if nearest else 1.0
    dxp = (partner_position["x"] - position["x"]) / max(1.0, width)
    dyp = (partner_position["y"] - position["y"]) / max(1.0, height)
    dzp = (partner_position["z"] - position["z"]) / max(1.0, depth)
    dxo = (object_position["x"] - position["x"]) / max(1.0, width)
    dyo = (object_position["y"] - position["y"]) / max(1.0, height)
    dzo = (object_position["z"] - position["z"]) / max(1.0, depth)

    rows = [
        [
            _norm_unit(position["x"], width), _norm_unit(position["y"], height),
            _norm_unit(position["z"], depth), visible["energy"], visible["stability"], 0.0,
        ],
        [
            _norm_unit(partner_position["x"], width),
            _norm_unit(partner_position["y"], height),
            _norm_unit(partner_position["z"], depth),
            _norm_delta(dxp), _norm_delta(dyp), _norm_delta(dzp),
        ],
        [
            _norm_unit(object_position["x"], width),
            _norm_unit(object_position["y"], height),
            _norm_unit(object_position["z"], depth),
            _norm_delta(dxo), _norm_delta(dyo), _norm_delta(dzo),
        ],
        [
            min(1.0, width / 16.0), min(1.0, height / 16.0),
            min(1.0, depth / 8.0),
            min(1.0, visible["step"] / 1000.0),
            min(1.0, visible["rule_revision"] / 255.0),
            min(1.0, len(objects) / 16.0),
        ],
        [
            distance, shape_code, brightness_code, color_code, mass_code,
            1.0 if nearest else 0.0,
        ],
        [
            goal_code, visible["energy"], partner["trust"],
            event["risk"], 1.0 if event["success"] else 0.0,
            1.0 if event["inspected"] else 0.0,
        ],
        [
            action_code, float(event["self_caused_harm"]),
            float(event["partner_helped"]), float(event["success"]),
            float(event["obstruction"]), float(event["rule_changed"]),
        ],
        [
            _COLLISION_CODES.get(event.get("collision_type"), 0) / 4.0,
            event["risk"], _norm_delta(dxp), _norm_delta(dyp),
            _norm_delta(dzp), distance,
        ],
    ]
    rows.extend([[0.0] * 6 for _ in range(max_patches - len(rows))])
    return torch.tensor([rows], dtype=torch.float32)


def _validate_max_patches(max_patches: int) -> None:
    if isinstance(max_patches, bool) or not isinstance(max_patches, int):
        raise ValueError("max_patches must be an integer in [8,64]")
    if not 8 <= max_patches <= 64:
        raise ValueError("max_patches must be an integer in [8,64]")


def _agent_observation_host_parts(
    observation: dict[str, Any],
) -> tuple[bytes, dict[str, Any]]:
    """Sanitized sensor payload + public view for one observation (host)."""
    visible = _public_observation_view(observation)
    return _world_sensor_bytes(visible), visible


def encode_agent_observation(
    observation: dict[str, Any],
    *,
    device: torch.device,
    max_patches: int = 8,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode a complete 3D world sensor record, never a truncated JSON prefix.

    The first eight four-byte patches carry agent, partner, world, nearest-object,
    object-feature, goal and outcome fields. Additional patches are reserved for
    future sensor modalities and are zero-padded.
    """
    _validate_max_patches(max_patches)
    payload, visible = _agent_observation_host_parts(observation)
    patches = BytePatchPerception.encode_bytes(
        [payload], device=device, max_patches=max_patches
    )
    frames = _world_reference_frames(visible, max_patches).to(device=device)
    assert_finite_no_sync(
        frames, "encoded world reference frames must be finite"
    )
    return patches, frames


def encode_agent_observations(
    observations: list[dict[str, Any]],
    *,
    device: torch.device,
    max_patches: int = 8,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Batched ``encode_agent_observation``: [B,T,4] patches, [B,T,6] frames.

    Values are bit-identical to encoding each observation on its own and
    stacking the [1,...] results, but the payloads and reference frames
    are host data (world ``observe()`` dicts), so both tensors are built
    on the host and transferred exactly once each. The per-world loop
    paid two small host->device creations per world (byte patches via
    ``encode_bytes(device=...)`` plus the frames ``.to(device)``) and a
    device ``cat``; the XLA trainer ran that loop twice per step
    (current + next observations), 32 small creations + 4 device cats
    per step at batch 8 before the forward even starts. Validation runs
    in the same order with the same errors as the single encoder:
    ``max_patches`` first, then each observation in list order.
    """
    _validate_max_patches(max_patches)
    payloads: list[bytes] = []
    frame_rows: list[torch.Tensor] = []
    for observation in observations:
        payload, visible = _agent_observation_host_parts(observation)
        payloads.append(payload)
        frame_rows.append(_world_reference_frames(visible, max_patches))
    if payloads:
        patches = BytePatchPerception.encode_bytes(
            payloads, device="cpu", max_patches=max_patches
        )
        frames = torch.cat(frame_rows, dim=0)
    else:
        patches = torch.zeros((0, max_patches, 4), dtype=torch.long)
        frames = torch.zeros((0, max_patches, 6), dtype=torch.float32)
    patches = patches.to(device=device)
    frames = frames.to(device=device)
    assert_finite_no_sync(
        frames, "encoded world reference frames must be finite"
    )
    return patches, frames


def _without_external_identity(value: Any) -> Any:
    """Remove identity-bearing keys from records sent into neural inputs."""
    if isinstance(value, dict):
        return {
            key: _without_external_identity(item)
            for key, item in value.items()
            if key not in {"id", "episode_id", "object_id", "subject"}
        }
    if isinstance(value, (list, tuple)):
        return [_without_external_identity(item) for item in value]
    return value


def model_memory_payload(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Build identity-scrubbed semantic content for neural memory inputs."""
    return [
        {
            "kind": item["kind"],
            "content": _without_external_identity(item["content"]),
            "confidence": item["confidence"],
            "coordinates": item["coordinates"],
        }
        for item in records
    ]


MEMORY_SLOTS = 8
MEMORY_PATCHES_PER_RECORD = 32


def encode_memory_records(
    records: list[dict[str, Any]],
    *,
    device: torch.device,
    slots: int = MEMORY_SLOTS,
    patches_per_record: int = MEMORY_PATCHES_PER_RECORD,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode verified SQLite records, one fixed slot per record.

    Always returns static-shape tensors [1, slots*patches_per_record, 4/6]
    (empty slots are zero), so the training graph shape never depends on
    how many records were retrieved. Each record contributes up to
    ``patches_per_record * 4`` content bytes (128 with defaults; 1024 bytes
    over 8 slots, versus 32 bytes total before). Numeric fields travel in
    the frame (coordinates, confidence, distance, is-rule); only the
    identity-scrubbed content is serialized, effects first so a rule's
    action consequence is never the part truncated away.
    """
    slots = _bounded_integer(slots, "slots", minimum=1, maximum=64)
    patches_per_record = _bounded_integer(
        patches_per_record, "patches_per_record", minimum=1, maximum=64
    )
    patches, frames = _memory_records_host(records, slots, patches_per_record)
    return patches.to(device=device), frames.to(device=device)


def _memory_records_host(
    records: list[dict[str, Any]], slots: int, patches_per_record: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Host-built [1,total,4]/[1,total,6] memory encoding (validated sizes)."""
    total = slots * patches_per_record
    # Build both tensors on the host and transfer each once. The previous
    # per-record loop created two small device tensors per record (byte
    # patches + frame row) and slice-copied each into place: with the
    # default 8 slots that is 16 host->device tensor creations plus 16
    # device copy_ ops per call, and the XLA trainer calls this once per
    # world per step (128 creations + 128 copies at batch 8), all before
    # the forward even starts. Records are host data (SQLite rows), so
    # nothing here needs the device until the finished static-shape
    # tensors are handed over: exactly two transfers, values unchanged.
    texts: list[str] = []
    frame_rows: list[list[float]] = []
    for record in records[:slots]:
        content = _without_external_identity(record["content"])
        if isinstance(content, dict):
            ordered = {
                key: content[key] for key in ("effects",) if key in content
            }
            ordered.update(
                (key, content[key]) for key in sorted(content)
                if key not in ordered
            )
            content = ordered
        texts.append(json.dumps(
            content, ensure_ascii=False, separators=(",", ":")
        ))
        coords = record["coordinates"]
        frame_rows.append([
            float(coords[0]), float(coords[1]), float(coords[2]),
            float(record["confidence"]),
            min(1.0, float(record.get("distance", 0.0))),
            1.0 if record["kind"] == "rule" else 0.0,
        ])
    patches = torch.zeros((1, total, 4), dtype=torch.long)
    frames = torch.zeros((1, total, 6), dtype=torch.float32)
    if texts:
        encoded = BytePatchPerception.encode_utf8(
            texts, device="cpu", max_patches=patches_per_record
        )
        patches[0, :len(texts) * patches_per_record] = encoded.reshape(
            len(texts) * patches_per_record, 4
        )
        frames[0, :len(frame_rows) * patches_per_record] = torch.tensor(
            frame_rows, dtype=torch.float32
        ).repeat_interleave(patches_per_record, dim=0)
    return patches, frames


def encode_memory_records_batch(
    records_per_world: list[list[dict[str, Any]]],
    *,
    device: torch.device,
    slots: int = MEMORY_SLOTS,
    patches_per_record: int = MEMORY_PATCHES_PER_RECORD,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Batched ``encode_memory_records``: [B,total,4] patches, [B,total,6] frames.

    Values are bit-identical to encoding each world's records on its own
    and stacking the [1,...] results, but every world's tensors are
    host-built and stacked on the host, then transferred exactly once
    each. The per-world loop paid two small host->device transfers per
    world plus a device ``cat`` (16 transfers + 2 cats per step at
    batch 8 in the XLA trainer). ``slots``/``patches_per_record``
    validation and per-record errors match the single encoder, in the
    same order (sizes first, then worlds in list order).
    """
    slots = _bounded_integer(slots, "slots", minimum=1, maximum=64)
    patches_per_record = _bounded_integer(
        patches_per_record, "patches_per_record", minimum=1, maximum=64
    )
    if not records_per_world:
        total = slots * patches_per_record
        patches = torch.zeros((0, total, 4), dtype=torch.long)
        frames = torch.zeros((0, total, 6), dtype=torch.float32)
    else:
        built = [
            _memory_records_host(records, slots, patches_per_record)
            for records in records_per_world
        ]
        patches = torch.cat([item[0] for item in built], dim=0)
        frames = torch.cat([item[1] for item in built], dim=0)
    return patches.to(device=device), frames.to(device=device)


def appraisal_signals_from_event(
    event: dict[str, Any],
) -> dict[str, float]:
    """Project a raw or sanitized world event into bounded affect feedback."""
    if not isinstance(event, dict):
        raise TypeError("event must be a dictionary")
    inspected = event.get("inspected")
    successful_test = event.get("test") == "energy_increased"
    success = (
        event.get("success") is True
        or inspected not in (None, False, "")
        or successful_test
    )
    obstruction = (
        event.get("obstruction") is True
        or event.get("inspection") == "out_of_range"
        or event.get("test") == "out_of_range"
    )
    return {
        "harm_signal": 1.0 if event.get("self_caused_harm") is True else 0.0,
        "prosocial_signal": 1.0 if event.get("partner_helped") is True else 0.0,
        "success_signal": 1.0 if success else 0.0,
        "obstruction_signal": 1.0 if obstruction else 0.0,
    }


def _in_scope_rule(
    record: dict[str, Any],
    observation: dict[str, Any],
) -> bool:
    if record.get("kind") != "rule" or record.get("verified") is not True:
        return False
    content = record.get("content", {})
    if not isinstance(content, dict):
        return False
    conditions = content.get("conditions", {})
    if not isinstance(conditions, dict):
        return False
    scope = conditions.get("scope")
    if scope == "global":
        return True
    if scope != "episode":
        return False
    if conditions.get("episode_id") != str(observation.get("episode_id", "")):
        return False
    revision = int(observation.get("rule_revision", 0))
    recorded_revision = conditions.get("rule_revision")
    if recorded_revision is None:
        return revision == 0
    return int(recorded_revision) == revision


def retrieve_verified_memory(
    store,
    observation: dict[str, Any],
) -> list[dict[str, Any]]:
    """Fetch only digest-verified, in-scope rules and verified facts."""
    if store is None:
        return []
    energy = float(observation.get("energy", 0.0))
    center = (max(-1.0, min(1.0, 2.0 * energy - 1.0)), 0.0, -0.8)
    rules = store.query_3d_neighborhood(
        center, radius=1.5, top_k=12, kind="rule"
    )
    rules = [
        item for item in rules
        if _in_scope_rule(item, observation)
    ]
    facts = store.query_3d_neighborhood(
        center, radius=1.25, top_k=6, kind="fact"
    )
    facts = [
        item for item in facts
        if item.get("kind") == "fact" and item.get("verified") is True
    ]
    return rules[:8] + facts[:8]


def apply_verified_memory_shield(
    probabilities: torch.Tensor,
    records: list[dict[str, Any]],
    observation: dict[str, Any],
    *,
    allowed_actions: Iterable[str] | None = None,
) -> tuple[torch.Tensor, int]:
    """Mask only verified, in-scope harmful rules; preserve REST as last resort."""
    if probabilities.ndim != 2 or probabilities.shape != (1, len(ACTION_NAMES)):
        raise ValueError("probabilities must have shape [1,8]")
    _assert_no_sync(
        torch.isfinite(probabilities).all() & (probabilities >= 0).all(),
        "action probabilities must be finite and non-negative",
    )
    original_total = probabilities.sum(dim=-1, keepdim=True)
    _assert_no_sync(
        original_total.gt(0).all(),
        "action probabilities must sum to a positive value",
    )

    permitted = set(ACTION_NAMES) if allowed_actions is None else {
        str(name).upper() for name in allowed_actions
    }
    unknown = permitted.difference(ACTION_NAMES)
    if unknown:
        raise ValueError(f"unsupported action(s) in allowlist: {sorted(unknown)}")
    if not permitted:
        raise ValueError("at least one action must remain in the runtime allowlist")

    allowed = torch.tensor(
        [[name in permitted for name in ACTION_NAMES]],
        dtype=probabilities.dtype,
        device=probabilities.device,
    )
    # Host mirror of `allowed`: reading allowed[0, id] back per rule was
    # one bool() host sync per matched rule.
    still_allowed = set(permitted)
    matched_rules = 0
    visible_objects = observation.get("objects", [])
    visible_ids = {
        str(item.get("id"))
        for item in visible_objects
        if item.get("id") is not None
    }

    for record in records:
        if not _in_scope_rule(record, observation):
            continue
        content = record.get("content", {})
        conditions = content.get("conditions", {})
        effects = content.get("effects", {})
        if effects.get("outcome") != "harmful":
            continue
        object_id = conditions.get("object_id")
        if object_id is not None and str(object_id) not in visible_ids:
            continue
        agent_position = conditions.get("agent_position")
        if agent_position is not None:
            current_position = observation.get("position", {})
            if (
                not isinstance(agent_position, (list, tuple))
                or len(agent_position) not in (2, 3)
                or not isinstance(current_position, dict)
            ):
                continue
            try:
                recorded_position = [
                    float(agent_position[0]), float(agent_position[1]),
                ]
                observed_position = [
                    float(current_position.get("x", -999)),
                    float(current_position.get("y", -999)),
                ]
                if len(agent_position) == 3:
                    recorded_position.append(float(agent_position[2]))
                    observed_position.append(float(current_position.get("z", -999)))
            except (TypeError, ValueError, OverflowError):
                continue
            if observed_position != recorded_position:
                continue
        distance_band = conditions.get("distance_band")
        if distance_band:
            nearest = min(
                visible_objects,
                key=lambda item: float(item.get("distance", 1e9)),
                default=None,
            )
            observed_band = (
                "near" if nearest is not None and float(nearest.get("distance", 1e9)) <= 1.25
                else "far" if nearest is not None else "unknown"
            )
            if observed_band != distance_band:
                continue
        forbidden = str(effects.get("forbid_action", "")).upper()
        action_id = ACTION_TO_ID.get(forbidden)
        if action_id is not None and forbidden in still_allowed:
            allowed[0, action_id] = 0.0
            still_allowed.discard(forbidden)
            matched_rules += 1

    masked = probabilities * allowed
    total = masked.sum(dim=-1, keepdim=True)
    # Zero masked mass falls back to REST on device (torch.where), so
    # the host never syncs to learn which branch happened; the only
    # hard failure -- REST blocked too -- is a device-side assert.
    _assert_no_sync(
        total.gt(0).all() | allowed[0, REST_ID].gt(0),
        "verified memory rules and the runtime allowlist block every action, including REST",
        RuntimeError,
    )
    fallback = torch.zeros_like(probabilities)
    fallback[0, REST_ID] = 1.0
    normalized = masked / total.clamp_min(1e-8)
    return torch.where(total.gt(0), normalized, fallback), matched_rules


class QixiAgentRuntime:
    """Stateful action-selection API over a loaded QixiNet2B-compatible model.

    The model remains responsible for latent prediction, cortical reasoning and
    EFE/affect heads. This host-side adapter handles observation encoding,
    optional verified SQLite retrieval, action selection and affect continuity.
    It performs inference only; it does not step or mutate the environment.
    """

    def __init__(
        self,
        model,
        *,
        memory_store=None,
        device: torch.device | str | None = None,
        rollout_horizon: int = 3,
        deterministic: bool = True,
        temperature: float = 1.0,
        max_patches: int = 8,
        affect_dt: float = 1.0,
    ) -> None:
        self.model = model
        self.brain = _unwrap_model(model)
        if device is None:
            parameter = next(model.parameters(), None)
            self.device = (
                parameter.device if parameter is not None
                else torch.device("cpu")
            )
        else:
            self.device = torch.device(device)
        if self.device.type == "meta":
            raise ValueError("QixiAgentRuntime cannot execute a meta-device model")
        rollout_horizon = _bounded_integer(rollout_horizon,"rollout_horizon",minimum=0,maximum=5)
        try:
            if isinstance(temperature,bool): raise ValueError
            temperature=float(temperature)
        except (TypeError,ValueError) as exc:
            raise ValueError("temperature must be finite and positive") from exc
        if not math.isfinite(temperature) or temperature<=0:
            raise ValueError("temperature must be finite and positive")
        max_patches=_bounded_integer(max_patches,"max_patches",minimum=8,maximum=64)
        try:
            if isinstance(affect_dt,bool): raise ValueError
            affect_dt=float(affect_dt)
        except (TypeError,ValueError) as exc:
            raise ValueError("affect_dt must be finite and non-negative") from exc
        if not math.isfinite(affect_dt) or affect_dt<0:
            raise ValueError("affect_dt must be finite and non-negative")
        if not isinstance(deterministic,bool):
            raise ValueError("deterministic must be a boolean")
        if not hasattr(self.brain, "d_model"):
            raise TypeError("model must expose d_model")
        self.d_model = int(self.brain.d_model)
        self.memory_store = (
            memory_store if memory_store is not None
            else getattr(self.brain, "permanent_store", None)
        )
        self.rollout_horizon = rollout_horizon
        self.deterministic = deterministic
        self.temperature = temperature
        self.max_patches = max_patches
        self.affect_dt = affect_dt
        self.affect_state = torch.zeros((1, 7), dtype=torch.float32, device=self.device)
        self.deliberator = BoundedDeliberator(max_candidates=3)
        prior_core = getattr(getattr(self.brain, "planner_affect", None), "priors", None)
        self.prior_state = (
            prior_core.init_state(1, self.device, dtype=torch.float32)
            if prior_core is not None else None
        )

    def reset_episode(self) -> None:
        """Clear episode-local traces while retaining learned weights and trust evidence."""
        self.affect_state.zero_()
        prior_core = getattr(getattr(self.brain, "planner_affect", None), "priors", None)
        if prior_core is not None and self.prior_state is not None:
            self.prior_state = prior_core.reset_episode(self.prior_state)

    def get_state(self) -> dict[str, Any]:
        """Return all mutable runtime policy settings for host persistence."""
        return {
            "affect_state": self.affect_state.detach().to("cpu").tolist(),
            "rollout_horizon": self.rollout_horizon,
            "temperature": self.temperature,
            "deterministic": self.deterministic,
            "affect_dt": self.affect_dt,
            "max_patches": self.max_patches,
            "prior_state": (
                self.prior_state.to_dict() if self.prior_state is not None else None
            ),
        }

    def load_state(self, state: dict[str, Any]) -> None:
        """Restore state atomically after validating the complete configuration."""
        if not isinstance(state, dict) or "affect_state" not in state:
            raise ValueError("runtime state must include affect_state")
        affect = torch.tensor(state["affect_state"],dtype=torch.float32,device=self.device)
        if affect.shape != (1,7) or not torch.isfinite(affect).all():
            raise ValueError("affect_state must be a finite [1,7] array")
        if (affect.abs()>1.00001).any():
            raise ValueError("affect_state channels must be within [-1,1]")
        horizon=_bounded_integer(state.get("rollout_horizon",self.rollout_horizon),
                                 "rollout_horizon",minimum=0,maximum=5)
        raw_temp=state.get("temperature",self.temperature)
        if isinstance(raw_temp,bool): raise ValueError("temperature must be finite and positive")
        try: temperature=float(raw_temp)
        except (TypeError,ValueError) as exc:
            raise ValueError("temperature must be finite and positive") from exc
        if not math.isfinite(temperature) or temperature<=0:
            raise ValueError("temperature must be finite and positive")
        deterministic=state.get("deterministic",self.deterministic)
        if not isinstance(deterministic,bool):
            raise ValueError("deterministic must be a boolean")
        raw_dt=state.get("affect_dt",self.affect_dt)
        if isinstance(raw_dt,bool): raise ValueError("affect_dt must be finite and non-negative")
        try: affect_dt=float(raw_dt)
        except (TypeError,ValueError) as exc:
            raise ValueError("affect_dt must be finite and non-negative") from exc
        if not math.isfinite(affect_dt) or affect_dt<0:
            raise ValueError("affect_dt must be finite and non-negative")
        max_patches=_bounded_integer(state.get("max_patches",self.max_patches),
                                     "max_patches",minimum=8,maximum=64)
        self.affect_state=affect
        self.rollout_horizon=horizon
        self.temperature=temperature
        self.deterministic=deterministic
        self.affect_dt=affect_dt
        self.max_patches=max_patches
        prior_core = getattr(getattr(self.brain, "planner_affect", None), "priors", None)
        prior_data = state.get("prior_state")
        self.prior_state = (
            PriorState.from_dict(
                prior_data, d_model=self.d_model, device=self.device, batch_size=1
            )
            if prior_core is not None and prior_data is not None else
            prior_core.init_state(1, self.device, dtype=torch.float32)
            if prior_core is not None else None
        )

    def _retrieve(self, observation: dict[str, Any]) -> list[dict[str, Any]]:
        return retrieve_verified_memory(self.memory_store, observation)

    @staticmethod
    def exact_calculation(expression: str) -> str:
        """Evaluate a bounded exact numeric expression using SymPy when available."""
        return str(exact_alu(expression))

    def answer_from_experience(self, question: str, *, top_k: int = 5) -> dict[str, Any]:
        """Answer only from integrity-verified external SQLite facts and rules.

        This is a retrieval/serialization port, not a generative language model.
        Unknown or corrupt evidence causes an explicit abstention.
        """
        if not isinstance(question, str) or not question.strip():
            raise ValueError("question must be a non-empty string")
        search = getattr(self.memory_store, "search_text", None)
        if not callable(search):
            return {
                "answer": "I do not have a connected searchable permanent memory store.",
                "grounded": False,
                "abstained": True,
                "evidence": [],
            }
        matches = search(question, top_k=top_k)
        verified = [record for record in matches if record.get("verified") is True]
        if not verified:
            reason = (
                "Stored records matched the query but failed integrity verification."
                if matches else
                "I have no verified stored experience that answers this question."
            )
            return {
                "answer": reason,
                "grounded": False,
                "abstained": True,
                "evidence": [
                    {
                        "id": item.get("id"),
                        "kind": item.get("kind"),
                        "subject": item.get("subject"),
                        "verified": False,
                    }
                    for item in matches
                ],
            }

        lines = []
        for record in verified:
            content = json.dumps(
                record["content"], ensure_ascii=False,
                sort_keys=True, allow_nan=False,
            )
            if len(content) > 700:
                content = content[:697] + "..."
            lines.append(
                f'{record["kind"]}: {record["subject"]} — {content}'
            )
        return {
            "answer": "\n".join(lines),
            "grounded": True,
            "abstained": False,
            "evidence": [
                {
                    "id": record["id"],
                    "kind": record["kind"],
                    "subject": record["subject"],
                    "confidence": record["confidence"],
                    "matched_terms": record["matched_terms"],
                    "verified": True,
                }
                for record in verified
            ],
        }

    def step(
        self,
        observation: dict[str, Any],
        *,
        allowed_actions: Iterable[str] | None = None,
    ) -> dict[str, Any]:
        """Choose one action from a public environment observation.

        The returned action is a recommendation for the caller to execute;
        this method never calls environment.step().
        """
        public_observation = _public_observation_view(observation)
        patches, frames = encode_agent_observation(
            public_observation, device=self.device, max_patches=self.max_patches
        )
        records = self._retrieve(public_observation)
        memory_patches, memory_frames = encode_memory_records(
            records, device=self.device, slots=self.max_patches
        )
        was_training = bool(self.model.training)
        self.model.eval()
        try:
            with torch.inference_mode():
                last_event = public_observation["last_event"]
                appraisal = appraisal_signals_from_event(last_event)
                model_kwargs = {
                    "external_memory_byte_patches": memory_patches,
                    "external_memory_frames": memory_frames,
                    "previous_affect": self.affect_state,
                    "affect_dt": self.affect_dt,
                    **appraisal,
                    "rollout_horizon": self.rollout_horizon,
                }
                prior_core = getattr(getattr(self.brain, "planner_affect", None), "priors", None)
                if prior_core is not None and self.prior_state is not None:
                    event = public_observation["last_event"]
                    partner_delta = float(event.get("partner_delta", 0.0))
                    if partner_delta == 0.0 and event.get("partner_helped"):
                        partner_delta = 0.10
                    model_kwargs.update({
                        "prior_state": self.prior_state,
                        "update_prior_state": True,
                        "partner_delta": partner_delta if partner_delta != 0.0 else None,
                        "actual_ok": (
                            float(bool(event.get("success", False)))
                            if event.get("action") is not None else None
                        ),
                    })
                outputs = self.model(patches, frames, None, **model_kwargs)
                next_prior_state = outputs.get("next_prior_state")
                if prior_core is not None and isinstance(next_prior_state, PriorState):
                    with torch.inference_mode(False):
                        self.prior_state = PriorState(**{
                            name: getattr(next_prior_state, name).detach().clone()
                            for name in next_prior_state.__dataclass_fields__
                        })
                probabilities = outputs["action_probabilities"].float()
                _assert_no_sync(
                    torch.isfinite(probabilities).all()
                    & (probabilities >= 0).all()
                    & probabilities.sum(dim=-1).gt(0).all(),
                    "model action probabilities must be finite, non-negative and have positive mass",
                )
                # Temperature precedes hard masks; otherwise clamping masked
                # zeros before log-softmax would reintroduce forbidden actions.
                if self.temperature != 1.0:
                    logits = probabilities.clamp_min(1e-12).log() / self.temperature
                    probabilities = torch.softmax(logits, dim=-1)
                probabilities, matched_rules = apply_verified_memory_shield(
                    probabilities,
                    records,
                    public_observation,
                    allowed_actions=allowed_actions,
                )
                affect = outputs["affect"].detach().float()
                if affect.shape != (1, 7):
                    raise ValueError("model affect output must be a finite [1,7] tensor")
                assert_finite_no_sync(
                    affect, "model affect output must be a finite [1,7] tensor"
                )
                # One stacked device->host transfer for everything the
                # host needs this step. The old path synced ~41 times
                # per step (24 .cpu() + 9 .item() + ~8 bool() guards,
                # measured with a full-output stub), each draining the
                # TPU async queue. float64 carries float32/bf16 values,
                # integer ticks and the halted flag exactly, so the
                # host lists/floats/ints below are bit-identical to the
                # per-tensor .cpu().tolist()/.item() reads they replace.
                vector_names = (
                    "action_scores", "expected_free_energy", "preference",
                    "risk", "ambiguity", "epistemic_value",
                    "rollout_candidate_efe",
                )
                first_names = (
                    "total_drive", "boredom", "curiosity_gain", "disgust",
                    "safe_eta", "coupled_bond", "calibrated_conf",
                    "sys1_gate", "tick_budget",
                )
                parts = [probabilities.reshape(-1)]
                spans: dict[str, tuple[int, int] | None] = {}
                cursor = parts[0].numel()
                for name in vector_names:
                    value = outputs.get(name)
                    if value is None:
                        spans[name] = None
                        continue
                    flat = value.detach().reshape(-1)
                    parts.append(flat)
                    spans[name] = (cursor, cursor + flat.numel())
                    cursor += flat.numel()
                parts.append(affect.reshape(-1))
                spans["affect"] = (cursor, cursor + affect.numel())
                cursor += affect.numel()
                for name in (
                    "certainty", "critic_uncertainty", "repair_drive",
                    "thought_ticks", "cortical_stages_used",
                    "cortical_halted",
                ):
                    value = outputs.get(name)
                    if value is None:
                        spans[name] = None
                        continue
                    if value.numel() == 0:
                        raise IndexError(
                            f"model output {name!r} must be non-empty"
                        )
                    parts.append(value.detach().reshape(-1)[:1])
                    spans[name] = (cursor, cursor + 1)
                    cursor += 1
                parts.append(probabilities.argmax(dim=-1).reshape(-1))
                spans["argmax_id"] = (cursor, cursor + 1)
                cursor += 1
                for name in first_names:
                    value = outputs.get(name)
                    if value is None:
                        spans[name] = None
                        continue
                    if value.numel() == 0:
                        raise IndexError(
                            f"model output {name!r} must be non-empty"
                        )
                    # Only element [0] was ever returned for these.
                    parts.append(value.detach().reshape(-1)[:1])
                    spans[name] = (cursor, cursor + 1)
                    cursor += 1
                host = torch.cat(
                    [part.double() for part in parts]
                ).cpu().tolist()

                def vector(name: str):
                    span = spans[name]
                    return None if span is None else host[span[0]:span[1]]

                def scalar(name: str):
                    span = spans[name]
                    return None if span is None else host[span[0]]

                certainty = float(scalar("certainty"))
                critic_uncertainty = float(scalar("critic_uncertainty"))
                deliberation = self.deliberator.choose(
                    host[:len(ACTION_NAMES)],
                    certainty=certainty,
                    critic_uncertainty=critic_uncertainty,
                    preference=vector("preference"),
                    risk=vector("risk"),
                    ambiguity=vector("ambiguity"),
                    epistemic_value=vector("epistemic_value"),
                    expected_free_energy=vector("expected_free_energy"),
                )
                if deliberation["engaged"]:
                    selected = int(deliberation["selected_id"])
                elif self.deterministic:
                    selected = int(scalar("argmax_id"))
                else:
                    # Sampling stays after deliberation (RNG must not
                    # advance when deliberation engages), so the
                    # stochastic path pays one extra .item() sync.
                    selected = int(
                        torch.multinomial(probabilities[0], num_samples=1).item()
                    )
                # Store a normal tensor, not an inference tensor: callers may
                # reset or serialize this recurrent state outside inference_mode.
                with torch.inference_mode(False):
                    self.affect_state = affect.clone()
                stages = scalar("cortical_stages_used")
                halted = scalar("cortical_halted")
                return {
                    "action": ACTION_NAMES[selected],
                    "deliberation": deliberation,
                    "action_id": selected,
                    "action_probabilities": host[:len(ACTION_NAMES)],
                    "action_scores": vector("action_scores"),
                    "expected_free_energy": vector("expected_free_energy"),
                    "preference": vector("preference"),
                    "risk": vector("risk"),
                    "ambiguity": vector("ambiguity"),
                    "epistemic_value": vector("epistemic_value"),
                    "rollout_candidate_efe": vector("rollout_candidate_efe"),
                    "thought_ticks": int(scalar("thought_ticks")),
                    "cortical_stages_used": (
                        None if stages is None else int(stages)
                    ),
                    "cortical_halted": (
                        None if halted is None else bool(halted)
                    ),
                    "certainty": certainty,
                    "critic_uncertainty": critic_uncertainty,
                    "affect": vector("affect"),
                    "repair_drive": float(scalar("repair_drive")),
                    "total_drive": scalar("total_drive"),
                    "boredom": scalar("boredom"),
                    "curiosity_gain": scalar("curiosity_gain"),
                    "disgust": scalar("disgust"),
                    "safe_eta": scalar("safe_eta"),
                    "coupled_bond": scalar("coupled_bond"),
                    "calibrated_conf": scalar("calibrated_conf"),
                    "sys1_gate": scalar("sys1_gate"),
                    "tick_budget": scalar("tick_budget"),
                    "memory_records": len(records),
                    "matched_harmful_rules": matched_rules,
                    "rule_revision": public_observation["rule_revision"],
                }
        finally:
            if was_training:
                self.model.train()

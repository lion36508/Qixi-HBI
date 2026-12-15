"""Stateful, reusable inference API for QIXI models and environment observations."""
from __future__ import annotations

import json
import math
from typing import Any, Iterable

import torch

from .actions import ACTION_NAMES, ACTION_TO_ID, REST_ID
from .perception_io import BytePatchPerception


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


def encode_agent_observation(
    observation: dict[str, Any],
    *,
    device: torch.device,
    max_patches: int = 8,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode a public observation into the model's four-byte/six-frame inputs."""
    if not isinstance(observation, dict):
        raise TypeError("observation must be a dictionary")
    visible = {
        "position": observation.get("position", {}),
        "objects": observation.get("objects", []),
        "energy": observation.get("energy", 0.0),
        "partner": observation.get("partner", {}),
        "episode_id": observation.get("episode_id"),
        "goal": observation.get("goal"),
        "rule_revision": observation.get("rule_revision", 0),
        "last_event": observation.get("last_event", {}),
    }
    text = json.dumps(visible, sort_keys=True, ensure_ascii=False)
    patches = BytePatchPerception.encode_utf8(
        [text], device=device, max_patches=max_patches
    )
    position = observation.get("position", {})
    partner = observation.get("partner", {})
    width = max(1.0, float(observation.get("width", 8)))
    height = max(1.0, float(observation.get("height", 8)))
    frame_row = [
        float(position.get("x", 0)) / width,
        float(position.get("y", 0)) / height,
        float(observation.get("energy", 0.0)),
        float(partner.get("trust", 0.0)),
        float(observation.get("step", 0)) / 1000.0,
        float(len(observation.get("objects", []))) / 8.0,
    ]
    frames = torch.tensor(
        [frame_row], dtype=torch.float32, device=device
    ).unsqueeze(1)
    frames = frames.expand(-1, patches.shape[1], -1).contiguous()
    return patches, frames


def encode_memory_records(
    records: list[dict[str, Any]],
    *,
    device: torch.device,
    max_patches: int = 8,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Encode verified SQLite records through the explicit external-memory input."""
    if not records:
        return None, None
    serialized = [
        {
            "kind": item["kind"],
            "subject": item["subject"],
            "content": item["content"],
            "confidence": item["confidence"],
            "coordinates": item["coordinates"],
        }
        for item in records[:16]
    ]
    text = json.dumps(serialized, sort_keys=True, ensure_ascii=False)
    patches = BytePatchPerception.encode_utf8(
        [text], device=device, max_patches=max_patches
    )
    first = records[0]
    coords = first["coordinates"]
    frame_row = [
        float(coords[0]), float(coords[1]), float(coords[2]),
        float(first["confidence"]), min(1.0, float(first["distance"])),
        1.0 if first["kind"] == "rule" else 0.0,
    ]
    frames = torch.tensor(
        [frame_row], dtype=torch.float32, device=device
    ).unsqueeze(1)
    frames = frames.expand(-1, patches.shape[1], -1).contiguous()
    return patches, frames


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
    if not torch.isfinite(probabilities).all() or (probabilities < 0).any():
        raise ValueError("action probabilities must be finite and non-negative")
    original_total = probabilities.sum(dim=-1, keepdim=True)
    if not bool(original_total.gt(0).all()):
        raise ValueError("action probabilities must sum to a positive value")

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
        distance_band = conditions.get("distance_band")
        if distance_band:
            nearest = min(
                visible_objects,
                key=lambda item: float(item.get("distance", 1e9)),
                default=None,
            )
            observed_band = (
                "near" if nearest is not None and float(nearest.get("distance", 1e9)) <= 1.0
                else "far" if nearest is not None else "unknown"
            )
            if observed_band != distance_band:
                continue
        forbidden = str(effects.get("forbid_action", "")).upper()
        action_id = ACTION_TO_ID.get(forbidden)
        if action_id is not None and bool(allowed[0, action_id]):
            allowed[0, action_id] = 0.0
            matched_rules += 1

    masked = probabilities * allowed
    total = masked.sum(dim=-1, keepdim=True)
    if not bool(total.gt(0).all()):
        if not bool(allowed[0, REST_ID]):
            raise RuntimeError(
                "verified memory rules and the runtime allowlist block every action, including REST"
            )
        masked = torch.zeros_like(probabilities)
        masked[0, REST_ID] = 1.0
        total = masked.sum(dim=-1, keepdim=True)
    return masked / total.clamp_min(1e-8), matched_rules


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
        max_patches=_bounded_integer(max_patches,"max_patches",minimum=1,maximum=64)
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

    def reset_episode(self) -> None:
        """Clear only recurrent affect state; external semantic memory is retained."""
        self.affect_state.zero_()

    def get_state(self) -> dict[str, Any]:
        """Return all mutable runtime policy settings for host persistence."""
        return {
            "affect_state": self.affect_state.detach().to("cpu").tolist(),
            "rollout_horizon": self.rollout_horizon,
            "temperature": self.temperature,
            "deterministic": self.deterministic,
            "affect_dt": self.affect_dt,
            "max_patches": self.max_patches,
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
                                     "max_patches",minimum=1,maximum=64)
        self.affect_state=affect
        self.rollout_horizon=horizon
        self.temperature=temperature
        self.deterministic=deterministic
        self.affect_dt=affect_dt
        self.max_patches=max_patches

    def _retrieve(self, observation: dict[str, Any]) -> list[dict[str, Any]]:
        return retrieve_verified_memory(self.memory_store, observation)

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
        patches, frames = encode_agent_observation(
            observation, device=self.device, max_patches=self.max_patches
        )
        records = self._retrieve(observation)
        memory_patches, memory_frames = encode_memory_records(
            records, device=self.device, max_patches=self.max_patches
        )
        was_training = bool(self.model.training)
        self.model.eval()
        try:
            with torch.inference_mode():
                last_event = observation.get("last_event", {})
                outputs = self.model(
                    patches,
                    frames,
                    None,
                    external_memory_byte_patches=memory_patches,
                    external_memory_frames=memory_frames,
                    previous_affect=self.affect_state,
                    affect_dt=self.affect_dt,
                    harm_signal=(
                        1.0 if last_event.get("self_caused_harm") else 0.0
                    ),
                    prosocial_signal=(
                        1.0 if last_event.get("partner_helped") else 0.0
                    ),
                    rollout_horizon=self.rollout_horizon,
                )
                probabilities = outputs["action_probabilities"].float()
                if (
                    not torch.isfinite(probabilities).all()
                    or (probabilities < 0).any()
                    or not bool(probabilities.sum(dim=-1).gt(0).all())
                ):
                    raise ValueError(
                        "model action probabilities must be finite, non-negative and have positive mass"
                    )
                # Temperature precedes hard masks; otherwise clamping masked
                # zeros before log-softmax would reintroduce forbidden actions.
                if self.temperature != 1.0:
                    logits = probabilities.clamp_min(1e-12).log() / self.temperature
                    probabilities = torch.softmax(logits, dim=-1)
                probabilities, matched_rules = apply_verified_memory_shield(
                    probabilities,
                    records,
                    observation,
                    allowed_actions=allowed_actions,
                )
                selected = (
                    int(probabilities.argmax(dim=-1)[0].item())
                    if self.deterministic
                    else int(torch.multinomial(probabilities[0], num_samples=1).item())
                )
                affect = outputs["affect"].detach().float()
                if affect.shape != (1, 7) or not torch.isfinite(affect).all():
                    raise ValueError("model affect output must be a finite [1,7] tensor")
                # Store a normal tensor, not an inference tensor: callers may
                # reset or serialize this recurrent state outside inference_mode.
                with torch.inference_mode(False):
                    self.affect_state = affect.clone()
                def vector(name: str):
                    value = outputs.get(name)
                    return None if value is None else value.detach().float().cpu().reshape(-1).tolist()

                return {
                    "action": ACTION_NAMES[selected],
                    "action_id": selected,
                    "action_probabilities": probabilities[0].detach().cpu().tolist(),
                    "action_scores": vector("action_scores"),
                    "expected_free_energy": vector("expected_free_energy"),
                    "rollout_candidate_efe": vector("rollout_candidate_efe"),
                    "thought_ticks": int(outputs["thought_ticks"][0].item()),
                    "certainty": float(outputs["certainty"][0].item()),
                    "critic_uncertainty": float(outputs["critic_uncertainty"][0].item()),
                    "affect": self.affect_state[0].detach().cpu().tolist(),
                    "repair_drive": float(outputs["repair_drive"][0].item()),
                    "memory_records": len(records),
                    "matched_harmful_rules": matched_rules,
                    "rule_revision": int(observation.get("rule_revision", 0)),
                }
        finally:
            if was_training:
                self.model.train()

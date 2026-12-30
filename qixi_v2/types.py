"""Shared dataclasses for tensors and records (spec §11.2)."""
from __future__ import annotations

import enum
import io
import json
import zlib
from dataclasses import dataclass, field, fields, is_dataclass, replace
from typing import Any, Callable

import torch
from torch import Tensor


def tree_map(fn: Callable[[Tensor], Tensor], obj: Any) -> Any:
    """Apply fn to every tensor inside nested dataclasses/dicts/lists."""
    if isinstance(obj, Tensor):
        return fn(obj)
    if is_dataclass(obj) and not isinstance(obj, type):
        return replace(obj, **{f.name: tree_map(fn, getattr(obj, f.name)) for f in fields(obj)})
    if isinstance(obj, dict):
        return {k: tree_map(fn, v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [tree_map(fn, v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(tree_map(fn, v) for v in obj)
    return obj


def cat_rows(items: list):
    """Concatenate single-row dataclasses along the batch axis."""
    first = items[0]
    kw = {}
    for f in fields(first):
        vals = [getattr(i, f.name) for i in items]
        kw[f.name] = torch.cat(vals, 0) if isinstance(vals[0], Tensor) else sum(vals, [])
    return replace(first, **kw)


def get_row(obj, i: int):
    return replace(obj, **{f.name: getattr(obj, f.name)[i:i + 1] for f in fields(obj)})


def zeros_obs(cfg, B: int = 1, device="cpu") -> "Observation":
    e, n = cfg.encoder, cfg.model.n_regions
    D, H, W = e.vox_shape
    return Observation(
        material=torch.zeros(B, D, H, W, dtype=torch.long, device=device),
        cell_feat=torch.zeros(B, e.cell_feats, D, H, W, device=device),
        text=torch.zeros(B, n, e.patches_per_seg, 4, dtype=torch.long, device=device),
        text_mask=torch.zeros(B, n, e.patches_per_seg, dtype=torch.bool, device=device),
        body=torch.zeros(B, e.body_dim, device=device),
        coord=torch.zeros(B, 3, device=device),
        has_voxels=torch.ones(B, dtype=torch.bool, device=device),
        has_text=torch.zeros(B, dtype=torch.bool, device=device),
        raw=[{} for _ in range(B)],
    )


def encode_bytes(cfg, data: bytes | str) -> tuple[Tensor, Tensor]:
    """Pack bytes into ([N,P,4], [N,P])."""
    if isinstance(data, str):
        data = data.encode("utf-8")
    n, p = cfg.model.n_regions, cfg.encoder.patches_per_seg
    cap = n * p * 4
    data = data[:cap]
    buf = torch.zeros(cap, dtype=torch.long)
    if data:
        buf[:len(data)] = torch.frombuffer(bytearray(data), dtype=torch.uint8).long()
    mask = torch.arange(n * p) * 4 < len(data)
    return buf.view(n, p, 4), mask.view(n, p)


@dataclass
class Observation:
    material: Tensor
    cell_feat: Tensor
    text: Tensor
    text_mask: Tensor
    body: Tensor
    coord: Tensor
    has_voxels: Tensor
    has_text: Tensor
    raw: list[dict] = field(default_factory=list)

    @property
    def batch(self) -> int:
        return self.material.shape[0]

    def to(self, device) -> "Observation":
        return tree_map(lambda t: t.to(device, non_blocking=True), self)

    def compress(self, i: int = 0) -> bytes:
        """zlib-compressed single row with float16 features."""
        row = get_row(self, i)
        payload = {f.name: getattr(row, f.name).detach().cpu() for f in fields(row) if f.name != "raw"}
        for k in ("cell_feat", "body", "coord"):
            payload[k] = payload[k].half()
        payload["material"] = payload["material"].to(torch.int16)
        payload["text"] = payload["text"].to(torch.uint8)
        payload["raw"] = json.dumps(row.raw, default=str)
        buf = io.BytesIO()
        torch.save(payload, buf)
        return zlib.compress(buf.getvalue(), 6)

    @classmethod
    def decompress(cls, blob: bytes) -> "Observation":
        payload = torch.load(io.BytesIO(zlib.decompress(blob)), map_location="cpu", weights_only=True)
        payload["raw"] = json.loads(payload["raw"])
        for k in ("cell_feat", "body", "coord"):
            payload[k] = payload[k].float()
        for k in ("material", "text"):
            payload[k] = payload[k].long()
        return cls(**payload)


@dataclass
class Feedback:
    done: Tensor
    valid: Tensor
    r_env: Tensor
    obs_energy: Tensor
    obs_integrity: Tensor
    obs_trust: Tensor
    food: Tensor
    harm_self: Tensor
    harm_partner: Tensor
    partner_delta: Tensor
    success: Tensor
    obstruction: Tensor
    blocked_air: Tensor

    @property
    def harm(self) -> Tensor:
        return torch.maximum(self.harm_self, self.harm_partner)

    @classmethod
    def empty(cls, B: int = 1, device="cpu", valid: bool = False, **vals) -> "Feedback":
        kw = {}
        for f in fields(cls):
            if f.name in ("done", "valid", "blocked_air"):
                default = valid if f.name == "valid" else False
                kw[f.name] = torch.full((B,), bool(vals.pop(f.name, default)), dtype=torch.bool, device=device)
            else:
                default = float("nan") if f.name.startswith("obs_") else 0.0
                v = vals.pop(f.name, default)
                kw[f.name] = torch.full((B,), float("nan") if v is None else float(v), dtype=torch.float32, device=device)
        if vals:
            raise TypeError(f"unknown feedback fields {sorted(vals)}")
        return cls(**kw)


@dataclass
class MemoryBatch:
    content: Tensor
    meta: Tensor
    valid: Tensor
    forbidden: Tensor

    @classmethod
    def empty(cls, B: int, d: int, A: int = 8, device="cpu") -> "MemoryBatch":
        return cls(torch.zeros(B, 0, d, device=device), torch.zeros(B, 0, 8, device=device),
                   torch.zeros(B, 0, dtype=torch.bool, device=device),
                   torch.zeros(B, A, dtype=torch.bool, device=device))


@dataclass
class ScarMatch:
    score: Tensor
    hit: Tensor

    @classmethod
    def empty(cls, B: int, A: int = 8, device="cpu") -> "ScarMatch":
        return cls(torch.zeros(B, A, device=device), torch.zeros(B, A, dtype=torch.bool, device=device))


@dataclass
class Imagination:
    z: Tensor            # [B,A,Hp,dz] fast-corrected forecasts
    q: Tensor            # [B,A]
    surv: Tensor         # [B,A,Hp+1]
    curiosity: Tensor    # [B,A]
    z_in: Tensor | None = None     # [B,A,Hp,dz] inputs of each imagined step
    actions: Tensor | None = None  # [B,A,Hp]
    valid: Tensor | None = None    # [B,A,Hp] bool
    final: Tensor | None = None    # [B,A,dz] state at each row's own depth
    z_base: Tensor | None = None   # [B,A,dz] uncorrected first step
    fast_out: Tensor | None = None # [B,A,2]


@dataclass
class Regulation:
    vitals: Tensor
    F: Tensor
    distress: Tensor
    relief: Tensor
    delta: Tensor
    ne: Tensor
    ht: Tensor
    cort: Tensor
    err: Tensor
    surprise_z: Tensor
    guilt: Tensor
    lr: Tensor
    temp: Tensor
    gamma: Tensor
    tau_eff: Tensor
    depth: Tensor
    tick_cap: Tensor
    vec: Tensor
    u: Tensor | None = None


@dataclass
class RegulatorState:
    vitals: Tensor
    beta_a: Tensor
    beta_b: Tensor
    mu_e: Tensor
    var_e: Tensor
    n_obs: Tensor
    err: Tensor
    err_bar: Tensor
    surprise_z: Tensor
    err_fast: Tensor
    err_slow: Tensor
    F_prev: Tensor
    guilt_trace: Tensor
    last_ticks: Tensor
    last_action: Tensor
    last: Regulation


@dataclass
class SelfOut:
    S: Tensor
    focus: Tensor
    conf: Tensor
    agency: Tensor
    hazard: Tensor
    bias: Tensor
    conf_logit: Tensor | None = None
    agency_logit: Tensor | None = None
    focus_logit: Tensor | None = None


@dataclass
class VetoOut:
    logits: Tensor
    probs: Tensor
    mask: Tensor
    risk: Tensor
    fallback: Tensor
    allowed: Tensor | None = None   # executable set (== ~mask, or the single fallback action)


@dataclass
class BrainState:
    volt: Tensor
    spikes: Tensor
    rate: Tensor
    S: Tensor
    q_prev: Tensor
    z_prev: Tensor
    z_hat_prev: Tensor
    z_base_prev: Tensor
    a_prev: Tensor
    v_prev: Tensor
    harm_imag_prev: Tensor
    harm_std_prev: Tensor
    alt_ok_prev: Tensor
    key_prev: Tensor
    W_f: Tensor
    plastic_left: Tensor
    block_hist: Tensor
    route: Tensor
    route_age: Tensor
    reg: RegulatorState
    step: Tensor
    # Extra carried context needed by speculated quantities in §4-§7.
    p_mean_prev: Tensor
    r_hat_prev: Tensor
    cur_prev: Tensor
    pol_ent: Tensor
    g_emp: Tensor
    recent_z: Tensor
    coord_prev: Tensor
    vitals_prev: Tensor
    force_open: Tensor
    # Per-action forecasts awaiting commitment (see QixiV2.commit).
    pending_hat: Tensor
    pending_base: Tensor
    pending_r: Tensor
    pending_cur: Tensor
    obs_prev: list = field(default_factory=list)


@dataclass
class StepOut:
    veto: VetoOut
    reg: Regulation
    self_out: SelfOut
    ticks: Tensor
    winners: Tensor
    aux: dict


@dataclass
class ScarRecord:
    env_id: str
    episode_id: str
    created_step: int
    action_id: int
    alt_action_id: int
    harm_self: float
    harm_partner: float
    harm_counterfactual: float
    cf_uncertainty: float
    regret: float
    free_energy: float
    xyz: tuple[float, float, float]
    context_key: Tensor
    state_latent: Tensor
    vitals: Tensor
    observation_zlib: bytes
    outcome: dict = field(default_factory=dict)
    encoder_version: str = ""
    scar_id: int = -1
    support: int = 1
    contradictions: int = 0
    priority: float = 0.0
    replay_count: int = 0
    status: str = "active"
    last_seen_step: int = 0

    @property
    def harm_observed(self) -> float:
        return max(self.harm_self, self.harm_partner)


@dataclass
class Answer:
    status: str             # "answer" | "abstain"
    text: str
    record_ids: list[int]
    confidence: float
    reason: str = ""


class Mode(enum.Enum):
    WAKE = "wake"
    IDLE = "idle"
    SLEEP = "sleep"


@dataclass
class LifeSignals:
    ne: float = 0.2
    cort: float = 0.1
    distress: float = 0.0
    energy: float = 0.8
    stimulus: bool = False
    user_event: bool = False
    urgent: bool = False
    vital_change: float = 0.0
    episode_over: bool = False
    new_scar: bool = False
    plastic: bool = False
    fallback: bool = False
    replay_items: int = 0


@dataclass
class SleepReport:
    committed: bool
    updates: int = 0
    reason: str = ""
    metrics: dict = field(default_factory=dict)


@dataclass
class Transition:
    """One stored step. obs is compressed; fb is the outcome *after* action."""
    obs: bytes
    next_obs: bytes
    action: int
    fb: Feedback
    fb_prev: Feedback | None = None
    beh_prob: float = 1.0
    forbidden: Tensor | None = None
    route: Tensor | None = None
    memory_text: list[str] = field(default_factory=list)
    episode: int = 0
    dv: Tensor | None = None   # change in vitals over this transition
    curriculum: dict | None = None


@dataclass
class SeqBatch:
    """B sequences of T transitions."""
    obs: list            # T+1 Observations [B]
    fb: list             # T Feedbacks, outcome of actions[t]
    fb0: Feedback        # feedback into step 0
    actions: Tensor      # [B,T]
    beh_prob: Tensor     # [B,T]
    forbidden: Tensor    # [B,T,A]
    memory: list | None = None       # T MemoryBatch
    actor_weight: Tensor | None = None   # [B] 1 if recent enough for the actor loss
    force_open: Tensor | None = None     # [B]
    same_episode: Tensor | None = None   # [B,B] bool
    curriculum: dict | None = None

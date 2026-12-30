"""Frozen configuration tree for QIXI-HBI v2 (spec §11.3)."""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path

import yaml

from src.qixi.actions import ACTION_NAMES, ACTION_TO_ID

TAU_RISK_MAX = 0.85
REFERENCE_CONFIG = Path(__file__).resolve().parent.parent / "configs" / "t4_2b_sparse.yaml"
OFFLOAD_MODES = ("windowed", "full", "fsdp2", "ep2", "none")
KERNELS = ("auto", "triton_gemv", "cuda_ext", "dequant_fp16", "cpu_int8")


@dataclass(frozen=True)
class ExpectedParamsConfig:
    total: int = 1965404687
    active: int = 144187919
    tolerance: float = 0.02


@dataclass(frozen=True)
class ModelConfig:
    d_model: int = 1024
    d_latent: int = 512
    d_self: int = 256
    n_actions: int = 8
    grid: tuple[int, ...] = (4, 8, 8)
    channels: int = 32
    n_regions: int = 8


@dataclass(frozen=True)
class EncoderConfig:
    n_materials: int = 2048
    mat_dim: int = 16
    vox_shape: tuple[int, ...] = (8, 16, 16)
    cell_feats: int = 8
    conv: tuple[int, ...] = (64, 128)
    byte_dim: int = 256
    patches_per_seg: int = 32
    body_dim: int = 32
    ffn: int = 2048


@dataclass(frozen=True)
class LatticeConfig:
    micro_steps: int = 2
    white_matter_fraction: float = 0.05
    threshold: float = 1.0
    surrogate_slope: float = 4.0
    rate_decay: float = 0.8
    spike_target: float = 0.1
    spike_weight: float = 0.01


@dataclass(frozen=True)
class JepaConfig:
    ffn: int = 2048
    enc_blocks: int = 2
    pred_blocks: int = 2
    ensemble: int = 3
    ens_hidden: int = 512
    bootstrap_keep: float = 0.8
    ema: tuple[float, ...] = (0.996, 0.999)
    rollout: int = 3
    w_inv: float = 25.0
    w_var: float = 25.0
    w_cov: float = 1.0
    var_gamma: float = 1.0
    min_eff_rank: int = 32


@dataclass(frozen=True)
class WorkspaceConfig:
    n_modules: int = 8
    top_k: int = 4
    scorer_hidden: int = 256
    noise_std: float = 0.5
    boundary_temp: float = 0.5
    swap_prob: float = 0.1
    swap_frac: float = 0.05
    balance_weight: float = 0.01


@dataclass(frozen=True)
class SelfModelConfig:
    compress: int = 128
    hidden: int = 512
    alpha: float = 0.3
    min_ticks: int = 1
    max_ticks: int = 6
    train_ticks: int = 4
    halt_threshold: float = 0.5
    prior_hazard: float = 0.4
    prior_u_gain: float = 0.2
    halt_kl: float = 0.01


@dataclass(frozen=True)
class MoeConfig:
    layers: int = 4
    n_banks: int = 64
    top_k: int = 2
    bank_hidden: int = 3584
    shared_hidden: int = 2048
    heads: int = 16
    film_scale: float = 0.1
    route_hold_steps: int = 4
    reroute_z: float = 2.0
    bmm_chunk: int = 8
    w_balance: float = 0.01
    w_z: float = 0.001


@dataclass(frozen=True)
class QuantConfig:
    ternary: bool = True
    act_bits: int = 8
    eps: float = 1e-05


@dataclass(frozen=True)
class HomeostasisTrustConfig:
    prior: float = 2.0
    decay: float = 0.995
    gain: float = 0.4
    loss: float = 2.5


@dataclass(frozen=True)
class HomeostasisModInitConfig:
    ne: float = 0.2
    ht: float = 0.5
    cort: float = 0.1


@dataclass(frozen=True)
class HomeostasisModDecayConfig:
    ne: float = 0.8
    ht: float = 0.98
    cort: float = 0.99


@dataclass(frozen=True)
class HomeostasisClampConfig:
    lr: tuple[float, ...] = (0.02, 0.5)
    temp: tuple[float, ...] = (0.5, 2.0)
    depth: tuple[int, ...] = (1, 6)
    gamma: tuple[float, ...] = (0.9, 0.99)
    tau_eff: tuple[float, ...] = (0.7, 0.85)


@dataclass(frozen=True)
class HomeostasisConfig:
    v_init: tuple[float, ...] = (0.8, 0.8, 1.0, 0.5)
    v_star: tuple[float, ...] = (0.85, 0.9, 1.0, 0.7)
    lambda_f: float = 0.5
    err_ema: float = 0.02
    surprise_clip: tuple[float, ...] = (-5.0, 10.0)
    trust: HomeostasisTrustConfig = field(default_factory=HomeostasisTrustConfig)
    distress_scale: float = 0.5
    distress_rise: float = 2.0
    relief_scale: float = 0.05
    mod_init: HomeostasisModInitConfig = field(default_factory=HomeostasisModInitConfig)
    mod_decay: HomeostasisModDecayConfig = field(default_factory=HomeostasisModDecayConfig)
    cort_on_wake: float = 0.5
    clamp: HomeostasisClampConfig = field(default_factory=HomeostasisClampConfig)


@dataclass(frozen=True)
class GuiltConfig:
    threshold: float = 0.3
    max_cf_std: float = 0.2
    trace_decay: float = 0.95
    cf_k: float = 1.0
    risk_members: int = 3
    risk_hidden: int = 512
    harm_label: float = 0.2
    outcome_hidden: int = 512


@dataclass(frozen=True)
class ScarsConfig:
    key_dim: int = 256
    key_seed: int = 20261229
    capacity: int = 65536
    match_sim: float = 0.9
    merge_sim: float = 0.95
    support_rate: float = 0.7
    consolidate_replays: int = 8
    retire_contradictions: int = 5


@dataclass(frozen=True)
class VetoConfig:
    tau_risk: float = 0.85
    unc_k: float = 0.5
    fast_gain: float = 0.2
    last_resort: str = 'REST'
    enable_auroc: float = 0.9

    def __post_init__(self):
        if not (0.0 < self.tau_risk <= TAU_RISK_MAX):
            raise ValueError(f"veto.tau_risk must be in (0, {TAU_RISK_MAX}], got {self.tau_risk}")
        if self.last_resort not in ACTION_TO_ID:
            raise ValueError(f"unknown veto.last_resort {self.last_resort!r}")
        if self.unc_k < 0 or self.fast_gain < 0:
            raise ValueError("veto uncertainty/fast gains must be non-negative")


@dataclass(frozen=True)
class PolicyConfig:
    bins: int = 255
    bin_range: tuple[float, ...] = (-20.0, 20.0)
    ffn: int = 2048
    gamma_train: float = 0.97
    lam: float = 0.95
    slow_critic: float = 0.98
    unimix: float = 0.01
    target_entropy: float = 0.5
    alpha_init: float = 0.01
    alpha_range: tuple[float, ...] = (0.001, 0.1)
    alpha_lr: float = 0.01
    w_homeo: float = 1.0
    w_guilt: float = 0.5
    beta_cur: float = 0.1
    kappa_q: float = 2.0
    kappa_f: float = 4.0
    cur_logit: float = 0.3
    logit_clip: float = 20.0
    actor_replay: int = 20000
    z_grad_scale: float = 0.1
    eval_argmax: bool = False


@dataclass(frozen=True)
class FastWeightsConfig:
    decay: float = 0.001
    resid_clip: float = 2.0
    norm_clip: float = 10.0
    trigger_z: float = 2.0
    warmup: int = 20
    block_count: int = 3
    block_window: int = 8
    reward_err: float = 0.5
    harm_p: float = 0.3
    window: int = 16
    flip_frac: float = 0.5
    force_open_frac: float = 0.25


@dataclass(frozen=True)
class MemoryConfig:
    db_path: str = 'memory_vault/permanent_3d.sqlite3'
    latents: int = 4
    attn_dim: int = 512
    heads: int = 8
    max_records: int = 32
    record_bytes: int = 1024
    key_dim: int = 256
    refresh_every: int = 4
    refresh_dist: float = 2.0
    immune_max: float = 6.0
    nce_temp: float = 0.07
    dropout: float = 0.2
    min_conf: float = 0.6
    low_knowledge_u: float = 0.9
    low_knowledge_steps: int = 5


@dataclass(frozen=True)
class LifecycleConfig:
    wake_hz: float = 5.0
    idle_hz: float = 1.0
    idle_after_s: int = 30
    pressure_tau_s: int = 3600
    consolidation: bool = False
    sleep_updates: int = 200
    sleep_max_s: int = 600
    sleep_batch: int = 64
    mix: tuple[int, ...] = (16, 32, 16)
    pr_alpha: float = 0.6
    pr_beta: float = 0.4
    max_banks: int = 64
    lr: float = 1e-05
    distill_t: float = 2.0
    w_scar: float = 0.5
    w_distill: float = 1.0
    fisher_samples: int = 64
    ewc_lambda: float = 10.0
    ewc_gamma: float = 0.9
    accept_inv_rise: float = 0.05
    accept_recall_drop: float = 0.02


@dataclass(frozen=True)
class OffloadConfig:
    mode: str = 'windowed'
    resident_per_layer: int = 16
    hot_per_layer: int = 4
    window_steps: int = 50
    master_store: str = 'ram'
    mmap_dir: str = '/tmp/qixi_v2_store'


@dataclass(frozen=True)
class TrainLrConfig:
    core: float = 0.0003
    banks: float = 0.0006
    shield: float = 0.0001


@dataclass(frozen=True)
class TrainPhasesConfig:
    p1: int = 20000
    p2: int = 60000
    p3: int = 10000


@dataclass(frozen=True)
class TrainLossWConfig:
    jepa: float = 0.04
    ens: float = 0.2
    rew: float = 1.0
    out: float = 1.0
    risk: float = 1.0
    critic: float = 0.5
    act: float = 1.0
    self: float = 0.1
    nce: float = 0.05
    valence: float = 0.1
    mat_prop: float = 0.1
    self_other: float = 0.1
    category: float = 0.1
    idk: float = 0.1


@dataclass(frozen=True)
class TrainCurriculumConfig:
    enabled: bool = True
    p1_physics: bool = False


@dataclass(frozen=True)
class TrainConfig:
    batch: int = 16
    seq_len: int = 16
    grad_accum: int = 1
    amp: str = 'fp16'
    init_scale: int = 4096
    grad_clip: float = 1.0
    checkpointing: bool = True
    lr: TrainLrConfig = field(default_factory=TrainLrConfig)
    betas: tuple[float, ...] = (0.9, 0.95)
    weight_decay: float = 0.05
    warmup: int = 1000
    phases: TrainPhasesConfig = field(default_factory=TrainPhasesConfig)
    loss_w: TrainLossWConfig = field(default_factory=TrainLossWConfig)
    curriculum: TrainCurriculumConfig = field(default_factory=TrainCurriculumConfig)
    replay_size: int = 200000
    ckpt_every: int = 2000
    max_peak_gb: float = 13.5


@dataclass(frozen=True)
class InferenceConfig:
    device: str = 'cuda'
    kernel: str = 'auto'
    cuda_graphs: bool = True
    watchdog_ms: int = 120
    cpu_threads: int = 4
    cpu_max_ticks: int = 3
    cpu_max_depth: int = 3


@dataclass(frozen=True)
class BenchBaselineConfig:
    layers: int = 11
    d_model: int = 1024
    heads: int = 16
    ffn: int = 4096
    context: int = 256


@dataclass(frozen=True)
class BenchConfig:
    episodes: int = 100
    seeds: tuple[int, ...] = (101, 202, 303)
    power_poll_ms: int = 20
    baseline: BenchBaselineConfig = field(default_factory=BenchBaselineConfig)


@dataclass(frozen=True)
class QixiV2Config:
    name: str = 't4_2b_sparse'
    seed: int = 1729
    expected_params: ExpectedParamsConfig = field(default_factory=ExpectedParamsConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    encoder: EncoderConfig = field(default_factory=EncoderConfig)
    lattice: LatticeConfig = field(default_factory=LatticeConfig)
    jepa: JepaConfig = field(default_factory=JepaConfig)
    workspace: WorkspaceConfig = field(default_factory=WorkspaceConfig)
    self_model: SelfModelConfig = field(default_factory=SelfModelConfig)
    moe: MoeConfig = field(default_factory=MoeConfig)
    quant: QuantConfig = field(default_factory=QuantConfig)
    homeostasis: HomeostasisConfig = field(default_factory=HomeostasisConfig)
    guilt: GuiltConfig = field(default_factory=GuiltConfig)
    scars: ScarsConfig = field(default_factory=ScarsConfig)
    veto: VetoConfig = field(default_factory=VetoConfig)
    policy: PolicyConfig = field(default_factory=PolicyConfig)
    fast_weights: FastWeightsConfig = field(default_factory=FastWeightsConfig)
    memory: MemoryConfig = field(default_factory=MemoryConfig)
    lifecycle: LifecycleConfig = field(default_factory=LifecycleConfig)
    offload: OffloadConfig = field(default_factory=OffloadConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    inference: InferenceConfig = field(default_factory=InferenceConfig)
    bench: BenchConfig = field(default_factory=BenchConfig)
    def __post_init__(self):
        _validate(self)

    @property
    def total_steps(self) -> int:
        p = self.train.phases
        return p.p1 + p.p2 + p.p3

    def to_dict(self) -> dict:
        return _plain(asdict(self))

    def replace(self, **nested) -> "QixiV2Config":
        """Return a validated copy with nested overrides applied."""
        return config_from_dict(_merge(self.to_dict(), _plain(nested)))


def _check(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


def _validate(c: QixiV2Config) -> None:
    m, e, moe, ws, sm = c.model, c.encoder, c.moe, c.workspace, c.self_model
    _check(len(m.grid) == 3 and min(m.grid) >= 4, "model.grid needs three dims >= 4")
    _check(m.n_regions * m.d_model == m.channels * math.prod(m.grid),
           "n_regions * d_model must equal channels * prod(grid)")
    _check(m.n_regions in (2, 4, 8), "n_regions must be 2, 4 or 8")
    _check(m.n_actions == len(ACTION_NAMES), f"n_actions must be {len(ACTION_NAMES)}")
    _check(len(e.conv) == 2, "encoder.conv needs two widths")
    for g, v in zip(m.grid, e.vox_shape):
        _check(v == 2 * g, "encoder.vox_shape must be twice model.grid")
    _check(ws.n_modules == 8, "the workspace has exactly 8 candidate sources")
    _check(1 <= ws.top_k <= 6, "workspace.top_k must be in [1, 6]")
    _check(1 <= sm.min_ticks <= sm.max_ticks and sm.train_ticks >= 1, "invalid tick limits")
    _check(moe.bank_hidden % 64 == 0 and moe.bank_hidden > 0, "moe.bank_hidden must be a multiple of 64")
    _check(1 <= moe.top_k <= moe.n_banks, "invalid moe.top_k")
    _check(m.d_model % moe.heads == 0, "d_model must divide by moe.heads")
    _check(c.memory.attn_dim % c.memory.heads == 0, "attn_dim must divide by memory.heads")
    _check(c.scars.key_dim == 256 and c.memory.key_dim == 256, "schema fixes key dims at 256")
    _check(c.offload.mode in OFFLOAD_MODES, f"unknown offload.mode {c.offload.mode}")
    _check(moe.top_k <= c.offload.resident_per_layer <= moe.n_banks,
           "offload.resident_per_layer must be in [moe.top_k, moe.n_banks]")
    _check(0 <= c.offload.hot_per_layer <= c.offload.resident_per_layer, "invalid hot_per_layer")
    _check(c.offload.master_store in ("ram", "mmap"), "master_store must be ram or mmap")
    _check(c.homeostasis.clamp.tau_eff[1] <= TAU_RISK_MAX, "tau_eff clamp above 0.85")
    _check(c.homeostasis.clamp.lr[1] < 1.0, "fast-weight lr must stay below 1")
    _check(sum(c.lifecycle.mix) == c.lifecycle.sleep_batch, "lifecycle.mix must sum to sleep_batch")
    _check(c.inference.kernel in KERNELS, f"unknown inference.kernel {c.inference.kernel}")
    _check(c.train.amp in ("fp16", "none"), "train.amp must be fp16 or none (T4 has no bf16)")
    _check(c.quant.act_bits == 8, "only 8-bit activations are supported")


def _plain(x):
    if isinstance(x, dict):
        return {k: _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    return x


def _merge(base: dict, over: dict) -> dict:
    out = dict(base)
    for k, v in over.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def _coerce(default, value, path):
    if is_dataclass(default):
        return _build(type(default), value, path)
    if isinstance(default, tuple):
        _check(isinstance(value, (list, tuple)) and len(value) > 0, f"{path}: expected a list")
        _check(len(value) == len(default) or path == "bench.seeds", f"{path}: expected {len(default)} items")
        return tuple(_coerce(default[0], v, f"{path}[]") for v in value)
    if isinstance(default, bool):
        _check(isinstance(value, bool), f"{path}: expected bool")
        return value
    if isinstance(default, int):
        _check(isinstance(value, int) and not isinstance(value, bool), f"{path}: expected int")
        return value
    if isinstance(default, float):
        _check(isinstance(value, (int, float)) and not isinstance(value, bool), f"{path}: expected float")
        return float(value)
    _check(isinstance(value, str), f"{path}: expected str")
    return value


def _build(cls, data, path=""):
    _check(isinstance(data, dict), f"{path or 'config'}: expected a mapping")
    names = {f.name for f in fields(cls)}
    unknown = set(data) - names
    _check(not unknown, f"unknown config keys at '{path}': {sorted(unknown)}")
    kwargs = {}
    for f in fields(cls):
        if f.name in data:
            default = f.default_factory() if callable(f.default_factory) else f.default
            kwargs[f.name] = _coerce(default, data[f.name], f"{path}.{f.name}".lstrip("."))
    return cls(**kwargs)


def config_from_dict(data: dict) -> QixiV2Config:
    return _build(QixiV2Config, data)


def load_config(path: str | Path = REFERENCE_CONFIG) -> QixiV2Config:
    with open(path, "r", encoding="utf-8") as fh:
        return config_from_dict(yaml.safe_load(fh))


def tiny_config(**overrides) -> QixiV2Config:
    """Unit-test fixture shapes (spec §11.5). Not a model meant for training."""
    base = QixiV2Config().to_dict()
    tiny = {
        "name": "tiny_fixture",
        "expected_params": {"total": 0, "active": 0},
        "model": {"d_model": 32, "d_latent": 16, "d_self": 8, "grid": [4, 4, 4], "channels": 2, "n_regions": 4},
        "encoder": {"n_materials": 16, "mat_dim": 4, "vox_shape": [8, 8, 8], "conv": [4, 8], "byte_dim": 8,
                    "patches_per_seg": 8, "ffn": 64},
        "jepa": {"ffn": 64, "ens_hidden": 16, "min_eff_rank": 2},
        "workspace": {"scorer_hidden": 16},
        "self_model": {"compress": 8, "hidden": 16},
        "moe": {"layers": 2, "n_banks": 4, "bank_hidden": 64, "shared_hidden": 64, "heads": 4},
        "guilt": {"risk_hidden": 16, "outcome_hidden": 16},
        "policy": {"bins": 31, "ffn": 64},
        "memory": {"attn_dim": 16},
        "lifecycle": {"sleep_updates": 2, "sleep_batch": 8, "mix": [2, 4, 2], "max_banks": 2, "fisher_samples": 2},
        "offload": {"resident_per_layer": 4, "hot_per_layer": 1},
        "train": {"batch": 2, "seq_len": 4, "amp": "none", "warmup": 2, "phases": {"p1": 2, "p2": 4, "p3": 2}},
        "inference": {"device": "cpu", "cuda_graphs": False},
        "bench": {"episodes": 2, "baseline": {"layers": 2, "d_model": 32, "heads": 4, "ffn": 64, "context": 16}},
    }
    return config_from_dict(_merge(_merge(base, tiny), _plain(overrides)))

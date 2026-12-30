import math

import numpy as np
import pytest
import torch

from qixi_v2.bench import axes as ax
from qixi_v2.bench.baseline import TransformerBaseline, baseline_loss
from qixi_v2.bench.report import AxisResult, claims
from qixi_v2.config import load_config, tiny_config
from qixi_v2.lifecycle.controller import LifeCycleController
from qixi_v2.lifecycle.replay import ReplayBuffer, collate, priority_probs
from qixi_v2.lifecycle.sleep import EWC, SleepConsolidator
from qixi_v2.memory.scars import ScarStore
from qixi_v2.memory.store import V2MemoryStore
from qixi_v2.model.brain import QixiV2
from qixi_v2.model.jepa import ema_copy
from qixi_v2.runtime.telemetry import EnergyMeter, integrate_power
from qixi_v2.scripts.count_params import analytic_counts, baseline_count, measured_counts, meta_counts, within_tolerance
from qixi_v2.scripts.export_packed import load_packed, load_trainable, pack_checkpoints, pack_model
from qixi_v2.types import Feedback, LifeSignals, MemoryBatch, Mode, ScarMatch
from .helpers import rand_obs, scar, transitions


# ---------------------------------------------------------------- ledger
def test_analytic_2b_param_count():
    c = load_config()
    assert (c.moe.layers, c.moe.n_banks, c.moe.top_k) == (4, 64, 2)
    a = analytic_counts(c)
    assert a["total"] == 1_965_685_288 and a["active"] == 144_468_520
    assert within_tolerance(a, c)


def test_param_count_meta(cfg, model):
    """The ledger is checked against real modules on small shapes only; 2B is never built."""
    assert measured_counts(model) == analytic_counts(cfg)
    for over in ({"model": {"grid": [4, 8, 4], "n_regions": 8}, "encoder": {"vox_shape": [8, 16, 8]}},
                 {"model": {"n_regions": 2, "channels": 1, "d_self": 12}, "memory": {"attn_dim": 32},
                  "moe": {"layers": 1, "n_banks": 6}, "jepa": {"ensemble": 2}}):
        c = tiny_config(**over)
        assert meta_counts(c) == analytic_counts(c)


# ---------------------------------------------------------------- lifecycle
def test_lifecycle_transitions(cfg):
    calm = LifeSignals(ne=0.05)
    busy = LifeSignals(ne=0.5, stimulus=True)
    lc = LifeCycleController(cfg)
    assert lc.tick(0, calm) is Mode.WAKE and lc.tick(29, calm) is Mode.WAKE and lc.tick(30, calm) is Mode.IDLE
    assert lc.period() == 1.0 and lc.tick(40, LifeSignals(user_event=True)) is Mode.WAKE
    assert lc.tick(10_000, busy) is Mode.WAKE  # consolidation off: never sleeps

    c = cfg.replace(lifecycle={"consolidation": True})
    lc = LifeCycleController(c)
    lc.tick(0, busy)
    assert lc.tick(3700, LifeSignals(fallback=True, stimulus=True)) is Mode.WAKE
    for i in range(19):
        assert lc.tick(3701 + i, busy) is Mode.WAKE
    assert lc.tick(3720, busy) is Mode.SLEEP
    assert lc.tick(3900, busy) is Mode.SLEEP
    lc.sleep_done(4000)
    assert lc.mode is Mode.WAKE and lc.pressure == 0
    lc.pressure = 0.75
    assert lc.tick(4001, LifeSignals(episode_over=True)) is Mode.IDLE
    assert lc.tick(4002, LifeSignals(replay_items=10)) is Mode.IDLE
    assert lc.tick(4003, LifeSignals(replay_items=300)) is Mode.SLEEP


def test_priority_sampling():
    p, w = priority_probs([1.0, 4.0], 0.5, 0.5)
    assert np.allclose(p, [1 / 3, 2 / 3]) and w[0] == 1 and w[1] == pytest.approx(math.sqrt(0.5))


def test_ewc_penalty():
    p = {"w": torch.nn.Parameter(torch.tensor([1.0, 2.0]))}
    e = EWC(10.0, 0.9)
    assert float(e.penalty(p)) == 0
    f = e.estimate(p, [lambda: (p["w"] * torch.tensor([1.0, 0.0])).sum()])
    assert torch.allclose(f["w"], torch.tensor([2.0, 0.0]), atol=1e-6)
    e.commit(p, f)
    with torch.no_grad():
        p["w"] += 0.5
    assert e.penalty(p).item() == pytest.approx(5 * 2 * 0.25)
    e.commit(p, f)
    assert float(e.fisher["w"][0]) == pytest.approx(3.8)


def _buffer():
    b = ReplayBuffer(100)
    for ep in transitions(3, 4):
        eid = b.new_episode()
        for t in ep:
            b.add(type(t)(**{**vars(t), "episode": eid}))
    return b


class _StubSleeper(SleepConsolidator):
    """Computes the real loss and gradient but never applies an optimizer step."""

    def __init__(self, *a, verdict=None, **k):
        super().__init__(*a, **k)
        self.verdict, self.calls = verdict, 0

    def update(self, opt, plan, params):
        opt.zero_grad(set_to_none=True)
        loss = self._loss(plan) + self.ewc.penalty(params)
        loss.backward()
        assert torch.isfinite(loss)
        assert params["ac.actor_net.inp.weight"].grad is not None
        self.touched = "bank.0.1.w1"
        with torch.no_grad():
            params[self.touched].add_(1.0)
            params["ac.actor_net.inp.weight"].add_(1.0)

    def evaluate(self):
        self.calls += 1
        return super().evaluate() if self.calls == 1 else {"inv": self.verdict, "recall": 1.0}


def test_sleep_rolls_back_on_regression(cfg, model, tmp_path):
    buf = _buffer()
    items = buf.items()
    model.moe.usage[0, 1] = 1e6
    stores = ScarStore(tmp_path / "s.db", cfg, "env")
    rid = stores.write(scar(cfg))
    before = {k: v.clone() for k, v in model.state_dict().items()}
    s = _StubSleeper(cfg, buf, items[:6], items[6:], stores, verdict=float("inf"))
    s.W_f = torch.zeros(1, 16, 16)
    rep = s.run(model, float("inf"))
    assert not rep.committed and rep.reason == "rejected" and rep.updates == 2
    assert all(torch.equal(before[k], v) for k, v in model.state_dict().items() if "usage" not in k)
    assert not s.ewc.fisher and stores.get(rid).replay_count > 0
    assert all(p.requires_grad for n, p in model.core_parameters() if n != "fast.out.bias")

    mem = V2MemoryStore(tmp_path / "m.db")
    s2 = _StubSleeper(cfg, buf, items[:6], items[6:], stores, mem, verdict=0.0)
    model.moe.usage[0, 1] = 1e6
    assert s2.run(model, float("inf")).committed
    assert "bank.0.1.w1" in s2.ewc.fisher and s2.m.bank_sets()[0].w1.shape == (4, 64, 32)
    s3 = _StubSleeper(cfg, buf, items[:6], items[6:], preempt=lambda: True)
    assert s3.run(model, float("inf")).reason == "preempted"
    mem.close(); stores.close()


# ---------------------------------------------------------------- runtime
def _step(m, cfg, B):
    with torch.no_grad():
        o, _ = m.step(rand_obs(cfg, B, 3), Feedback.empty(B), m.init_state(B), MemoryBatch.empty(B, cfg.model.d_model), ScarMatch.empty(B))
    return o


def wide_config(**over):
    """Packing needs input widths that are multiples of 64."""
    return tiny_config(model={"d_model": 64, "channels": 2, "n_regions": 2}, **over)


def test_packed_model_parity(tmp_path):
    cfg = wide_config()
    model = QixiV2(cfg).eval()
    pm = pack_model(model)
    assert pm.banks[0]["p1"].dtype == torch.uint8 and pm.banks[0]["p1"].shape == (4, 64, 16)
    pm.save(tmp_path / "m.pt")
    q = load_packed(tmp_path / "m.pt", kernel="dequant_fp16")
    assert not list(q.bank_sets()[0].parameters()) and q.version == pm.meta["version"]
    for B in (1, 3):
        a, b = _step(model, cfg, B), _step(q, cfg, B)
        assert torch.allclose(a.aux["q"], b.aux["q"], atol=0.05) and torch.allclose(a.self_out.S, b.self_out.S, atol=0.05)
        assert torch.allclose(a.veto.probs, b.veto.probs, atol=0.02)


@pytest.mark.parametrize("mode", ["windowed", "none"])
def test_export_from_checkpoint_and_live_cli(cfg, tmp_path, capsys, mode):
    from qixi_v2.scripts import run_live
    from qixi_v2.train.trainer import Trainer
    c = wide_config(offload={"mode": mode})
    t = Trainer(QixiV2(c, allocate_banks=mode == "none"), tmp_path / "r")
    ck = t.save()
    out = tmp_path / "p.pt"
    pack_checkpoints([ck]).save(out)
    dense, _ = load_trainable(ck)
    ref = pack_model(dense).banks[1]
    assert torch.equal(ref["p2"], load_packed(out).bank_sets()[1].p2)
    if mode == "none":
        run_live.main(["--weights", str(out), "--steps", "11", "--task", "memory", "--db", str(tmp_path / "d.db"),
                       "--device", "cpu", "--no-pace"])
        assert "latency_ms" in capsys.readouterr().out


class FakeNvml:
    def __init__(self, counter=True):
        self.mj = 1000
        if counter:
            self.nvmlDeviceGetTotalEnergyConsumption = lambda h: self.mj

    def nvmlInit(self):
        pass

    def nvmlDeviceGetHandleByIndex(self, i):
        return i

    def nvmlDeviceGetPowerUsage(self, h):
        return 50_000


def test_energy_integration_mock_nvml():
    assert integrate_power([(0, 10), (2, 30), (3, 30)]) == 70
    n = FakeNvml()
    with EnergyMeter(nvml=n) as e:
        n.mj += 2500
    assert e.method == "nvml_counter" and e.joules == 2.5
    now = [0.0]
    e = EnergyMeter(nvml=FakeNvml(False), clock=lambda: now[0], poll_ms=10_000)
    assert e.method == "nvml_power_integration"
    assert e.idle_watts(3, sleep=lambda s: now.__setitem__(0, now[0] + s)) == pytest.approx(50)
    with EnergyMeter(nvml=object()) as e:
        pass
    assert e.method == "unavailable" and e.joules is None


# ---------------------------------------------------------------- bench
def test_baseline_param_match(cfg):
    b = TransformerBaseline(cfg)
    assert sum(p.numel() for p in b.parameters()) == baseline_count(cfg)
    full = load_config()
    assert abs(baseline_count(full) / analytic_counts(full)["active"] - 1) <= 0.05
    b.eval()
    obs = [rand_obs(cfg, 1, i) for i in range(3)]
    with torch.no_grad():
        h, _ = b(obs)
        cache = None
        for i, o in enumerate(obs):
            hi, cache = b.trunk(b.token(o), cache, i)
            assert torch.allclose(hi[:, 0], h[:, i], atol=1e-4)
    b.train()
    loss, _ = baseline_loss(b, ema_copy(b.encoder), collate(transitions(2, 4, "memory"), cfg, b), ema_copy(b.ac.critic))
    loss.backward()
    assert torch.isfinite(loss)


def test_axis_metrics_on_synthetic(cfg):
    assert ax.action_entropy(list(range(8)) * 3) == pytest.approx(1) and ax.action_entropy([2] * 9) == 0
    assert math.isnan(ax.action_entropy([1], [2]))
    assert ax.longest_streak([1, 1, 3, 3, 3, 1]) == 3
    assert ax.adaptation_time([1.0] * 20, [0.0] * 20 + [1.0] * 40, 1.0, 0.0) == 28
    assert ax.adaptation_time([1.0] * 20, [0.0] * 60, 1.0, 0.0) == 200
    rng = np.random.default_rng(0)
    lg = rng.normal(0, 3, 4000)
    y = (rng.random(4000) < 1 / (1 + np.exp(-lg))).astype(float)
    cal = ax.calibration(lg[:2000], y[:2000], lg[2000:], y[2000:])
    assert cal["ece"] < 0.06 and cal["auroc"] > 0.85 and cal["temperature"] == pytest.approx(1, abs=0.2)
    assert ax.energy_pass(200, None, None) is False and ax.energy_pass(10, None, None) is None
    assert ax.energy_pass(10, {"hi": 1}, {"lo": 2}) is True
    assert ax.mechanical_veto(cfg, 200) == 1
    assert ax.memory_edit_probe(9) == {"edit_acc": 1.0, "abstain": 1.0, "fabricated": 0}
    R = lambda a, s, p: AxisResult(a, "x", s, p)
    v = claims([R(1, "qixi_v2", True), R(1, "transformer", False), R(2, "qixi_v2", True), R(3, "qixi_v2", True),
                R(3, "transformer+veto", True)])
    assert v[1] == "supported" and v[2] == "inconclusive" and "no beyond-transformer" in v[3]


def test_bench_suite_smoke(cfg, model, tmp_path):
    """Inference-only wiring check of all six axes at miniature scale."""
    from qixi_v2.scripts.run_bench import run_suite
    S = ax.Scale(episodes=2, steps1=4, mechanical=50, hazard_states=2, revisits=2, correction_trials=1, pre_flip=4,
                 post_flip=4, queries=3, control_steps=3, decisions=8, warmup=1, timed=3, repeats=1, idle_s=0)
    res = run_suite(model, TransformerBaseline(cfg), tmp_path, S)
    assert {r.axis for r in res} == {1, 2, 3, 4, 5, 6}
    assert (tmp_path / "report.md").stat().st_size > 0


def test_agent_idle_and_sleep_cycle(cfg, model):
    from qixi_v2.env.voxel_v2 import VoxelEnvV2
    from qixi_v2.runtime.agent import Agent
    from qixi_v2.types import SleepReport
    calls = []

    class Sleeper:
        clock = staticmethod(lambda: 0.0)

        def run(self, m, deadline):
            calls.append(self.preempt())
            return SleepReport(True, 0, "stub")

    model.cfg = cfg.replace(lifecycle={"consolidation": True})
    ag = Agent(model, consolidator=Sleeper(), pace=False, watchdog=False)
    env = VoxelEnvV2(cfg, "explore", length=5)
    assert ag.run(env, 6) == 6 and len(ag.replay) >= 5
    ag.life._go(Mode.IDLE, ag.clock())
    assert ag.run(env, 3, stop_when_idle=True) == 0
    ag.life._go(Mode.SLEEP, ag.clock())
    ag.post_event("urgent")
    ag.st.W_f.fill_(1.0)
    ag.sleep()
    assert calls == [True] and ag.life.mode is Mode.WAKE and not ag.st.W_f.any()

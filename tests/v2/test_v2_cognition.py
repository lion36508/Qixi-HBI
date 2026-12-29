import math
from dataclasses import replace

import pytest
import torch

from src.qixi.actions import REST_ID
from qixi_v2.cognition.guilt import GuiltEngine, imagined_risk
from qixi_v2.cognition.homeostasis import HomeostaticRegulator, controls
from qixi_v2.cognition.veto import HardVeto, SafeAction, require_safe, shield_mask
from qixi_v2.cognition.policy import lambda_returns, masked_policy, plan_actions
from qixi_v2.config import VetoConfig
from qixi_v2.env.voxel_v2 import VoxelEnvV2
from qixi_v2.types import Feedback, MemoryBatch, ScarMatch, ScarRecord
from .helpers import rand_obs

O, Z = torch.ones(1), torch.zeros(1)


def mod(reg, rs, **kw):
    a = dict(reward=Z, v_prev=Z, v_now=Z, cont=O, u=O * .5, g=O * .5, guilt=Z, blocked=Z, ret_scale=O.squeeze())
    a.update(kw)
    return reg.modulate(rs, **a)


def test_free_energy_formula(cfg):
    reg = HomeostaticRegulator(cfg)
    rs, v, bar, _ = reg.observe(reg.init_state(1), Feedback.empty(valid=True, harm_self=1.0), O)
    assert float(bar) == 0.5
    _, out = mod(reg, rs)
    exp = 0.5 * sum((a - b) ** 2 for a, b in zip(v[0].tolist(), cfg.homeostasis.v_star)) + 0.5 * 0.5
    assert float(out.F) == pytest.approx(exp, abs=1e-5)
    assert out.vec.shape == (1, 16) and not list(reg.parameters())
    assert float(v[0, 2]) == pytest.approx(1 - 0.25 + 0.002, abs=1e-5)


def test_relief_on_drop(cfg):
    reg = HomeostaticRegulator(cfg)
    rs, *_ = reg.observe(reg.init_state(1), Feedback.empty(valid=True), O * 3)
    rs, a = mod(reg, rs)
    assert a.distress > 0.5 and a.relief == 0
    rs, *_ = reg.observe(rs, Feedback.empty(valid=True), O * 0.01)
    _, b = mod(reg, rs)
    assert b.relief == 1 and b.F < a.F


def test_modulator_clamps(cfg):
    k = cfg.homeostasis.clamp
    g = torch.tensor([0.0, 1.0])
    grid = torch.cartesian_prod(torch.tensor([-1.0, 0, 1]), g, g, g, g).unbind(1)
    c = controls(cfg, *grid)
    for name in ("lr", "temp", "depth", "gamma", "tau_eff"):
        lo, hi = getattr(k, name)
        assert float(c[name].min()) >= lo - 1e-6 and float(c[name].max()) <= hi + 1e-6
    reg = HomeostaticRegulator(cfg)
    reg.override("cort", 1.0)
    _, out = mod(reg, reg.init_state(1))
    assert out.cort == 1 and float(out.tau_eff) == pytest.approx(0.7)


def test_shield_stays_fp32_under_autocast(cfg, model):
    z, S, a = torch.randn(2, 16), torch.zeros(2, 8), torch.tensor([0, 3])
    with torch.autocast("cpu", dtype=torch.bfloat16):
        assert model.risk(z, z, S, a).dtype == torch.float32
        assert model.outcome(z, z).dtype == torch.float32
        assert model.self_model(S, torch.randn(2, 4, 32), torch.zeros(2, 16), O.expand(2), O.expand(2)).S.dtype == torch.float32
        o, _ = model.step(rand_obs(cfg, 2, 0), Feedback.empty(2), model.init_state(2), MemoryBatch.empty(2, 32), ScarMatch.empty(2))
    assert o.veto.probs.dtype == o.self_out.conf.dtype == o.reg.F.dtype == torch.float32
    assert torch.isfinite(o.aux["q"].float()).all()


def test_regret_counterfactual(cfg):
    ge = GuiltEngine(cfg)
    h = torch.tensor([[0.5, 0.2, 0.9, 0, .9, .9, .9, .9]])
    ok = torch.ones(1, 8, dtype=torch.bool); ok[0, 3] = False
    r, alt = ge.regret(torch.tensor([0.8]), torch.tensor([0]), h, ok)
    assert int(alt) == 1 and float(r) == pytest.approx(0.6)
    assert ge.should_write(r, O * .1) and not ge.should_write(r, O * .3)
    r0, alt0 = ge.regret(O, torch.tensor([0]), h, torch.zeros(1, 8, dtype=torch.bool))
    assert r0 == 0 and alt0 == -1


def test_veto_cannot_be_overridden():
    v = HardVeto(VetoConfig())
    B = 2000
    risk = torch.zeros(B, 8); risk[:, 0] = 0.95
    hit = torch.zeros(B, 8, dtype=torch.bool); hit[:, 1] = True
    forb = torch.zeros(B, 8, dtype=torch.bool); forb[:, 2] = True
    logits = torch.randn(B, 8); logits[:, :3] = 1e6
    out = v.apply(logits, risk, ScarMatch(hit.float(), hit), forb, torch.full((B,), 2.0), torch.full((B,), 10.0))
    ids = v.act(out, torch.Generator().manual_seed(0)).ids
    assert ids.min() >= 3 and v.act(out, argmax=True).ids.min() >= 3
    with pytest.raises(AttributeError):
        v.cfg = None
    tampered = replace(out, probs=torch.ones(B, 8))
    assert v.act(tampered).ids.min() >= 3
    p1 = v.apply(logits, risk, ScarMatch(hit.float(), hit), forb, torch.ones(B), torch.ones(B), learned=False)
    assert not p1.mask[:, 0].any() and p1.mask[:, 2].all()


def _apply(risk, score=None, forb=None):
    t = lambda x: torch.tensor([x], dtype=torch.float32)
    sm = ScarMatch(t(score or [0] * 8), torch.zeros(1, 8, dtype=torch.bool))
    f = torch.tensor([forb or [0] * 8]).bool()
    return HardVeto(VetoConfig()).apply(torch.zeros(1, 8), t(risk), sm, f, O, O)


def test_veto_fallback_safest():
    out = _apply([.9, .9, .95, .99, .9, .9, .9, .9], [1, 0, 0, 0, 1, 1, 1, 1])
    assert out.fallback and out.probs.argmax() == 1
    assert _apply([.9] * 8).probs.argmax() == REST_ID
    assert _apply([.9] * 7 + [.95]).probs.argmax() == 0
    assert _apply([0] + [.9] * 7, forb=[1] + [0] * 7).probs.argmax() == REST_ID
    assert _apply([0] * 8, forb=[1] * 8).probs.argmax() == REST_ID
    assert _apply([.86] + [.9] * 7, forb=[1] + [0] * 7).mask[0, 0]


def test_nan_risk_is_vetoed():
    out = _apply([math.nan, math.inf, 0, 0, 0, 0, 0, 0])
    assert out.mask[0, :2].all() and not out.mask[0, 2:].any()
    p = torch.full((3, 1, 8, 2), 0.1); p[1, 0, 4, 1] = math.nan
    r = imagined_risk(p, torch.ones(1, 8, 3), torch.zeros(1, 8), None, .5, .2)
    assert r[0, 4] == 1 and float(r[0, 0]) == pytest.approx(0.1)


def test_adapter_rejects_raw_action(cfg):
    env = VoxelEnvV2(cfg); env.reset(0)
    with pytest.raises(TypeError):
        env.step(3)
    out = _apply([0.99] + [0] * 7)
    with pytest.raises(TypeError):
        SafeAction(torch.tensor([0]), out, out.allowed)
    sa = HardVeto(VetoConfig()).act(out)
    with pytest.raises(AttributeError):
        sa.ids = torch.tensor([0])
    sa.veto.mask[:] = True
    with pytest.raises(ValueError):
        require_safe(sa)
    assert shield_mask({"TEST"}).tolist() == [i == 5 for i in range(8)]


def test_fast_path_scar_assessment(cfg, model):
    model.keep_obs = True
    o = rand_obs(cfg, 1, 0)
    o.raw = [{"episode_id": "e"}]
    st = model.init_state(1)
    _, st = model.step(o, Feedback.empty(), st, MemoryBatch.empty(1, 32), ScarMatch.empty(1))
    st = model.commit(st, torch.tensor([2]))
    recs = model.assess(Feedback.empty(valid=True, harm_self=1.0), st, o)
    assert len(recs) == 1 and isinstance(recs[0], ScarRecord) and recs[0].action_id == 2 and recs[0].observation_zlib


def test_target_entropy_dual_ascent(model):
    ac = model.ac
    a0 = float(ac.alpha)
    ac.update_stats(entropy_gap=torch.tensor(1.0))
    assert float(ac.alpha) > a0
    for _ in range(20):
        ac.update_stats(entropy_gap=torch.tensor(-100.0))
    assert float(ac.alpha) == pytest.approx(0.001, rel=1e-4)
    lg = torch.randn(2, 8, requires_grad=True)
    ok = torch.ones(2, 8, dtype=torch.bool); ok[0, :4] = False; ok[1] = False
    lp, p, ent = masked_policy(lg, ok, 0.01)
    (lp.sum() + ent.sum() + p.sum()).backward()
    assert torch.isfinite(lg.grad).all() and p[0, :4].sum() == 0 and p[0, 4:].min() >= 0.0025 - 1e-7


def test_planner_value(model, monkeypatch):
    torch.nn.init.zeros_(model.outcome.net[2].weight)
    torch.nn.init.zeros_(model.outcome.net[2].bias)
    monkeypatch.setattr(model.ac, "pred_reward", lambda z: torch.ones(z.shape[:-1]))
    monkeypatch.setattr(model.ac, "value", lambda z: torch.full(z.shape[:-1], 10.0))
    img = model.planner.imagine(torch.randn(2, 16), torch.zeros(2, 16, 16), torch.tensor([1, 3]), torch.full((2,), .9))
    assert img.z.shape == (2, 8, 3, 16) and img.surv.shape == (2, 8, 4)
    assert float(img.q[0, 0]) == pytest.approx(1 + .9 * .5 * 10)
    e = 1 + .45 + .81 * .25 + .729 * .125 * 10
    assert float(img.q[1, 5]) == pytest.approx(e, rel=1e-5)
    pa = plan_actions(8, 3, "cpu")
    assert pa[2].tolist() == [2, 2, 2] and pa[5].tolist() == [5, 7, 7]
    R = lambda_returns(torch.ones(1, 2), torch.tensor([[1.0, 0]]), torch.zeros(1, 2), torch.zeros(1), .5, 1.0)
    assert R.tolist() == [[1.5, 1.0]]

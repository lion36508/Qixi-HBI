from dataclasses import replace

import pytest
import torch

from qixi_v2.cognition.homeostasis import tick_cap
from qixi_v2.model.encoder import SensorEncoder
from qixi_v2.model.jepa import JEPAEncoder, ema_copy, ema_tau, ema_update
from qixi_v2.model.lattice import from_grid, to_grid
from qixi_v2.model.moe import CorticalMoE, balance_losses
from qixi_v2.model.self_model import geometric_prior, halt_kl, ponder_distribution
from qixi_v2.model.workspace import GlobalWorkspace, source_dims
from qixi_v2.train.losses import CollapseMonitor, effective_rank, jepa_loss, vicreg_terms
from qixi_v2.types import Feedback, MemoryBatch, ScarMatch
from .helpers import rand_obs


def _mb(cfg, B):
    return MemoryBatch.empty(B, cfg.model.d_model), ScarMatch.empty(B)


def test_unselected_banks_not_executed(cfg):
    moe = CorticalMoE(cfg).eval()
    for l in moe.layers:
        l.banks.executed = []
    route = torch.tensor([[[0, 2], [1, 3]]]).repeat(3, 1, 1)
    moe(torch.randn(3, 4, 32), torch.zeros(3, 8), route)
    assert set(torch.cat(moe.layers[0].banks.executed).tolist()) == {0, 2}
    assert set(torch.cat(moe.layers[1].banks.executed).tolist()) == {1, 3}


def test_route_is_batch_invariant(cfg):
    moe = CorticalMoE(cfg).eval()
    G, S = torch.randn(6, 4, 32), torch.randn(6, 8)
    y, r, _ = moe(G, S)
    y1, r1, _ = moe(G[:1], S[:1])
    assert r.shape == (6, 2, 2) and torch.equal(r[0], r1[0])
    assert torch.allclose(y[0], y1[0], atol=2e-2)


def test_balance_loss_minimum():
    even = torch.zeros(8, 4).scatter_(1, torch.stack([torch.arange(8) % 4, (torch.arange(8) + 1) % 4], 1), 1e-3)
    bal, _, _ = balance_losses(even, 2)
    assert abs(float(bal) - 1) < 1e-3
    collapsed = torch.tensor([[50.0, 50.0, 0, 0]] * 8)
    assert float(balance_losses(collapsed, 2)[0]) == pytest.approx(2.0)


def test_router_windowed_restriction_keeps_gradient(cfg):
    moe = CorticalMoE(cfg).train()
    for l in moe.layers:
        l.banks.eligible_mask = torch.tensor([True, False, True, False])
    _, r, aux = moe(torch.randn(3, 4, 32), torch.randn(3, 8))
    assert set(r.flatten().tolist()) == {0, 2}
    aux["z"].backward()
    assert moe.layers[0].router.proj.weight.grad[1].abs().sum() > 0


def test_encoder_absent_modality(cfg):
    enc = SensorEncoder(cfg).eval()
    o = rand_obs(cfg, 2, 0)
    o.has_voxels[:] = False
    o2 = replace(o, material=(o.material + 1) % 8, cell_feat=o.cell_feat * 3)
    assert torch.equal(enc(o), enc(o2))
    o.has_voxels[:] = True; o.has_text[:] = False
    assert torch.equal(enc(o), enc(replace(o, text=torch.zeros_like(o.text))))
    assert enc(o).shape == (2, 4, 32)


def test_ema_fp32_and_no_grad(cfg):
    on = JEPAEncoder(cfg)
    tg = ema_copy(on)
    assert not any(p.requires_grad for p in tg.parameters())
    before = tg.proj.weight.clone()
    with torch.no_grad():
        on.proj.weight.add_(1.0)
    ema_update(tg, on, 0.9)
    assert tg.proj.weight.dtype == torch.float32
    assert torch.allclose(tg.proj.weight, before + 0.1, atol=1e-6)
    assert ema_tau(0) == pytest.approx(0.996) and ema_tau(1) == pytest.approx(0.999)


def test_vicreg_penalizes_collapse(cfg):
    good, bad = torch.randn(512, 8), torch.full((512, 8), 0.7) + 1e-3 * torch.randn(512, 8)
    assert vicreg_terms(bad)[0] > vicreg_terms(good)[0] + 0.8
    assert jepa_loss(bad, bad, bad, cfg.jepa)[0] > jepa_loss(good, good, good, cfg.jepa)[0]
    assert effective_rank(good) > 7 and effective_rank(torch.randn(100, 1).repeat(1, 8)) < 1.1
    mon = CollapseMonitor(4, patience=2, warmup=0)
    mon.update(1, 0)
    with pytest.raises(RuntimeError):
        mon.update(1, 1)


@pytest.mark.parametrize("n", [2, 4, 8])
def test_grid_roundtrip(n):
    t = torch.randn(2, n, 256 // n)
    g = to_grid(t, 4, (2, 4, 8), n)
    assert g.shape == (2, 4, 2, 4, 8) and torch.equal(from_grid(g, n), t)


def test_lattice_state_persists(cfg, model):
    lat = model.lattice
    st, x, q = model.init_state(2), torch.randn(2, 4, 32), torch.zeros(2, 32)
    y0, (u, s, r), rate = lat(x, q, st)
    assert set(s.unique().tolist()) <= {0.0, 1.0}
    y1, *_ = lat(x, q, replace(st, volt=u, spikes=s, rate=r))
    assert not torch.allclose(y0, y1)
    (y0.sum() + rate).backward()
    assert lat.theta_beta.grad is not None and torch.isfinite(lat.theta_beta.grad).all()


def _gw(cfg, B=5):
    gw = GlobalWorkspace(cfg).eval()
    C = gw.encode([torch.randn(B, d) for d in source_dims(cfg.model)])
    return gw, C, torch.ones(B, 8, dtype=torch.bool), torch.randn(B, 8), torch.zeros(B, 8), torch.zeros(B, 4, 32)


def test_exactly_k_winners(cfg):
    gw, C, v, S, b, G0 = _gw(cfg)
    G, idx, s = gw.compete(C, v, S, b, G0, None)
    assert G.shape == (5, 4, 32) and all(len(set(r)) == 4 for r in idx.tolist())
    rest = s.scatter(1, idx, float("-inf"))
    assert (s.gather(1, idx).min(1).values >= rest.max(1).values).all()


def test_losers_are_excluded(cfg, model):
    obs = rand_obs(cfg, 2, 4)
    st = model.init_state(2)
    model.workspace.forced_idx = torch.tensor([[0, 1, 3, 5]] * 2)
    with torch.no_grad():
        a, _ = model.step(obs, Feedback.empty(2), st, *_mb(cfg, 2))
        model.workspace.proj[6].weight.normal_()
        model.workspace.proj[4].weight.normal_()
        b, _ = model.step(obs, Feedback.empty(2), st, *_mb(cfg, 2))
    assert torch.equal(a.aux["q"], b.aux["q"]) and torch.equal(a.aux["logits"], b.aux["logits"])


def test_invalid_candidates_never_win(cfg):
    gw, C, v, S, b, G0 = _gw(cfg)
    v[:, [2, 7]] = False
    b = b.clone(); b[:, [2, 7]] = 100
    gw.train(); gw.swap_active = True
    for _ in range(5):
        G, idx, s = gw.compete(C, v, S, b, G0, None)
        assert v.gather(1, idx).all() and torch.isfinite(G).all()
        assert torch.isfinite(gw.balance_loss(s, idx))


def test_boundary_gradient(cfg):
    gw, C, v, S, _, G0 = _gw(cfg, 2)
    gw.train()
    b = torch.zeros(2, 8, requires_grad=True)
    G, idx, _ = gw.compete(C, v, S, b, G0, None)
    G.sum().backward()
    got = (b.grad != 0).sum(1)
    assert (got == 5).all()


def test_halting_distribution_sums_to_one():
    lam = torch.rand(4, 6)
    cap = torch.tensor([1, 2, 4, 6])
    p = ponder_distribution(lam, cap)
    assert torch.allclose(p.sum(1), torch.ones(4))
    assert p[0, 0] == 1 and p[1, 2:].sum() == 0
    prior = geometric_prior(torch.full((4,), 0.3), 6, cap)
    assert torch.allclose(halt_kl(prior, prior), torch.zeros(4), atol=1e-6)


def test_early_exit_skips_compute(cfg, model):
    calls = []
    model.moe.register_forward_hook(lambda *a: calls.append(1))
    with torch.no_grad():
        model.self_model.h2.bias.fill_(20)
        o, _ = model.step(rand_obs(cfg, 1, 0), Feedback.empty(), model.init_state(1), *_mb(cfg, 1))
        assert int(o.ticks[0]) == 1 and len(calls) == 1
        calls.clear()
        model.self_model.h2.bias.fill_(-20)
        st = model.init_state(1)
        o, _ = model.step(rand_obs(cfg, 1, 0), Feedback.empty(), st, *_mb(cfg, 1))
    assert int(o.ticks[0]) == len(calls) == int(st.reg.last.tick_cap[0]) > 1


def test_tick_cap_formula():
    t = lambda *v: int(tick_cap(*map(torch.tensor, v)))
    assert t(0.2, 0.5, 0.5, 0.1) == round(2 + 4 * 0.35 + 1 - 0.2)
    assert t(0, 0, 0, 1) == 1 and t(1, 1, 1, 0) == 6
    assert t(0.1, 0.1, 0.9, 0.5) > t(0.1, 0.1, 0.1, 0.5)

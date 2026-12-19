"""JEPA EMA target must actually move in BF16 (no rounding erasure).

Regression: update_target did an in-place BF16 mul_/add_. With decay
0.996 one increment is ~0.4% of the online-target gap, far below BF16
spacing (~0.4% of magnitude), so deterministic rounding erased almost
every step and the target stayed a frozen copy of its initialization.
"""
import torch

from src.qixi.world_jepa import WorldJEPA


def _bf16_jepa(d_model=64, budget=400_000, decay=0.996):
    model = WorldJEPA(d_model=d_model, budget=budget, ema_decay=decay)
    model.to(torch.bfloat16)
    return model


def test_bf16_ema_converges_toward_online():
    torch.manual_seed(0)
    model = _bf16_jepa()
    with torch.no_grad():
        for online in model.online_encoder.parameters():
            online.add_(0.01)
    def mean_gap():
        gaps = [
            (online.float() - target.float()).abs().mean()
            for online, target in zip(model.online_encoder.parameters(),
                                      model.target_encoder.parameters())
        ]
        return float(torch.stack(gaps).mean())
    initial = mean_gap()
    assert initial > 0.005
    for _ in range(500):
        model.update_target()
    # Exact EMA residual after 500 steps at decay 0.996 is 0.996**500
    # ~= 0.135 of the initial gap. The erased BF16 update left ~98% of
    # the gap after twice as many steps; allow generous stochastic
    # slack but require real convergence.
    assert mean_gap() < 0.35 * initial


def test_bf16_ema_single_step_is_unbiased_below_spacing():
    torch.manual_seed(1)
    # ~660k target parameters: enough for the stochastic-rounding mean
    # to be tight (std of the mean move ~3% of the expected move).
    model = _bf16_jepa(d_model=256, budget=2_000_000)
    with torch.no_grad():
        for target in model.target_encoder.parameters():
            target.fill_(1.0)
        for online in model.online_encoder.parameters():
            online.fill_(1.01)
    model.update_target()
    moves = torch.cat([
        (target.float() - 1.0).reshape(-1)
        for target in model.target_encoder.parameters()
    ])
    # Expected move: (1 - 0.996) * 0.01 = 4e-5, far below BF16 spacing
    # at 1.0 (0.0078125). Deterministic BF16 rounding moves exactly 0.
    assert 2e-5 < float(moves.mean()) < 6e-5


def test_fp32_ema_stays_exact():
    torch.manual_seed(2)
    model = WorldJEPA(d_model=32, budget=10_000, ema_decay=0.996)
    with torch.no_grad():
        for online in model.online_encoder.parameters():
            online.add_(0.003)
    before = [t.detach().clone() for t in model.target_encoder.parameters()]
    model.update_target()
    for target, old, online in zip(model.target_encoder.parameters(), before,
                                   model.online_encoder.parameters()):
        expected = old * 0.996 + online.detach() * 0.004
        assert torch.allclose(target, expected, atol=1e-7)

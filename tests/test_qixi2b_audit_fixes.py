"""Regression tests for the 2026-12-18 audit fixes (dead grads, padding,
shield no-op, BF16 update erasure, adaptive-forward-in-training)."""
import torch

from src.qixi.ops_3d_lowbit import BudgetedMLP
from src.qixi.planner_affect import HardSafetyShield, PlannerAffect
from src.qixi.thought_core import CorticalThoughtCore
from src.qixi.world_jepa import WorldJEPA
from src.qixi.xla_training import FactoredAdafactor, stochastic_round_bf16


def test_no_padding_tail_and_honest_count():
    module = BudgetedMLP(32, 10_003, depth=2)
    assert not hasattr(module, "tail")
    assert module.parameter_count() <= 10_003
    assert module.parameter_count() == 2 * 32 * 2 * module.hidden


def test_router_receives_nonzero_gradient():
    torch.manual_seed(0)
    core = CorticalThoughtCore(
        d_model=256, budget=500_000, stages=2, sparse_banks=4, top_k=2,
        cortex_shape=(4, 4, 4), cortex_channels=4,
    )
    core.train()
    core.static_training = True
    out = core(torch.randn(2, 3, 256))
    loss = out["thought"].square().mean() + 0.01 * out["router_aux_loss"]
    loss.backward()
    for name, param in core.router.named_parameters():
        assert param.grad is not None, name
        assert torch.isfinite(param.grad).all(), name
        assert param.grad.abs().sum() > 0, name


def test_policy_has_no_dead_output_rows():
    torch.manual_seed(0)
    planner = PlannerAffect(d_model=64, budget=200_000)
    out = planner(torch.randn(2, 3, 64))
    loss = (
        out["action_scores"].square().mean()
        + out["affect"].square().mean()
        + out["risk_logits"].square().mean()
    )
    loss.backward()
    # Priors train through prior losses in the full brain, not this loss.
    dead = [
        name for name, param in planner.named_parameters()
        if param.requires_grad and not name.startswith("priors.")
        and (param.grad is None or not bool(param.grad.abs().sum() > 0))
    ]
    assert dead == []


def test_action_embedding_has_only_real_rows():
    world = WorldJEPA(d_model=32, budget=10_000)
    assert world.action_embedding.num_embeddings == 8


def test_shield_actually_masks_forbidden_action():
    shield = HardSafetyShield()
    scores = torch.zeros(1, 8)
    scores[0, 0] = 100.0  # MOVE_N would win
    masked = shield.mask_scores(scores, forbidden={"MOVE_N"})
    assert masked[0, 0] == float("-inf")
    assert int(masked.argmax()) != 0
    # Planner path: forbidden action gets zero probability.
    planner = PlannerAffect(d_model=64, budget=200_000)
    out = planner(torch.randn(1, 2, 64), forbidden_actions={"MOVE_N", "MOVE_S"})
    assert out["action_probabilities"][0, 0] == 0
    assert out["action_probabilities"][0, 1] == 0


def test_stochastic_rounding_preserves_small_updates():
    torch.manual_seed(0)
    values = torch.full((100_000,), 0.02, dtype=torch.float32)
    rounded = stochastic_round_bf16(values + 1e-5).float()
    # Deterministic BF16 rounding would erase the +1e-5 entirely.
    assert abs(rounded.mean().item() - 0.02001) < 2e-6


def test_adafactor_bf16_updates_accumulate():
    torch.manual_seed(0)
    param = torch.nn.Parameter(torch.full((4096,), 0.02, dtype=torch.bfloat16))
    optimizer = FactoredAdafactor([param], lr=1e-4)
    start = param.detach().float().mean().item()
    for _ in range(50):
        param.grad = torch.ones_like(param)
        optimizer.step()
    # Without stochastic rounding most steps round back to the same BF16.
    assert param.detach().float().mean().item() < start - 0.001


def test_static_policy_mode_keeps_static_shapes():
    from train_stage2_xla import static_policy_mode

    class _Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.thought_core = CorticalThoughtCore(
                d_model=256, budget=500_000, stages=2, sparse_banks=4,
                top_k=2, cortex_shape=(4, 4, 4), cortex_channels=4,
            )

    model = _Model()
    model.train()
    model.thought_core.static_training = True
    with static_policy_mode(model):
        assert model.training is False
        assert model.thought_core.static_training is True
    assert model.training is True
    assert model.thought_core.static_training is True

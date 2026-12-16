"""Single-step compact-profile optimizer smoke test (CPU, synthetic only)."""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from src.qixi.brain import QixiNet2B
from src.qixi.perception_io import BytePatchPerception
from src.qixi.profiles import load_profile


def test_15m_profile_completes_finite_forward_backward_adamw_step():
    torch.manual_seed(2026)
    profile = load_profile("15m")
    kwargs = dict(profile["model_kwargs"])
    kwargs["max_thought_ticks"] = 1
    model = QixiNet2B(**kwargs)
    model.train()

    # Force a high JEPA surprise so the real one-shot write path is exercised.
    def high_surprise_forward(latent, action_ids, next_latent=None):
        if next_latent is None:
            raise AssertionError("training smoke must provide the next state")
        target = torch.full_like(next_latent, 0.1).detach()
        prediction = latent + 10.0
        loss = torch.nn.functional.mse_loss(prediction.float(), target.float())
        return {
            "latent": latent,
            "prediction": prediction,
            "target": target,
            "loss": loss,
        }

    model.world_model.forward = high_surprise_forward

    current = BytePatchPerception.encode_utf8(
        ["synthetic current state"], max_patches=2
    )
    following = BytePatchPerception.encode_utf8(
        ["synthetic next state"], max_patches=2
    )
    frames = torch.zeros((1, 2, 6), dtype=torch.float32)
    next_frames = torch.full((1, 2, 6), 0.05, dtype=torch.float32)
    actions = torch.tensor([0], dtype=torch.long)

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5)
    outputs = model(
        current, frames, actions, following, next_frames,
        rollout_horizon=0,
    )
    from train_stage2 import grounded_efe_supervision_loss

    efe = grounded_efe_supervision_loss(
        outputs,
        action_id=0,
        reward=0.1,
        event={"risk": 0.0, "self_caused_harm": False},
    )
    loss = (
        outputs["jepa_loss"]
        + 0.25 * efe["total_loss"]
        + 1e-4 * outputs["action_scores"].float().square().mean()
    )
    assert loss.ndim == 0 and torch.isfinite(loss)
    loss.backward()

    gradients = [
        parameter.grad for parameter in model.parameters()
        if parameter.requires_grad and parameter.grad is not None
    ]
    assert gradients
    assert all(torch.isfinite(gradient).all() for gradient in gradients)
    optimizer.step()
    model.world_model.update_target()

    assert all(
        torch.isfinite(parameter).all()
        for parameter in model.parameters()
    )
    assert outputs["fast_memory_write_count"].item() == 1
    for name in (
        "total_drive", "homeo_reward", "boredom", "curiosity_gain",
        "disgust", "safe_eta", "coupled_bond", "tom_coop_prob",
        "calibrated_conf", "sys1_gate", "reflex_action_logits", "tick_budget",
    ):
        assert name in outputs
        assert torch.isfinite(outputs[name]).all()
    assert model.parameter_breakdown()["planner_affect"] == profile["model_kwargs"]["budgets"]["planner_affect"]
    assert outputs["tick_budget"].shape == (1,)
    assert torch.count_nonzero(model.memory.fast_state).item() > 0
    assert torch.count_nonzero(model.memory.working_slots).item() > 0
    assert torch.isfinite(model.memory.fast_state).all()


def test_50m_profile_completes_finite_forward_backward_adamw_step():
    torch.manual_seed(2028)
    profile = load_profile("50m")
    kwargs = dict(profile["model_kwargs"])
    kwargs["max_thought_ticks"] = 1
    model = QixiNet2B(**kwargs)
    model.train()

    current = BytePatchPerception.encode_utf8(
        ["synthetic current state for 50m"], max_patches=2
    )
    following = BytePatchPerception.encode_utf8(
        ["synthetic next state for 50m"], max_patches=2
    )
    frames = torch.zeros((1, 2, 6), dtype=torch.float32)
    next_frames = torch.full((1, 2, 6), 0.05, dtype=torch.float32)
    actions = torch.tensor([0], dtype=torch.long)

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5)
    outputs = model(
        current, frames, actions, following, next_frames,
        rollout_horizon=0,
    )
    from train_stage2 import grounded_efe_supervision_loss

    efe = grounded_efe_supervision_loss(
        outputs,
        action_id=0,
        reward=0.1,
        event={"risk": 0.0, "self_caused_harm": False},
    )
    loss = (
        outputs["jepa_loss"]
        + 0.25 * efe["total_loss"]
        + 1e-4 * outputs["action_scores"].float().square().mean()
    )
    assert loss.ndim == 0 and torch.isfinite(loss)
    loss.backward()

    gradients = [
        parameter.grad for parameter in model.parameters()
        if parameter.requires_grad and parameter.grad is not None
    ]
    assert gradients
    assert all(torch.isfinite(gradient).all() for gradient in gradients)
    optimizer.step()
    model.world_model.update_target()
    assert all(torch.isfinite(parameter).all() for parameter in model.parameters())
    assert torch.isfinite(model.memory.fast_state).all()

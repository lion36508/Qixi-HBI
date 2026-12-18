"""Non-finite resilience: one NaN step must not poison or kill training.

Before this fix: FactoredAdafactor applied NaN/Inf gradients (finite loss,
non-finite grads) straight into the weights and its factored state;
FisherConsolidator turned NaN forever from one NaN gradient; a NaN
surprise corrupted replay ranking; idle deliberation raised
FloatingPointError, crashing the trainer with no emergency checkpoint and
skipping Sleep consolidation. CPU, real tensors, no mocks.
"""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from src.qixi.sleep_cycle import (
    FisherConsolidator, ReplayTransition, SurpriseReplayBuffer,
    idle_deliberation,
)
from src.qixi.xla_training import FactoredAdafactor
from tests.test_qixi2b_phase_c import _batched_transitions, scaled_model


def test_optimizer_skips_nonfinite_gradients_atomically():
    torch.manual_seed(0)
    matrix = torch.nn.Parameter(torch.randn(4, 3))
    vector = torch.nn.Parameter(torch.randn(3))
    before = [matrix.detach().clone(), vector.detach().clone()]
    optimizer = FactoredAdafactor([matrix, vector], lr=0.05)

    matrix.grad = torch.randn(4, 3)
    vector.grad = torch.tensor([0.1, float("nan"), 0.2])
    optimizer.step()
    # Neither parameter moved and no optimizer state was created: the
    # finite-gradient parameter is not half-updated either.
    assert torch.equal(matrix.detach(), before[0])
    assert torch.equal(vector.detach(), before[1])
    assert optimizer.last_step_skipped_nonfinite is True
    assert optimizer.skipped_nonfinite_steps == 1
    assert all(not optimizer.state[p] for p in (matrix, vector))

    vector.grad = torch.tensor([0.1, float("inf"), 0.2])
    optimizer.step()
    assert torch.equal(matrix.detach(), before[0])
    assert optimizer.skipped_nonfinite_steps == 2

    # A later finite step trains normally.
    matrix.grad = torch.randn(4, 3)
    vector.grad = torch.randn(3)
    optimizer.step()
    assert optimizer.last_step_skipped_nonfinite is False
    assert not torch.equal(matrix.detach(), before[0])
    assert torch.isfinite(matrix.detach()).all()


def test_fisher_survives_nonfinite_gradient():
    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(4, 3), torch.nn.Linear(3, 2))
    fisher = FisherConsolidator(model, decay=0.0)
    model(torch.randn(5, 4)).square().mean().backward()
    with torch.no_grad():
        model[0].weight.grad[0, 0] = float("nan")
    fisher.observe_gradients(model)
    assert all(torch.isfinite(v) for v in fisher.fisher.values())
    penalty = fisher.penalty(model, strength=10.0)
    assert torch.isfinite(penalty)


def _transition(surprise: float) -> ReplayTransition:
    empty = torch.zeros(1, 1)
    return ReplayTransition(
        patches=empty, frames=empty, next_patches=empty, next_frames=empty,
        memory_patches=empty, memory_frames=empty, action=0, reward=0.0,
        reward_baseline=0.0, event={}, appraisal={}, partner_delta=0.0,
        actual_ok=0.0, surprise=surprise)


def test_replay_buffer_rejects_nonfinite_surprise():
    buffer = SurpriseReplayBuffer(capacity=4)
    assert buffer.add(_transition(1.0)) is True
    assert buffer.add(_transition(float("nan"))) is False
    assert buffer.add(_transition(float("inf"))) is False
    assert len(buffer) == 1
    assert buffer.top(1)[0].surprise == 1.0


def test_idle_deliberation_reports_nonfinite_instead_of_crashing():
    model = scaled_model()
    batch = _batched_transitions(model, 8)
    prior = model.planner_affect.priors.init_state(8, "cpu", torch.float32)
    affect = torch.zeros(8, 7)
    appraisal = {key: 0.0 for key in (
        "harm_signal", "prosocial_signal", "success_signal",
        "obstruction_signal")}
    buffer = SurpriseReplayBuffer(capacity=16)
    for index in range(8):
        buffer.add(ReplayTransition(
            patches=batch["patches"][index:index + 1],
            frames=batch["frames"][index:index + 1],
            next_patches=batch["next_patches"][index:index + 1],
            next_frames=batch["next_frames"][index:index + 1],
            memory_patches=batch["memory_patches"][index:index + 1],
            memory_frames=batch["memory_frames"][index:index + 1],
            action=batch["actions"][index], reward=batch["rewards"][index],
            reward_baseline=0.0, event=batch["events"][index],
            appraisal=dict(appraisal), partner_delta=0.0, actual_ok=0.0,
            surprise=1.0 + index * 0.01,
        ))
    # Poison one weight: replay loss becomes non-finite.
    with torch.no_grad():
        next(model.parameters()).view(-1)[0] = float("nan")
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    optimizer = FactoredAdafactor(
        [p for p in model.parameters() if p.requires_grad], lr=1e-3)
    result = idle_deliberation(
        model, optimizer, buffer, batch_size=8, prior_state=prior,
        affect_state=affect, fisher=FisherConsolidator(model),
        fisher_strength=1000.0)
    assert result["ran"] is False
    assert result["reason"] in ("non_finite_loss", "non_finite_gradients")
    # No parameter was updated by the skipped replay.
    for name, parameter in model.named_parameters():
        assert torch.equal(
            torch.nan_to_num(parameter.detach()),
            torch.nan_to_num(before[name])), name
    # Stored surprises stay finite and rankable.
    assert all(item.surprise == item.surprise for item in buffer.top(8))


def test_priors_sanitize_internal_nan_but_reject_external_nan():
    from src.qixi.evolutionary_priors import EvolutionaryPriorCore

    torch.manual_seed(71)
    core = EvolutionaryPriorCore(d_latent=64, n_actions=8)
    state = core.init_state(1, "cpu")
    z = torch.randn(1, 8, 64)
    needs = torch.tensor([[0.9, 0.98, 0.9, 0.8]])
    # Internal signals gone non-finite (poisoned weights/activations)
    # must not crash forward or poison the recurrent prior state; the
    # trainer's loss check is what skips such a step.
    outputs, next_state = core(
        z_t=z, z_partner=torch.zeros(1, 64), needs_t=needs,
        jepa_error=torch.tensor([float("nan")]), partner_delta=0.0,
        stated_conf=torch.tensor([float("inf")]),
        actual_ok=torch.tensor([1.0]),
        base_eta=torch.tensor([float("nan")]), state=state)
    assert torch.isfinite(next_state.err_fast).all()
    assert torch.isfinite(next_state.err_slow).all()
    assert torch.isfinite(outputs["safe_eta"]).all()
    # External feedback non-finite is a caller bug and still raises.
    with pytest.raises(ValueError, match="finite"):
        core(
            z_t=z, z_partner=torch.zeros(1, 64), needs_t=needs,
            jepa_error=torch.tensor([0.5]),
            partner_delta=torch.tensor([float("nan")]),
            stated_conf=torch.tensor([0.8]),
            actual_ok=torch.tensor([1.0]),
            base_eta=torch.tensor([0.95]), state=state)

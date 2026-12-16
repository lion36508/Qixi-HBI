"""Behavioral stress tests for continuous evolutionary priors."""
from __future__ import annotations

import torch

from src.qixi.evolutionary_priors import EvolutionaryPriorCore


def _core():
    torch.manual_seed(71)
    return EvolutionaryPriorCore(d_latent=64, n_actions=8, min_ticks=1, max_ticks=16)


def _run(core, state, z, needs, error, partner_delta=0.0, confidence=0.8, actual=1.0):
    z_partner = torch.zeros((z.shape[0], 64), dtype=z.dtype)
    outputs, next_state = core(
        z_t=z,
        z_partner=z_partner,
        needs_t=needs,
        jepa_error=torch.full((z.shape[0],), float(error)),
        partner_delta=partner_delta,
        stated_conf=torch.full((z.shape[0],), float(confidence)),
        actual_ok=torch.full((z.shape[0],), float(actual)),
        base_eta=torch.full((z.shape[0],), 0.95),
        state=state,
    )
    return outputs, next_state


def test_noisy_tv_is_suppressed_while_learnable_error_decline_preserves_curiosity():
    core = _core()
    needs = torch.tensor([[0.9, 0.98, 0.9, 0.8]])

    noisy_state = core.init_state(1, "cpu")
    noisy_out = None
    generator = torch.Generator().manual_seed(13)
    for _ in range(20):
        z = torch.randn((1, 8, 64), generator=generator)
        noisy_out, noisy_state = _run(core, noisy_state, z, needs, 0.90)
    assert noisy_out is not None
    assert noisy_out["boredom"].item() > 0.70
    assert noisy_out["curiosity_gain"].item() < 0.30

    learnable_state = core.init_state(1, "cpu")
    learnable_out = None
    for index in range(20):
        # A predictable hidden rule becomes steadily easier to forecast.
        error = 0.90 - 0.80 * (index / 19.0)
        z = torch.ones((1, 8, 64)) * (0.05 + 0.002 * index)
        learnable_out, learnable_state = _run(
            core, learnable_state, z, needs, error
        )
    assert learnable_out is not None
    assert learnable_out["learning_progress"].item() > 0.0
    assert learnable_out["boredom"].item() < noisy_out["boredom"].item()
    assert learnable_out["curiosity_gain"].item() > noisy_out["curiosity_gain"].item()


def test_poisoned_latent_is_rejected_without_relearning_its_statistics():
    core = _core()
    state = core.init_state(2, "cpu")
    needs = torch.tensor([[0.9, 0.98, 0.9, 0.8]]).expand(2, -1)
    clean = torch.randn((2, 8, 64), generator=torch.Generator().manual_seed(29))
    clean_out, state = _run(core, state, clean, needs, 0.10)
    mean_before = core.clean_mean.clone()
    eta_base = torch.full((2,), 0.95)

    poisoned = 10.0 * torch.randn(
        (2, 8, 64), generator=torch.Generator().manual_seed(31)
    )
    out, _ = core(
        z_t=poisoned,
        z_partner=torch.zeros((2, 64)),
        needs_t=needs,
        jepa_error=torch.full((2,), 0.95),
        partner_delta=torch.zeros(2),
        stated_conf=torch.full((2,), 0.8),
        actual_ok=torch.ones(2),
        base_eta=eta_base,
        state=state,
    )
    assert out["disgust"].min().item() > 0.80
    assert (out["safe_eta"] <= 0.20 * eta_base).all()
    assert torch.allclose(core.clean_mean, mean_before, atol=1e-7, rtol=0.0)
    assert torch.isfinite(core.clean_var).all()


def test_one_betrayal_costs_at_least_four_times_one_helpful_trust_gain():
    core = _core()
    state = core.init_state(1, "cpu")
    needs = torch.tensor([[0.9, 0.98, 0.9, 0.8]])
    z = torch.zeros((1, 8, 64))
    for _ in range(4):
        _, state = _run(core, state, z, needs, 0.0, partner_delta=0.8)

    baseline, _ = _run(core, state, z, needs, 0.0)
    helped, _ = _run(core, state, z, needs, 0.0, partner_delta=0.8)
    betrayed, _ = _run(core, state, z, needs, 0.0, partner_delta=-0.8)
    help_gain = helped["coupled_bond"] - baseline["coupled_bond"]
    betrayal_loss = baseline["coupled_bond"] - betrayed["coupled_bond"]
    assert betrayal_loss.item() >= 4.0 * help_gain.item()
    assert (
        baseline["bayesian_trust"] - betrayed["bayesian_trust"]
        >= 4.0 * (helped["bayesian_trust"] - baseline["bayesian_trust"])
    ).all()


def test_lethal_homeostatic_deficit_raises_reflex_and_collapses_tick_budget():
    core = _core()
    state = core.init_state(1, "cpu")
    z = torch.zeros((1, 8, 64))
    healthy_needs = torch.tensor([[0.95, 0.99, 0.9, 0.8]])
    lethal_needs = torch.tensor([[0.05, 0.10, 0.9, 0.8]])

    healthy, _ = _run(core, state, z, healthy_needs, 0.0, confidence=0.9)
    lethal, _ = _run(core, state, z, lethal_needs, 0.0, confidence=0.9)
    assert lethal["sys1_gate"].item() > 0.90
    assert lethal["tick_budget"].item() <= 1.5
    assert lethal["tick_budget"].item() < healthy["tick_budget"].item()
    assert lethal["total_drive"].item() > healthy["total_drive"].item()


def test_module_does_not_encode_tribal_sunk_cost_or_status_drives():
    state_fields = set(EvolutionaryPriorCore(64).__class__.__module__.split("."))
    assert "evolutionary_priors" in state_fields
    assert not any(
        token in name.lower()
        for name, _ in _core().named_parameters()
        for token in ("tribal_bias", "sunk_cost", "status_drive", "dominance_drive")
    )
def test_retrieved_poison_memory_is_gated_before_cortical_injection():
    core = _core()
    state = core.init_state(1, "cpu")
    needs = torch.tensor([[0.9, 0.98, 0.9, 0.8]])
    clean = torch.randn((1, 8, 64), generator=torch.Generator().manual_seed(47))
    _, state = _run(core, state, clean, needs, 0.10)
    mean_before = core.clean_mean.clone()
    memory_poison = 10.0 * torch.randn(
        (1, 8, 64), generator=torch.Generator().manual_seed(53)
    )
    output, _ = core(
        z_t=clean,
        z_partner=torch.zeros((1, 64)),
        needs_t=needs,
        jepa_error=torch.tensor([0.10]),
        partner_delta=None,
        stated_conf=torch.tensor([0.8]),
        actual_ok=None,
        base_eta=torch.tensor([0.9]),
        state=state,
        contamination_latent=memory_poison,
        update_state=False,
    )
    assert output["disgust"].item() > 0.80
    assert output["safe_eta"].item() < 0.20
    assert torch.equal(core.clean_mean, mean_before)


def test_prior_state_serializes_and_read_only_evaluation_does_not_advance_it():
    core = _core()
    state = core.init_state(1, "cpu")
    z = torch.ones((1, 3, 64)) * 0.1
    needs = torch.tensor([[0.9, 0.98, 0.9, 0.8]])
    mean_before = core.clean_mean.clone()
    output, same_state = core(
        z_t=z,
        z_partner=torch.zeros((1, 64)),
        needs_t=needs,
        jepa_error=torch.tensor([0.2]),
        partner_delta=None,
        stated_conf=torch.tensor([0.8]),
        actual_ok=None,
        base_eta=torch.tensor([0.2]),
        state=state,
        update_state=False,
    )
    assert same_state is state
    assert torch.equal(core.clean_mean, mean_before)
    assert output["calibrated_conf"].item() == torch.tensor(0.65).item()

    _, updated = _run(core, state, z, needs, 0.2)
    restored = type(updated).from_dict(
        updated.to_dict(), d_model=64, device="cpu", batch_size=1
    )
    for name in updated.__dataclass_fields__:
        assert torch.equal(getattr(updated, name), getattr(restored, name))

def test_nonfinite_latent_and_memory_tokens_cannot_poison_clean_statistics():
    core = _core()
    state = core.init_state(1, "cpu")
    needs = torch.tensor([[0.9, 0.98, 0.9, 0.8]])
    mean_before = core.clean_mean.clone()
    bad_latent = torch.full((1, 8, 64), float("nan"))
    bad_memory = torch.full((1, 8, 64), float("inf"))
    output, _ = core(
        z_t=bad_latent,
        z_partner=torch.zeros((1, 64)),
        needs_t=needs,
        jepa_error=torch.tensor([0.25]),
        partner_delta=None,
        stated_conf=torch.tensor([0.8]),
        actual_ok=None,
        base_eta=torch.tensor([0.9]),
        state=state,
        contamination_latent=bad_memory,
    )
    assert output["disgust"].item() > 0.80
    assert output["safe_eta"].item() < 0.20
    assert torch.isfinite(output["safe_eta"]).all()
    assert torch.equal(core.clean_mean, mean_before)
    assert torch.isfinite(core.clean_mean).all()
    assert torch.isfinite(core.clean_var).all()

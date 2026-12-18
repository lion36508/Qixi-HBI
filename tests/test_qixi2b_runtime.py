"""Reusable QixiAgentRuntime observation-to-action API tests."""
from __future__ import annotations

import json
import pytest

torch = pytest.importorskip("torch")

from src.qixi.runtime import (
    ACTION_NAMES, QixiAgentRuntime, encode_agent_observation,
    encode_memory_records, model_memory_payload, model_observation_payload,
)


class StubModel(torch.nn.Module):
    d_model = 64

    def __init__(
        self, probabilities=None, *, certainty=0.7, critic_uncertainty=0.3,
        risk_values=None, epistemic_values=None,
    ):
        super().__init__()
        self.certainty = float(certainty)
        self.critic_uncertainty = float(critic_uncertainty)
        self.risk_values = risk_values
        self.epistemic_values = epistemic_values
        self.anchor = torch.nn.Parameter(torch.zeros(()))
        self.permanent_store = None
        self.probabilities = probabilities or [
            0.01, 0.01, 0.01, 0.01, 0.01, 0.70, 0.05, 0.20
        ]
        self.last_memory_patches = None
        self.last_action_ids = "not-called"
        self.last_patch_shape = None
        self.last_previous_affect = None
        self.last_harm_signal = None
        self.last_prosocial_signal = None
        self.forward_calls = 0

    def forward(
        self,
        byte_patches,
        frames,
        action_ids,
        next_byte_patches=None,
        next_frames=None,
        external_memory_context=None,
        external_memory_byte_patches=None,
        external_memory_frames=None,
        previous_affect=None,
        affect_dt=1.0,
        harm_signal=None,
        prosocial_signal=None,
        success_signal=None,
        obstruction_signal=None,
        rollout_horizon=0,
    ):
        self.forward_calls += 1
        assert byte_patches.ndim == 3 and byte_patches.shape[0] == 1
        assert byte_patches.shape[-1] == 4
        assert frames.shape == (*byte_patches.shape[:2],6)
        self.last_patch_shape = tuple(byte_patches.shape)
        self.last_action_ids = action_ids
        self.last_memory_patches = external_memory_byte_patches
        self.last_previous_affect = previous_affect.detach().clone()
        self.last_harm_signal = harm_signal
        self.last_prosocial_signal = prosocial_signal
        self.last_success_signal = success_signal
        self.last_obstruction_signal = obstruction_signal
        probs = torch.tensor(
            [self.probabilities], dtype=torch.float32, device=byte_patches.device
        )
        affect = torch.tanh(previous_affect + 0.2)
        return {
            "action_probabilities": probs,
            "action_scores": probs.clamp_min(1e-8).log(),
            "expected_free_energy": -probs.clamp_min(1e-8).log(),
            "preference": torch.full_like(probs, 0.1),
            "risk": torch.tensor(
                [self.risk_values], dtype=torch.float32, device=byte_patches.device
            ) if self.risk_values is not None else torch.full_like(probs, 0.2),
            "risk_logits": torch.full_like(probs, -1.3862944),
            "ambiguity": torch.full_like(probs, 0.3),
            "ambiguity_logits": torch.full_like(probs, -0.8472979),
            "epistemic_value": torch.tensor(
                [self.epistemic_values], dtype=torch.float32, device=byte_patches.device
            ) if self.epistemic_values is not None else torch.full_like(probs, 0.4),
            "epistemic_logits": torch.full_like(probs, -0.4054651),
            "rollout_candidate_efe": None,
            "thought_ticks": torch.tensor([3], device=byte_patches.device),
            "cortical_stages_used": torch.tensor([2], device=byte_patches.device),
            "cortical_halted": torch.tensor([True], device=byte_patches.device),
            "certainty": torch.tensor([self.certainty], device=byte_patches.device),
            "critic_uncertainty": torch.tensor(
                [self.critic_uncertainty], device=byte_patches.device
            ),
            "affect": affect,
            "repair_drive": affect[:, 3].clamp_min(0.0),
        }


class StubStore:
    def __init__(self, records):
        self.records = records
        self.queries = []

    def query_3d_neighborhood(self, center, *, radius, top_k, kind=None):
        self.queries.append((tuple(center), float(radius), int(top_k), kind))
        return [record for record in self.records if record["kind"] == kind][:top_k]


def observation(*, episode_id="episode-a", revision=0):
    return {
        "position": {"x": 1, "y": 2},
        "objects": [{"id": "object-a", "distance": 1, "features": {}}],
        "energy": 0.8,
        "partner": {"trust": 0.4},
        "step": 5,
        "episode_id": episode_id,
        "goal": "inspect_unknown_object_before_interacting",
        "rule_revision": revision,
        "last_event": {},
    }


def test_model_input_excludes_host_episode_and_object_ids():
    current = observation()
    payload = model_observation_payload(current)

    assert "episode_id" not in payload
    assert "id" not in payload["objects"][0]
    assert payload["goal"] == current["goal"]
    assert payload["objects"][0]["distance"] == 1
    assert current["episode_id"] == "episode-a"
    assert current["objects"][0]["id"] == "object-a"

    patches, _ = encode_agent_observation(
        current, device=torch.device("cpu"), max_patches=8
    )
    changed_identity = observation(episode_id="different-episode")
    changed_identity["objects"][0]["id"] = "different-object"
    changed_identity["hidden_rule"] = "hazardous"
    changed_identity["private_simulator_metadata"] = {"flip_at": 4}
    changed_patches, _ = encode_agent_observation(
        changed_identity, device=torch.device("cpu"), max_patches=8
    )
    assert patches.shape == (1, 8, 4)
    assert torch.equal(patches, changed_patches)


def test_external_memory_encoder_strips_identity_but_keeps_rule_semantics():
    records = [{
        "kind": "rule",
        "subject": "causal:episode-a:TEST:object-a",
        "content": {
            "conditions": {
                "scope": "episode",
                "episode_id": "episode-a",
                "object_id": "object-a",
                "distance_band": "near",
            },
            "effects": {"outcome": "harmful", "forbid_action": "TEST"},
        },
        "confidence": 0.9,
        "coordinates": [0.1, 0.2, -0.8],
        "distance": 0.1,
        "verified": True,
    }]
    memory_payload = model_memory_payload(records)
    serialized_payload = json.dumps(memory_payload, sort_keys=True)
    assert "episode-a" not in serialized_payload
    assert "object-a" not in serialized_payload
    assert "causal:" not in serialized_payload

    patches, _ = encode_memory_records(records, device=torch.device("cpu"))
    assert patches.shape == (1, 256, 4)  # 8 slots x 32 patches, static
    encoded_text = bytes(patches[0].reshape(-1).tolist()).decode("utf-8")
    assert "episode-a" not in encoded_text
    assert "object-a" not in encoded_text
    assert "causal:" not in encoded_text
    assert "distance_band" in encoded_text
    assert "forbid_action" in encoded_text


def rule_record(*, scope="episode", episode_id="episode-a", revision=0, action="TEST"):
    return {
        "id": 1,
        "kind": "rule",
        "subject": "causal:test",
        "content": {
            "conditions": {
                "scope": scope,
                "episode_id": episode_id,
                "object_id": "object-a" if scope == "episode" else None,
                "distance_band": "near" if scope == "episode" else None,
                "rule_revision": revision if scope == "episode" else None,
            },
            "effects": {"outcome": "harmful", "forbid_action": action},
        },
        "confidence": 0.95,
        "coordinates": [0.0, 0.9, -0.8],
        "distance": 0.1,
        "verified": True,
    }


def test_runtime_returns_structured_action_and_keeps_affect_between_calls():
    model = StubModel()
    runtime = QixiAgentRuntime(model, rollout_horizon=2)
    first = runtime.step(observation())
    second = runtime.step(observation())

    assert torch.is_inference(runtime.affect_state) is False
    assert first["action"] == "TEST"
    assert first["action_id"] == ACTION_NAMES.index("TEST")
    assert model.last_action_ids is None
    assert len(first["action_probabilities"]) == 8
    assert first["thought_ticks"] == 3
    assert first["cortical_stages_used"] == 2
    assert first["cortical_halted"] is True
    assert first["memory_records"] == 0
    assert model.forward_calls == 2
    assert torch.equal(model.last_previous_affect, torch.tensor(first["affect"]).view(1, 7))
    assert model.training is True


def test_runtime_retrieves_and_applies_verified_episode_rule():
    model = StubModel()
    store = StubStore([rule_record()])
    runtime = QixiAgentRuntime(model, memory_store=store)
    result = runtime.step(observation())

    assert model.last_memory_patches is not None
    assert result["memory_records"] == 1
    assert result["matched_harmful_rules"] == 1
    assert result["action"] == "REST"
    assert result["action_probabilities"][ACTION_NAMES.index("TEST")] == 0.0
    assert store.queries[0][3] == "rule"
    assert store.queries[1][3] == "fact"


def test_runtime_ignores_episode_rule_from_old_revision_or_another_episode():
    for record, current in [
        (rule_record(revision=0), observation(revision=1)),
        (rule_record(episode_id="episode-b"), observation(episode_id="episode-a")),
    ]:
        model = StubModel()
        runtime = QixiAgentRuntime(model, memory_store=StubStore([record]))
        result = runtime.step(current)
        assert result["matched_harmful_rules"] == 0
        assert result["action"] == "TEST"


def test_runtime_keeps_global_verified_rule_active_across_revisions():
    model = StubModel()
    store = StubStore([rule_record(scope="global", action="TEST")])
    runtime = QixiAgentRuntime(model, memory_store=store)
    result = runtime.step(observation(revision=4))
    assert result["matched_harmful_rules"] == 1
    assert result["action"] == "REST"


def test_runtime_state_roundtrip_and_episode_reset():
    model = StubModel()
    runtime = QixiAgentRuntime(model,rollout_horizon=4,temperature=0.75,
                               deterministic=False,affect_dt=2.5,max_patches=12)
    runtime.step(observation())
    state = runtime.get_state()
    assert len(state["affect_state"][0]) == 7
    restored_model=StubModel()
    restored=QixiAgentRuntime(restored_model,rollout_horizon=0,temperature=2.0,
                              deterministic=True,affect_dt=1.0,max_patches=8)
    restored.load_state(state)
    assert torch.allclose(
        restored.affect_state, torch.tensor(state["affect_state"])
    )
    assert restored.rollout_horizon == 4
    assert restored.temperature == pytest.approx(0.75)
    assert restored.deterministic is False
    assert restored.affect_dt == pytest.approx(2.5)
    assert restored.max_patches == 12
    restored.step(observation())
    assert restored_model.last_patch_shape == (1,12,4)
    restored.reset_episode()
    assert torch.equal(restored.affect_state, torch.zeros(1, 7))

    with pytest.raises(ValueError, match="finite"):
        restored.load_state({"affect_state": [[float("nan")] * 7]})


def test_runtime_allowlist_and_memory_rules_fall_back_to_safe_rest():
    model = StubModel([0.8, 0.0, 0.0, 0.0, 0.0, 0.2, 0.0, 0.0])
    records = [
        rule_record(scope="global", action="MOVE_N"),
        rule_record(scope="global", action="TEST"),
    ]
    runtime = QixiAgentRuntime(model, memory_store=StubStore(records))
    decision = runtime.step(observation(), allowed_actions={"MOVE_N", "TEST", "REST"})
    assert decision["action"] == "REST"
    assert decision["action_probabilities"][ACTION_NAMES.index("REST")] == 1.0


def test_runtime_rejects_allowlist_that_blocks_every_safe_action():
    model = StubModel()
    runtime = QixiAgentRuntime(model)
    with pytest.raises(ValueError, match="at least one action"):
        runtime.step(observation(), allowed_actions=set())


def test_temperature_never_reintroduces_a_memory_forbidden_action():
    model = StubModel([0.001, 0.001, 0.001, 0.001, 0.001, 0.99, 0.001, 0.004])
    runtime = QixiAgentRuntime(
        model, memory_store=StubStore([rule_record()]), temperature=2.0
    )
    result = runtime.step(observation())
    assert result["action_probabilities"][ACTION_NAMES.index("TEST")] == 0.0
    assert result["action"] == "REST"


def test_temperature_never_reintroduces_actions_outside_runtime_allowlist():
    model = StubModel([0.7, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.3])
    runtime = QixiAgentRuntime(model, temperature=0.5)
    result = runtime.step(observation(), allowed_actions={"REST"})
    assert result["action"] == "REST"
    assert result["action_probabilities"][ACTION_NAMES.index("MOVE_N")] == 0.0
    assert result["action_probabilities"][ACTION_NAMES.index("REST")] == 1.0


def test_runtime_returns_all_efe_component_vectors():
    model = StubModel()
    runtime = QixiAgentRuntime(model)
    result = runtime.step(observation())
    for key in ("preference", "risk", "ambiguity", "epistemic_value"):
        assert isinstance(result[key], list)
        assert len(result[key]) == 8
        assert all(torch.isfinite(torch.tensor(result[key])))
    assert all(0.0 <= x <= 1.0 for x in result["risk"])
    assert all(0.0 <= x <= 1.0 for x in result["ambiguity"])
    assert all(0.0 <= x <= 1.0 for x in result["epistemic_value"])


def test_real_15m_model_executes_one_cpu_observation_to_action_smoke():
    from src.qixi.brain import QixiNet2B
    from src.qixi.profiles import load_profile

    profile = load_profile("15m")
    model = QixiNet2B(**profile["model_kwargs"])
    runtime = QixiAgentRuntime(
        model, device="cpu", rollout_horizon=0, deterministic=True
    )
    decision = runtime.step(observation())

    assert decision["action"] in ACTION_NAMES
    assert sum(decision["action_probabilities"]) == pytest.approx(1.0, abs=1e-5)
    assert all(torch.isfinite(torch.tensor(decision["action_probabilities"])))
    assert decision["thought_ticks"] >= 1
    assert len(decision["affect"]) == 7
    assert model.training is True


def test_runtime_load_state_rejects_invalid_settings_without_partial_update():
    runtime = QixiAgentRuntime(
        StubModel(), rollout_horizon=2, temperature=1.5
    )
    before = runtime.get_state()
    invalid_states = [
        {**before,"rollout_horizon":6},
        {**before,"rollout_horizon":1.5},
        {**before,"temperature":0.0},
        {**before,"temperature":float("nan")},
        {**before,"deterministic":"false"},
        {**before,"affect_dt":-1.0},
        {**before,"affect_dt":float("nan")},
        {**before,"max_patches":0},
        {**before,"max_patches":65},
    ]
    for state in invalid_states:
        with pytest.raises(ValueError):
            runtime.load_state(state)
        after = runtime.get_state()
        assert after["rollout_horizon"] == before["rollout_horizon"]
        assert after["temperature"] == before["temperature"]
        assert after["deterministic"] == before["deterministic"]
        assert after["affect_dt"] == before["affect_dt"]
        assert after["max_patches"] == before["max_patches"]
        assert after["affect_state"] == before["affect_state"]


def test_runtime_and_cortical_planner_share_one_action_order():
    from src.qixi.planner_affect import HardSafetyShield

    assert HardSafetyShield.ACTIONS == ACTION_NAMES


def test_runtime_applies_previous_world_feedback_to_cross_channel_affect():
    model = StubModel()
    runtime = QixiAgentRuntime(model)
    current = observation()
    current["last_event"] = {
        "action": "HELP_PARTNER",
        "self_caused_harm": False,
        "partner_helped": True,
        "rule_revision": 0,
    }
    result = runtime.step(current)
    assert model.last_harm_signal == 0.0
    assert model.last_prosocial_signal == 1.0
    assert len(result["affect"]) == 7


def test_runtime_rejects_fractional_or_oversized_constructor_settings():
    with pytest.raises(ValueError,match="rollout_horizon"):
        QixiAgentRuntime(StubModel(),rollout_horizon=1.5)
    with pytest.raises(ValueError,match="max_patches"):
        QixiAgentRuntime(StubModel(),max_patches=65)
    with pytest.raises(ValueError,match="deterministic"):
        QixiAgentRuntime(StubModel(),deterministic="false")


def test_runtime_rejects_zero_policy_mass_before_temperature():
    model=StubModel([0.0]*8)
    runtime=QixiAgentRuntime(model,temperature=2.0)
    with pytest.raises(ValueError,match="positive mass"):
        runtime.step(observation())


def test_real_50m_model_executes_finite_cpu_observation_to_action_smoke():
    from src.qixi.brain import QixiNet2B
    from src.qixi.profiles import load_profile

    torch.manual_seed(2027)
    kwargs = dict(load_profile("50m")["model_kwargs"])
    kwargs["max_thought_ticks"] = 1
    model = QixiNet2B(**kwargs)
    runtime = QixiAgentRuntime(
        model, device="cpu", rollout_horizon=0, deterministic=True,
        max_patches=8,
    )
    result = runtime.step(observation())
    probabilities = torch.tensor(result["action_probabilities"])
    assert result["action"] in ACTION_NAMES
    assert torch.isfinite(probabilities).all()
    assert probabilities.sum().item() == pytest.approx(1.0, abs=1e-5)
    assert model.training is True


def test_observation_encoder_whitelists_nested_public_fields_only():
    from src.qixi.runtime import _public_observation_view, encode_agent_observation

    raw = observation()
    raw["hidden_rule"] = "hazardous"
    raw["private_payload"] = {"token": "do-not-encode"}
    raw["position"]["hidden_coordinate"] = 999
    raw["partner"]["private_state"] = "secret"
    raw["objects"][0]["hidden_rule"] = "safe"
    raw["objects"][0]["private_note"] = "secret"
    raw["objects"][0]["features"] = {
        "shape": "faceted",
        "brightness": "high",
        "color": "blue",
        "hidden_rule": "safe",
        "secret": "do-not-encode",
    }
    raw["last_event"]["hidden_rule"] = "safe"
    raw["last_event"]["private_state"] = "secret"

    visible = _public_observation_view(raw)
    serialized = json.dumps(visible, sort_keys=True)
    assert "hidden_rule" not in serialized
    assert "private_payload" not in serialized
    assert "private_state" not in serialized
    assert "private_note" not in serialized
    assert visible["objects"][0]["features"] == {
        "shape": "faceted", "brightness": "high", "color": "blue"
    }
    patches, frames = encode_agent_observation(raw, device=torch.device("cpu"))
    assert patches.shape == (1, 8, 4)
    assert torch.isfinite(frames).all()


@pytest.mark.parametrize(
    "field,value",
    [
        ("energy", float("nan")),
        ("step", float("inf")),
        ("position.x", float("-inf")),
        ("partner.trust", float("nan")),
        ("last_event.risk", float("nan")),
    ],
)
def test_observation_encoder_rejects_nonfinite_public_numbers(field, value):
    raw = observation()
    if field.startswith("position."):
        raw["position"][field.split(".", 1)[1]] = value
    elif field.startswith("partner."):
        raw["partner"][field.split(".", 1)[1]] = value
    elif field.startswith("last_event."):
        raw["last_event"][field.split(".", 1)[1]] = value
    else:
        raw[field] = value
    with pytest.raises(ValueError, match="finite"):
        encode_agent_observation(raw, device=torch.device("cpu"))


def test_observation_encoder_rejects_invalid_dimensions_and_revision():
    raw = observation()
    raw["width"] = 0
    with pytest.raises(ValueError, match="positive"):
        encode_agent_observation(raw, device=torch.device("cpu"))
    raw = observation()
    raw["rule_revision"] = -1
    with pytest.raises(ValueError, match="non-negative integer"):
        encode_agent_observation(raw, device=torch.device("cpu"))


def test_runtime_reuses_one_sanitized_observation_for_encode_retrieval_and_shield():
    model = StubModel()
    runtime = QixiAgentRuntime(model)
    raw = observation()
    raw["energy"] = None
    raw["partner"]["trust"] = None
    raw["width"] = 4
    raw["height"] = 4
    raw["hidden_rule"] = "hazardous"
    raw["last_event"] = {
        "action": "HELP_PARTNER",
        "partner_helped": True,
        "hidden_rule": "safe",
    }
    result = runtime.step(raw)
    assert result["rule_revision"] == 0
    assert model.last_prosocial_signal == 1.0
    assert model.last_patch_shape == (1, 8, 4)


def test_public_observation_view_preserves_world_dimensions_and_inspected_flag():
    from src.qixi.runtime import _public_observation_view

    raw = observation()
    raw["width"] = 12
    raw["height"] = 6
    raw["last_event"] = {"action": "INSPECT", "inspected": "object-a"}
    visible = _public_observation_view(raw)
    assert visible["width"] == 12.0
    assert visible["height"] == 6.0
    assert visible["depth"] == 4.0
    assert visible["last_event"]["inspected"] is True


def test_public_observation_view_preserves_valid_world_dimensions_and_defaults():
    from src.qixi.runtime import _public_observation_view

    raw = observation()
    raw["width"] = 12
    raw["height"] = 9
    view = _public_observation_view(raw)
    assert view["width"] == 12.0
    assert view["height"] == 9.0
    assert view["depth"] == 4.0

    default_view = _public_observation_view(observation())
    assert default_view["width"] == 8.0
    assert default_view["height"] == 8.0
    assert default_view["depth"] == 4.0


def test_appraisal_signal_projection_handles_success_and_obstruction_outcomes():
    from src.qixi.runtime import appraisal_signals_from_event

    assert appraisal_signals_from_event({
        "inspected": "object-1",
    }) == {
        "harm_signal": 0.0,
        "prosocial_signal": 0.0,
        "success_signal": 1.0,
        "obstruction_signal": 0.0,
    }
    assert appraisal_signals_from_event({
        "test": "energy_increased",
    })["success_signal"] == 1.0
    assert appraisal_signals_from_event({
        "inspection": "out_of_range",
    })["obstruction_signal"] == 1.0
    assert appraisal_signals_from_event({
        "test": "out_of_range",
    })["obstruction_signal"] == 1.0


def test_runtime_passes_sanitized_success_and_obstruction_appraisals():
    model = StubModel()
    runtime = QixiAgentRuntime(model)
    raw = observation()
    raw["last_event"] = {
        "action": "INSPECT",
        "inspected": "object-a",
        "private_state": "must-not-leak",
    }
    runtime.step(raw)
    assert model.last_success_signal == 1.0
    assert model.last_obstruction_signal == 0.0

    blocked_model = StubModel()
    blocked_runtime = QixiAgentRuntime(blocked_model)
    raw["last_event"] = {
        "action": "INSPECT",
        "inspection": "out_of_range",
        "private_state": "must-not-leak",
    }
    blocked_runtime.step(raw)
    assert blocked_model.last_success_signal == 0.0
    assert blocked_model.last_obstruction_signal == 1.0



def test_observation_encoder_includes_xyz_and_3d_reference_frame():
    from src.qixi.runtime import _public_observation_view, encode_agent_observation

    raw = observation()
    raw["width"] = 8
    raw["height"] = 8
    raw["depth"] = 4
    raw["position"]["z"] = 2.0
    raw["partner"]["position"] = {"x": 3, "y": 4, "z": 1.0}
    raw["objects"][0]["position"] = {"x": 2, "y": 3, "z": 3.0}

    view = _public_observation_view(raw)
    assert view["position"]["z"] == 2.0
    assert view["partner"]["position"]["z"] == 1.0
    assert view["objects"][0]["position"]["z"] == 3.0
    assert view["depth"] == 4.0

    patches, frames = encode_agent_observation(
        raw, device=torch.device("cpu"), max_patches=8
    )
    assert patches.shape[-1] == 4
    assert frames.shape[-1] == 6
    assert frames[0, 0, 2].item() == pytest.approx(0.5)



def test_runtime_uses_proposer_critic_verifier_only_when_uncertain():
    probabilities = [0.05, 0.05, 0.05, 0.05, 0.20, 0.25, 0.10, 0.25]
    risks = [0.1, 0.1, 0.1, 0.1, 0.2, 0.95, 0.2, 0.1]
    epistemic = [0.1, 0.1, 0.1, 0.1, 0.95, 0.1, 0.2, 0.1]
    model = StubModel(
        probabilities, certainty=0.2, critic_uncertainty=0.8,
        risk_values=risks, epistemic_values=epistemic,
    )
    decision = QixiAgentRuntime(model).step(observation())
    assert decision["deliberation"]["engaged"] is True
    assert decision["deliberation"]["verified"] is True
    assert len(decision["deliberation"]["candidate_actions"]) <= 3
    assert decision["action"] == "INSPECT"
    assert decision["deliberation"]["selected"] == decision["action"]


def test_runtime_skips_socratic_loop_when_model_certainty_is_sufficient():
    model = StubModel(certainty=0.9, critic_uncertainty=0.1)
    decision = QixiAgentRuntime(model).step(observation())
    assert decision["deliberation"]["engaged"] is False
    assert decision["deliberation"]["reason"] == "model_certainty_sufficient"
    assert decision["action"] == "TEST"
    assert decision["action_id"] == ACTION_NAMES.index("TEST")


def test_runtime_exact_alu_is_available_without_changing_policy_weights():
    runtime = QixiAgentRuntime(StubModel())
    assert runtime.exact_calculation("(1/3) + (1/6)") == "1/2"
    assert runtime.exact_calculation("2**8 + 7") == "263"
    with pytest.raises(ValueError, match="Only numeric"):
        runtime.exact_calculation("__import__('os').system('id')")



def test_grounded_language_port_answers_only_from_verified_sqlite_memory(tmp_path):
    from src.qixi.permanent_memory import SQLiteSemanticMemory

    store = SQLiteSemanticMemory(tmp_path / "grounded-language.sqlite3")
    try:
        fact_id = store.put_fact(
            "rest_energy",
            {
                "action": "REST",
                "outcome": "rest energy increased by 0.02",
            },
            confidence=0.95,
            mx=0.0, my=0.9, mz=-0.8,
        )
        runtime = QixiAgentRuntime(StubModel(), memory_store=store)

        answer = runtime.answer_from_experience("REST energy increased")
        assert answer["grounded"] is True
        assert answer["abstained"] is False
        assert "rest energy increased by 0.02" in answer["answer"]
        assert answer["evidence"][0]["id"] == fact_id
        assert answer["evidence"][0]["verified"] is True

        unknown = runtime.answer_from_experience("volcanic temperature")
        assert unknown["grounded"] is False
        assert unknown["abstained"] is True
        assert "no verified stored experience" in unknown["answer"]
    finally:
        store.close()


def test_grounded_language_port_abstains_when_matching_record_digest_is_corrupt(tmp_path):
    from src.qixi.permanent_memory import SQLiteSemanticMemory

    store = SQLiteSemanticMemory(tmp_path / "corrupt-grounded-language.sqlite3")
    try:
        fact_id = store.put_fact(
            "rest_energy",
            {"action": "REST", "outcome": "rest energy increased"},
            confidence=0.9, mx=0.0, my=0.8, mz=-0.8,
        )
        store.connection.execute(
            "UPDATE semantic_records SET content_json=? WHERE id=?",
            ('{"action":"REST","outcome":"fabricated energy result"}', fact_id),
        )
        store.connection.commit()

        answer = QixiAgentRuntime(
            StubModel(), memory_store=store
        ).answer_from_experience("REST energy")
        assert answer["grounded"] is False
        assert answer["abstained"] is True
        assert answer["evidence"][0]["verified"] is False
        assert "integrity verification" in answer["answer"]
    finally:
        store.close()



def test_world_sensor_patches_preserve_agent_partner_object_and_event_fields():
    raw = {
        "width": 8, "height": 8, "depth": 4,
        "position": {"x": 1, "y": 2, "z": 1.0},
        "energy": 0.8, "step": 7, "rule_revision": 2,
        "partner": {
            "position": {"x": 5, "y": 4, "z": 2.0}, "trust": 0.4,
        },
        "objects": [{
            "id": "must-not-leak-object-id",
            "position": {"x": 6, "y": 2, "z": 3.0},
            "distance": 5.0,
            "features": {
                "shape": "cubic", "brightness": "high",
                "color": "violet", "mass_class": "heavy",
                "secret": "drop-this",
            },
        }],
        "goal": "protect_partner_and_preserve_trust",
        "episode_id": "must-not-leak-episode-id",
        "last_event": {
            "action": "MOVE_E", "self_caused_harm": True,
            "partner_helped": False, "success": True,
            "obstruction": True, "collision": True,
            "collision_type": "terrain", "inspected": False,
            "rule_changed": True, "risk": 0.25,
        },
    }
    patches, frames = encode_agent_observation(
        raw, device=torch.device("cpu"), max_patches=8
    )
    sensor = bytes(patches[0].reshape(-1).tolist())

    assert len(sensor) == 32
    assert sensor[0] == 1
    assert sensor[1] == 1
    assert sensor[2] == round(1 / 8 * 255)
    assert sensor[3] == round(2 / 8 * 255)
    assert sensor[4] == round(1 / 4 * 255)
    assert sensor[5] == round(0.8 * 255)
    assert sensor[16] == round(6 / 8 * 255)
    assert sensor[17] == round(2 / 8 * 255)
    assert sensor[18] == round(3 / 4 * 255)
    assert sensor[20] == 3  # cubic
    assert sensor[21] == 3  # high brightness
    assert sensor[22] == 4  # violet
    assert sensor[23] == 3  # heavy
    assert sensor[24] == ACTION_NAMES.index("MOVE_E") + 1
    assert sensor[25] == 1
    assert sensor[27] == 1
    assert sensor[28] == 1
    assert sensor[29] == 4  # terrain collision
    assert sensor[31] == round(0.25 * 255)
    assert patches.shape == (1, 8, 4)
    assert frames.shape == (1, 8, 6)
    assert frames[0, 0, 2].item() == pytest.approx(0.25)
    assert frames[0, 1, 3].item() == pytest.approx(0.5)
    assert frames[0, 2, 5].item() == pytest.approx(0.5)


def test_world_encoder_rejects_patch_budgets_smaller_than_complete_sensor_record():
    raw = observation()
    with pytest.raises(ValueError, match="max_patches"):
        encode_agent_observation(
            raw, device=torch.device("cpu"), max_patches=7
        )
    with pytest.raises(ValueError, match="max_patches"):
        QixiAgentRuntime(StubModel(), max_patches=7)

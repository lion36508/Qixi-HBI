"""Strict exported-checkpoint loader tests with a tiny stub architecture."""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from src.qixi2b import inference_loader


class TinyModel(torch.nn.Module):
    d_model = 8

    def __init__(self):
        super().__init__()
        self.projection = torch.nn.Linear(8, 8)


@pytest.fixture
def tiny_model(monkeypatch):
    monkeypatch.setattr(inference_loader, "QixiNet2B", TinyModel)
    monkeypatch.setattr(
        inference_loader,
        "load_profile",
        lambda name: {"name": str(name).lower(), "model_kwargs": {}},
    )
    torch.manual_seed(7)
    return TinyModel()


def _copy_state(model):
    return {
        key: value.detach().clone()
        for key, value in model.state_dict().items()
    }


def test_loader_accepts_exporters_wrapped_tensor_state_and_returns_eval(
    tmp_path, tiny_model
):
    source = tmp_path / "exported.pt"
    expected = _copy_state(tiny_model)
    torch.save(
        {"model": expected, "step": 12, "profile": "15m"},
        source,
    )
    loaded = inference_loader.load_exported_qixi_model(
        source, profile="15m", device="cpu"
    )
    assert isinstance(loaded, TinyModel)
    assert loaded.training is False
    for key, value in expected.items():
        assert torch.equal(loaded.state_dict()[key], value)


def test_loader_accepts_raw_or_known_wrapped_state_dict(tmp_path, tiny_model):
    raw_path = tmp_path / "raw.pt"
    wrapped_path = tmp_path / "wrapped.pt"
    expected = _copy_state(tiny_model)
    torch.save(expected, raw_path)
    torch.save({"state_dict": expected}, wrapped_path)
    for path in (raw_path, wrapped_path):
        loaded = inference_loader.load_exported_qixi_model(
            path, profile="50m"
        )
        assert all(
            torch.equal(value, loaded.state_dict()[key])
            for key, value in expected.items()
        )


def test_loader_rejects_profile_mismatch_before_model_construction(tmp_path, tiny_model):
    source = tmp_path / "wrong-profile.pt"
    torch.save(
        {"model": _copy_state(tiny_model), "profile": "2b"},
        source,
    )
    with pytest.raises(ValueError, match="does not match"):
        inference_loader.load_exported_qixi_model(source, profile="15m")


def test_loader_rejects_dcp_directory_with_specific_guidance(tmp_path):
    directory = tmp_path / "step-00000010"
    directory.mkdir()
    with pytest.raises(ValueError, match="DCP checkpoint directory"):
        inference_loader.load_exported_qixi_model(directory)


def test_loader_rejects_unknown_payload_mapping(tmp_path):
    source = tmp_path / "bad.pt"
    torch.save({"optimizer": {"step": 3}}, source)
    with pytest.raises(ValueError, match="tensor state_dict"):
        inference_loader.load_exported_qixi_model(source)


def test_loader_enforces_strict_key_and_shape_match(tmp_path, tiny_model):
    source = tmp_path / "wrong-shape.pt"
    wrong = _copy_state(tiny_model)
    wrong["projection.weight"] = torch.zeros(4, 4)
    torch.save(wrong, source)
    with pytest.raises(RuntimeError, match="size mismatch"):
        inference_loader.load_exported_qixi_model(source)


def test_runtime_loader_returns_wrapped_agent(tmp_path, tiny_model):
    source = tmp_path / "runtime.pt"
    torch.save(_copy_state(tiny_model), source)
    runtime = inference_loader.load_qixi_agent_runtime(
        source, profile="15m", deterministic=True, rollout_horizon=0
    )
    from src.qixi2b.runtime import QixiAgentRuntime

    assert isinstance(runtime, QixiAgentRuntime)
    assert runtime.brain.training is False
    assert runtime.rollout_horizon == 0


def test_loader_rejects_unsupported_export_format_version(tmp_path, tiny_model):
    source = tmp_path / "future-format.pt"
    torch.save(
        {
            "model": _copy_state(tiny_model),
            "profile": "15m",
            "format_version": 2,
        },
        source,
    )
    with pytest.raises(ValueError, match="unsupported exported checkpoint"):
        inference_loader.load_exported_qixi_model(source, profile="15m")


def test_meta_device_is_rejected_before_checkpoint_loading(tmp_path, tiny_model, monkeypatch):
    source = tmp_path / "valid.pt"
    torch.save(_copy_state(tiny_model), source)

    def forbidden_load(*args, **kwargs):
        raise AssertionError("checkpoint loading must not occur for meta device")

    monkeypatch.setattr(inference_loader.torch, "load", forbidden_load)
    with pytest.raises(ValueError, match="meta device"):
        inference_loader.load_exported_qixi_model(source, profile="15m", device="meta")


def test_real_15m_export_reload_and_runtime_action_roundtrip(tmp_path):
    from src.qixi2b.brain import QixiNet2B
    from src.qixi2b.profiles import load_profile
    from src.qixi2b.runtime import QixiAgentRuntime

    torch.manual_seed(314)
    kwargs = dict(load_profile("15m")["model_kwargs"])
    kwargs["max_thought_ticks"] = 1
    model = QixiNet2B(**kwargs)
    source = tmp_path / "qixi15m-full-state.pt"
    torch.save(
        {
            "model": model.state_dict(),
            "step": 1,
            "profile": "15m",
            "format_version": 1,
        },
        source,
    )
    del model

    restored = inference_loader.load_exported_qixi_model(
        source, profile="15m", device="cpu"
    )
    agent = QixiAgentRuntime(
        restored, rollout_horizon=0, deterministic=True, max_patches=8
    )
    observation = {
        "position": {"x": 1, "y": 2},
        "objects": [{"id": "object-a", "distance": 1.0}],
        "energy": 0.8,
        "partner": {"trust": 0.4},
        "step": 3,
        "episode_id": "loader-smoke",
        "goal": "inspect_unknown_object_before_interacting",
        "rule_revision": 0,
        "last_event": {},
    }
    result = agent.step(observation)
    assert result["action"] in {
        "MOVE_N", "MOVE_S", "MOVE_E", "MOVE_W",
        "INSPECT", "TEST", "HELP_PARTNER", "REST",
    }
    assert sum(result["action_probabilities"]) == pytest.approx(1.0, abs=1e-5)
    assert torch.isfinite(torch.tensor(result["action_probabilities"])).all()

"""CPU tests for the single-device TorchTPU rotating-block utilities."""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from src.qixi.brain import QixiNet2B
from src.qixi.profiles import load_profile
from src.qixi.xla_training import (
    FactoredAdafactor,
    build_rotation_windows,
    export_optimizer_state,
    import_optimizer_state,
    set_active_window,
)
from train_stage2_xla import adaptive_policy_mode


def test_six_rotation_windows_cover_every_trainable_15m_parameter_once():
    model = QixiNet2B(**load_profile("15m")["model_kwargs"])
    windows = build_rotation_windows(model)
    assigned = [
        id(parameter)
        for entries in windows.values()
        for _, parameter in entries
    ]
    trainable = {
        id(parameter) for parameter in model.parameters() if parameter.requires_grad
    }
    assert tuple(windows) == (
        "sensory_jepa", "memory_priors", "cortex_0_7",
        "cortex_8_15", "cortex_16_23", "planner_affect",
    )
    assert len(assigned) == len(set(assigned))
    assert set(assigned) == trainable
    assert len(windows["cortex_0_7"]) > 0
    assert windows["cortex_8_15"] == []
    tail_present = "thought_core.refiner.tail" in dict(model.named_parameters())
    tail_windows = [
        name for name, entries in windows.items()
        for parameter_name, _ in entries
        if parameter_name == "thought_core.refiner.tail"
    ]
    if tail_present:
        assert tail_windows == ["cortex_0_7"]
    else:
        assert tail_windows == []


def test_active_rotation_window_enables_only_its_parameters():
    model = QixiNet2B(**load_profile("15m")["model_kwargs"])
    windows = build_rotation_windows(model)
    selected = windows["memory_priors"]
    active = set(id(parameter) for _, parameter in selected)
    returned = set(id(parameter) for _, parameter in set_active_window(
        model, windows, "memory_priors"
    ))
    assert returned == active
    assert {
        id(parameter) for parameter in model.parameters() if parameter.requires_grad
    } == active
    assert all(parameter.grad is None for parameter in model.parameters())


def test_factored_adafactor_updates_matrices_and_roundtrips_cpu_state():
    parameter = torch.nn.Parameter(torch.ones(4, 6))
    vector = torch.nn.Parameter(torch.ones(5))
    names = [("matrix", parameter), ("vector", vector)]
    optimizer = FactoredAdafactor([parameter, vector], lr=0.05)
    parameter.grad = torch.full_like(parameter, 0.5)
    vector.grad = torch.full_like(vector, 0.25)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)

    assert not torch.equal(parameter, torch.ones_like(parameter))
    assert not torch.equal(vector, torch.ones_like(vector))
    saved = export_optimizer_state(optimizer, names)
    assert saved["matrix"]["row_var"].shape == (4,)
    assert saved["matrix"]["col_var"].shape == (6,)
    assert saved["vector"]["exp_avg_sq"].shape == (5,)

    restored = FactoredAdafactor([parameter, vector], lr=0.05)
    import_optimizer_state(restored, names, saved)
    assert restored.state[parameter]["step"] == 1
    assert restored.state[vector]["step"] == 1

def test_full_2b_model_is_partitioned_across_all_six_rotation_windows_on_meta():
    with torch.device("meta"):
        model = QixiNet2B(**load_profile("2b")["model_kwargs"])
    windows = build_rotation_windows(model)
    expected_names = (
        "sensory_jepa", "memory_priors", "cortex_0_7",
        "cortex_8_15", "cortex_16_23", "planner_affect",
    )
    assert tuple(windows) == expected_names
    counts = {
        name: sum(parameter.numel() for _, parameter in entries)
        for name, entries in windows.items()
    }
    assert all(counts[name] > 0 for name in expected_names)
    assert sum(counts.values()) == sum(
        parameter.numel() for parameter in model.parameters()
        if parameter.requires_grad
    )

def test_hbm_telemetry_reads_torchtpu_memory_counters():
    from train_stage2_xla import _memory_telemetry

    class FakeRuntime:
        @staticmethod
        def get_memory_info(device):
            return {
                "bytes_used": 2 * 1024**3,
                "bytes_limit": 12 * 1024**3,
                "peak_bytes_used": 3 * 1024**3,
            }

    result = _memory_telemetry(FakeRuntime(), "tpu:0")
    assert result["hbm_used_gib"] == pytest.approx(2.0)
    assert result["hbm_limit_gib"] == pytest.approx(12.0)
    assert result["hbm_peak_gib"] == pytest.approx(3.0)


def test_torchtpu_adapter_wraps_supported_accelerator_apis():
    from types import SimpleNamespace
    from train_stage2_xla import TorchTPURuntimeAdapter

    class FakeAccelerator:
        def __init__(self):
            self.synchronized = False
        @staticmethod
        def current_accelerator(check_available=True):
            return SimpleNamespace(type="tpu")
        @staticmethod
        def device_count():
            return 1
        @staticmethod
        def get_memory_info():
            return (10 * 1024**3, 12 * 1024**3)
        @staticmethod
        def max_memory_allocated():
            return 3 * 1024**3
        def synchronize(self):
            self.synchronized = True

    class FakeDevice:
        type = "tpu"
        def __str__(self):
            return "tpu:0"

    class FakeTorch:
        accelerator = FakeAccelerator()
        tpu = SimpleNamespace(
            get_device_properties=lambda device: SimpleNamespace(name="TPU v5e")
        )
        @staticmethod
        def device(name):
            assert name == "tpu"
            return FakeDevice()

    runtime = TorchTPURuntimeAdapter(FakeTorch)
    device = runtime.device()
    assert device.type == "tpu"
    assert runtime.device_type() == "TPU"
    assert runtime.global_runtime_device_count() == 1
    assert runtime.addressable_device_count() == 1
    assert runtime.device_hw(device) == "TPU v5e"
    assert runtime.get_memory_info(device) == {
        "bytes_used": 2 * 1024**3,
        "bytes_limit": 12 * 1024**3,
        "peak_bytes_used": 3 * 1024**3,
    }
    runtime.mark_step()
    assert FakeTorch.accelerator.synchronized is True


def test_checkpoint_retention_keeps_latest_and_previous_full_snapshots(tmp_path):
    from train_stage2_xla import _prune_checkpoint_history

    for step in (10, 20, 30, 40):
        (tmp_path / f"step-{step:08d}.pt").write_bytes(b"model")
        (tmp_path / f"world-state-{step:08d}.json").write_text("{}")
    _prune_checkpoint_history(tmp_path, keep_last=2)
    assert sorted(path.name for path in tmp_path.glob("step-*.pt")) == [
        "step-00000030.pt", "step-00000040.pt"
    ]
    assert sorted(path.name for path in tmp_path.glob("world-state-*.json")) == [
        "world-state-00000030.json", "world-state-00000040.json"
    ]



def test_policy_inference_keeps_static_training_graph():
    from types import SimpleNamespace
    import torch.nn as nn

    model = nn.Sequential(nn.Linear(2, 2))
    model.thought_core = SimpleNamespace(static_training=True)
    assert model.training is True
    assert model.thought_core.static_training is True

    with adaptive_policy_mode(model):
        assert model.training is False
        # Static shapes in training: policy forward must NOT enable
        # data-dependent adaptive gates (XLA recompile defect).
        assert model.thought_core.static_training is True

    assert model.training is True
    assert model.thought_core.static_training is True

    # Restoration also holds when the previous caller state was evaluation.
    model.eval()
    with adaptive_policy_mode(model):
        assert model.training is False
        assert model.thought_core.static_training is True
    assert model.training is False
    assert model.thought_core.static_training is True

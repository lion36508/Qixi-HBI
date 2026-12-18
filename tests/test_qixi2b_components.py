"""Small functional tests for QIXI-2B components without allocating the 2B model."""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from src.qixi.world import SpatialLifeWorld
from src.qixi.perception_io import BytePatchPerception
from src.qixi.ops_3d_lowbit import BudgetedMLP, lif_spike, ternary_ste
from src.qixi.planner_affect import HardSafetyShield
from src.qixi.thought_core import CorticalVoxelStage, _shortcut_pairs
from src.qixi.train_utils import move_runtime_buffers
from src.qixi.world_jepa import WorldJEPA
from train_stage2 import encode_observation


def test_ternary_ste_preserves_scale_and_identity_gradient():
    weight = torch.tensor([[-2.0, -0.1, 0.0, 0.2, 3.0]], requires_grad=True)
    result = ternary_ste(weight)
    scale = weight.detach().abs().mean()
    expected = torch.tensor([[-scale.item(), 0.0, 0.0, 0.0, scale.item()]])
    assert torch.allclose(result.detach(), expected)
    allowed_levels = torch.tensor([-scale.item(), 0.0, scale.item()])
    assert all(
        torch.isclose(value, allowed_levels, atol=1e-7, rtol=1e-6).any()
        for value in result.detach().flatten()
    )
    result.sum().backward()
    assert torch.equal(weight.grad, torch.ones_like(weight))


def test_scaled_ternary_budgeted_mlp_stays_finite_on_random_inputs():
    module = BudgetedMLP(d_model=32, target_params=10_003, depth=4)
    inputs = torch.randn(2, 3, 32)
    output = module(inputs)
    assert torch.isfinite(output).all()
    assert output.abs().max() < 100.0


def test_surrogate_spike_forward_and_gradient():
    voltage = torch.tensor([-0.5, 0.0, 0.5], requires_grad=True)
    spikes = lif_spike(voltage)
    assert spikes.tolist() == [0.0, 1.0, 1.0]
    spikes.sum().backward()
    assert torch.all(voltage.grad > 0)


def test_budgeted_mlp_honest_count_under_budget():
    module = BudgetedMLP(d_model=32, target_params=10_003, depth=4)
    # No padding tail: real count is floored stage arithmetic, under budget.
    assert module.parameter_count() == 9_984
    assert not hasattr(module, "tail")
    x = torch.randn(2, 3, 32)
    assert module(x).shape == x.shape


def test_white_matter_shortcuts_are_unique_and_balanced_count():
    source, destination = _shortcut_pairs((8, 8, 8), 0.05)
    assert len(source) == 666
    assert len(set(zip(source, destination))) == 666
    assert all(a != b for a, b in zip(source, destination))


def test_cortical_voxel_stage_forward_shape():
    module = CorticalVoxelStage()
    x = torch.randn(1, 2, 2048)
    result = module(x)
    assert result.shape == x.shape
    assert module.white_matter_count == 666


def test_stage2_world_observation_shapes_align():
    world = SpatialLifeWorld()
    patches, frames = encode_observation(world.observe(), torch.device("cpu"))
    assert patches.ndim == 3 and patches.shape[-1] == 4
    assert frames.shape == (*patches.shape[:2], 6)


def test_safety_shield_is_non_bypassable_allowlist():
    shield = HardSafetyShield()
    scores = torch.randn(1, 8)
    safe = shield.mask_scores(scores)
    assert safe.shape == scores.shape
    assert torch.isfinite(safe).all()
    blocked = shield.mask_scores(scores, allowed={"DELETE", "TRANSFER_MONEY"})
    # No real action is allowed: everything except the REST fallback is
    # masked (all -inf would make softmax NaN).
    assert torch.isneginf(blocked[0, :7]).all()
    assert torch.isfinite(blocked[0, 7])


def test_runtime_buffers_move_without_touching_parameter_storage():
    class BufferOnly(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("indices", torch.tensor([0, 1, 2]))
            self.weight = torch.nn.Parameter(torch.ones(2, 2))

    module = BufferOnly()
    parameter_before = module.weight
    move_runtime_buffers(module, torch.device("cpu"))
    assert module.indices.device.type == "cpu"
    assert module.weight is parameter_before


def test_fast_memory_forgets_continuously_and_writes_only_on_surprise():
    from src.qixi.memory_3layer import ThreeLayerMemory

    memory = ThreeLayerMemory(d_model=32, budget=10_000, fast_budget=6_000,
                              working_slots=2)
    memory.fast_state.fill_(1.0)
    zero = torch.zeros(32)
    written = memory.write_one_shot(zero, zero, surprise=0.1, threshold=0.8,
                                    forgetting=0.1)
    assert written is False
    assert torch.allclose(memory.fast_state, torch.full_like(memory.fast_state, 0.9))
    key = torch.ones(32)
    value = torch.ones(32)
    written = memory.write_one_shot(key, value, surprise=0.95, threshold=0.8,
                                    forgetting=0.1)
    assert written is True
    assert int(memory.write_cursor.item()) == 1
    assert memory.working_slots[0].sum() > 0


def test_external_context_is_pooled_into_bounded_memory_slots():
    from src.qixi.memory_3layer import ThreeLayerMemory

    memory = ThreeLayerMemory(d_model=32, budget=10_000, fast_budget=6_000,
                              working_slots=2)
    latent = torch.randn(2, 2, 32)
    external = torch.randn(1, 5, 32)
    result = memory(latent, external)
    assert result.shape == latent.shape


def test_ema_target_encoder_starts_as_online_copy():
    model = WorldJEPA(d_model=2048, budget=161_072)
    for online, target in zip(model.online_encoder.parameters(),
                              model.target_encoder.parameters()):
        assert torch.equal(online, target)
        assert target.requires_grad is False


def test_cortical_functional_zones_and_memory_face_injection():
    stage = CorticalVoxelStage()
    assert stage.sensory_face_mask.shape == (1, 1, 1, 8, 8, 8)
    assert stage.reasoning_core_mask.sum().item() == 4 * 8 * 4
    assert stage.planner_lobe_mask.sum().item() == 4 * 8 * 8
    assert stage.memory_face_mask.sum().item() == 8 * 8 * 2

    sensory = torch.zeros(1, 1, 2048)
    memory = torch.zeros_like(sensory)
    memory.reshape(1, 1, 4, 8, 8, 8)[..., 6:8] = 2.0
    output = stage(sensory, memory_context=memory)
    firing = output.reshape(1, 1, 4, 8, 8, 8)
    assert firing[..., 6:8].sum() > 0
    assert firing[..., :6].sum() == 0


def test_fast_memory_runtime_buffers_remain_local_and_can_be_cleared():
    from src.qixi.memory_3layer import ThreeLayerMemory

    memory = ThreeLayerMemory(d_model=32, budget=10_000, fast_budget=6_000,
                              working_slots=2)
    state = memory.state_dict()
    # Keep these names in state_dict for backwards-compatible DCP schema,
    # but the checkpoint writer replaces their values with zeros.
    assert "working_slots" in state
    assert "fast_state" in state
    assert "write_cursor" in state
    assert state["fast_state"].dtype == torch.float32

    memory.fast_state.fill_(0.75)
    memory.working_slots.fill_(1.0)
    memory.write_cursor.fill_(9)
    memory.clear_transient()
    assert torch.count_nonzero(memory.fast_state).item() == 0
    assert torch.count_nonzero(memory.working_slots).item() == 0
    assert memory.write_cursor.item() == 0


def test_ema_target_changes_only_via_configured_ema_update():
    from src.qixi.world_jepa import WorldJEPA

    model = WorldJEPA(d_model=32, budget=10_000, ema_decay=0.5)
    online = next(model.online_encoder.parameters())
    target = next(model.target_encoder.parameters())
    original_target = target.detach().clone()
    with torch.no_grad():
        online.add_(2.0)
    assert torch.equal(target, original_target)
    assert target.requires_grad is False
    model.update_target()
    expected = original_target * 0.5 + online.detach() * 0.5
    assert torch.allclose(target, expected)
    assert target.grad is None


def test_cortical_voxel_stage_supports_compact_4x4x4_lattice():
    module = CorticalVoxelStage(channels=4, shape=(4, 4, 4))
    assert module.white_matter_count == 83
    assert module.sensory_face_mask.any()
    assert module.reasoning_core_mask.any()
    assert module.planner_lobe_mask.any()
    assert module.memory_face_mask.any()
    x = torch.zeros(1, 2, 256)
    memory = torch.zeros_like(x)
    memory.reshape(1, 2, 4, 4, 4, 4)[..., 3] = 2.0
    result = module(x, memory_context=memory)
    assert result.shape == x.shape
    assert result.reshape(1, 2, 4, 4, 4, 4)[..., 3].sum() > 0


def test_stage2_action_names_use_the_same_order_as_planner_allowlist():
    from src.qixi.actions import ACTION_NAMES
    from src.qixi.planner_affect import HardSafetyShield
    from train_stage2 import ACTION_NAMES as STAGE2_ACTION_NAMES

    assert STAGE2_ACTION_NAMES == ACTION_NAMES
    assert tuple(HardSafetyShield.ACTIONS) == ACTION_NAMES


def test_world_jepa_uses_mean_action_embedding_when_action_is_not_selected():
    from src.qixi.actions import ACTION_NAMES
    from src.qixi.world_jepa import WorldJEPA
    torch.manual_seed(17)
    model=WorldJEPA(d_model=64,budget=10_000)
    latent=torch.randn(2,3,64)
    with torch.no_grad():
        online=model.online_encoder(latent)
        neutral=model.action_embedding.weight[:len(ACTION_NAMES)].mean(0)
        expected=model.predictor(online+neutral.view(1,1,64).expand(2,3,64))
        actual=model(latent,None)["prediction"]
    assert torch.allclose(actual,expected)
    assert torch.isfinite(actual).all()


def test_cortical_activation_checkpointing_backward_matches_eager_reference():
    from src.qixi.thought_core import CorticalThoughtCore

    torch.manual_seed(17)
    eager = CorticalThoughtCore(
        d_model=256, budget=500_000, stages=2, sparse_banks=4, top_k=2,
        max_thought_ticks=2, cortex_shape=(4, 4, 4), cortex_channels=4,
        gradient_checkpointing=False,
    )
    checkpointed = CorticalThoughtCore(
        d_model=256, budget=500_000, stages=2, sparse_banks=4, top_k=2,
        max_thought_ticks=2, cortex_shape=(4, 4, 4), cortex_channels=4,
        gradient_checkpointing=True,
    )
    checkpointed.load_state_dict(eager.state_dict())
    eager.train()
    checkpointed.train()
    x1 = torch.randn(1, 2, 256, requires_grad=True)
    x2 = x1.detach().clone().requires_grad_(True)
    y1 = eager(x1)["thought"]
    y2 = checkpointed(x2)["thought"]
    assert torch.allclose(y1, y2, atol=1e-6, rtol=1e-5)
    y1.square().mean().backward()
    y2.square().mean().backward()
    assert torch.isfinite(x1.grad).all()
    assert torch.isfinite(x2.grad).all()
    assert torch.allclose(x1.grad, x2.grad, atol=1e-5, rtol=1e-4)



def test_checkpoint_snapshot_zeroes_only_transient_memory_buffers():
    from src.qixi.train_utils import zero_transient_memory_snapshot

    original = {
        "perception.weight": torch.full((2, 2), 3.0),
        "memory.fast_state": torch.full((2, 2), 0.75),
        "memory.working_slots": torch.full((2, 2), 0.5),
        "memory.write_cursor": torch.tensor(7),
    }
    snapshot = zero_transient_memory_snapshot(original)

    assert torch.equal(snapshot["perception.weight"], original["perception.weight"])
    assert torch.count_nonzero(snapshot["memory.fast_state"]).item() == 0
    assert torch.count_nonzero(snapshot["memory.working_slots"]).item() == 0
    assert snapshot["memory.write_cursor"].item() == 0
    # The live buffers remain available during the current episode.
    assert torch.all(original["memory.fast_state"] == 0.75)
    assert torch.all(original["memory.working_slots"] == 0.5)
    assert original["memory.write_cursor"].item() == 7


def test_checkpoint_snapshot_handles_fsdp_wrapped_memory_keys():
    from src.qixi.train_utils import zero_transient_memory_snapshot

    value = torch.ones(4)
    snapshot = zero_transient_memory_snapshot({
        "_fsdp_wrapped_module.memory.fast_state": value,
    })
    assert torch.count_nonzero(snapshot["_fsdp_wrapped_module.memory.fast_state"]).item() == 0
    assert torch.all(value == 1.0)



def test_raw_sensor_byte_encoder_preserves_exact_patch_order_and_padding():
    patches = BytePatchPerception.encode_bytes(
        [bytes(range(16))], device=torch.device("cpu"), max_patches=5
    )
    assert patches.shape == (1, 5, 4)
    assert patches[0, :4].reshape(-1).tolist() == list(range(16))
    assert patches[0, 4].tolist() == [0, 0, 0, 0]



def test_fast_state_and_working_slots_are_both_read_by_memory_forward():
    from src.qixi.memory_3layer import ThreeLayerMemory

    torch.manual_seed(321)
    memory = ThreeLayerMemory(
        d_model=32, budget=10_000, fast_budget=6_000, working_slots=2
    ).eval()
    latent = torch.randn(1, 2, 32)

    with torch.no_grad():
        baseline = memory(latent).clone()
        memory.working_slots[0].fill_(0.75)
        working_read = memory(latent).clone()
        memory.working_slots.zero_()
        memory.fast_state.fill_(0.01)
        fast_read = memory(latent).clone()

    assert not torch.allclose(baseline, working_read)
    assert not torch.allclose(baseline, fast_read)

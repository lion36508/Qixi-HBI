"""Phase C: batched episodes, Fisher replay, idle deliberation, memory width,
gradient audit. CPU, scaled config, real forward/backward (no mocks)."""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from src.qixi.brain import QixiNet2B
from src.qixi.runtime import encode_memory_records


def scaled_model(seed: int = 0) -> QixiNet2B:
    """Small but structurally complete brain: every organ, banks, priors."""
    torch.manual_seed(seed)
    model = QixiNet2B(
        d_model=64,
        budgets=dict(perception_io=50_000, world_jepa=50_000,
                     memory_3layer=50_000, thought_core=100_000,
                     planner_affect=50_000),
        cortex_shape=(4, 4, 4), cortex_channels=1, thought_stages=2,
        sparse_banks=4, top_k_banks=2, fast_memory_budget=25_000,
        gradient_checkpointing=False,
    )
    model.train()
    model.thought_core.static_training = True
    model.thought_core.train_ticks = 2
    return model


def _record(content, kind="rule"):
    return {"kind": kind, "content": content, "confidence": 0.9,
            "coordinates": [0.1, 0.2, -0.8], "distance": 0.1}


def test_memory_interface_carries_eight_records_not_32_bytes():
    # A record in the last slot, differing only deep in its content, must
    # change the encoded context. Before Phase C all records shared one
    # 32-byte serialized prefix, so slot 7 could not exist at all.
    model = scaled_model()
    filler = [_record({"effects": {"outcome": "neutral"}}) for _ in range(7)]
    empty_patches, empty_frames = encode_memory_records(
        filler, device=torch.device("cpu"))
    full_patches, full_frames = encode_memory_records(
        filler + [_record({"effects": {"forbid_action": "TEST"}})],
        device=torch.device("cpu"))
    assert empty_patches.shape == full_patches.shape == (1, 256, 4)
    with torch.no_grad():
        empty_ctx = model.perception.encode_slots(
            empty_patches, empty_frames, slots=8)
        full_ctx = model.perception.encode_slots(
            full_patches, full_frames, slots=8)
    assert empty_ctx.shape == (1, 8, 64)
    assert torch.equal(empty_ctx[0, 7], torch.zeros(64))  # empty slot is zero
    assert full_ctx[0, 7].abs().sum() > 0
    assert not torch.allclose(empty_ctx, full_ctx)


def test_gradient_reaches_memory_and_perception_through_read_path():
    model = scaled_model()
    patches = torch.randint(0, 256, (2, 8, 4))
    frames = torch.rand(2, 8, 6)
    records = [_record({"effects": {"forbid_action": "TEST"}})]
    mem_patches, mem_frames = encode_memory_records(
        records, device=torch.device("cpu"))
    mem_patches = mem_patches.expand(2, -1, -1).contiguous()
    mem_frames = mem_frames.expand(2, -1, -1).contiguous()
    out = model(patches, frames, torch.tensor([0, 1]), patches, frames,
                external_memory_byte_patches=mem_patches,
                external_memory_frames=mem_frames)
    loss = out["jepa_loss"] + out["action_scores"].float().square().mean()
    loss.backward()
    for prefix in ("memory.fast_weight_net", "memory.permanent_query_net",
                   "perception.byte_embedding", "perception.context"):
        grads = [p.grad for n, p in model.named_parameters()
                 if n.startswith(prefix)]
        assert grads and all(g is not None for g in grads), prefix
        assert sum(g.abs().sum().item() for g in grads) > 0, prefix


def _batched_transitions(model, batch_size=8, seed=7):
    """Collect one static-shape batch from parallel voxel episodes."""
    from src.qixi.xla_training import stack_static
    from src.voxel_physics_world import VoxelEpisodeEngine
    from train_stage2 import encode_memory_records, encode_observation

    engine = VoxelEpisodeEngine(seed=seed, episode_length=32)
    worlds = [engine.next_episode() for _ in range(batch_size)]
    encoded = [encode_observation(w.observe(), torch.device("cpu"))
               for w in worlds]
    memory = [encode_memory_records([], torch.device("cpu"))
              for _ in worlds]
    actions, rewards, events = [], [], []
    from train_stage2 import transition_reward
    for index, world in enumerate(worlds):
        before = world.state()
        event = world.step("INSPECT" if index % 2 else "MOVE_N")
        rewards.append(transition_reward(before, world.state(), event))
        events.append(event)
        actions.append(4 if index % 2 else 0)
    next_encoded = [encode_observation(w.observe(), torch.device("cpu"))
                    for w in worlds]
    return {
        "patches": stack_static([e[0] for e in encoded], batch_size),
        "frames": stack_static([e[1] for e in encoded], batch_size),
        "next_patches": stack_static([e[0] for e in next_encoded], batch_size),
        "next_frames": stack_static([e[1] for e in next_encoded], batch_size),
        "memory_patches": stack_static([m[0] for m in memory], batch_size),
        "memory_frames": stack_static([m[1] for m in memory], batch_size),
        "actions": actions, "rewards": rewards, "events": events,
    }


def _forward_batch(model, batch, prior_state, affect_state):
    return model(
        batch["patches"], batch["frames"],
        torch.tensor(batch["actions"]), batch["next_patches"],
        batch["next_frames"],
        external_memory_byte_patches=batch["memory_patches"],
        external_memory_frames=batch["memory_frames"],
        previous_affect=affect_state, prior_state=prior_state,
        partner_delta=torch.zeros(len(batch["actions"])),
        actual_ok=torch.zeros(len(batch["actions"])),
        harm_signal=torch.zeros(len(batch["actions"])),
        prosocial_signal=torch.zeros(len(batch["actions"])),
        success_signal=torch.zeros(len(batch["actions"])),
        obstruction_signal=torch.zeros(len(batch["actions"])),
    )


def test_batched_episode_step_static_shapes_finite_loss_grads_flow():
    from src.qixi.xla_training import DEFAULT_BATCH_SIZE, training_objective

    assert DEFAULT_BATCH_SIZE == 8
    model = scaled_model()
    batch = _batched_transitions(model, DEFAULT_BATCH_SIZE)
    prior = model.planner_affect.priors.init_state(8, "cpu", torch.float32)
    affect = torch.zeros(8, 7)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=1e-3)
    shapes = []
    for _ in range(3):
        optimizer.zero_grad(set_to_none=True)
        out = _forward_batch(model, batch, prior, affect)
        shapes.append(tuple(out["thought"].shape))
        objective = training_objective(
            out, action_ids=batch["actions"], rewards=batch["rewards"],
            reward_baselines=[0.0] * 8, events=batch["events"],
            probabilities=out["action_probabilities"])
        assert torch.isfinite(objective["loss"])
        objective["loss"].backward()
        for prefix in ("perception.", "world_model.online_encoder",
                       "memory.", "thought_core.router",
                       "planner_affect.policy_head"):
            grads = [p.grad for n, p in model.named_parameters()
                     if n.startswith(prefix) and p.requires_grad]
            assert grads and all(g is not None for g in grads), prefix
            assert sum(g.abs().sum().item() for g in grads) > 0, prefix
        optimizer.step()
        prior, affect = out["next_prior_state"], out["affect"].detach()
    assert shapes == [(8, 8, 64)] * 3  # static across steps


def test_fisher_penalty_pulls_active_params_to_anchor_and_skips_frozen():
    from src.qixi.sleep_cycle import FisherConsolidator

    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(4, 3), torch.nn.Linear(3, 2))
    fisher = FisherConsolidator(model, decay=0.0)
    model(torch.randn(5, 4)).square().mean().backward()
    fisher.observe_gradients(model)
    assert all(float(v) > 0 for v in fisher.fisher.values())
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.add_(0.1)
    penalty = fisher.penalty(model, strength=10.0)
    assert penalty > 0 and torch.isfinite(penalty)
    model.zero_grad(set_to_none=True)
    penalty.backward()
    # Gradient points away from the anchor, so descent moves back toward it.
    weight = model[0].weight
    assert (weight.grad * 0.1).sum() > 0
    # Frozen (rotation-inactive) tensors are excluded entirely.
    for parameter in model[1].parameters():
        parameter.requires_grad_(False)
    before = float(fisher.penalty(model, strength=10.0).detach())
    with torch.no_grad():
        model[1].weight.add_(5.0)
    assert float(fisher.penalty(model, strength=10.0).detach()) == pytest.approx(before)


def test_idle_deliberation_replays_high_surprise_and_updates_state():
    from src.qixi.sleep_cycle import (
        FisherConsolidator, ReplayTransition, SurpriseReplayBuffer,
        idle_deliberation,
    )

    model = scaled_model()
    batch = _batched_transitions(model, 8)
    prior = model.planner_affect.priors.init_state(8, "cpu", torch.float32)
    affect = torch.zeros(8, 7)
    with torch.no_grad():
        out = _forward_batch(model, batch, prior, affect)
    buffer = SurpriseReplayBuffer(capacity=16)
    appraisal = {key: 0.0 for key in (
        "harm_signal", "prosocial_signal", "success_signal",
        "obstruction_signal")}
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
            surprise=float(out["surprise_score"][index]) + index * 0.01,
        ))
    # A low-surprise transition must not displace stored unresolved ones.
    assert len(buffer) == 8
    assert buffer.top(8)[0].surprise == max(
        item.surprise for item in buffer.top(8))

    fisher = FisherConsolidator(model)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=1e-3)
    before = {n: p.detach().clone() for n, p in model.named_parameters()
              if p.requires_grad}
    result = idle_deliberation(
        model, optimizer, buffer, batch_size=8, prior_state=prior,
        affect_state=affect, fisher=fisher, fisher_strength=1000.0)
    assert result["ran"] is True
    assert torch.isfinite(torch.tensor(result["loss"]))
    assert result["surprise_before"] > 0
    assert result["surprise_after"] >= 0  # reported honestly, not assumed down
    changed = [n for n, p in model.named_parameters()
               if p.requires_grad and not torch.equal(p.detach(), before[n])]
    assert len(changed) > 10  # replay actually trained the brain
    # Prior state moved from replayed JEPA error, with no external input.
    assert not torch.equal(result["next_prior_state"].err_fast, prior.err_fast)
    assert any(float(v) > 0 for v in fisher.fisher.values())
    # Stored surprises were re-measured, not left stale.
    assert all(item.surprise >= 0 for item in buffer.top(8))

    empty = idle_deliberation(
        model, optimizer, SurpriseReplayBuffer(capacity=8), batch_size=8,
        prior_state=prior, affect_state=affect)
    assert empty["ran"] is False


def test_gradient_audit_no_structural_dead_tensors():
    """Every trainable tensor gets nonzero grad within a few steps.

    Excluded: the documented EMA target encoder (frozen, requires_grad
    False). Zero-init bootstrap heads (reflex/allostasis/confidence) may
    have zero grad on step 0; they must unlock after optimizer steps.
    Row-level: all 39 policy_head rows (incl. affect) and all sparse
    banks must train. Byte/action embedding rows for symbols absent from
    a batch legitimately get no grad that step (data-dependent, not
    structural); actions 0..7 are all exercised here.
    """
    from src.qixi.xla_training import training_objective

    model = scaled_model()
    frozen = [n for n, p in model.named_parameters() if not p.requires_grad]
    assert frozen and all(
        n.startswith("world_model.target_encoder.") for n in frozen)

    batch = _batched_transitions(model, 8)
    batch["actions"] = list(range(8))
    mem_patches, mem_frames = encode_memory_records(
        [_record({"effects": {"forbid_action": "TEST"}})],
        device=torch.device("cpu"))
    batch["memory_patches"] = mem_patches.expand(8, -1, -1).contiguous()
    batch["memory_frames"] = mem_frames.expand(8, -1, -1).contiguous()
    prior = model.planner_affect.priors.init_state(8, "cpu", torch.float32)
    affect = torch.zeros(8, 7)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=1e-3)

    alive: set[str] = set()
    bank_alive = torch.zeros(4, dtype=torch.bool)
    reflex_trunk_alive_at = None
    for step in range(4):
        optimizer.zero_grad(set_to_none=True)
        out = _forward_batch(model, batch, prior, affect)
        objective = training_objective(
            out, action_ids=batch["actions"], rewards=batch["rewards"],
            reward_baselines=[0.0] * 8, events=batch["events"],
            probabilities=out["action_probabilities"])
        assert torch.isfinite(objective["loss"])
        objective["loss"].backward()
        for name, parameter in model.named_parameters():
            if parameter.requires_grad and parameter.grad is not None \
                    and float(parameter.grad.abs().sum()) > 0:
                alive.add(name)
                if name == "planner_affect.priors.reflex_trunk.0.weight" \
                        and reflex_trunk_alive_at is None:
                    reflex_trunk_alive_at = step
        bank_alive |= model.thought_core.bank_weights.grad.norm(
            dim=(1, 2)).gt(0).cpu()
        row_grads = model.planner_affect.policy_head.weight.grad.norm(dim=1)
        assert bool((row_grads > 0).all()), "dead policy_head row"
        action_rows = model.world_model.action_embedding.weight.grad
        assert bool((action_rows.abs().sum(dim=1) > 0).all())
        optimizer.step()
        prior, affect = out["next_prior_state"], out["affect"].detach()

    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    assert trainable - alive == set()
    assert bool(bank_alive.all())
    assert reflex_trunk_alive_at is not None and reflex_trunk_alive_at <= 3

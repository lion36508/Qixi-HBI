"""Configurable multi-stage 3D cortical thought core with sparse top-k banks."""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint as activation_checkpoint
from torch.nn import functional as F

from .ops_3d_lowbit import (
    BudgetedMLP,
    assert_finite_no_sync,
    lif_spike,
    ternary_bank_states,
    ternary_ste,
)


def _zone_for_voxel(x: int, z: int, shape: tuple[int, int, int]) -> int:
    """Return sensory/reasoning/planner/memory zone for any supported lattice."""
    x_size, _, z_size = shape
    x_margin = max(1, x_size // 4)
    z_margin = max(1, z_size // 4)
    x_inner = x_margin <= x < x_size - x_margin
    z_middle = z_margin <= z < z_size - z_margin
    if z < z_margin:
        return 0  # sensory face
    if x_inner and z_middle:
        return 1  # reasoning core
    if not x_inner:
        return 2  # planner / affect side lobes
    if z >= z_size - z_margin:
        return 3  # permanent-memory interface face
    return 1


def _shortcut_pairs(shape: tuple[int, int, int], fraction: float = 0.05):
    """Generate unique, balanced cross-zone shortcuts for a configurable 3D grid."""
    if len(shape) != 3 or any(int(size) < 4 for size in shape):
        raise ValueError("each cortical lattice dimension must be at least four")
    if not 0.0 <= float(fraction) <= 0.25:
        raise ValueError("white_matter_fraction must be in [0,0.25]")
    x_size, y_size, z_size = map(int, shape)
    pools = [[], [], [], []]
    for x in range(x_size):
        for y in range(y_size):
            for z in range(z_size):
                pools[_zone_for_voxel(x, z, (x_size, y_size, z_size))].append(
                    (x * y_size + y) * z_size + z
                )
    if any(not pool for pool in pools):
        raise ValueError("each cortical zone must contain at least one voxel")

    total = x_size * y_size * z_size
    target = int(round(total * 26 * float(fraction)))
    zone_pairs = [(0, 1), (1, 2), (2, 3), (3, 0), (0, 2),
                  (1, 3), (1, 0), (2, 1), (3, 2), (0, 3)]
    pairs = []
    seen = set()
    cursor = 0
    attempts = 0
    while len(pairs) < target:
        pair_index = cursor % len(zone_pairs)
        local_index = cursor // len(zone_pairs)
        source_zone, target_zone = zone_pairs[pair_index]
        source_pool = pools[source_zone]
        target_pool = pools[target_zone]
        source = source_pool[local_index % len(source_pool)]
        destination_index = (
            local_index * 17 + local_index // len(source_pool)
        ) % len(target_pool)
        destination = target_pool[destination_index]
        edge = (source, destination)
        if source != destination and edge not in seen:
            seen.add(edge)
            pairs.append(edge)
        cursor += 1
        attempts += 1
        if attempts > max(1, target) * 100:
            raise RuntimeError("could not construct enough unique cross-zone white-matter links")
    return [edge[0] for edge in pairs], [edge[1] for edge in pairs]

class CorticalVoxelStage(nn.Module):
    """Configurable channels × 3D lattice with local LIF and shortcut paths."""

    def __init__(self, channels: int = 4, shape: tuple[int, int, int] = (8, 8, 8),
                 white_matter_fraction: float = 0.05) -> None:
        super().__init__()
        self.channels, self.shape = int(channels), tuple(map(int, shape))
        if self.channels < 1 or len(self.shape) != 3 or any(size < 4 for size in self.shape):
            raise ValueError("cortical channels must be positive and lattice dimensions at least four")
        self.columns = math.prod(self.shape)
        # Only the 7 cross positions of the 3x3x3 kernel are parametrized;
        # the other 20 positions are structural zeros, not counted weights.
        self.conv_weight = nn.Parameter(torch.empty(
            self.channels, self.channels, 7
        ))
        cross = [(1,1,1),(0,1,1),(2,1,1),(1,0,1),(1,2,1),(1,1,0),(1,1,2)]
        self.register_buffer(
            "cross_positions",
            torch.tensor(cross, dtype=torch.long, device="cpu"),
            persistent=False,
        )

        x_size, _, z_size = self.shape
        x_margin = max(1, x_size // 4)
        z_margin = max(1, z_size // 4)
        x_coords = torch.arange(x_size).view(x_size, 1, 1)
        z_coords = torch.arange(z_size).view(1, 1, z_size)
        x_inner = ((x_coords >= x_margin) & (x_coords < x_size - x_margin)).expand(self.shape)
        z_sensory = (z_coords < z_margin).expand(self.shape)
        z_memory = (z_coords >= z_size - z_margin).expand(self.shape)
        z_middle = ((z_coords >= z_margin) & (z_coords < z_size - z_margin)).expand(self.shape)
        sensory = z_sensory
        reasoning = x_inner & z_middle
        planner = ~x_inner
        memory_face = z_memory
        self.register_buffer("sensory_face_mask", sensory.view(1, 1, 1, *self.shape), persistent=False)
        self.register_buffer("reasoning_core_mask", reasoning.view(1, 1, 1, *self.shape), persistent=False)
        self.register_buffer("planner_lobe_mask", planner.view(1, 1, 1, *self.shape), persistent=False)
        self.register_buffer("memory_face_mask", memory_face.view(1, 1, 1, *self.shape), persistent=False)
        src, dst = _shortcut_pairs(self.shape, white_matter_fraction)
        self.register_buffer("src_idx", torch.tensor(src, dtype=torch.long, device="cpu"), persistent=False)
        self.register_buffer("dst_idx", torch.tensor(dst, dtype=torch.long, device="cpu"), persistent=False)
        self.white_matter_weights = nn.Parameter(torch.empty(len(src), self.channels))
        nn.init.normal_(self.conv_weight, mean=0.0, std=0.02)
        nn.init.normal_(self.white_matter_weights, mean=0.0, std=0.02)
        self.white_matter_count = len(src)

    def forward(self, x: torch.Tensor,
                memory_context: torch.Tensor | None = None) -> torch.Tensor:
        batch, steps, width = x.shape
        if width != self.columns * self.channels:
            raise ValueError(
                f"thought latent width must equal {self.columns} columns × "
                f"{self.channels} cortical channels"
            )
        sequence = x.reshape(batch, steps, self.channels, *self.shape)
        memory_sequence = None
        if memory_context is not None:
            if memory_context.shape != x.shape:
                raise ValueError("memory_context must match the cortical latent shape")
            memory_grid = memory_context.reshape(
                batch, steps, self.channels, *self.shape
            )
            memory_sequence = memory_grid * self.memory_face_mask.to(
                device=memory_grid.device, dtype=memory_grid.dtype
            )

        kernel = torch.zeros(
            self.channels, self.channels, 3, 3, 3,
            device=self.conv_weight.device, dtype=self.conv_weight.dtype,
        )
        pos = self.cross_positions
        kernel[:, :, pos[:, 0], pos[:, 1], pos[:, 2]] = ternary_ste(self.conv_weight)
        edge_weight = ternary_ste(self.white_matter_weights).transpose(0, 1)
        # Keep LIF membrane potential in FP32 even when the surrounding
        # QIXI model runs BF16 on a TPU; spikes are cast back for voxel traffic.
        voltage = torch.zeros_like(sequence[:, 0], dtype=torch.float32)
        previous_spikes = torch.zeros_like(sequence[:, 0])
        outputs = []
        spike_total = torch.zeros((), device=x.device, dtype=torch.float32)
        spike_elements = 0
        for tick in range(steps):
            local = F.conv3d(
                previous_spikes, kernel.to(dtype=previous_spikes.dtype), padding=1
            )
            flat = previous_spikes.reshape(batch, self.channels, self.columns)
            source = flat.index_select(2, self.src_idx)
            messages = source * edge_weight.to(dtype=source.dtype).unsqueeze(0)
            destinations = self.dst_idx.view(1, 1, -1).expand(
                batch, self.channels, self.dst_idx.numel()
            )
            white_matter = torch.zeros_like(flat).scatter_add(
                2, destinations, messages
            ).reshape(batch, self.channels, *self.shape)
            current = sequence[:, tick] + local + white_matter
            if memory_sequence is not None:
                current = current + memory_sequence[:, tick]
            voltage = 0.85 * voltage + current.float()
            spikes_fp32 = lif_spike(voltage - 1.0)
            spike_total = spike_total + spikes_fp32.detach().sum()
            spike_elements += spikes_fp32.numel()
            voltage = voltage - spikes_fp32.detach()
            previous_spikes = spikes_fp32.to(dtype=sequence.dtype)
            outputs.append(sequence[:, tick] + previous_spikes)
        self.last_spike_fraction = (
            spike_total / max(1, spike_elements)
        ).detach()
        return torch.stack(outputs, dim=1).reshape(batch, steps, width)

class CorticalThoughtCore(nn.Module):
    def __init__(self, d_model: int = 2048, budget: int = 1_150_000_000,
                 stages: int = 24, sparse_banks: int = 8, top_k: int = 2,
                 min_thought_ticks: int = 1, max_thought_ticks: int = 16,
                 certainty_target: float = 0.75,
                 cortex_shape: tuple[int, int, int] = (8, 8, 8),
                 cortex_channels: int = 4,
                 white_matter_fraction: float = 0.05,
                 gradient_checkpointing: bool = True,
                 min_cortical_stages: int | None = None) -> None:
        super().__init__()
        self.d_model, self.stages = int(d_model), int(stages)
        self.sparse_banks, self.top_k = int(sparse_banks), int(top_k)
        self.min_cortical_stages = (
            min(2, self.stages) if min_cortical_stages is None
            else int(min_cortical_stages)
        )
        if not 1 <= self.min_cortical_stages <= self.stages:
            raise ValueError("min_cortical_stages must be in [1, stages]")
        if not isinstance(gradient_checkpointing, bool):
            raise ValueError("gradient_checkpointing must be a boolean")
        self.gradient_checkpointing = gradient_checkpointing
        self.static_training = False
        self.train_ticks = 4
        self.cortex_shape = tuple(map(int, cortex_shape))
        self.cortex_channels = int(cortex_channels)
        if math.prod(self.cortex_shape) * self.cortex_channels != self.d_model:
            raise ValueError(
                "d_model must equal product(cortex_shape) * cortex_channels"
            )
        if self.stages < 1 or self.sparse_banks < 2:
            raise ValueError("stages must be positive and sparse_banks at least two")
        if not 1 <= self.top_k <= self.sparse_banks:
            raise ValueError("top_k must be between one and sparse_banks")
        self.min_thought_ticks = int(min_thought_ticks)
        self.max_thought_ticks = int(max_thought_ticks)
        self.certainty_target = float(certainty_target)
        if not (1 <= self.min_thought_ticks <= self.max_thought_ticks <= 16):
            raise ValueError("thought ticks must satisfy 1 <= min <= max <= 16")
        if not 0.0 <= self.certainty_target <= 1.0:
            raise ValueError("certainty_target must be in [0,1]")
        self.voxel_stages = nn.ModuleList(
            CorticalVoxelStage(
                channels=self.cortex_channels, shape=self.cortex_shape,
                white_matter_fraction=white_matter_fraction,
            )
            for _ in range(self.stages)
        )
        self.router = nn.Linear(self.d_model, self.sparse_banks, bias=True)
        self.bank_weights = nn.Parameter(
            torch.empty(self.sparse_banks, self.d_model, self.d_model)
        )
        nn.init.normal_(self.bank_weights, mean=0.0, std=0.02)
        voxel_fixed = sum(
            stage.conv_weight.numel() + stage.white_matter_weights.numel()
            for stage in self.voxel_stages
        )
        fixed = (
            voxel_fixed + self.sparse_banks * self.d_model * self.d_model
            + self.sparse_banks * self.d_model + self.sparse_banks
        )
        self.fixed_parameter_count = fixed
        self.refiner = BudgetedMLP(self.d_model, int(budget) - fixed, depth=self.stages)
    def forward(
        self,
        latent: torch.Tensor,
        memory_context: torch.Tensor | None = None,
        tick_budget: torch.Tensor | float | None = None,
    ) -> dict[str, torch.Tensor]:
        x = latent
        batch = x.shape[0]
        use_checkpoint = (
            self.training and self.gradient_checkpointing and torch.is_grad_enabled()
        )
        if tick_budget is None:
            requested_ticks = torch.full(
                (batch,), float(self.max_thought_ticks),
                device=x.device, dtype=torch.float32,
            )
        else:
            requested_ticks = torch.as_tensor(
                tick_budget, device=x.device, dtype=torch.float32
            ).reshape(-1)
            if requested_ticks.numel() == 1:
                requested_ticks = requested_ticks.expand(batch)
            if requested_ticks.shape != (batch,):
                raise ValueError("tick_budget must be a finite scalar or one value per sample")
            assert_finite_no_sync(
                requested_ticks,
                "tick_budget must be a finite scalar or one value per sample")
            requested_ticks = requested_ticks.clamp(
                float(self.min_thought_ticks), float(self.max_thought_ticks)
            )
        budget_ticks = requested_ticks.detach().ceil().long().clamp(
            self.min_thought_ticks, self.max_thought_ticks
        )
        if self.static_training:
            budget_ticks = budget_ticks.clamp_max(
                min(self.max_thought_ticks, max(self.min_thought_ticks, int(self.train_ticks)))
            )

        # Cortical depth is calibrated independently from recurrent thought
        # ticks. Every sample may use the full stack until confidence criteria
        # stop it; the reflex/tick controller separately budgets inner ticks.
        stage_budget = torch.full(
            (batch,), self.stages, dtype=torch.long, device=x.device
        )
        global_stage_limit = stage_budget.max().clone()
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.all_reduce(
                global_stage_limit, op=torch.distributed.ReduceOp.MAX
            )
        max_stage_runs = (
            self.stages if self.static_training
            else int(global_stage_limit.item())
        )

        cortical_halted = torch.zeros(batch, dtype=torch.bool, device=x.device)
        cortical_stages_used = torch.zeros(batch, dtype=torch.long, device=x.device)
        cumulative_stage_gate = torch.ones(
            batch, dtype=x.dtype, device=x.device
        )
        stage_gate_trace: list[torch.Tensor] = []
        for index in range(max_stage_runs):
            previous_x = x
            voxel_stage = self.voxel_stages[index]
            stage_memory = memory_context if index == 0 else None
            if use_checkpoint:
                if stage_memory is None:
                    stage_x = activation_checkpoint(
                        voxel_stage, x, use_reentrant=False
                    )
                else:
                    stage_x = activation_checkpoint(
                        voxel_stage, x, stage_memory, use_reentrant=False
                    )
                stage_x = activation_checkpoint(
                    lambda value, stage_index=index: self.refiner.forward_stage(
                        stage_index, value
                    ),
                    stage_x,
                    use_reentrant=False,
                )
            else:
                stage_x = voxel_stage(x, stage_memory)
                stage_x = self.refiner.forward_stage(index, stage_x)

            previous_scores = self.router(previous_x.mean(dim=1))
            previous_probs = torch.softmax(
                previous_scores.float(), dim=-1
            ).clamp_min(1e-9)
            previous_entropy = -(
                previous_probs * previous_probs.log()
            ).sum(dim=-1)
            previous_certainty = (
                1.0 - previous_entropy / math.log(self.sparse_banks)
            ).clamp(0.0, 1.0)

            if index + 1 <= self.min_cortical_stages:
                stage_gate = torch.ones_like(cumulative_stage_gate)
            elif self.static_training:
                # Static XLA shape: use a differentiable continuation
                # probability, accumulated across stages, rather than a
                # detached boolean early-exit mask.
                continuation = torch.sigmoid(
                    8.0 * (self.certainty_target - previous_certainty)
                ).to(dtype=x.dtype)
                cumulative_stage_gate = cumulative_stage_gate * continuation
                stage_gate = cumulative_stage_gate
            else:
                stage_gate = (
                    (~cortical_halted) & (index < stage_budget)
                ).to(dtype=x.dtype)

            if self.static_training:
                x = previous_x + (
                    stage_x - previous_x
                ) * stage_gate[:, None, None]
                stage_active = stage_gate.detach().ge(0.5)
                cortical_halted = stage_gate.detach().lt(0.5)
            else:
                stage_active = (
                    (~cortical_halted) & (index < stage_budget)
                )
                x = torch.where(
                    stage_active[:, None, None], stage_x, previous_x
                )
            stage_gate_trace.append(stage_gate)
            cortical_stages_used = torch.where(
                stage_active,
                torch.full_like(cortical_stages_used, index + 1),
                cortical_stages_used,
            )
            stage_scores = self.router(x.mean(dim=1))
            stage_probs = torch.softmax(stage_scores.float(), dim=-1).clamp_min(1e-9)
            stage_entropy = -(stage_probs * stage_probs.log()).sum(dim=-1)
            stage_certainty = (
                1.0 - stage_entropy / math.log(self.sparse_banks)
            ).clamp(0.0, 1.0)
            if (
                not self.static_training
                and index + 1 >= self.min_cortical_stages
            ):
                cortical_halted = cortical_halted | (
                    stage_active & stage_certainty.detach().ge(self.certainty_target)
                )

            if not (self.static_training):
                local_done = bool(
                    (cortical_halted | ((index + 1) >= stage_budget)).all()
                )
                all_ranks_done = local_done
                if torch.distributed.is_available() and torch.distributed.is_initialized():
                    done_flag = torch.tensor(
                        int(local_done), dtype=torch.int32, device=x.device
                    )
                    torch.distributed.all_reduce(
                        done_flag, op=torch.distributed.ReduceOp.MIN
                    )
                    all_ranks_done = bool(done_flag.item())
                if all_ranks_done:
                    break

        halted_at = torch.zeros(batch, dtype=torch.long, device=x.device)
        selected = torch.zeros((batch, self.top_k), dtype=torch.long, device=x.device)
        certainty = torch.zeros(batch, dtype=torch.float32, device=x.device)
        scores = torch.zeros(
            (batch, self.sparse_banks), dtype=x.dtype, device=x.device
        )
        global_tick_limit = budget_ticks.max().clone()
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.all_reduce(
                global_tick_limit, op=torch.distributed.ReduceOp.MAX
            )
        max_tick_runs = (
            min(self.max_thought_ticks, max(self.min_thought_ticks, int(self.train_ticks)))
            if self.static_training
            else int(global_tick_limit.item())
        )
        for tick in range(max_tick_runs):
            pooled = x.mean(dim=1)
            scores = self.router(pooled)
            selected = torch.topk(scores, k=self.top_k, dim=-1).indices
            # Copy-free bank application: index_select + ternary_ste +
            # einsum materialized a [B, k, d, d] selected copy and retained
            # a same-size quantized copy for backward every tick (128 MiB
            # per tick at the 2B profile). ternary_bank_states recomputes
            # one bank at a time from the resident parameter instead.
            bank_states = ternary_bank_states(x, self.bank_weights, selected)
            # Differentiable routing: selected banks are weighted by their
            # renormalized router probabilities, so router parameters receive
            # real gradient from the task loss (previously top-k indices were
            # the only path and router grad was permanently None).
            router_probs = torch.softmax(scores.float(), dim=-1)
            selected_probs = router_probs.gather(1, selected)
            gate = selected_probs / selected_probs.sum(dim=1, keepdim=True).clamp_min(1e-9)
            update = (
                bank_states * gate.to(bank_states.dtype)[:, :, None, None]
            ).sum(dim=1) / math.sqrt(self.top_k * self.d_model)
            active = (
                torch.ones_like(halted_at, dtype=torch.bool)
                if self.static_training
                else halted_at.eq(0) & (tick < budget_ticks)
            )
            smooth_tick_gate = torch.sigmoid(
                6.0 * (requested_ticks - (float(tick) + 0.5))
            )
            gated_update = update * smooth_tick_gate[:, None, None].to(update.dtype)
            if self.static_training:
                # Execute every statically unrolled tick; the sigmoid mask
                # softly suppresses updates beyond the learned compute budget.
                x = x + gated_update
            else:
                x = x + torch.where(
                    active[:, None, None], gated_update, torch.zeros_like(update)
                )

            scores = self.router(x.mean(dim=1))
            probs = torch.softmax(scores.float(), dim=-1).clamp_min(1e-9)
            entropy = -(probs * probs.log()).sum(dim=-1)
            certainty = (1.0 - entropy / math.log(self.sparse_banks)).clamp(0.0, 1.0)
            newly_halted = (
                active & certainty.detach().ge(self.certainty_target)
                if not self.static_training else
                torch.zeros_like(active)
            )
            if tick + 1 >= self.min_thought_ticks:
                halted_at = torch.where(
                    newly_halted, torch.full_like(halted_at, tick + 1), halted_at
                )

            if not (self.static_training):
                locally_finished = bool(
                    (halted_at.gt(0) | ((tick + 1) >= budget_ticks)).all()
                )
                all_ranks_finished = locally_finished
                if torch.distributed.is_available() and torch.distributed.is_initialized():
                    finished_flag = torch.tensor(
                        int(locally_finished), dtype=torch.int32, device=x.device
                    )
                    torch.distributed.all_reduce(
                        finished_flag, op=torch.distributed.ReduceOp.MIN
                    )
                    all_ranks_finished = bool(finished_flag.item())
                if all_ranks_finished:
                    break

        thought_ticks = (
            budget_ticks if self.static_training
            else torch.where(halted_at.gt(0), halted_at, budget_ticks)
        )
        critic_uncertainty = 1.0 - certainty
        # Switch-style load-balancing loss on final router probabilities:
        # encourages uniform bank utilization and gives the router a direct,
        # always-on gradient signal even when task gradient is small.
        final_probs = torch.softmax(scores.float(), dim=-1)
        router_aux_loss = self.sparse_banks * (
            final_probs.mean(dim=0).square().sum()
        )
        spike_fractions = [
            getattr(stage, "last_spike_fraction", None)
            for stage in self.voxel_stages[:max_stage_runs]
        ]
        spike_fractions = [
            value.to(device=x.device, dtype=torch.float32)
            for value in spike_fractions if isinstance(value, torch.Tensor)
        ]
        active_spike_fraction = (
            torch.stack(spike_fractions).mean()
            if spike_fractions else torch.zeros((), device=x.device, dtype=torch.float32)
        )
        return {
            "thought": x,
            "stage_gates": (
                torch.stack(stage_gate_trace, dim=-1)
                if stage_gate_trace else
                torch.empty((batch, 0), device=x.device, dtype=x.dtype)
            ),
            "active_spike_fraction": active_spike_fraction,
            "cortical_stages_used": cortical_stages_used,
            "cortical_halted": cortical_halted,
            "bank_scores": scores,
            "router_aux_loss": router_aux_loss,
            "selected_banks": selected,
            "certainty": certainty,
            "thought_ticks": thought_ticks,
            "critic_uncertainty": critic_uncertainty,
            "halted": (
                torch.zeros_like(halted_at, dtype=torch.bool)
                if self.static_training else halted_at.gt(0)
            ),
            "tick_budget": requested_ticks,
        }

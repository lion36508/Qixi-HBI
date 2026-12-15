"""Configurable multi-stage 3D cortical thought core with sparse top-k banks."""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint as activation_checkpoint
from torch.nn import functional as F

from .ops_3d_lowbit import BudgetedMLP, lif_spike, ternary_ste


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
        self.conv_weight = nn.Parameter(torch.empty(
            self.channels, self.channels, 3, 3, 3
        ))
        mask = torch.zeros((1, 1, 3, 3, 3), dtype=torch.float32, device="cpu")
        mask[0, 0, 1, 1, 1] = 1
        mask[0, 0, 0, 1, 1] = mask[0, 0, 2, 1, 1] = 1
        mask[0, 0, 1, 0, 1] = mask[0, 0, 1, 2, 1] = 1
        mask[0, 0, 1, 1, 0] = mask[0, 0, 1, 1, 2] = 1
        self.register_buffer("cross_mask", mask, persistent=False)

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

        kernel = ternary_ste(self.conv_weight) * self.cross_mask.to(self.conv_weight.device)
        edge_weight = ternary_ste(self.white_matter_weights).transpose(0, 1)
        voltage = torch.zeros_like(sequence[:, 0])
        previous_spikes = torch.zeros_like(voltage)
        outputs = []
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
            voltage = 0.85 * voltage + current
            spikes = lif_spike(voltage - 1.0)
            voltage = voltage - spikes.detach()
            previous_spikes = spikes
            outputs.append(sequence[:, tick] + spikes)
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
    def forward(self, latent: torch.Tensor,
                memory_context: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        x = latent
        use_checkpoint = (
            self.training and self.gradient_checkpointing and torch.is_grad_enabled()
        )
        # Confidence-gated cortical exit: easy inputs can stop before all
        # configured stages. The gate is checked after every stage, but cannot
        # halt before min_cortical_stages have run.
        cortical_halted = torch.zeros(x.shape[0], dtype=torch.bool, device=x.device)
        cortical_stages_used = 0
        for index in range(self.stages):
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

            # Freeze samples already accepted by the cortical confidence gate.
            x = torch.where(cortical_halted[:, None, None], previous_x, stage_x)
            stage_scores = self.router(x.mean(dim=1))
            stage_probs = torch.softmax(stage_scores.float(), dim=-1).clamp_min(1e-9)
            stage_entropy = -(stage_probs * stage_probs.log()).sum(dim=-1)
            stage_certainty = (
                1.0 - stage_entropy / math.log(self.sparse_banks)
            ).clamp(0.0, 1.0)
            if index + 1 >= self.min_cortical_stages:
                cortical_halted = (
                    cortical_halted
                    | stage_certainty.detach().ge(self.certainty_target)
                )
            cortical_stages_used = index + 1

            if index + 1 >= self.min_cortical_stages:
                local_halted = bool(cortical_halted.all())
                all_ranks_halted = local_halted
                if torch.distributed.is_available() and torch.distributed.is_initialized():
                    # Every rank participates at every gate boundary to avoid
                    # divergent FSDP stage calls and collective deadlocks.
                    halt_flag = torch.tensor(
                        int(local_halted), dtype=torch.int32, device=x.device
                    )
                    torch.distributed.all_reduce(
                        halt_flag, op=torch.distributed.ReduceOp.MIN
                    )
                    all_ranks_halted = bool(halt_flag.item())
                if all_ranks_halted:
                    break

        # Recurrent cortical-bank feedback supplies 1..16 adaptive thought
        # ticks after the confidence-gated 3D cortical stage sequence.
        halted_at = torch.zeros(x.shape[0], dtype=torch.long, device=x.device)
        selected = torch.zeros(
            (x.shape[0], self.top_k), dtype=torch.long, device=x.device
        )
        certainty = torch.zeros(x.shape[0], dtype=torch.float32, device=x.device)
        scores = torch.zeros(
            (x.shape[0], self.sparse_banks), dtype=x.dtype, device=x.device
        )
        for tick in range(self.max_thought_ticks):
            pooled = x.mean(dim=1)
            scores = self.router(pooled)
            selected = torch.topk(scores, k=self.top_k, dim=-1).indices
            selected_weights = self.bank_weights.index_select(0, selected.reshape(-1))
            selected_weights = selected_weights.reshape(
                x.shape[0], self.top_k, self.d_model, self.d_model
            )
            ternary_weights = ternary_ste(selected_weights).to(dtype=x.dtype)
            bank_states = torch.einsum("btd,bkdo->bkto", x, ternary_weights)
            update = bank_states.mean(dim=1) / math.sqrt(self.top_k * self.d_model)
            active = halted_at.eq(0)
            x = x + torch.where(active[:, None, None], update, torch.zeros_like(update))

            scores = self.router(x.mean(dim=1))
            probs = torch.softmax(scores.float(), dim=-1).clamp_min(1e-9)
            entropy = -(probs * probs.log()).sum(dim=-1)
            certainty = (1.0 - entropy / math.log(self.sparse_banks)).clamp(0.0, 1.0)
            newly_halted = active & certainty.detach().ge(self.certainty_target)
            if tick + 1 >= self.min_thought_ticks:
                halted_at = torch.where(
                    newly_halted, torch.full_like(halted_at, tick + 1), halted_at
                )
            if tick + 1 >= self.min_thought_ticks and bool(halted_at.gt(0).all()):
                break

        thought_ticks = torch.where(
            halted_at.gt(0), halted_at,
            torch.full_like(halted_at, self.max_thought_ticks),
        )
        critic_uncertainty = 1.0 - certainty
        return {
            "thought": x,
            "cortical_stages_used": torch.full(
                (x.shape[0],), cortical_stages_used,
                dtype=torch.long, device=x.device,
            ),
            "cortical_halted": cortical_halted,
            "bank_scores": scores,
            "selected_banks": selected,
            "certainty": certainty,
            "thought_ticks": thought_ticks,
            "critic_uncertainty": critic_uncertainty,
            "halted": halted_at.gt(0),
        }

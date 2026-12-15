"""24-stage 3D cortical thought core with sparse top-2 cortical banks."""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from .ops_3d_lowbit import BudgetedMLP, lif_spike, ternary_ste


def _shortcut_pairs(shape: tuple[int, int, int], fraction: float = 0.05):
    """Generate unique, balanced cross-zone shortcuts deterministically."""
    x_size, y_size, z_size = shape
    pools = [[], [], [], []]
    for x in range(x_size):
        for y in range(y_size):
            for z in range(z_size):
                if z <= 1:
                    zone = 0
                elif 2 <= z <= min(5, z_size - 3) and 2 <= x <= min(5, x_size - 3):
                    zone = 1
                elif x <= 1 or x >= x_size - 2:
                    zone = 2
                elif z >= z_size - 2:
                    zone = 3
                else:
                    zone = 1
                pools[zone].append((x * y_size + y) * z_size + z)

    total = x_size * y_size * z_size
    target = int(round(total * 26 * fraction))
    zone_pairs = [(0, 1), (1, 2), (2, 3), (3, 0), (0, 2),
                  (1, 3), (1, 0), (2, 1), (3, 2), (0, 3)]
    for source_zone, target_zone in zone_pairs:
        if not pools[source_zone] or not pools[target_zone]:
            raise ValueError("each cortical zone must contain at least one voxel")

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
        destination_index = (local_index * 17 + local_index // len(source_pool)) % len(target_pool)
        destination = target_pool[destination_index]
        edge = (source, destination)
        if source != destination and edge not in seen:
            seen.add(edge)
            pairs.append(edge)
        cursor += 1
        attempts += 1
        if attempts > target * 100:
            raise RuntimeError("could not construct enough unique cross-zone white-matter links")
    return [edge[0] for edge in pairs], [edge[1] for edge in pairs]

class CorticalVoxelStage(nn.Module):
    """Four channels × 8 × 8 × 8 equals 2048 features per cortical stage."""

    def __init__(self, channels: int = 4, shape: tuple[int, int, int] = (8, 8, 8),
                 white_matter_fraction: float = 0.05) -> None:
        super().__init__()
        self.channels, self.shape = int(channels), tuple(shape)
        self.columns = math.prod(shape)
        self.conv_weight = nn.Parameter(torch.empty(channels, channels, 3, 3, 3))
        mask = torch.zeros((1, 1, 3, 3, 3), dtype=torch.float32, device="cpu")
        mask[0, 0, 1, 1, 1] = 1
        mask[0, 0, 0, 1, 1] = mask[0, 0, 2, 1, 1] = 1
        mask[0, 0, 1, 0, 1] = mask[0, 0, 1, 2, 1] = 1
        mask[0, 0, 1, 1, 0] = mask[0, 0, 1, 1, 2] = 1
        self.register_buffer("cross_mask", mask, persistent=False)
        # Functional zones intentionally overlap at the side-lobe/memory-face edges.
        x_coords = torch.arange(shape[0]).view(shape[0], 1, 1)
        z_coords = torch.arange(shape[2]).view(1, 1, shape[2])
        sensory = (z_coords <= 1).expand(shape)
        reasoning = ((x_coords >= 2) & (x_coords <= 5)
                     & (z_coords >= 2) & (z_coords <= 5)).expand(shape)
        planner = ((x_coords <= 1) | (x_coords >= 6)).expand(shape)
        memory_face = (z_coords >= 6).expand(shape)
        self.register_buffer("sensory_face_mask", sensory.view(1, 1, 1, *shape), persistent=False)
        self.register_buffer("reasoning_core_mask", reasoning.view(1, 1, 1, *shape), persistent=False)
        self.register_buffer("planner_lobe_mask", planner.view(1, 1, 1, *shape), persistent=False)
        self.register_buffer("memory_face_mask", memory_face.view(1, 1, 1, *shape), persistent=False)
        src, dst = _shortcut_pairs(shape, white_matter_fraction)
        self.register_buffer("src_idx", torch.tensor(src, dtype=torch.long, device="cpu"), persistent=False)
        self.register_buffer("dst_idx", torch.tensor(dst, dtype=torch.long, device="cpu"), persistent=False)
        self.white_matter_weights = nn.Parameter(torch.empty(len(src), channels))
        nn.init.normal_(self.conv_weight, mean=0.0, std=0.02)
        nn.init.normal_(self.white_matter_weights, mean=0.0, std=0.02)
        self.white_matter_count = len(src)

    def forward(self, x: torch.Tensor,
                memory_context: torch.Tensor | None = None) -> torch.Tensor:
        batch, steps, width = x.shape
        if width != self.columns * self.channels:
            raise ValueError("thought latent width must equal 512 columns × cortical channels")
        sequence = x.reshape(batch, steps, self.channels, *self.shape)
        memory_sequence = None
        if memory_context is not None:
            if memory_context.shape != x.shape:
                raise ValueError("memory_context must match the cortical latent shape [B,T,2048]")
            memory_grid = memory_context.reshape(batch, steps, self.channels, *self.shape)
            memory_sequence = memory_grid * self.memory_face_mask.to(
                device=memory_grid.device, dtype=memory_grid.dtype
            )

        kernel = ternary_ste(self.conv_weight) * self.cross_mask.to(self.conv_weight.device)
        edge_weight = ternary_ste(self.white_matter_weights).transpose(0, 1)
        voltage = torch.zeros_like(sequence[:, 0])
        previous_spikes = torch.zeros_like(voltage)
        outputs = []

        # The input latent occupies the full 3D cortical lattice. Retrieved
        # permanent-memory context is separately injected only through Z=6..7.
        for tick in range(steps):
            local = F.conv3d(previous_spikes, kernel.to(dtype=previous_spikes.dtype),
                             padding=1)
            flat = previous_spikes.reshape(batch, self.channels, self.columns)
            source = flat.index_select(2, self.src_idx)
            messages = source * edge_weight.to(dtype=source.dtype).unsqueeze(0)
            destinations = self.dst_idx.view(1, 1, -1).expand(
                batch, self.channels, self.dst_idx.numel()
            )
            white_matter = torch.zeros_like(flat).scatter_add(2, destinations, messages)
            white_matter = white_matter.reshape(batch, self.channels, *self.shape)

            current = sequence[:, tick] + local + white_matter
            if memory_sequence is not None:
                current = current + memory_sequence[:, tick]
            voltage = 0.85 * voltage + current
            spikes = lif_spike(voltage - 1.0)
            voltage = voltage - spikes.detach()
            previous_spikes = spikes
            outputs.append(sequence[:, tick] + spikes)

        result = torch.stack(outputs, dim=1)
        return result.reshape(batch, steps, width)


class CorticalThoughtCore(nn.Module):
    def __init__(self, d_model: int = 2048, budget: int = 1_150_000_000,
                 stages: int = 24, sparse_banks: int = 8, top_k: int = 2,
                 min_thought_ticks: int = 1, max_thought_ticks: int = 16,
                 certainty_target: float = 0.75) -> None:
        super().__init__()
        self.d_model, self.stages = int(d_model), int(stages)
        self.sparse_banks, self.top_k = int(sparse_banks), int(top_k)
        self.min_thought_ticks = int(min_thought_ticks)
        self.max_thought_ticks = int(max_thought_ticks)
        self.certainty_target = float(certainty_target)
        if not (1 <= self.min_thought_ticks <= self.max_thought_ticks <= 16):
            raise ValueError("thought ticks must satisfy 1 <= min <= max <= 16")
        if not 0.0 <= self.certainty_target <= 1.0:
            raise ValueError("certainty_target must be in [0,1]")
        self.voxel_stages = nn.ModuleList(CorticalVoxelStage() for _ in range(self.stages))
        self.router = nn.Linear(self.d_model, self.sparse_banks, bias=True)
        self.bank_weights = nn.Parameter(
            torch.empty(self.sparse_banks, self.d_model, self.d_model)
        )
        nn.init.normal_(self.bank_weights, mean=0.0, std=0.02)
        fixed = (
            self.stages * (4 * 4 * 3 * 3 * 3 + 666 * 4)
            + self.sparse_banks * self.d_model * self.d_model
            + self.sparse_banks * self.d_model + self.sparse_banks
        )
        self.fixed_parameter_count = fixed
        self.refiner = BudgetedMLP(self.d_model, int(budget) - fixed, depth=self.stages)

    def forward(self, latent: torch.Tensor,
                memory_context: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        x = latent
        for index in range(self.stages):
            x = self.voxel_stages[index](
                x, memory_context if index == 0 else None
            )
            x = self.refiner.forward_stage(index, x)
        # Recurrent cortical-bank feedback supplies 1..16 adaptive internal
        # thought ticks after the 24-stage 3D cortical pass. Each batch member
        # freezes independently once its router certainty reaches the target.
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
            "bank_scores": scores,
            "selected_banks": selected,
            "certainty": certainty,
            "thought_ticks": thought_ticks,
            "critic_uncertainty": critic_uncertainty,
            "halted": halted_at.gt(0),
        }

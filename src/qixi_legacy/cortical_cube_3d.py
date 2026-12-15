"""3D cortical lattice with ternary shared kernels and sparse white-matter links.

The portable backend uses NumPy arrays and vectorized tensor operations. An
optional PyTorch backend uses Conv3d and a straight-through ternary estimator.
The spike percentage is an activity metric, not a measurement of electrical
power or a guarantee that inactive voxels consume zero CPU cycles.
"""
from __future__ import annotations

from collections import deque
from typing import Any, Iterable

import numpy as np


class CorticalCube3D:
    """3D lattice of cortical columns with LIF dynamics.

    Tensor layout is (batch, channels, X, Y, Z). The default cube has 512
    columns (8x8x8) and 16 channels per column.
    """

    def __init__(
        self,
        shape: tuple[int, int, int] = (8, 8, 8),
        channels: int = 16,
        *,
        shortcut_fraction: float = 0.05,
        neighborhood: int = 6,
        threshold: float = 1.0,
        beta: float = 0.85,
        seed: int = 17,
        backend: str = "numpy",
    ) -> None:
        self.shape = tuple(int(v) for v in shape)
        if len(self.shape) != 3 or any(v < 4 for v in self.shape):
            raise ValueError("shape must contain three dimensions, each at least 4")
        self.channels = int(channels)
        if self.channels < 1:
            raise ValueError("channels must be positive")
        if neighborhood not in (6, 26):
            raise ValueError("neighborhood must be either 6 or 26")
        if not 0.0 <= shortcut_fraction <= 0.25:
            raise ValueError("shortcut_fraction must be in [0, 0.25]")
        self.neighborhood = int(neighborhood)
        self.shortcut_fraction = float(shortcut_fraction)
        self.threshold = float(threshold)
        self.beta = float(beta)
        # Channel normalization prevents runaway recurrent amplification.
        self.local_gain = 1.0 / max(1, self.channels)
        self.shortcut_gain = 1.0 / max(1, self.channels)
        self.seed = int(seed)
        self.backend_requested = str(backend).lower()
        if self.backend_requested not in {"numpy", "torch", "auto"}:
            raise ValueError("backend must be numpy, torch or auto")

        self.columns = int(np.prod(self.shape))
        self.rng = np.random.default_rng(self.seed)
        self.zone_masks, self.zone_ids = self._make_zones()
        self.local_mask = self._make_local_mask()
        self.master_weights = self.rng.normal(
            0.0, 0.7, size=(self.channels, self.channels, 3, 3, 3)
        ).astype(np.float32)
        self.ternary_weights = np.where(
            self.master_weights >= 0.5, 1,
            np.where(self.master_weights <= -0.5, -1, 0)
        ).astype(np.int8)
        self.ternary_weights *= self.local_mask[None, None, :, :, :]

        self.src_idx, self.dst_idx, self.shortcut_weights = self._make_shortcuts()
        self.local_spatial_edges = self._count_local_spatial_edges()
        self.sparse_spatial_connections = self.local_spatial_edges + len(self.src_idx)
        self.parameter_count = int(np.count_nonzero(self.local_mask) * self.channels**2
                                   + len(self.src_idx))
        self.ternary_weight_bytes = int((2 * self.parameter_count + 7) // 8)
        self.dense_baseline_parameters = self.columns * self.columns
        self.dense_baseline_weight_bytes = self.dense_baseline_parameters * 4

        self.backend = "numpy"
        self._torch = None
        self._torch_functional = None
        self._torch_master = None
        self._torch_mask = None
        self._torch_membrane = None
        self._torch_spikes = None
        if self.backend_requested in {"torch", "auto"}:
            try:
                import torch
                import torch.nn.functional as torch_functional
                self._torch = torch
                self._torch_functional = torch_functional
                self.backend = "torch"
                self._init_torch()
            except ImportError:
                if self.backend_requested == "torch":
                    raise RuntimeError("PyTorch backend requested but torch is not installed")
        if self.backend == "numpy":
            # The NumPy runtime only needs quantized values; release the FP32
            # master array instead of retaining an unused dense precision copy.
            self.master_weights = None
        self.membrane = np.zeros((1, self.channels, *self.shape), dtype=np.float32)
        self.spikes = np.zeros_like(self.membrane)
        self.tick_count = 0
        self._last_pose: tuple[int, int] | None = None
        self._last_energy: float | None = None
        self._last_objects: set[str] = set()
        self.last_active_spike_pct = 0.0
        self.last_active_columns = 0
        self.last_local_ops = 0
        self.last_shortcut_ops = 0

    def _make_zones(self) -> tuple[dict[str, np.ndarray], np.ndarray]:
        x_size, y_size, z_size = self.shape
        xx, yy, zz = np.indices(self.shape)
        x_low = max(1, x_size // 4)
        x_high = min(x_size - 2, (3 * x_size) // 4 - 1)
        masks = {
            "sensory": zz <= 1,
            "reasoning": ((zz >= 2) & (zz <= min(5, z_size - 3))
                          & (xx >= x_low) & (xx <= x_high)),
            "planner_affect": (xx <= 1) | (xx >= x_size - 2),
            "memory": zz >= z_size - 2,
        }
        # Assign each voxel to one zone for shortcut stratification. The visible
        # zone masks may overlap at their intersections; zone_ids are exclusive.
        zone_ids = np.full(self.shape, 4, dtype=np.int8)
        zone_ids[masks["planner_affect"]] = 2
        zone_ids[masks["reasoning"]] = 1
        zone_ids[masks["memory"]] = 3
        zone_ids[masks["sensory"]] = 0
        return masks, zone_ids.reshape(-1)

    def _make_local_mask(self) -> np.ndarray:
        mask = np.zeros((3, 3, 3), dtype=np.int8)
        if self.neighborhood == 6:
            mask[1, 1, 1] = 1
            mask[0, 1, 1] = mask[2, 1, 1] = 1
            mask[1, 0, 1] = mask[1, 2, 1] = 1
            mask[1, 1, 0] = mask[1, 1, 2] = 1
        else:
            mask[:, :, :] = 1
        return mask

    def _flat(self, point: tuple[int, int, int]) -> int:
        x, y, z = point
        return (x * self.shape[1] + y) * self.shape[2] + z

    def _make_shortcuts(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Build deterministic 5%-of-directed-26-neighbour-budget shortcuts."""
        x_size, y_size, z_size = self.shape
        target = max(4, int(round(self.columns * 26 * self.shortcut_fraction)))
        mid_x, mid_y = x_size // 2, y_size // 2
        mid_z = max(2, min(z_size - 3, z_size // 2))

        # A guaranteed 3-shortcut route: sensory corner -> side lobe ->
        # reasoning core -> memory corner. Its route length is measured by BFS.
        required = [
            (self._flat((0, 0, 0)), self._flat((0, mid_y, mid_z))),
            (self._flat((0, mid_y, mid_z)), self._flat((mid_x, mid_y, mid_z))),
            (self._flat((mid_x, mid_y, mid_z)), self._flat((x_size - 1, y_size - 1, z_size - 1))),
            (self._flat((mid_x, mid_y, 0)), self._flat((mid_x, mid_y, mid_z))),
            (self._flat((mid_x, mid_y, mid_z)), self._flat((mid_x, mid_y, z_size - 1))),
        ]
        pairs: list[tuple[int, int]] = []
        seen: set[tuple[int, int]] = set()
        for pair in required:
            if pair[0] != pair[1] and pair not in seen:
                pairs.append(pair)
                seen.add(pair)

        # Sample cross-zone, non-local directed pairs. Construction is one-time;
        # propagation itself uses gather/index-select and scatter operations.
        attempts = 0
        while len(pairs) < target and attempts < 40:
            batch = max(256, (target - len(pairs)) * 8)
            src = self.rng.integers(0, self.columns, size=batch)
            dst = self.rng.integers(0, self.columns, size=batch)
            sx = src // (y_size * z_size)
            sy = (src // z_size) % y_size
            sz = src % z_size
            dx = dst // (y_size * z_size)
            dy = (dst // z_size) % y_size
            dz = dst % z_size
            distance = np.abs(sx - dx) + np.abs(sy - dy) + np.abs(sz - dz)
            valid = ((src != dst) & (distance >= 4)
                     & (self.zone_ids[src] != self.zone_ids[dst]))
            candidates = np.stack((src[valid], dst[valid]), axis=1)
            for s, d in candidates:
                pair = (int(s), int(d))
                if pair not in seen:
                    pairs.append(pair)
                    seen.add(pair)
                    if len(pairs) >= target:
                        break
            attempts += 1

        pair_array = np.asarray(pairs, dtype=np.int64)
        if pair_array.size == 0:
            pair_array = np.empty((0, 2), dtype=np.int64)
        return (pair_array[:, 0], pair_array[:, 1],
                self.rng.choice(np.asarray([-1, 1], dtype=np.int8), size=len(pair_array)))

    def _count_local_spatial_edges(self) -> int:
        x, y, z = self.shape
        # Directed 6-neighbour edges. A 26-neighbour lattice is counted exactly
        # by enumerating its offset stencil once, not by allocating dense weights.
        if self.neighborhood == 6:
            return 2 * ((x - 1) * y * z + x * (y - 1) * z + x * y * (z - 1))
        xx, yy, zz = np.indices(self.shape)
        count = 0
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    if dx == dy == dz == 0:
                        continue
                    count += int(
                        ((xx + dx >= 0) & (xx + dx < x)
                         & (yy + dy >= 0) & (yy + dy < y)
                         & (zz + dz >= 0) & (zz + dz < z)).sum()
                    )
        return count

    def _init_torch(self) -> None:
        torch = self._torch
        self._torch_master = torch.nn.Parameter(
            torch.as_tensor(self.master_weights, dtype=torch.float32)
        )
        self._torch_mask = torch.as_tensor(self.local_mask, dtype=torch.float32)[None, None]
        self._torch_membrane = torch.zeros((1, self.channels, *self.shape), dtype=torch.float32)
        self._torch_spikes = torch.zeros_like(self._torch_membrane)

    def ternary_ste_weights(self):
        """Return {-1,0,+1} Conv3d weights with a straight-through gradient."""
        if self.backend != "torch":
            raise RuntimeError("ternary_ste_weights is available only with backend='torch'")
        torch = self._torch
        quantized = torch.where(
            self._torch_master >= 0.5, 1.0,
            torch.where(self._torch_master <= -0.5, -1.0, 0.0)
        )
        straight_through = self._torch_master + (quantized - self._torch_master).detach()
        return straight_through * self._torch_mask

    def stimulus(self, zone: str, amplitude: float = 0.5,
                 channel: int = 0) -> np.ndarray:
        if zone not in self.zone_masks:
            raise ValueError(f"unknown zone: {zone}")
        if not 0 <= channel < self.channels:
            raise ValueError("channel is out of range")
        mask = self.zone_masks[zone]
        coords = np.argwhere(mask)
        tensor = np.zeros((1, self.channels, *self.shape), dtype=np.float32)
        if coords.size:
            x, y, z = coords[len(coords) // 2]
            tensor[0, channel, int(x), int(y), int(z)] = float(amplitude)
        return tensor

    def encode_observation(self, observation: dict[str, Any],
                           surprise: float = 0.0) -> np.ndarray:
        """Encode spatial *events* on the sensory face, not repeated static values."""
        x_size, y_size, z_size = self.shape
        tensor = np.zeros((1, self.channels, *self.shape), dtype=np.float32)
        position = observation.get("position", {})
        x = int(round(float(position.get("x", 0)))) % x_size
        y = int(round(float(position.get("y", 0)))) % y_size
        pose = (x, y)
        if pose != self._last_pose:
            tensor[0, 0, x, y, 0] = 0.75
        energy = float(observation.get("energy", 0.0))
        if self._last_energy is not None:
            energy_delta = min(1.0, abs(energy - self._last_energy) * 8.0)
            if energy_delta > 0.02:
                tensor[0, 1, x, y, min(1, z_size - 1)] = energy_delta
        objects = observation.get("objects", [])
        present = {str(item.get("id", "unknown")) for item in objects}
        for item in objects:
            object_id = str(item.get("id", "unknown"))
            p = item.get("position", {})
            ox = int(round(float(p.get("x", 0)))) % x_size
            oy = int(round(float(p.get("y", 0)))) % y_size
            if object_id not in self._last_objects:
                tensor[0, 2, ox, oy, 0] = 0.75
            distance = float(item.get("distance", 0.0))
            tensor[0, 3, ox, oy, min(1, z_size - 1)] = (
                min(1.0, distance / max(x_size, y_size)) * 0.15
            )
        if surprise > 0:
            tensor[0, 4, x, y, 1 if z_size > 1 else 0] = max(
                0.0, min(1.0, float(surprise))
            )
        self._last_pose = pose
        self._last_energy = energy
        self._last_objects = present
        return tensor

    def _numpy_local_messages(self, spikes: np.ndarray) -> np.ndarray:
        if not np.any(spikes):
            return np.zeros_like(spikes)
        x_size, y_size, z_size = self.shape
        padded = np.pad(spikes, ((0, 0), (0, 0), (1, 1), (1, 1), (1, 1)))
        output = np.zeros_like(spikes)
        if self.neighborhood == 6:
            offsets = ((0, 0, 0), (-1, 0, 0), (1, 0, 0),
                       (0, -1, 0), (0, 1, 0), (0, 0, -1), (0, 0, 1))
        else:
            offsets = tuple((dx, dy, dz)
                            for dx in (-1, 0, 1)
                            for dy in (-1, 0, 1)
                            for dz in (-1, 0, 1))
        for dx, dy, dz in offsets:
            if not self.local_mask[dx + 1, dy + 1, dz + 1]:
                continue
            block = padded[:, :, 1 + dx:1 + dx + x_size,
                           1 + dy:1 + dy + y_size,
                           1 + dz:1 + dz + z_size]
            kernel = self.ternary_weights[:, :, dx + 1, dy + 1, dz + 1]
            output += np.einsum("bcxyz,oc->boxyz", block, kernel, optimize=True)
        return output * self.local_gain

    def _numpy_white_matter(self, spikes: np.ndarray) -> np.ndarray:
        if not np.any(spikes) or len(self.src_idx) == 0:
            return np.zeros_like(spikes)
        batch = spikes.shape[0]
        flat = spikes.reshape(batch, self.channels, self.columns)
        output = np.zeros_like(flat)
        positive = self.shortcut_weights > 0
        negative = self.shortcut_weights < 0
        batch_ids = np.arange(batch)[:, None, None]
        channel_ids = np.arange(self.channels)[None, :, None]
        if positive.any():
            indices = (batch_ids, channel_ids, self.dst_idx[positive][None, None, :])
            np.add.at(output, indices, flat[:, :, self.src_idx[positive]])
        if negative.any():
            indices = (batch_ids, channel_ids, self.dst_idx[negative][None, None, :])
            np.add.at(output, indices, -flat[:, :, self.src_idx[negative]])
        return output.reshape((batch, self.channels, *self.shape)) * self.shortcut_gain

    def step(self, inputs: np.ndarray | Any | None = None) -> dict[str, Any]:
        if inputs is None:
            current = np.zeros((1, self.channels, *self.shape), dtype=np.float32)
        else:
            current = np.asarray(inputs, dtype=np.float32)
            if current.ndim == 4:
                current = current[None, ...]
            if current.shape[1:] != (self.channels, *self.shape):
                raise ValueError(f"input must have shape (B,{self.channels},{self.shape})")

        if self.backend == "numpy" and not np.any(current) and not np.any(self.spikes):
            if np.any(self.membrane):
                self.membrane *= self.beta
                if float(np.max(np.abs(self.membrane))) < 1e-6:
                    self.membrane.fill(0.0)
            self.tick_count += 1
            self.last_active_columns = 0
            self.last_active_spike_pct = 0.0
            self.last_local_ops = 0
            self.last_shortcut_ops = 0
            return self.telemetry()

        if self.backend == "torch":
            torch = self._torch
            value = torch.as_tensor(current, dtype=torch.float32)
            if value.shape[0] != 1:
                raise ValueError("torch backend currently supports batch size 1")
            weights = self.ternary_ste_weights()
            local = self._torch_functional.conv3d(self._torch_spikes, weights, padding=1) * self.local_gain
            flat = self._torch_spikes.flatten(2)
            src = torch.as_tensor(self.src_idx, dtype=torch.long)
            dst = torch.as_tensor(self.dst_idx, dtype=torch.long)
            w = torch.as_tensor(self.shortcut_weights, dtype=torch.int8)
            gathered = flat.index_select(2, src)
            signed = torch.where(w.view(1, 1, -1) > 0, gathered,
                                 torch.where(w.view(1, 1, -1) < 0, -gathered,
                                             torch.zeros_like(gathered)))
            scatter_index = dst.view(1, 1, -1).expand(1, self.channels, -1)
            shortcut_flat = torch.zeros_like(flat).scatter_add(2, scatter_index, signed)
            shortcut = shortcut_flat.reshape((1, self.channels, *self.shape)) * self.shortcut_gain
            self._torch_membrane = self.beta * self._torch_membrane + value + local + shortcut
            fired = self._torch_membrane.abs() >= self.threshold
            self._torch_spikes = torch.where(fired, torch.sign(self._torch_membrane),
                                             torch.zeros_like(self._torch_membrane))
            self._torch_membrane = torch.where(fired, torch.zeros_like(self._torch_membrane),
                                               self._torch_membrane)
            self.spikes = self._torch_spikes.detach().cpu().numpy()
            self.membrane = self._torch_membrane.detach().cpu().numpy()
        else:
            local = self._numpy_local_messages(self.spikes)
            shortcut = self._numpy_white_matter(self.spikes)
            self.membrane = self.beta * self.membrane + current + local + shortcut
            fired = np.abs(self.membrane) >= self.threshold
            self.spikes = np.where(fired, np.sign(self.membrane), 0.0).astype(np.float32)
            self.membrane = np.where(fired, 0.0, self.membrane).astype(np.float32)

        self.tick_count += 1
        active_units = int(np.count_nonzero(self.spikes))
        total_units = int(self.spikes.size)
        active_voxels = int(np.count_nonzero(np.any(self.spikes[0] != 0, axis=0)))
        self.last_active_columns = active_voxels
        self.last_active_spike_pct = 100.0 * active_units / max(1, total_units)
        self.last_local_ops = int(self.local_spatial_edges * self.channels**2)
        self.last_shortcut_ops = int(len(self.src_idx) * self.channels)
        return self.telemetry()

    def telemetry(self) -> dict[str, Any]:
        return {
            "backend": self.backend,
            "tensor_shape": [1, self.channels, *self.shape],
            "cortical_columns": self.columns,
            "channels": self.channels,
            "active_spikes": int(np.count_nonzero(self.spikes)),
            "total_neuron_units": int(self.spikes.size),
            "active_spike_pct": round(self.last_active_spike_pct, 6),
            "active_columns": self.last_active_columns,
            "silent_spike_pct": round(100.0 - self.last_active_spike_pct, 6),
            "tick_count": self.tick_count,
            "local_spatial_edges": self.local_spatial_edges,
            "white_matter_shortcuts": int(len(self.src_idx)),
            "sparse_spatial_connections": self.sparse_spatial_connections,
            "dense_column_connections": self.dense_baseline_parameters,
            "connection_reduction_pct": round(
                100.0 * (1.0 - self.sparse_spatial_connections /
                         max(1, self.dense_baseline_parameters)), 6
            ),
            "parameter_count": self.parameter_count,
            "theoretical_ternary_weight_bytes_2bit_packed": self.ternary_weight_bytes,
            "actual_ternary_kernel_array_bytes": int(self.ternary_weights.nbytes),
            "shortcut_weight_array_bytes": int(self.shortcut_weights.nbytes),
            "shortcut_index_array_bytes": int(self.src_idx.nbytes + self.dst_idx.nbytes),
            "actual_numpy_weight_and_index_bytes": int(
                self.ternary_weights.nbytes + self.shortcut_weights.nbytes
                + self.src_idx.nbytes + self.dst_idx.nbytes
                + (self.master_weights.nbytes if self.master_weights is not None else 0)
            ),
            "state_buffer_bytes": int(self.membrane.nbytes + self.spikes.nbytes),
            "dense_fp32_weight_bytes": self.dense_baseline_weight_bytes,
            "local_channel_ops_per_tick_upper_bound": self.last_local_ops,
            "white_matter_channel_ops_per_tick_upper_bound": self.last_shortcut_ops,
            "local_message_gain": self.local_gain,
            "white_matter_message_gain": self.shortcut_gain,
            "torch_ste_available": self.backend == "torch",
        }

    def shortest_path_hops(self, start: tuple[int, int, int],
                           goal: tuple[int, int, int], *,
                           include_shortcuts: bool = True) -> int | None:
        start_idx, goal_idx = self._flat(start), self._flat(goal)
        if start_idx == goal_idx:
            return 0
        x_size, y_size, z_size = self.shape
        adjacency: list[list[int]] = [[] for _ in range(self.columns)]
        offsets = ((-1, 0, 0), (1, 0, 0), (0, -1, 0), (0, 1, 0),
                   (0, 0, -1), (0, 0, 1))
        for x in range(x_size):
            for y in range(y_size):
                for z in range(z_size):
                    source = self._flat((x, y, z))
                    for dx, dy, dz in offsets:
                        point = (x + dx, y + dy, z + dz)
                        if (0 <= point[0] < x_size and 0 <= point[1] < y_size
                                and 0 <= point[2] < z_size):
                            adjacency[source].append(self._flat(point))
        if include_shortcuts:
            for source, destination in zip(self.src_idx, self.dst_idx):
                adjacency[int(source)].append(int(destination))
        distance = [-1] * self.columns
        distance[start_idx] = 0
        queue = deque([start_idx])
        while queue:
            source = queue.popleft()
            for destination in adjacency[source]:
                if distance[destination] < 0:
                    distance[destination] = distance[source] + 1
                    if destination == goal_idx:
                        return distance[destination]
                    queue.append(destination)
        return None

    def cube_points(self) -> dict[str, list[Any]]:
        x, y, z = np.indices(self.shape)
        active = np.any(self.spikes[0] != 0, axis=0)
        return {
            "x": x.reshape(-1).astype(int).tolist(),
            "y": y.reshape(-1).astype(int).tolist(),
            "z": z.reshape(-1).astype(int).tolist(),
            "active": active.reshape(-1).astype(bool).tolist(),
            "zone": self.zone_ids.astype(int).tolist(),
        }

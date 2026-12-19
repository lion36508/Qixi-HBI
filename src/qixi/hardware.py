"""Hardware detection + mode selection (blueprint: CPU/T4/TPU division).

CPU  -> audit / pack / exams (no heavy backprop)
CUDA -> ignition: first 100-1000 steps, debug, adversarial tests
TPU  -> marathon: torch_xla static-shape rotating-block training
Peak-memory discipline: <13.5 GiB on 16 GiB devices, asserted where the
runtime exposes a measurement; never promised where it cannot be measured.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

PEAK_MEMORY_BUDGET_BYTES = int(13.5 * 1024 ** 3)
DEVICE_MEMORY_BYTES = 16 * 1024 ** 3
ROTATION_WINDOWS = ("sensory_jepa", "memory_priors", "cortex_0_7",
                    "cortex_8_15", "cortex_16_23", "planner_affect")
STATIC_TRAIN_TICKS = 4


@dataclass(frozen=True)
class HardwareMode:
    device_kind: str  # "cpu" | "cuda" | "tpu"
    mode: str         # "audit" | "ignition" | "marathon"
    device_name: str
    total_memory_bytes: int | None
    detail: str


def detect_hardware(torch_module: Any = None) -> HardwareMode:
    if torch_module is None:
        import torch as torch_module  # noqa: N813
    torch = torch_module
    # TPU first: torch_xla / torch_tpu register an accelerator type.
    try:
        accelerator = torch.accelerator.current_accelerator(check_available=True)
        accel_type = "" if accelerator is None else str(accelerator.type).lower()
    except Exception:
        accel_type = ""
    if accel_type == "tpu":
        total = None
        try:
            _free, total = torch.accelerator.get_memory_info()
        except Exception:
            pass
        return HardwareMode("tpu", "marathon", "TPU (torch_xla/torch_tpu)",
                            int(total) if total else None,
                            "static-shape rotating-block marathon training")
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        return HardwareMode("cuda", "ignition", str(props.name),
                            int(props.total_memory),
                            "live ignition/debug; rotating windows mandatory, "
                            "no full FP32 AdamW")
    return HardwareMode("cpu", "audit", "CPU", None,
                        "Step-0 audit, voxel world, sleep consolidation, "
                        "packing, exams; no heavy backprop")


def assert_peak_within_budget(peak_bytes: int | None, *,
                              budget: int = PEAK_MEMORY_BUDGET_BYTES) -> None:
    """Hard-fail on a measured peak above budget; unmeasured stays honest."""
    if peak_bytes is None:
        return
    if int(peak_bytes) > int(budget):
        raise MemoryError(
            f"measured peak {peak_bytes / 1024**3:.2f} GiB exceeds the "
            f"blueprint budget {budget / 1024**3:.2f} GiB on a 16 GiB device; "
            "stop and fix memory before continuing (no silent OOM roulette)")

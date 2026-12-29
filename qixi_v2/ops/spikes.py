"""Surrogate-gradient LIF spike, reused from v1."""
from torch import Tensor

from src.qixi.ops_3d_lowbit import SurrogateSpike, assert_finite_no_sync, lif_spike


def spike(voltage: Tensor, threshold: float = 1.0, slope: float = 4.0) -> Tensor:
    return lif_spike(voltage - threshold, slope)


__all__ = ["spike", "lif_spike", "SurrogateSpike", "assert_finite_no_sync"]

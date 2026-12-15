"""Backward-compatible imports for the portable QIXI-HBI simulator.

The shared simulator implementation lives in :mod:`src.spatial_world` so the
trainable QIXI-2B engine does not depend on the legacy HBI package.
"""
from src.spatial_world import SpatialLifeWorld, WorldObject

__all__ = ["SpatialLifeWorld", "WorldObject"]

"""Portable QIXI-HBI cognitive-architecture prototype."""
from .brain import QixiBrain
from .world import SpatialLifeWorld
from .cortical_cube_3d import CorticalCube3D

__all__ = ["QixiBrain", "SpatialLifeWorld", "CorticalCube3D"]

"""The active QIXI engine has one canonical package root."""
from __future__ import annotations

import importlib.util


def test_active_qixi_package_exports_the_trainable_model_and_runtime():
    from src.qixi import QixiAgentRuntime, QixiNet2B

    assert QixiNet2B.__name__ == "QixiNet2B"
    assert QixiAgentRuntime.__name__ == "QixiAgentRuntime"


def test_legacy_demo_is_isolated_and_old_duplicate_model_package_is_gone():
    from src.qixi_legacy import QixiBrain
    from src.qixi_legacy.world import SpatialLifeWorld

    assert QixiBrain.__name__ == "QixiBrain"
    assert SpatialLifeWorld.__module__ == "src.spatial_world"
    assert importlib.util.find_spec("src.qixi2b") is None


def test_qixi_world_and_shared_world_are_the_same_canonical_simulator():
    from src.qixi.world import SpatialLifeWorld as QixiWorld
    from src.spatial_world import SpatialLifeWorld as SharedWorld

    assert QixiWorld is SharedWorld

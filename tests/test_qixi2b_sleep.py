"""Memory-bounded Fisher/EWC helper tests."""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from src.qixi2b.sleep_cycle import FisherConsolidator


def test_fisher_consolidator_uses_cpu_bf16_anchors_and_updates():
    model = torch.nn.Linear(4, 3)
    consolidation = FisherConsolidator(model, decay=0.5)
    assert all(t.device.type == "cpu" for t in consolidation.anchor.values())
    assert all(t.dtype == torch.bfloat16 for t in consolidation.anchor.values())
    x = torch.randn(2, 4)
    model(x).square().mean().backward()
    consolidation.observe_gradients(model)
    penalty = consolidation.penalty(model)
    assert penalty.ndim == 0
    assert torch.isfinite(penalty)
    assert consolidation.consolidate_anchor(model) == len(consolidation.anchor)

"""PyTorch Distributed Checkpoint save/load smoke test on one CPU rank."""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
dist = torch.distributed

from src.qixi2b.train_utils import (
    load_dcp_model_checkpoint,
    save_dcp_model_checkpoint,
)


def test_dcp_model_checkpoint_roundtrip_one_rank(tmp_path):
    if not dist.is_available() or not dist.is_gloo_available():
        pytest.skip("CPU Gloo backend is not available")
    if dist.is_initialized():
        pytest.skip("Another test already initialized a process group")

    rendezvous = tmp_path / "gloo-rendezvous"
    dist.init_process_group(
        backend="gloo",
        init_method=f"file://{rendezvous}",
        rank=0,
        world_size=1,
    )
    try:
        torch.manual_seed(11)
        original = torch.nn.Linear(5, 3)
        expected = {name: tensor.detach().clone()
                    for name, tensor in original.state_dict().items()}

        optimizer = torch.optim.AdamW(original.parameters(), lr=0.01)
        loss = original(torch.randn(2, 5)).square().mean()
        loss.backward()
        optimizer.step()
        expected = {name: tensor.detach().clone()
                    for name, tensor in original.state_dict().items()}
        checkpoint = save_dcp_model_checkpoint(
            original, tmp_path / "dcp", step=17, optimizer=optimizer
        )
        assert (checkpoint / ".metadata").exists()

        restored = torch.nn.Linear(5, 3)
        restored_optimizer = torch.optim.AdamW(restored.parameters(), lr=0.01)
        with torch.no_grad():
            for parameter in restored.parameters():
                parameter.zero_()
        step = load_dcp_model_checkpoint(restored, checkpoint, restored_optimizer)

        assert step == 17
        for name, tensor in restored.state_dict().items():
            assert torch.equal(tensor, expected[name])
        assert len(restored_optimizer.state) == len(optimizer.state)
        for restored_state in restored_optimizer.state.values():
            assert "exp_avg" in restored_state and "exp_avg_sq" in restored_state

        # Exporters may load model-only from checkpoints that also contain optimizer keys.
        weights_only = torch.nn.Linear(5, 3)
        step_only = load_dcp_model_checkpoint(weights_only, checkpoint)
        assert step_only == 17
        for name, tensor in weights_only.state_dict().items():
            assert torch.equal(tensor, expected[name])
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()

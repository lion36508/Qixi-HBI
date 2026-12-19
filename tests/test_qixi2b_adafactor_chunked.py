"""FactoredAdafactor must not materialize full-size FP32 copies per tensor.

Before this fix one optimizer step on a BF16 matrix built, in sequence,
FP32 copies of the gradient, its square, the factored variance estimate,
its square root, the update, the updated weights, and an int32 noise
tensor for stochastic rounding. The largest 2B tensor has 37.5M elements
(memory.fast_weight_net stages, 2048x18310), so one FP32 copy is 143 MiB
and the live transient set was roughly 0.7-1 GiB of HBM on top of the
resident weights and the active window's gradients, against the 16 GB
single-chip budget. The step now streams fixed-size row chunks: same
Adafactor math (factored row/col variance, RMS clipping, weight decay,
stochastic BF16 rounding), bounded transient workspace independent of
tensor size.
"""
import torch
from torch.profiler import ProfilerActivity, profile

from src.qixi.xla_training import FactoredAdafactor


def _reference_step(param, grad, state, *, lr, beta2_decay=0.8, eps=1e-30,
                    clip_threshold=1.0, weight_decay=0.0):
    """Whole-tensor Adafactor math (the pre-chunking specification)."""
    state["step"] = state.get("step", 0) + 1
    beta2 = 1.0 - float(state["step"]) ** (-beta2_decay)
    g = grad.detach().float()
    if param.ndim >= 2:
        matrix = g.reshape(param.numel() // param.shape[-1], param.shape[-1])
        squared = matrix.square().add_(eps)
        row = squared.mean(dim=1)
        col = squared.mean(dim=0)
        if "row_var" not in state:
            state["row_var"] = torch.zeros_like(row)
            state["col_var"] = torch.zeros_like(col)
        state["row_var"].mul_(beta2).add_(row, alpha=1.0 - beta2)
        state["col_var"].mul_(beta2).add_(col, alpha=1.0 - beta2)
        normalizer = state["row_var"].mean().clamp_min(eps)
        estimate = (
            state["row_var"].unsqueeze(1) * state["col_var"].unsqueeze(0)
            / normalizer
        ).clamp_min(eps)
        update = (matrix / estimate.sqrt()).reshape_as(param)
    else:
        squared = g.square().add_(eps)
        if "exp_avg_sq" not in state:
            state["exp_avg_sq"] = torch.zeros_like(param, dtype=torch.float32)
        state["exp_avg_sq"].mul_(beta2).add_(squared, alpha=1.0 - beta2)
        update = g / state["exp_avg_sq"].clamp_min(eps).sqrt()
    update_rms = update.square().mean().sqrt().clamp_min(eps)
    update = update / (update_rms / clip_threshold).clamp_min(1.0)
    if weight_decay:
        param.mul_(1.0 - lr * weight_decay)
    param.add_(update.to(dtype=param.dtype), alpha=-lr)
    return state


def test_chunked_matrix_step_matches_whole_tensor_math_across_chunks():
    # 300x9000 crosses the chunk boundary (rows are streamed in blocks).
    torch.manual_seed(7)
    initial = torch.randn(300, 9000) * 0.02
    grads = [torch.randn(300, 9000) * scale for scale in (0.5, 2.0)]
    param = torch.nn.Parameter(initial.clone())
    optimizer = FactoredAdafactor(
        [param], lr=0.01, clip_threshold=0.05, weight_decay=0.1)
    reference = initial.clone()
    ref_state = {}
    for grad in grads:
        param.grad = grad.clone()
        optimizer.step()
        _reference_step(
            reference, grad, ref_state,
            lr=0.01, clip_threshold=0.05, weight_decay=0.1)
        torch.testing.assert_close(param.detach(), reference,
                                   rtol=1e-5, atol=1e-7)
    state = optimizer.state[param]
    torch.testing.assert_close(state["row_var"], ref_state["row_var"],
                               rtol=1e-5, atol=1e-9)
    torch.testing.assert_close(state["col_var"], ref_state["col_var"],
                               rtol=1e-5, atol=1e-9)
    assert state["step"] == 2


def test_chunked_vector_step_matches_whole_tensor_math_across_chunks():
    torch.manual_seed(11)
    initial = torch.randn(2_500_000) * 0.02
    grad = torch.randn(2_500_000)
    param = torch.nn.Parameter(initial.clone())
    optimizer = FactoredAdafactor([param], lr=0.01, clip_threshold=0.05)
    param.grad = grad.clone()
    optimizer.step()
    reference = initial.clone()
    ref_state = _reference_step(
        reference, grad, {}, lr=0.01, clip_threshold=0.05)
    torch.testing.assert_close(param.detach(), reference,
                               rtol=1e-5, atol=1e-7)
    torch.testing.assert_close(
        optimizer.state[param]["exp_avg_sq"], ref_state["exp_avg_sq"],
        rtol=1e-6, atol=1e-9)


def test_bf16_chunked_step_moves_weights_by_expected_amount():
    # Sub-spacing BF16 updates must still accumulate in expectation.
    torch.manual_seed(3)
    param = torch.nn.Parameter(
        torch.full((512, 8192), 0.02, dtype=torch.bfloat16))
    optimizer = FactoredAdafactor([param], lr=1e-4)
    for _ in range(20):
        param.grad = torch.ones_like(param)
        optimizer.step()
    moved = 0.02 - param.detach().float().mean().item()
    # Unit grads -> update RMS clipped to 1 -> ~lr per step, 20 steps.
    assert 0.0012 < moved < 0.0028


def test_nonfinite_guard_catches_nan_and_both_infinities():
    for bad in (float("nan"), float("inf"), float("-inf")):
        param = torch.nn.Parameter(torch.ones(64, 128))
        optimizer = FactoredAdafactor([param], lr=0.01)
        grad = torch.ones(64, 128)
        grad[3, 5] = bad
        param.grad = grad
        optimizer.step()
        assert optimizer.last_step_skipped_nonfinite
        assert torch.equal(param.detach(), torch.ones(64, 128))


def test_step_allocates_no_full_size_fp32_copy():
    # 2048x8192 = 16.7M elements: one FP32 copy would be 64 MiB.
    torch.manual_seed(0)
    param = torch.nn.Parameter(
        (torch.randn(2048, 8192) * 0.02).to(torch.bfloat16))
    param.grad = torch.randn(2048, 8192).to(torch.bfloat16)
    optimizer = FactoredAdafactor([param], lr=1e-4)
    with profile(activities=[ProfilerActivity.CPU],
                 profile_memory=True) as prof:
        optimizer.step()
    largest = max(
        (event.cpu_memory_usage for event in prof.events()), default=0)
    # Chunk workspace is a few 8 MiB FP32 blocks; a full-size FP32 copy
    # (64 MiB) must never appear.
    assert largest < 24 * 1024 * 1024, (
        f"largest single allocation {largest / 2**20:.1f} MiB")

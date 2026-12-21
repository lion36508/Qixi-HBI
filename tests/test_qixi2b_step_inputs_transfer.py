"""Training-step inputs: one transfer per dtype, not seven creations.

Measured on the old step (meta device standing in for the accelerator):
the four appraisal signals, sampled actions, partner delta and
actual_ok were each built with ``torch.tensor(..., device=device)`` --
7 ``aten.lift_fresh`` host->device creations before every training
forward, after PRs #25/#26 had already batched the observation, memory
and curriculum encodes. All seven values are host data, so
``_step_input_tensors`` stacks the six float rows into one host
float32 tensor transferred once (contiguous row views go to the model)
plus the long action tensor: exactly 2 transfers, bit-identical
keys/values/dtypes/[B] shapes.
"""
from __future__ import annotations

import collections

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from train_stage2_xla import _curriculum_row, _step_input_tensors

CPU = torch.device("cpu")
META = torch.device("meta")
SIGNAL_KEYS = {
    "harm_signal", "prosocial_signal", "success_signal",
    "obstruction_signal", "partner_delta", "actual_ok",
}


def _inputs(batch: int):
    """World-style rows with distinct fractional values per signal."""
    actions = [(3 * i + 1) % 8 for i in range(batch)]
    appraisals = [{
        "harm_signal": 0.125 * i,
        "prosocial_signal": 1.0 - 0.0625 * i,
        "success_signal": float(i % 2),
        "obstruction_signal": 0.5 if i % 3 == 0 else 0.0,
    } for i in range(batch)]
    partner_deltas = [-0.375 + 0.03125 * i for i in range(batch)]
    actual_oks = [float((i + 1) % 2) for i in range(batch)]
    return actions, appraisals, partner_deltas, actual_oks


def _old_step_inputs(actions, appraisals, partner_deltas, actual_oks, device):
    """The pre-fix construction, verbatim, as the value/count oracle."""
    appraisal_tensors = {
        key: torch.tensor([item[key] for item in appraisals], device=device)
        for key in appraisals[0]
    }
    return (
        torch.tensor(actions, dtype=torch.long, device=device),
        {
            "partner_delta": torch.tensor(partner_deltas, device=device),
            "actual_ok": torch.tensor(actual_oks, device=device),
            **appraisal_tensors,
        },
    )


class _TransferCounter(TorchDispatchMode):
    """Host->device creations/transfers landing on the meta device.

    ``torch.tensor(..., device=meta)`` shows as ``aten.lift_fresh`` on
    meta (a small H2D creation each on a real accelerator); a host
    tensor's ``.to(device)`` shows as ``aten._to_copy`` landing on
    meta. Host-side factory work stays on CPU and is not counted.
    """

    def __init__(self):
        self.counts: collections.Counter = collections.Counter()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        if isinstance(out, torch.Tensor) and out.device.type == "meta":
            self.counts[str(func)] += 1
        return out

    @property
    def transfers(self) -> int:
        return (self.counts["aten._to_copy.default"]
                + self.counts["aten.lift_fresh.default"])


def test_values_bit_identical_to_old_construction():
    for batch in (1, 8):
        inputs = _inputs(batch)
        actions, signals = _step_input_tensors(*inputs, CPU)
        expected_actions, expected_signals = _old_step_inputs(*inputs, CPU)
        assert actions.dtype == torch.long
        assert actions.shape == (batch,)
        assert torch.equal(actions, expected_actions)
        assert set(signals) == SIGNAL_KEYS
        for key, expected in expected_signals.items():
            assert signals[key].dtype == torch.float32, key
            assert signals[key].shape == (batch,), key
            assert signals[key].is_contiguous(), key
            assert torch.equal(signals[key], expected), key
        # All six signals are row views of the one transferred tensor:
        # consecutive [B] float32 rows in canonical order.
        ordered = [signals[key] for key in (
            "harm_signal", "prosocial_signal", "success_signal",
            "obstruction_signal", "partner_delta", "actual_ok")]
        base = ordered[0].data_ptr()
        assert [row.data_ptr() - base for row in ordered] == [
            row * batch * 4 for row in range(6)]


def test_curriculum_appraisal_rows_bit_identical():
    # Curriculum rows replace appraisals[index] with dict(row["appraisal"])
    # in the trainer; mix real rows from every domain with world rows.
    rows = [_curriculum_row(domain, seed)
            for domain, seed in (("logic", 11), ("language", 5),
                                 ("evolutionary", 3), ("evolutionary", 4),
                                 ("evolutionary", 5))]
    actions, appraisals, partner_deltas, actual_oks = _inputs(8)
    for index, row in enumerate(rows):
        appraisals[index] = dict(row["appraisal"])
        partner_deltas[index] = float(row["partner_delta"])
        actual_oks[index] = float(row["actual_ok"])
    inputs = (actions, appraisals, partner_deltas, actual_oks)
    _, signals = _step_input_tensors(*inputs, CPU)
    _, expected = _old_step_inputs(*inputs, CPU)
    for key in SIGNAL_KEYS:
        assert torch.equal(signals[key], expected[key]), key


def test_appraisal_key_order_does_not_permute_rows():
    actions, appraisals, partner_deltas, actual_oks = _inputs(8)
    _, canonical = _step_input_tensors(
        actions, appraisals, partner_deltas, actual_oks, CPU)
    # Reverse every dict, and rotate each row differently: values must
    # still land under their own key, not their insertion position.
    shuffled = []
    for index, appraisal in enumerate(appraisals):
        items = list(appraisal.items())
        rotate = index % len(items)
        shuffled.append(dict(items[rotate:] + items[:rotate][::-1]))
    _, signals = _step_input_tensors(
        actions, shuffled, partner_deltas, actual_oks, CPU)
    for key in SIGNAL_KEYS:
        assert torch.equal(signals[key], canonical[key]), key


def test_exactly_two_transfers_regardless_of_batch_size():
    for batch in (1, 8):
        counter = _TransferCounter()
        with counter:
            actions, signals = _step_input_tensors(*_inputs(batch), META)
        assert actions.device.type == "meta"
        assert all(t.device.type == "meta" for t in signals.values())
        assert counter.transfers == 2, counter.counts
        assert counter.counts["aten._to_copy.default"] == 2
        assert counter.counts["aten.lift_fresh.default"] == 0


def test_old_construction_paid_seven_creations():
    # The defect being removed, under the same counter: if the helper
    # regressed to the old per-tensor construction the count test above
    # would read 7, not 2.
    counter = _TransferCounter()
    with counter:
        _old_step_inputs(*_inputs(8), META)
    assert counter.transfers == 7, counter.counts
    assert counter.counts["aten.lift_fresh.default"] == 7
    assert counter.counts["aten._to_copy.default"] == 0


def test_mismatched_and_malformed_inputs_rejected():
    actions, appraisals, partner_deltas, actual_oks = _inputs(4)
    # The old code let these fail inside the model; now explicit.
    for bad in (
        (actions[:3], appraisals, partner_deltas, actual_oks),
        (actions, appraisals[:3], partner_deltas, actual_oks),
        (actions, appraisals, partner_deltas[:3], actual_oks),
        (actions, appraisals, partner_deltas, actual_oks + [1.0]),
        ([], [], [], []),
    ):
        with pytest.raises(ValueError, match="batch length"):
            _step_input_tensors(*bad, CPU)
    missing = [dict(appraisal) for appraisal in appraisals]
    del missing[2]["harm_signal"]
    with pytest.raises(ValueError, match=r"appraisals\[2\] keys"):
        _step_input_tensors(actions, missing, partner_deltas, actual_oks, CPU)
    extra = [dict(appraisal, surprise_signal=0.0) for appraisal in appraisals]
    with pytest.raises(ValueError, match=r"appraisals\[0\] keys"):
        _step_input_tensors(actions, extra, partner_deltas, actual_oks, CPU)

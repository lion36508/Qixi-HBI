from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from qixi_v2.config import tiny_config
from qixi_v2.lifecycle.replay import collate
from qixi_v2.model.brain import QixiV2
from qixi_v2.train import tpu
from qixi_v2.train.collect import Collector


MASKS = ("mat_mask", "self_other_mask", "cat_mask", "idk_mask")


def _masked(b, active):
    if active is None:
        return replace(b, curriculum=None)
    cb = {k: v.clone() for k, v in b.curriculum.items()}
    for k in MASKS:
        cb[k].fill_(1.0 if k in active else 0.0)
    return replace(b, curriculum=cb)


@pytest.mark.parametrize("step", [0, 7])
def test_static_tpu_curriculum_matches_reference_and_preserves_inactive_heads(tmp_path, step):
    cfg = tiny_config(encoder={"n_materials": 32})

    def make(name):
        torch.manual_seed(17)
        return tpu.TpuTrainer(QixiV2(cfg, allocate_banks=False), tmp_path / name, precision="fp32")

    static, reference = make("static"), make("reference")
    reference.loss.static_curriculum = False
    Collector(static.m, static.buf, seed=17, length=12, batch=4).collect(24, phase="p3", progress=0.5)
    seqs, w = static.buf.sample_seqs(4, cfg.train.seq_len, np.random.default_rng(17))
    base = collate(seqs, cfg, static.m, w, rng=np.random.default_rng(17))
    assert base.curriculum is not None

    cases = [
        [_masked(base, None)],
        [_masked(base, ("mat_mask", "cat_mask"))],
        [_masked(base, ("mat_mask", "self_other_mask")), _masked(base, ("idk_mask",))],
        [_masked(base, None)],
    ]
    for i, batches in enumerate(cases):
        outs = []
        for tr in (static, reference):
            tr.step = step
            torch.manual_seed(100 + i)
            outs.append(tr.train_step(batches))
            assert tr.step == step + 1
        assert outs[0]["loss"] == pytest.approx(outs[1]["loss"], abs=1e-5)
        for (name, p), (_, q) in zip(static.m.named_parameters(), reference.m.named_parameters()):
            torch.testing.assert_close(p, q, rtol=1e-5, atol=1e-6, msg=lambda msg: f"case {i} {name}: {msg}")
        for p, q in zip(static.m.curriculum.parameters(), reference.m.curriculum.parameters()):
            a, b = static.opt.state.get(p, {}), reference.opt.state.get(q, {})
            if b:
                for k in ("step", "exp_avg", "exp_avg_sq"):
                    torch.testing.assert_close(a[k].cpu(), b[k].cpu(), rtol=1e-5, atol=1e-6)
            elif a:
                assert all(torch.count_nonzero(v).item() == 0 for v in a.values() if torch.is_tensor(v))


def test_distributed_curriculum_uses_identical_gradients_across_different_batches(tmp_path):
    cfg = tiny_config(encoder={"n_materials": 32})
    torch.manual_seed(17)
    tr = tpu.TpuTrainer(QixiV2(cfg, allocate_banks=False), tmp_path, precision="fp32")
    Collector(tr.m, tr.buf, seed=17, length=12, batch=4).collect(24, phase="p3", progress=0.5)
    seqs, w = tr.buf.sample_seqs(4, cfg.train.seq_len, np.random.default_rng(17))
    base = collate(seqs, cfg, tr.m, w, rng=np.random.default_rng(17))

    rt = tpu.TpuRuntime(device=torch.device("cpu"), rank=0, world=2)
    seen = []

    def capture(grads, scale=1.0):
        ids = {id(g) for g in grads}
        seen.append([n for n, p in tr.m.named_parameters() if p.grad is not None and id(p.grad) in ids])

    rt.all_reduce_grads = capture
    # Simulate another core training the category probe while this core has no labels.
    remote = {"category": False}

    def reduce(x):
        if x.numel() == 4 and remote["category"]:
            return x + torch.tensor([0.0, 0.0, 1.0, 0.0])
        return x

    rt.all_reduce_sum = reduce
    tr.rt = rt
    tr.step = 7
    for active in (None, ("mat_mask", "cat_mask"), ("self_other_mask",)):
        tr.train_step(_masked(base, active))

    assert len(seen) == 3
    assert seen[0] == seen[1] == seen[2]
    for head in ("mat_prop_net", "self_other_net", "category_net", "idk_net"):
        assert f"curriculum.{head}.0.weight" in seen[0]

    remote["category"] = True
    cat = next(tr.m.curriculum.category_net.parameters())
    before = float(tr.opt.state[cat]["step"])
    tr.train_step(_masked(base, None))
    assert float(tr.opt.state[cat]["step"]) == before + 1
    tr.train_step(_masked(base, None))
    # All cores remain active once more; disable the remote contribution and verify a skip.
    remote["category"] = False
    saved = cat.detach().clone()
    before = float(tr.opt.state[cat]["step"])
    tr.train_step(_masked(base, None))
    assert float(tr.opt.state[cat]["step"]) == before
    assert torch.equal(cat, saved)


def test_tpu_worker_enables_requested_stage_one_curriculum(tmp_path, monkeypatch):
    class Captured(Exception):
        pass

    results = []

    def capture(cfg, allocate_banks=False):
        results.append(cfg.train.curriculum)
        raise Captured

    monkeypatch.setattr(tpu, "QixiV2", capture)
    repo = str(Path(__file__).resolve().parents[2])
    for extra in ({}, {"p1_physics": False}):
        with pytest.raises(Captured):
            tpu._tpu_worker(0, {"use_xla": False, "repo_dir": repo, **extra}, str(tmp_path), "", None)
    assert results[0].enabled and results[0].p1_physics
    assert not results[1].p1_physics

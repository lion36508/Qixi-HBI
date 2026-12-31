import inspect
import itertools
import math
import sys
import types
import warnings

import pytest
import torch
import torch.nn.functional as F

from qixi_v2.cognition import policy
from qixi_v2.ops import tpu_compat as C
from qixi_v2.train import tpu_cpu_fallback as fb
from qixi_v2.train import tpu_offload as off

NAMES = ("smooth_l1_loss", "mse_loss", "binary_cross_entropy_with_logits")


@pytest.fixture
def ref(monkeypatch):
    C_orig = {n: getattr(F, n) for n in NAMES}
    for n, f in C_orig.items():
        monkeypatch.setattr(F, n, f)
    return C_orig


def close(a, b):
    torch.testing.assert_close(a, b, rtol=0, atol=1e-6, equal_nan=True)


def compare(fn, reference, x, y, **kw):
    results = []
    for f in (fn, reference):
        a = x.detach().clone().requires_grad_(True)
        b = y.detach().clone().requires_grad_(True)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out = f(a, b, **kw)
        g = torch.autograd.grad(out, (a, b), grad_outputs=torch.ones_like(out))
        results.append((out.detach(), *g))
    for a, b in zip(*results):
        close(a, b)


@pytest.mark.parametrize("reduction", ["none", "mean", "sum"])
@pytest.mark.parametrize("beta", [0.0, 0.5, 1.0, 2.0])
def test_smooth_l1(ref, reduction, beta):
    x = torch.tensor([[-2.0, -0.25, 0.0], [0.5, 1.0, 3.0]])
    y = torch.zeros(3)
    close(C.smooth_l1_loss(x, y, reduction=reduction, beta=beta),
          _reference_broadcast(ref["smooth_l1_loss"], x, y, reduction=reduction, beta=beta))
    y2 = torch.randn(2, 3) * 0.1 + 0.013
    compare(C.smooth_l1_loss, ref["smooth_l1_loss"], x, y2, reduction=reduction, beta=beta)


def _reference_broadcast(fn, x, y, **kw):
    x, y = torch.broadcast_tensors(x, y)
    return fn(x, y, **kw)


@pytest.mark.parametrize("reduction", ["none", "mean", "sum"])
@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("broadcast", [False, True])
def test_mse(ref, reduction, weighted, broadcast):
    x = torch.randn(2, 3)
    y = torch.randn(3) if broadcast else torch.randn(2, 3)
    x, y = x.double(), y.double()
    a, b = torch.broadcast_tensors(x, y)
    kw = {"weight": torch.rand(2, 3, dtype=torch.float64)} if weighted else {}
    expected = ref["mse_loss"](a, b, reduction=reduction, **kw)
    close(C.mse_loss(x, y, reduction=reduction, **kw), expected)
    if not broadcast:
        compare(C.mse_loss, ref["mse_loss"], x, y, reduction=reduction, **kw)


@pytest.mark.parametrize("reduction", ["none", "mean", "sum"])
@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("positive", [False, True])
@pytest.mark.parametrize("broadcast", [False, True])
def test_bce(ref, reduction, weighted, positive, broadcast):
    x = torch.tensor([[-120.0, -3.0, -0.1], [0.0, 2.5, 120.0]])
    y = torch.tensor([0.0, 0.3, 1.0]) if broadcast else torch.rand(2, 3)
    x, y = x.double(), y.double()
    kw = {}
    if weighted:
        kw["weight"] = torch.tensor([[0.5, 1.0, 1.5], [2.0, 0.5, 1.0]])
    if positive:
        kw["pos_weight"] = torch.tensor([[0.5, 1.0, 3.0], [0.5, 1.0, 3.0]])
    reference = ref["binary_cross_entropy_with_logits"]
    # PyTorch CPU requires identical shapes; expand its inputs for the broadcast reference.
    def expanded(a, b, **args):
        a, b = torch.broadcast_tensors(a, b)
        return reference(a, b, **args)

    close(C.binary_cross_entropy_with_logits(x, y, reduction=reduction, **kw),
          expanded(x, y, reduction=reduction, **kw))
    # At exactly zero, relu and PyTorch's BCE use different (both valid) subgradients.
    nonzero = torch.where(x == 0, torch.full_like(x, 0.2), x)
    kw = {k: v.double() for k, v in kw.items()}
    compare(C.binary_cross_entropy_with_logits, expanded, nonzero, y, reduction=reduction, **kw)


@pytest.mark.parametrize("name", NAMES)
def test_signatures(ref, name):
    assert list(inspect.signature(getattr(C, name)).parameters) == list(inspect.signature(ref[name]).parameters)


PAIRS = list(itertools.product([-math.inf, -1000.0, -2.0, 0.0, 3.0, 1000.0, math.inf, math.nan],
                               [-math.inf, -2.0, 0.0, 3.0, 1000.0, math.inf, math.nan]))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_logaddexp_infinities(dtype):
    a = torch.tensor([p[0] for p in PAIRS], dtype=dtype)
    b = torch.tensor([p[1] for p in PAIRS], dtype=dtype)
    close(C.logaddexp(a, b), torch.logaddexp(a, b))
    a = torch.tensor([[-math.inf], [0.0], [math.inf]], dtype=dtype)
    b = torch.tensor([-math.inf, 1.0, math.inf], dtype=dtype)
    close(C.logaddexp(a, b), torch.logaddexp(a, b))


def test_logaddexp_finite_gradients():
    a = torch.randn(3, 1) * 4
    b = torch.randn(1, 4) * 4
    compare(C.logaddexp, torch.logaddexp, a, b)
    # Finite inputs mixed with -inf, as in masked log-probabilities.
    x = torch.tensor([-math.inf, -1.0, 2.0], requires_grad=True)
    y = torch.tensor([0.0, -math.inf, 2.0], requires_grad=True)
    gx = torch.autograd.grad(C.logaddexp(x, y).sum(), (x, y))
    rx = torch.autograd.grad(torch.logaddexp(x, y).sum(), (x, y))
    for g, r in zip(gx, rx):
        close(g, r)


def test_policy_cpu_uses_torch(monkeypatch):
    logits = torch.tensor([[1.0, 2.0, 3.0]])
    ok = torch.tensor([[True, False, True]])
    calls = []
    original = torch.logaddexp

    def native(*args):
        calls.append("torch")
        return original(*args)

    def compat(*args):
        calls.append("compat")
        return C.logaddexp(*args)

    monkeypatch.setattr(torch, "logaddexp", native)
    monkeypatch.setattr(policy, "compat_logaddexp", compat)
    policy.masked_policy(logits, ok, unimix=0.1)
    assert calls == ["torch"]


def test_install_only_native_tpu(ref, monkeypatch):
    def runtime(device, use_xla=False):
        return types.SimpleNamespace(device=torch.device("cpu") if device == "cpu" else torch.device("meta"),
                                     is_xla=use_xla)

    monkeypatch.setitem(sys.modules, "torch_tpu", None)
    monkeypatch.setattr(off, "has_torch_xla", lambda: False)
    monkeypatch.setattr(off, "make_runtime", lambda use_xla=False: runtime("cpu", use_xla))
    off.make_colab_tpu_runtime(require_tpu=False)
    assert all(getattr(F, n) is ref[n] for n in NAMES)

    monkeypatch.setattr(off, "has_torch_xla", lambda: True)
    off.make_colab_tpu_runtime(require_tpu=True)
    assert all(getattr(F, n) is ref[n] for n in NAMES)

    real_device = torch.device
    monkeypatch.setitem(sys.modules, "torch_tpu", types.ModuleType("torch_tpu"))

    class FakeTorch:
        def __getattr__(self, name):
            return getattr(torch, name)

        def device(self, name):
            return torch.device("cpu")

    monkeypatch.setattr(off, "torch", FakeTorch())
    rt = off.make_colab_tpu_runtime()
    assert isinstance(rt, off.NativeTpuRuntime)
    for _ in range(2):
        C.install_tpu_compat()
        assert all(getattr(F, n) is getattr(C, n) for n in NAMES)


def test_mark_step_sync(monkeypatch):
    calls = []

    def bad():
        raise RuntimeError("synchronize is internal to TorchTPU")

    monkeypatch.setattr(torch, "tpu", types.SimpleNamespace(synchronize=bad), raising=False)
    monkeypatch.setattr(torch, "accelerator", types.SimpleNamespace(synchronize=lambda: calls.append(1)), raising=False)
    rt = off.NativeTpuRuntime(device=torch.device("cpu"))
    rt.mark_step()
    assert calls == [1]
    monkeypatch.setattr(torch, "accelerator", types.SimpleNamespace(synchronize=bad))
    rt.mark_step()


@pytest.mark.parametrize("device", ["tpu", "cpu"])
@pytest.mark.parametrize("setting", [None, "0"])
def test_run_fallback_scope(ref, monkeypatch, device, setting, capsys):
    if setting is None:
        monkeypatch.delenv("QIXI_TPU_FALLBACK", raising=False)
    else:
        monkeypatch.setenv("QIXI_TPU_FALLBACK", setting)
    rt = types.SimpleNamespace(device=types.SimpleNamespace(type=device))
    monkeypatch.setattr(off, "make_colab_tpu_runtime", lambda **kw: rt)
    observed = []

    def stop(*args, **kwargs):
        observed.append((fb._MODE is not None, F.mse_loss is C.mse_loss))
        raise LookupError("stop")

    monkeypatch.setattr(off, "load_config", stop)
    threads = torch.get_num_threads()
    try:
        with pytest.raises(LookupError):
            off.run_colab_tpu(repo_dir=".", work_dir=".", resume_root=".", drive_out="", hours=1,
                              require_tpu=(device == "tpu"))
    finally:
        torch.set_num_threads(threads)
    enabled = device == "tpu" and setting != "0"
    assert observed == [(enabled, device == "tpu")]
    assert fb._MODE is None
    assert ("[op-fallback]" in capsys.readouterr().out) == enabled

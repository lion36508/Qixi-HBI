import pytest
import torch

from qixi_v2.config import QixiV2Config, VetoConfig, config_from_dict, load_config, tiny_config
from qixi_v2.ops.bitlinear import BitLinear, BitResidualBlock, quantize_weight, ternary_codes
from qixi_v2.ops.grouped_gemm import dense_reference, grouped_execute
from qixi_v2.ops.kernels import dispatch
from qixi_v2.ops.norms import TwoHot, symexp, symlog
from qixi_v2.ops.packing import dequantize, pack_codes, pack_weight, unpack_codes
from qixi_v2.types import Observation
from .helpers import rand_obs


def test_config_roundtrip():
    c = load_config()
    assert c == QixiV2Config()
    assert config_from_dict(c.to_dict()) == c
    with pytest.raises(Exception):
        c.model.d_model = 3


@pytest.mark.parametrize("bad", [{"nope": 1}, {"model": {"channels": 3}}, {"moe": {"bank_hidden": 100}},
                                 {"veto": {"tau_risk": 0.9}}, {"offload": {"resident_per_layer": 1}},
                                 {"model": {"d_model": "x"}}])
def test_config_rejects_invalid(bad):
    with pytest.raises(ValueError):
        tiny_config(**bad)
    with pytest.raises(ValueError):
        VetoConfig(tau_risk=0.86)


def test_symlog_twohot_roundtrip():
    th = TwoHot()
    x = torch.tensor([-1000.0, -3.3, 0.0, 0.7, 12.0])
    assert torch.allclose(symexp(symlog(x)), x, rtol=1e-4)
    enc = th.encode(x)
    assert torch.allclose(enc.sum(-1), torch.ones(5))
    assert torch.allclose(th.decode(enc.clamp_min(1e-30).log()), x, rtol=1e-3, atol=1e-3)
    assert th.decode(torch.zeros(255)).abs() < 1e-6


def test_bitlinear_ternary_and_ste():
    lin = BitLinear(64, 8)
    codes, s = ternary_codes(lin.weight)
    assert set(codes.unique().tolist()) <= {-1, 0, 1}
    assert torch.allclose(quantize_weight(lin.weight), codes.float() * s)
    x = torch.randn(3, 64, requires_grad=True)
    lin(x).sum().backward()
    assert x.grad.abs().sum() > 0 and lin.weight.grad.abs().sum() > 0
    b = BitResidualBlock(64, 64, 4)
    assert b.scale == 0.5
    # per-bank scales are independent
    w = torch.stack([torch.randn(8, 64), 10 * torch.randn(8, 64)])
    assert torch.allclose(quantize_weight(w)[0], quantize_weight(w[0]))


def test_pack_unpack_exact():
    c = torch.randint(-1, 2, (3, 5, 128)).to(torch.int8)
    p = pack_codes(c)
    assert p.dtype == torch.uint8 and p.shape == (3, 5, 32)
    assert torch.equal(unpack_codes(p, check=True), c)
    one = torch.zeros(64, dtype=torch.int8); one[0] = 1; one[1] = -1
    assert int(pack_codes(one)[0]) == 0b01010010
    with pytest.raises(ValueError):
        unpack_codes(torch.full((16,), 255, dtype=torch.uint8), check=True)
    with pytest.raises(ValueError):
        pack_codes(torch.zeros(10, dtype=torch.int8))
    w = torch.randn(4, 64)
    assert torch.allclose(dequantize(*pack_weight(w), dtype=torch.float32), quantize_weight(w))


@pytest.mark.parametrize("route", [[[0, 1], [1, 2], [2, 3], [3, 0]],
                                   [[0, 1], [0, 2], [0, 3], [0, 4], [0, 5], [1, 6]],
                                   [[2, 5]]])
def test_grouped_matches_dense_reference(route):
    W = torch.randn(8, 6, 6, requires_grad=True)
    fn = lambda ids, x: torch.bmm(x, W[ids])
    r = torch.tensor(route)
    x = torch.randn(len(route), 3, 6, requires_grad=True)
    g = torch.rand(len(route), 2, requires_grad=True)
    y, ref = grouped_execute(x, r, g, 8, fn, chunk=2), dense_reference(x, r, g, fn)
    assert torch.allclose(y, ref, atol=1e-5)
    gy = torch.autograd.grad(y.square().sum(), (x, g, W))
    gr = torch.autograd.grad(ref.square().sum(), (x, g, W))
    for a, b in zip(gy, gr):
        assert torch.allclose(a, b, atol=1e-3)


def test_kernel_fallback(monkeypatch):
    monkeypatch.setitem(dispatch.LOADERS, "cuda_ext", lambda: (_ for _ in ()).throw(RuntimeError("no")))
    monkeypatch.setitem(dispatch.LOADERS, "triton_gemv", lambda: (lambda x, *a: torch.zeros(2, 4, 96)))
    for k in ("cuda_ext", "triton_gemv"):
        with pytest.warns(UserWarning):
            assert dispatch.select_kernel(k, "cpu")[0] == "dequant_fp16"

    def ref(xq, sx, p, s, ids):
        return torch.bmm(xq.float(), unpack_codes(p[ids]).float().transpose(1, 2)) * s[ids][:, None, None] / sx.reshape(xq.shape[0], xq.shape[1], 1)
    monkeypatch.setitem(dispatch.LOADERS, "cpu_int8", lambda: dispatch._int_kernel(ref))
    assert dispatch.select_kernel("cpu_int8")[0] == "cpu_int8"


@pytest.mark.cuda
def test_triton_kernel_parity():
    name, fn = dispatch.select_kernel("triton_gemv", "cuda")
    assert dispatch.parity_ok(fn, "cuda")


def test_observation_compression(cfg):
    o = rand_obs(cfg, 2, 1)
    r = Observation.decompress(o.compress(1))
    assert torch.equal(r.material, o.material[1:]) and r.raw == [{"episode_id": "ep1"}]
    assert torch.allclose(r.body, o.body[1:], atol=1e-2)

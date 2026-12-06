"""CPU-only unit tests of the new modules against the literal formulas of SPEC 5.2 / 5.3."""
from __future__ import annotations

import torch

from lab.model.dca import DCAMix, _WeightedSum
from lab.model.gate import DampGate, rms_norm
from lab.model.lora import LoRALinear


def test_weighted_sum_backward_matches_autograd():
    torch.manual_seed(0)
    w = torch.randn(2, 3, 4, dtype=torch.float64, requires_grad=True)
    states = [torch.randn(2, 3, 5, dtype=torch.float64, requires_grad=True) for _ in range(4)]

    def fn(w_, *s):  # plain autograd reference
        return sum(w_[..., j : j + 1] * s[j] for j in range(len(s)))

    ref = fn(w, *states)
    out = _WeightedSum.apply(w.float(), *[s.float() for s in states])
    assert torch.allclose(out.double(), ref, atol=1e-5)
    # analytic backward of the custom Function vs autograd of the reference
    w32 = w.detach().float().requires_grad_()
    s32 = [s.detach().float().requires_grad_() for s in states]
    go = torch.randn(2, 3, 5)
    got = torch.autograd.grad(_WeightedSum.apply(w32, *s32), [w32, *s32], go)
    want = torch.autograd.grad(fn(w32, *s32), [w32, *s32], go)
    for a, b in zip(got, want):
        assert torch.allclose(a, b, atol=1e-5)


def test_dca_matches_spec_formula_and_identity_at_init():
    torch.manual_seed(0)
    d, m = 16, 3
    mix = DCAMix(d, m)
    assert float(mix.u.detach().abs().max()) == 0.0 and float(mix.c.detach().abs().max()) == 0.0
    hist = [torch.randn(2, 5, d) * 10 for _ in range(m + 1)]
    out, a = mix(hist)
    assert torch.equal(out, hist[-1]) and a.shape == (2, 5, m) and float(a.detach().abs().max()) == 0.0
    hb = [h.to(torch.bfloat16) for h in hist]
    assert torch.equal(mix(hb)[0], hb[-1])            # bit-for-bit in bf16 too
    with torch.no_grad():
        mix.u.normal_(std=0.2)
        mix.c.normal_(std=0.2)
    out, a = mix(hist)
    s_m = hist[-1]
    a_ref = torch.tanh(rms_norm(s_m) @ mix.u.T + mix.c)                      # a_j = tanh(u_j . RMSNorm(s_m) + c_j)
    ref = s_m + sum(a_ref[..., j : j + 1] * (hist[j] - s_m) for j in range(m))  # mix = s_m + sum a_j (s_j - s_m)
    assert torch.allclose(a, a_ref, atol=1e-6) and torch.allclose(out, ref, atol=1e-4)
    # gradients agree with the literal formula
    hist_g = [h.clone().requires_grad_() for h in hist]
    g1 = torch.autograd.grad(mix(hist_g)[0].pow(2).sum(), [mix.u, mix.c, *hist_g])
    s = hist_g[-1]
    a2 = torch.tanh(rms_norm(s) @ mix.u.T + mix.c)
    lit = s + sum(a2[..., j : j + 1] * (hist_g[j] - s) for j in range(m))
    g2 = torch.autograd.grad(lit.pow(2).sum(), [mix.u, mix.c, *hist_g])
    for x, y in zip(g1, g2):
        assert torch.allclose(x, y, rtol=1e-3, atol=1e-3)


def test_rms_norm_is_parameter_free_unit_rms():
    x = torch.randn(4, 7, 32) * 3
    n = rms_norm(x)
    assert torch.allclose(n.pow(2).mean(-1), torch.ones(4, 7), atol=1e-4)


def test_gate_matches_spec_formula_and_identity_at_init():
    torch.manual_seed(0)
    d = 16
    gate = DampGate(d)
    assert sorted(n for n, _ in gate.named_parameters()) == ["alpha", "b", "w"]
    assert gate.w.shape == (d,) and gate.b.shape == () and gate.alpha.shape == ()
    assert float(gate.w.detach().abs().max()) == 0.0 and gate.b.item() == 0.0 and gate.alpha.item() == 0.0
    h1, h2 = torch.randn(2, 5, d), torch.randn(2, 5, d)
    g = gate(h1)
    assert g.shape == (2, 5) and float(g.detach().abs().max()) == 0.0
    assert torch.equal(DampGate.blend(h1, h2, g), h1)
    assert torch.equal(DampGate.blend(h1.bfloat16(), h2.bfloat16(), g), h1.bfloat16())
    with torch.no_grad():
        gate.w.normal_(std=0.3)
        gate.b.fill_(0.2)
        gate.alpha.fill_(0.7)
    g = gate(h1)
    g_ref = 0.7 * torch.sigmoid(rms_norm(h1) @ gate.w + 0.2)
    assert torch.allclose(g, g_ref, atol=1e-6)
    assert torch.allclose(DampGate.blend(h1, h2, g), h1 + g_ref[..., None] * (h2 - h1), atol=1e-5)
    # alpha == 1 and a saturated sigmoid would pass h2 through
    assert torch.allclose(DampGate.blend(h1, h2, torch.ones(2, 5)), h2, atol=1e-5)


def test_lora_wraps_base_and_is_identity_at_init():
    base = torch.nn.Linear(12, 20, bias=True)
    gen = torch.Generator().manual_seed(0)
    lora = LoRALinear(base, 12, 20, rank=16, alpha=32.0, generator=gen)
    assert lora.base is base and lora.scale == 2.0
    assert lora.lora_A.shape == (16, 12) and lora.lora_B.shape == (20, 16)
    x = torch.randn(3, 12)
    assert torch.equal(lora(x), base(x))
    with torch.no_grad():
        lora.lora_B.normal_(std=0.1)
    ref = base(x) + 2.0 * (x @ lora.lora_A.T @ lora.lora_B.T)
    assert torch.allclose(lora(x), ref, atol=1e-5)
    with torch.no_grad():                       # cached casts follow in-place parameter updates
        xb = x.double()
        base.double()
        y1 = lora(xb)
        lora.lora_B.mul_(2.0)
        y2 = lora(xb)
    assert not torch.allclose(y1, y2)

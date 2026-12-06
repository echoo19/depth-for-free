"""Per-channel round-to-nearest quantization math, CPU only."""
import pytest
import torch
import torch.nn as nn

from lab.quant.quantize import (find_decoder_layers, iter_target_linears, quantize_linear_,
                                quantize_model_, rtn_quantize_tensor)


def _w(out_f=24, in_f=40, seed=0):
    g = torch.Generator().manual_seed(seed)
    # rows with very different magnitudes, to exercise the per-channel scale
    return torch.randn(out_f, in_f, generator=g) * torch.logspace(-2, 1, out_f).unsqueeze(1)


@pytest.mark.parametrize("bits", [8, 4])
def test_error_bound_and_grid(bits):
    w = _w()
    w_hat, q, scale = rtn_quantize_tensor(w, bits)
    qmax = 2 ** (bits - 1) - 1
    assert scale.shape == (24, 1)
    assert torch.allclose(scale.squeeze(1), w.abs().amax(dim=1) / qmax)
    err = (w - w_hat).abs()
    assert (err <= scale / 2 * (1 + 1e-5) + 1e-12).all()        # round-to-nearest bound, per row
    assert q.abs().max() <= qmax and q.dtype == torch.int8
    assert torch.allclose(q.float() * scale, w_hat)             # values lie on the grid
    assert (q.abs().amax(dim=1) == qmax).all()                  # each row uses its full range
    for row in q:                                               # no more than 2**bits - 1 levels
        assert row.unique().numel() <= 2 * qmax + 1


def test_8bit_closer_than_4bit():
    w = _w(seed=1)
    e8 = (w - rtn_quantize_tensor(w, 8)[0]).pow(2).mean()
    e4 = (w - rtn_quantize_tensor(w, 4)[0]).pow(2).mean()
    assert e8 < e4 / 50          # step is 127/7 = 18x finer -> roughly 330x lower MSE


@pytest.mark.parametrize("bits", [8, 4])
def test_idempotent(bits):
    w1 = rtn_quantize_tensor(_w(seed=2), bits)[0]
    w2 = rtn_quantize_tensor(w1, bits)[0]
    assert torch.allclose(w1, w2, rtol=1e-5, atol=1e-8)


def test_per_channel_scale_protects_small_rows():
    w = _w(seed=3)
    per_channel = (w - rtn_quantize_tensor(w, 4)[0]).abs()
    small_row_step = w[0].abs().max() / 7
    assert per_channel[0].max() <= small_row_step / 2 * 1.0001   # small rows keep their own scale
    assert small_row_step < (w.abs().max() / 7) / 100            # a per-tensor step would zero them


def test_group_size_reduces_error_and_handles_remainder():
    w = _w(out_f=8, in_f=50, seed=4)
    w_hat, q, scale = rtn_quantize_tensor(w, 4, group_size=16)
    assert w_hat.shape == w.shape and q.shape == w.shape and scale.shape == (8, 4)
    assert (w - w_hat).pow(2).mean() <= (w - rtn_quantize_tensor(w, 4)[0]).pow(2).mean()


def test_zero_rows_and_bad_arguments():
    w = _w(out_f=4, in_f=8)
    w[2] = 0
    w_hat, _, _ = rtn_quantize_tensor(w, 4)
    assert torch.isfinite(w_hat).all() and (w_hat[2] == 0).all()
    with pytest.raises(ValueError):
        rtn_quantize_tensor(w, 3)
    with pytest.raises(ValueError):
        rtn_quantize_tensor(torch.zeros(4), 8)


def test_linear_in_place_keeps_dtype_bias_and_bf16():
    lin = nn.Linear(40, 24)
    lin.weight.data = _w()
    bias = lin.bias.data.clone()
    ref = lin.weight.data.clone()
    st = quantize_linear_(lin, 8)
    assert lin.weight.dtype == torch.float32 and torch.equal(lin.bias.data, bias)
    assert st["max_abs_err"] == pytest.approx(float((ref - lin.weight.data).abs().max()))
    assert not torch.equal(ref, lin.weight.data)

    lin16 = nn.Linear(40, 24).to(torch.bfloat16)
    lin16.weight.data = (_w() * 0.01).to(torch.bfloat16)
    ref16 = lin16.weight.data.float().clone()
    quantize_linear_(lin16, 4)
    assert lin16.weight.dtype == torch.bfloat16
    rowmax = ref16.abs().amax(dim=1, keepdim=True)
    # RTN bound plus bf16 rounding of the stored value (relative 2**-8)
    assert ((ref16 - lin16.weight.data.float()).abs() <= rowmax / 7 / 2 + rowmax * 2 ** -7).all()
    assert all(r.unique().numel() <= 15 for r in lin16.weight.data.float())


class _LoRA(nn.Module):
    """Stand-in for the wrapper's LoRA layer: frozen base linear + trainable low-rank linears."""

    def __init__(self, base):
        super().__init__()
        self.base = base
        self.lora_A = nn.Linear(base.in_features, 2, bias=False)
        self.lora_B = nn.Linear(2, base.out_features, bias=False)

    def forward(self, x):
        return self.base(x) + self.lora_B(self.lora_A(x))


class _Layer(nn.Module):
    def __init__(self, d, lora):
        super().__init__()
        self.q_proj = _LoRA(nn.Linear(d, d)) if lora else nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, 2 * d), nn.Linear(2 * d, d))
        self.norm = nn.LayerNorm(d)


class _Inner(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.embed_tokens = nn.Embedding(11, d)
        self.layers = nn.ModuleList([_Layer(d, lora=i == 1) for i in range(3)])


class _HF(nn.Module):
    def __init__(self, d=8):
        super().__init__()
        self.model = _Inner(d)
        self.lm_head = nn.Linear(d, 11, bias=False)


class _Wrapper(nn.Module):
    def __init__(self):
        super().__init__()
        self.hf = _HF()
        self.gate_w = nn.Linear(8, 1)                    # a "new module" outside the HF layers
        for p in self.hf.parameters():
            p.requires_grad_(False)
        for n, p in self.hf.named_parameters():
            if "lora" in n:
                p.requires_grad_(True)


def test_quantize_model_targets_only_base_layer_linears():
    torch.manual_seed(0)
    m = _Wrapper()
    before = {n: p.detach().clone() for n, p in m.named_parameters()}
    assert find_decoder_layers(m.hf)[0] == "model.layers"
    names = [t[0] for t in iter_target_linears(m)]
    assert len(names) == 9 and "model.layers.1.q_proj.base" in names
    assert not any("lora" in n or "lm_head" in n or "embed" in n for n in names)

    info = quantize_model_(m, 4)
    assert info["backend"] == "rtn" and info["simulated_memory"] is True
    assert info["n_modules"] == 9 and info["bits"] == 4 and m.quant_info is info
    changed = {n for n, p in m.named_parameters() if not torch.equal(p, before[n])}
    expect = {f"hf.{n}.weight" for n in names}
    assert changed == expect                             # embeddings, head, norms, biases, LoRA, gate untouched
    params = dict(m.named_parameters())
    for n in expect:                                     # 4 bit: at most 15 levels per row
        assert all(r.unique().numel() <= 15 for r in params[n])
    with pytest.raises(RuntimeError):
        quantize_model_(m, 8)                            # refuses to quantize twice
    with pytest.raises(ValueError):
        quantize_model_(_Wrapper(), 16)


def test_bnb_backend_refuses_on_cpu_and_auto_falls_back():
    with pytest.raises(RuntimeError):
        quantize_model_(_Wrapper(), 8, backend="bnb")
    info = quantize_model_(_Wrapper(), 8, backend="auto")
    assert info["backend"] == "rtn" and "CUDA" in info["bnb_message"]


# --------------------------------------------------------------------------- default backend / fallback
# bitsandbytes needs CUDA: its two entry points are mocked, everything around them is real.

import lab.quant.quantize as Q


class _FakeQuantLinear(nn.Module):
    """Stand-in for bnb Linear4bit / Linear8bitLt: not an nn.Linear, frozen, same maths."""

    def __init__(self, old):
        super().__init__()
        self.weight = nn.Parameter(old.weight.detach().clone(), requires_grad=False)
        self.bias = None if old.bias is None else nn.Parameter(old.bias.detach().clone(), requires_grad=False)

    def forward(self, x):
        return torch.nn.functional.linear(x, self.weight, self.bias)


class _Tok:
    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [1, 2, 3, 4, 5]}


class _Out:
    def __init__(self, logits):
        self.logits = logits


class _Runnable(_Wrapper):
    """_Wrapper with a tokenizer and a forward, so the whole-model self-test runs."""

    def __init__(self):
        super().__init__()
        self.tokenizer = _Tok()
        self.poison = False

    def forward(self, input_ids):
        x = self.hf.model.embed_tokens(input_ids)
        for layer in self.hf.model.layers:
            x = x + layer.q_proj(x) + layer.mlp(x)
        logits = self.hf.lm_head(x)
        if self.poison and any(isinstance(m, _FakeQuantLinear) for m in self.modules()):
            logits = logits * float("nan")
        return _Out(logits)


def _mock_bnb(monkeypatch, fail_at=None):
    calls = {"n": 0}

    def make(old, bits, compute_dtype):
        calls["n"] += 1
        if fail_at is not None and calls["n"] == fail_at:
            raise RuntimeError("CUDA Setup failed (mocked)")
        return _FakeQuantLinear(old)

    monkeypatch.setattr(Q, "bnb_self_test", lambda bits, device, dtype=None, tol=None: (True, "ok (mocked)"))
    monkeypatch.setattr(Q, "_make_bnb_linear", make)
    return calls


def test_default_backend_is_bitsandbytes_when_it_works(monkeypatch):
    monkeypatch.delenv(Q.BACKEND_ENV, raising=False)
    _mock_bnb(monkeypatch)
    torch.manual_seed(0)
    m = _Runnable()
    names = [n for n, p in m.named_parameters() if p.requires_grad]
    trainable = {n: p.detach().clone() for n, p in m.named_parameters() if p.requires_grad}
    info = quantize_model_(m, 8)                       # exactly how lab.model.build_model calls it
    assert info["backend"] == "bnb" and info["simulated_memory"] is False and info["fallback"] is False
    assert info["requested_backend"] == "auto" and info["bits"] == 8 and info["n_modules"] == 9
    assert m.quant_info is info and len(info["modules"]) == 9
    # every target swapped, none left behind, LoRA wrapper kept with its base replaced
    assert sum(isinstance(x, _FakeQuantLinear) for x in m.modules()) == 9
    assert list(iter_target_linears(m)) == []
    assert isinstance(m.hf.model.layers[1].q_proj, _LoRA)
    assert isinstance(m.hf.model.layers[1].q_proj.base, _FakeQuantLinear)
    # trainable names and values untouched -> a trained run's trainable.pt still loads
    assert [n for n, p in m.named_parameters() if p.requires_grad] == names
    assert all(torch.equal(dict(m.named_parameters())[n], v) for n, v in trainable.items())
    st = info["self_test"]
    assert st["message"] == "ok" and st["top1_agreement"] == 1.0 and st["logit_max_abs_diff"] == 0.0
    assert Q.quant_summary(m) == {"quant_backend": "bnb", "quant_bits": 8, "simulated_memory": False}


@pytest.mark.parametrize("fail_at", [1, 5, 9])
def test_swap_failure_rolls_back_and_whole_model_uses_rtn(monkeypatch, fail_at):
    monkeypatch.delenv(Q.BACKEND_ENV, raising=False)
    _mock_bnb(monkeypatch, fail_at=fail_at)
    torch.manual_seed(0)
    m = _Runnable()
    info = quantize_model_(m, 4)
    assert info["backend"] == "rtn" and info["simulated_memory"] is True and info["fallback"] is True
    assert "mocked" in info["bnb_message"] and info["n_modules"] == 9
    assert not any(isinstance(x, _FakeQuantLinear) for x in m.modules())      # never mixed
    params = dict(m.named_parameters())
    for n in info["modules"]:                                                 # all nine are RTN-quantized
        assert all(r.unique().numel() <= 15 for r in params[f"hf.{n}.weight"])
    assert info["self_test"]["message"] == "ok" and info["self_test"]["logit_max_abs_diff"] > 0
    assert Q.quant_summary(m) == {"quant_backend": "rtn", "quant_bits": 4, "simulated_memory": True}


def test_failed_model_self_test_rolls_back(monkeypatch):
    monkeypatch.delenv(Q.BACKEND_ENV, raising=False)
    _mock_bnb(monkeypatch)
    m = _Runnable()
    m.poison = True                                    # forward gives NaN once bnb modules are in
    info = quantize_model_(m, 8)
    assert info["backend"] == "rtn" and info["fallback"] is True and "non-finite" in info["bnb_message"]
    assert not any(isinstance(x, _FakeQuantLinear) for x in m.modules())
    # explicit "bnb" raises instead of falling back, and leaves the model at full precision
    m2 = _Runnable()
    m2.poison = True
    before = {n: p.detach().clone() for n, p in m2.named_parameters()}
    with pytest.raises(RuntimeError, match="non-finite"):
        quantize_model_(m2, 8, backend="bnb")
    assert getattr(m2, "quant_info", None) is None
    assert not any(isinstance(x, _FakeQuantLinear) for x in m2.modules())
    assert all(torch.equal(p, before[n]) for n, p in m2.named_parameters())


def test_failed_layer_self_test_falls_back_without_touching_bnb(monkeypatch):
    monkeypatch.delenv(Q.BACKEND_ENV, raising=False)
    calls = _mock_bnb(monkeypatch)
    monkeypatch.setattr(Q, "bnb_self_test", lambda *a, **k: (False, "OSError: libbitsandbytes missing (mocked)"))
    info = quantize_model_(_Wrapper(), 8)
    assert info["backend"] == "rtn" and info["fallback"] is True and calls["n"] == 0
    assert "libbitsandbytes" in info["bnb_message"]


def test_backend_env_override_and_validation(monkeypatch):
    calls = _mock_bnb(monkeypatch)
    monkeypatch.setenv(Q.BACKEND_ENV, "rtn")
    info = quantize_model_(_Wrapper(), 8)
    assert info["backend"] == "rtn" and info["requested_backend"] == "rtn" and info["fallback"] is False
    assert calls["n"] == 0
    info = quantize_model_(_Wrapper(), 8, backend="auto")      # explicit argument beats the environment
    assert info["backend"] == "bnb"
    monkeypatch.setenv(Q.BACKEND_ENV, "gguf")
    with pytest.raises(ValueError):
        quantize_model_(_Wrapper(), 8)
    assert Q.quant_summary(_Wrapper()) == {"quant_backend": None, "quant_bits": None, "simulated_memory": None}


def test_real_lora_layer_keeps_trainable_names_and_loads_after_quantization(monkeypatch):
    """Order used by run_eval.load_model: quantize first, load trained parameters after."""
    from lab.model.lora import LoRALinear

    monkeypatch.delenv(Q.BACKEND_ENV, raising=False)
    _mock_bnb(monkeypatch)

    def build():
        torch.manual_seed(0)
        m = _Wrapper()
        for p in m.parameters():
            p.requires_grad_(False)
        layer = m.hf.model.layers[2]
        base = layer.mlp[0]
        layer.mlp[0] = LoRALinear(base, base.in_features, base.out_features, 2, 4.0,
                                  torch.Generator().manual_seed(0))
        return m

    def trainable(m):
        return {n: p for n, p in m.named_parameters() if p.requires_grad}

    trained = build()
    with torch.no_grad():
        for p in trainable(trained).values():
            p.add_(torch.randn_like(p))
    state = {n: p.detach().clone() for n, p in trainable(trained).items()}
    assert set(state) == {"hf.model.layers.2.mlp.0.lora_A", "hf.model.layers.2.mlp.0.lora_B"}

    m = build()
    info = quantize_model_(m, 4)
    assert info["backend"] == "bnb" and "model.layers.2.mlp.0.base" in info["modules"]
    assert isinstance(m.hf.model.layers[2].mlp[0], LoRALinear)
    assert isinstance(m.hf.model.layers[2].mlp[0].base, _FakeQuantLinear)
    own = trainable(m)
    assert set(own) == set(state)                       # strict load would pass
    with torch.no_grad():
        for n, p in own.items():
            p.copy_(state[n])
    x = torch.randn(3, 8)
    assert torch.allclose(m.hf.model.layers[2].mlp[0](x), trained.hf.model.layers[2].mlp[0](x), atol=1e-6)

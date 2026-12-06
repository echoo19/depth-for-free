"""CPU tests for lab/extras/model.py on the small model (Qwen2.5-Coder-0.5B, float32).

One HF model is shared by the whole file; each wrapper strips the previous one's LoRA and hooks.
Non-identity tests move zero-init params off zero first, so "equal" is never vacuous.
"""
import math

import lab.common as common

import pytest
import torch

from lab.extras.model import EXTRA_CONFIGS, QKV, ExtrasModel, XSpec, resolve_config
from lab.model.configs import LORA_TARGETS, ModelConfig, get_config
from lab.model.gate import DampGate
from lab.model.lora import LoRALinear
from lab.model.wrapper import LoopDCAModel, build_model

torch.set_num_threads(6)
TEXTS = ["def add(a, b):\n    return a + b\n\n\nprint(add(1, 2))\nprint(add(3, 4) * 2)\nprint(add(5, 6))\n",
         "import os\nimport sys\n\nfor name in sorted(os.listdir('.')):\n    print(name, file=sys.stderr)\n    pass\n"]
N_LAYERS, MID0, N_MID = 24, 8, 8
TOL = 2e-3          # float32 cached-vs-uncached noise (measured up to 4e-4)


@pytest.fixture(scope="module")
def base():
    m = build_model("A", 0, model_id=common.FALLBACK_MODEL, device="cpu", dtype=torch.float32)
    assert len(m.hf.model.layers) == N_LAYERS
    return m.hf, m.tokenizer


@pytest.fixture(scope="module")
def ids(base):
    _, tok = base
    a = tok(TEXTS[0], return_tensors="pt")["input_ids"][:, :20]
    b = tok(TEXTS[1], return_tensors="pt")["input_ids"][:, :20]
    assert a.shape == b.shape == (1, 20)
    return torch.cat([a, b])


def unwrap(hf):
    for layer in hf.model.layers:
        for owner_name, proj in LORA_TARGETS:
            owner = getattr(layer, owner_name)
            mod = getattr(owner, proj)
            if isinstance(mod, LoRALinear):
                setattr(owner, proj, mod.base)
            getattr(owner, proj)._forward_pre_hooks.clear()
            getattr(owner, proj)._forward_hooks.clear()


def make(base, config, spec=None, seed=0):
    hf, tok = base
    unwrap(hf)
    if isinstance(config, ModelConfig):
        cfg, default = config, XSpec()
    else:
        cfg, default = resolve_config(config)
    m = ExtrasModel(hf, tok, cfg, seed, common.FALLBACK_MODEL, spec if spec is not None else default)
    m.eval()
    return m


def make_frozen(base, config_id, seed=0):
    hf, tok = base
    unwrap(hf)
    m = LoopDCAModel(hf, tok, get_config(config_id), seed, common.FALLBACK_MODEL)
    m.eval()
    return m


def perturb(model, seed=0):
    g = torch.Generator().manual_seed(1234 + seed)
    with torch.no_grad():
        for n, p in model.named_parameters():
            if not p.requires_grad or "lora_A" in n:
                continue
            if n.endswith("alpha"):
                p.fill_(0.4)
            elif "lora_B" in n:
                p.copy_(torch.randn(p.shape, generator=g) * 0.05)
            elif n.endswith(".u"):                  # kept small: up to 15 slots, larger is ill-conditioned
                p.copy_(torch.randn(p.shape, generator=g) * 0.001)
            elif n.endswith(".c"):
                p.copy_(torch.randn(p.shape, generator=g) * 0.03)
            elif n.endswith(".w"):
                p.copy_(torch.randn(p.shape, generator=g) * 0.01)
            else:                                   # gate bias
                p.copy_(torch.randn(p.shape, generator=g) * 0.1)
    return model


@torch.no_grad()
def logits(model, ids):
    return model(ids).logits


@torch.no_grad()
def cached_logits(model, ids, split=7):
    """Prefill `split` tokens, then feed the rest one by one; logits for every position."""
    st = model.new_cache_state()
    outs = [model.forward_cached(ids[:, :split], st)]
    for t in range(split, ids.shape[1]):
        outs.append(model.forward_cached(ids[:, t:t + 1], st))
    return torch.cat(outs, dim=1)


# ---- small independent reference: which layers in which order, formulas literal

@torch.no_grad()
def embed(model, ids):
    x = model.hf.model.embed_tokens(ids)
    pos = model.hf.model.rotary_emb(x, torch.arange(ids.shape[1])[None])
    return x, pos


@torch.no_grad()
def seq(model, x, pos, order):
    for li in order:
        x = model._call_layer(li, x, None, pos, None)
    return x


PRE, MID, CODA = list(range(0, 8)), list(range(8, 16)), list(range(16, 24))


def maxdiff(a, b):
    return float((a - b).abs().max())


# --------------------------------------------------------------------------- fallback model

def test_wrapper_A_matches_plain_hf(base, ids):
    m = make(base, "A")
    with torch.no_grad():
        ref = m.hf(input_ids=ids).logits
    assert maxdiff(logits(m, ids), ref) == 0.0
    assert m.layer_passes_per_token == 24


@pytest.mark.parametrize("cid", ["B", "C", "D", "E"])
def test_frozen_configs_identity_at_init_on_fallback_model(base, ids, cid):
    with torch.no_grad():
        ref = base[0](input_ids=ids).logits
    m = make_frozen(base, cid)
    out = m(ids, return_traces=True)
    assert maxdiff(out.logits, ref) == 0.0
    assert out.traces["layer_passes"] == m.layer_passes_per_token == (32 if cid in "CE" else 24)


@pytest.mark.parametrize("cid", ["B", "C", "D", "E", "C_gate_only", "C_two_gate", "D_qkv"])
def test_extras_identity_at_init(base, ids, cid):
    with torch.no_grad():
        ref = base[0](input_ids=ids).logits
    m = make(base, cid)
    assert maxdiff(logits(m, ids), ref) == 0.0
    assert maxdiff(cached_logits(m, ids), ref) < TOL
    with torch.no_grad():       # hooks / wrappers are inert in a plain HF forward
        assert maxdiff(m.hf(input_ids=ids).logits, ref) == 0.0


@pytest.mark.parametrize("cid", ["B", "C", "D", "E", "A_naive_loop"])
def test_default_spec_reproduces_frozen_trunk(base, ids, cid):
    f = perturb(make_frozen(base, cid))
    sd = f.trainable_state_dict()
    ref = f(ids, return_traces=True)
    ref_cached = cached_logits(f, ids)
    gen_ref = f.generate_ids(ids[:, :10], max_new_tokens=6)
    m = make(base, cid)
    m.load_trainable_state_dict(sd, strict=True)
    out = m(ids, return_traces=True)
    assert torch.equal(out.logits, ref.logits)
    assert out.traces["layer_passes"] == ref.traces["layer_passes"]
    if ref.traces["gate"] is not None:
        assert torch.equal(out.traces["gate"], ref.traces["gate"])
    if ref.traces["dca"] is not None:
        assert len(out.traces["dca"]) == len(ref.traces["dca"])
        assert all(torch.equal(a["weights"], b["weights"]) for a, b in zip(out.traces["dca"], ref.traces["dca"]))
    assert torch.equal(cached_logits(m, ids), ref_cached)
    assert m.generate_ids(ids[:, :10], max_new_tokens=6) == gen_ref
    assert m.stats().keys() == f.stats().keys() or cid in ("B", "A_naive_loop")


# --------------------------------------------------------------------------- pass_sweep

def test_pass_counts_C(base, ids):
    c = perturb(make(base, "C"))
    sd = c.trainable_state_dict()
    full = logits(c, ids)
    x, pos = embed(c, ids)
    h1 = seq(c, x, pos, PRE + MID)
    h2 = seq(c, h1, pos, MID)
    g = c.gate(h1)
    assert float(g.abs().min()) > 0
    x2 = h1 + g.unsqueeze(-1) * (h2 - h1)
    assert maxdiff(c._head(seq(c, x2, pos, CODA)), full) < 1e-5          # k = 2 is the trained model

    c.set_spec(XSpec(n_passes=1))
    out = c(ids, return_traces=True)
    assert out.traces["layer_passes"] == c.layer_passes_per_token == 24
    assert maxdiff(out.logits, c._head(seq(c, h1, pos, CODA))) < 1e-5     # k = 1: coda gets h1
    assert maxdiff(out.logits, full) > 1e-3
    k1 = out.logits

    c.set_spec(XSpec(n_passes=3, pass3="anchored"))
    out = c(ids, return_traces=True)
    assert out.traces["layer_passes"] == c.layer_passes_per_token == 40
    h3 = seq(c, h2, pos, MID)
    assert maxdiff(out.logits, c._head(seq(c, h1 + g.unsqueeze(-1) * (h3 - h1), pos, CODA))) < 1e-5
    assert maxdiff(cached_logits(c, ids), out.logits) < TOL

    c.set_spec(XSpec(n_passes=3, pass3="chained"))
    out = c(ids)
    g2 = c.gate(x2)
    h3c = seq(c, x2, pos, MID)
    assert maxdiff(out.logits, c._head(seq(c, x2 + g2.unsqueeze(-1) * (h3c - x2), pos, CODA))) < 1e-5
    assert maxdiff(cached_logits(c, ids), out.logits) < TOL
    assert len(c.new_cache_state().kvs) == 40

    # k = 1 of C is exactly the control architecture B carrying C's LoRA weights
    b = make_frozen(base, "B")
    b.load_trainable_state_dict({k: v for k, v in sd.items() if ".lora_" in k}, strict=True)
    assert torch.equal(logits(b, ids), k1)


def test_pass_counts_E(base, ids):
    e = perturb(make(base, "E"))
    sd = e.trainable_state_dict()
    full = e(ids, return_traces=True)
    x, pos = embed(e, ids)
    s0 = seq(e, x, pos, PRE)

    def routed_pass(hist, mixers, x_in):
        x = x_in
        for i, li in enumerate(MID):
            inp = mixers[str(i)](hist)[0] if str(i) in mixers else x
            x = e._call_layer(li, inp, None, pos, None)
            hist.append(x)
        return x

    with torch.no_grad():
        hist = [s0]
        h1 = routed_pass(hist, e.dca["pass1"], s0)
        h2 = routed_pass(hist, e.dca["pass2"], h1)
        g = e.gate(h1)
        assert maxdiff(e._head(seq(e, DampGate.blend(h1, h2, g), pos, CODA)), full.logits) < 1e-5
        p1, p2 = hist[1:9], hist[9:17]
        assert len(hist) == 17

        e.set_spec(XSpec(n_passes=1))
        k1 = e(ids, return_traces=True)
        assert k1.traces["layer_passes"] == 24 and len(k1.traces["dca"]) == 8
        assert maxdiff(k1.logits, e._head(seq(e, h1, pos, CODA))) < 1e-5

        # anchored + shift: pass three reuses the pass-two mixers; previous pass = pass two
        e.set_spec(XSpec(n_passes=3, pass3="anchored", pass3_dca="shift"))
        out = e(ids, return_traces=True)
        assert out.traces["layer_passes"] == 40 and len(out.traces["dca"]) == 24
        h3 = routed_pass([s0] + p2[:-1] + [h2], e.dca["pass2"], h2)
        assert maxdiff(out.logits, e._head(seq(e, DampGate.blend(h1, h3, g), pos, CODA))) < 1e-5
        assert maxdiff(cached_logits(e, ids), out.logits) < TOL

        e.set_spec(XSpec(n_passes=3, pass3="chained", pass3_dca="shift"))
        out = e(ids)
        x2 = DampGate.blend(h1, h2, g)
        h3 = routed_pass([s0] + p2[:-1] + [x2], e.dca["pass2"], x2)
        want = e._head(seq(e, DampGate.blend(x2, h3, e.gate(x2)), pos, CODA))
        assert maxdiff(out.logits, want) < 1e-5

        e.set_spec(XSpec(n_passes=3, pass3="anchored", pass3_dca="plain"))
        out = e(ids, return_traces=True)
        assert len(out.traces["dca"]) == 16
        h3 = seq(e, h2, pos, MID)
        assert maxdiff(out.logits, e._head(seq(e, DampGate.blend(h1, h3, g), pos, CODA))) < 1e-5
        assert maxdiff(cached_logits(e, ids), out.logits) < TOL
    assert p1 is not None

    # k = 1 of E is exactly D carrying E's LoRA and pass-one routing
    d = make_frozen(base, "D")
    d.load_trainable_state_dict({k: v for k, v in sd.items() if ".lora_" in k or k.startswith("dca.pass1.")},
                                strict=True)
    assert torch.equal(logits(d, ids), k1.logits)


def test_spec_validation(base):
    c = make(base, "C")
    for bad in (XSpec(n_passes=4), XSpec(loop_span=(0, 2)), XSpec(exit_threshold=0.1, n_passes=3),
                XSpec(two_gate=True), XSpec(pass3="x")):
        with pytest.raises(ValueError):
            c.set_spec(bad)
    with pytest.raises(NotImplementedError):
        c.set_gradient_checkpointing(True)
    c.set_gradient_checkpointing(False)
    d = make(base, "D")
    with pytest.raises(ValueError):
        d.set_spec(XSpec(n_passes=2))
    a = make(base, "A")
    for bad in (XSpec(loop_span=(20, 5)), XSpec(loop_span=(0, 0)), XSpec(span_gate=0.2),
                XSpec(exit_threshold=0.1)):
        with pytest.raises(ValueError):
            a.set_spec(bad)


# --------------------------------------------------------------------------- where_to_loop

def test_loop_span_positions(base, ids):
    f = make_frozen(base, "A_naive_loop")
    naive = logits(f, ids)
    a = make(base, "A")
    plain = logits(a, ids)
    a.set_spec(XSpec(loop_span=(MID0, N_MID)))
    assert torch.equal(logits(a, ids), naive)                 # the middle block twice = A_naive_loop
    x, pos = embed(a, ids)
    for s, length in [(0, 1), (23, 1), (0, 24), (5, 3), (14, 6), (8, 8)]:
        a.set_spec(XSpec(loop_span=(s, length)))
        out = a(ids, return_traces=True)
        assert out.traces["layer_passes"] == a.layer_passes_per_token == 24 + length
        h1 = seq(a, x, pos, range(0, s + length))
        h2 = seq(a, h1, pos, range(s, s + length))
        want = a._head(seq(a, h2, pos, range(s + length, 24)))
        assert maxdiff(out.logits, want) < 1e-5
        assert maxdiff(out.logits, plain) > 1e-3
        assert maxdiff(cached_logits(a, ids), out.logits) < TOL * 4
        a.set_spec(XSpec(loop_span=(s, length), span_gate=0.25))
        want = a._head(seq(a, h1 + 0.25 * (h2 - h1), pos, range(s + length, 24)))
        got = logits(a, ids)
        assert maxdiff(got, want) < 1e-4
        assert maxdiff(got, out.logits) > 1e-3
    a.set_spec(XSpec(loop_span=(3, 4), span_gate=0.0))        # strength 0 = the plain model
    assert torch.equal(logits(a, ids), plain)
    a.set_spec(XSpec())
    assert torch.equal(logits(a, ids), plain) and a.layer_passes_per_token == 24


# --------------------------------------------------------------------------- early_exit

@pytest.mark.parametrize("cid", ["C", "E"])
def test_early_exit_endpoints_and_kv_rule(base, ids, cid):
    m = perturb(make(base, cid))
    with torch.no_grad():       # make g vary strongly across tokens
        m.gate.w.mul_(8.0)
    full = m(ids, return_traces=True)
    g = full.traces["gate"]
    m.set_spec(XSpec(n_passes=1))
    k1 = logits(m, ids)
    k1_cached = cached_logits(m, ids)
    full_cached = None
    for mode in ("kv_passone", "gate_zero"):
        m.set_spec(XSpec(exit_threshold=-math.inf, exit_mode=mode))       # nothing skipped
        out = m(ids, return_traces=True)
        assert torch.equal(out.logits, full.logits) and not bool(out.traces["skip"].any())
        if full_cached is None:
            m.set_spec(XSpec())
            full_cached = cached_logits(m, ids)
            m.set_spec(XSpec(exit_threshold=-math.inf, exit_mode=mode))
        assert torch.equal(cached_logits(m, ids), full_cached)
        m.set_spec(XSpec(exit_threshold=math.inf, exit_mode=mode))        # everything skipped
        out = m(ids, return_traces=True)
        assert torch.equal(out.logits, k1) and bool(out.traces["skip"].all())
        assert torch.equal(cached_logits(m, ids), k1_cached)

    thr = float(g.abs().flatten().median())
    skip = g.abs() < thr
    assert 0 < int(skip.sum()) < skip.numel()
    m.set_spec(XSpec(exit_threshold=thr, exit_mode="kv_passone"))
    out = m(ids, return_traces=True)
    assert torch.equal(out.traces["skip"], skip)
    assert maxdiff(cached_logits(m, ids), out.logits) < TOL
    m.set_spec(XSpec(exit_threshold=thr, exit_mode="gate_zero"))
    gz = logits(m, ids)
    assert maxdiff(gz, out.logits) > 1e-4         # the two rules are different models
    assert maxdiff(out.logits, full.logits) > 1e-4 and maxdiff(out.logits, k1) > 1e-4

    if cid != "C":
        return
    # skipped tokens are seen through their pass-one k/v: replay pass two with skipped tokens'
    # k_proj / v_proj outputs swapped for the pass-one ones, then keep h1 for them
    m.set_spec(XSpec())
    x, pos = embed(m, ids)
    store, phase = {}, {"p": 0}

    def hook_for(li, name):
        def hook(_mod, _inp, outp):
            if phase["p"] == 1:
                store[(li, name)] = outp
            elif phase["p"] == 2:
                return torch.where(skip.unsqueeze(-1), store[(li, name)], outp)
            return None
        return hook

    handles = []
    for li in MID:
        attn = m.hf.model.layers[li].self_attn
        for name in ("k", "v"):
            handles.append(getattr(attn, f"{name}_proj").register_forward_hook(hook_for(li, name)))
    try:
        with torch.no_grad():
            h0 = seq(m, x, pos, PRE)
            phase["p"] = 1
            h1 = seq(m, h0, pos, MID)
            phase["p"] = 2
            h2 = seq(m, h1, pos, MID)
            phase["p"] = 0
            blended = DampGate.blend(h1, h2, m.gate(h1))
            want = m._head(seq(m, torch.where(skip.unsqueeze(-1), h1, blended), pos, CODA))
    finally:
        for h in handles:
            h.remove()
    assert maxdiff(out.logits, want) < 1e-4


def test_early_exit_accounting(base):
    m = perturb(make(base, "C"))
    with torch.no_grad():
        m.gate.w.mul_(8.0)
    tok = m.tokenizer
    prompts = ["def add(a, b):\n", "import os\n\n\ndef list_python_files(root):\n    out = []\n"]
    enc = tok(prompts, return_tensors="pt", padding=True)
    n_prompt = int(enc["attention_mask"].sum())
    m.track_gate, m.collect_g = True, True
    m.reset_exit_counts()
    out = m.generate_ids(enc["input_ids"], enc["attention_mask"], max_new_tokens=5, ignore_eos=True)
    assert [len(o) for o in out] == [5, 5]
    # 5 new tokens per row, the last one is never fed back: 4 decode steps per row
    assert m.exit_counts == {"tokens": n_prompt + 8, "skipped": 0}
    absg = torch.cat(m.g_values)
    assert absg.numel() == n_prompt + 8 and m.effective_layer_passes() == 32.0
    thr = float(absg.median())
    m.set_spec(XSpec(exit_threshold=thr))
    m.reset_exit_counts()
    m.generate_ids(enc["input_ids"], enc["attention_mask"], max_new_tokens=5, ignore_eos=True)
    c = m.exit_counts
    assert c["tokens"] == n_prompt + 8 and 0 < c["skipped"] < c["tokens"]
    assert m.effective_layer_passes() == pytest.approx(24 + 8 * (1 - c["skipped"] / c["tokens"]))
    m.set_spec(XSpec(exit_threshold=math.inf))
    m.reset_exit_counts()
    m.generate_ids(enc["input_ids"], enc["attention_mask"], max_new_tokens=5, ignore_eos=True)
    assert m.exit_counts["skipped"] == m.exit_counts["tokens"] and m.effective_layer_passes() == 24.0
    # a row that stops early is not charged for the steps the batch keeps running
    m.set_spec(XSpec())
    m.reset_exit_counts()
    out = m.generate_ids(enc["input_ids"], enc["attention_mask"], max_new_tokens=6, stop=["\n"])
    assert m.exit_counts["tokens"] <= n_prompt + sum(len(o) for o in out)


# --------------------------------------------------------------------------- dca_qkv

def test_dca_qkv_routing(base, ids):
    m = perturb(make(base, "D_qkv"))
    names = {n for n, p in m.named_parameters() if p.requires_grad}
    new = {n for n in names if ".lora_" not in n}
    assert new == {f"dca_qkv.{q}.{i}.{p}" for q in QKV for i in range(1, 8) for p in ("u", "c")}
    assert m.added_param_count() == sum(p.numel() for p in m.parameters() if p.requires_grad)
    with torch.no_grad():
        ref = base[0].model.embed_tokens(ids)       # base still usable
    assert ref.shape[0] == 2
    out = m(ids, return_traces=True)
    assert out.traces["layer_passes"] == 24 and len(out.traces["dca"]) == 7
    assert set(out.traces["dca"][0]) == {"pass", "layer", "q", "k", "v"}
    assert maxdiff(cached_logits(m, ids), out.logits) < TOL
    assert m.generate_ids(ids[:, :10], max_new_tokens=4)
    st = m.stats()
    assert st["dca_q_u_norm"] > 0 and st["dca_abs_weight_mean"] > 0

    # only K mixers active: q_proj / v_proj see the plain normed stream, k_proj does not
    with torch.no_grad():
        for name in ("q", "v"):
            for mix in m.dca_qkv[name].values():
                mix.u.zero_()
                mix.c.zero_()
    li = MID[3]
    layer = m.hf.model.layers[li]
    seen = {}
    hs = [layer.input_layernorm.register_forward_hook(lambda _m, i, o: seen.setdefault("norm", []).append((i[0], o)))]
    for name in QKV:
        hs.append(getattr(layer.self_attn, f"{name}_proj").register_forward_hook(
            lambda _m, i, _o, name=name: seen.__setitem__(name, i[0])))
    hs.append(layer.post_attention_layernorm.register_forward_hook(lambda _m, i, _o: seen.__setitem__("post", i[0])))
    hs.append(layer.self_attn.o_proj.register_forward_hook(lambda _m, _i, o: seen.__setitem__("attn_out", o)))
    try:
        only_k = logits(m, ids)
    finally:
        for h in hs:
            h.remove()
    stream, normed_stream = seen["norm"][-1]            # the layer's own call: norm(plain stream)
    assert torch.equal(seen["q"], normed_stream) and torch.equal(seen["v"], normed_stream)
    assert maxdiff(seen["k"], normed_stream) > 1e-3
    assert maxdiff(seen["post"], stream + seen["attn_out"]) < 1e-5     # residual = plain stream
    assert maxdiff(only_k, out.logits) > 1e-4

    # gradients reach every routing and LoRA parameter and nothing else
    perturb(m)
    m.train()
    loss = m(ids, labels=ids, return_logits=False).loss
    loss.backward()
    for n, p in m.named_parameters():
        if p.requires_grad:
            assert p.grad is not None and float(p.grad.abs().sum()) > 0, n
        else:
            assert p.grad is None, n
    m.zero_grad(set_to_none=True)
    m.eval()
    groups = m.param_groups()
    assert len(groups["new"]) == 3 * 7 * 2 and len(groups["lora"]) == 8 * 7 * 2


# --------------------------------------------------------------------------- two_gate

def test_two_gate_formula(base, ids):
    m = perturb(make(base, "C_two_gate"))
    names = {n for n, p in m.named_parameters() if p.requires_grad and ".lora_" not in n}
    assert names == {"gate.w", "gate.b", "gate.alpha", "gate1.w", "gate1.b", "gate1.alpha"}
    out = m(ids, return_traces=True)
    assert out.traces["layer_passes"] == 32
    x, pos = embed(m, ids)
    with torch.no_grad():
        h0 = seq(m, x, pos, PRE)
        b0 = seq(m, h0, pos, MID)
        g1 = 1.0 - m.gate1.alpha * torch.sigmoid(
            (h0 * torch.rsqrt(h0.pow(2).mean(-1, keepdim=True) + 1e-6)) @ m.gate1.w + m.gate1.b)
        x1 = h0 + g1.unsqueeze(-1) * (b0 - h0)
        g2 = m.gate(x1)
        x2 = x1 + g2.unsqueeze(-1) * (seq(m, x1, pos, MID) - x1)
        want = m._head(seq(m, x2, pos, CODA))
    assert maxdiff(out.logits, want) < 1e-4
    assert maxdiff(out.traces["gate1"], 1.0 - g1) < 1e-6 and maxdiff(out.traces["gate"], g2) < 1e-5
    assert maxdiff(cached_logits(m, ids), out.logits) < TOL
    st = m.stats()
    assert {"alpha", "alpha1", "gate_mean", "damp1_mean"} <= st.keys()
    m.train()
    m(ids, labels=ids, return_logits=False).loss.backward()
    for n, p in m.named_parameters():
        if p.requires_grad:
            assert p.grad is not None and float(p.grad.abs().sum()) > 0, n
    m.zero_grad(set_to_none=True)
    m.eval()

    # at init: pass one is the plain block bit for bit, and alpha1 already receives gradient
    m = make(base, "C_two_gate")
    m.train()
    m(ids, labels=ids, return_logits=False).loss.backward()
    assert float(m.gate.alpha.grad.abs()) > 0 and float(m.gate1.alpha.grad.abs()) > 0
    assert float(m.gate1.w.grad.abs().sum()) == 0          # by construction while alpha1 == 0
    m.zero_grad(set_to_none=True)


# --------------------------------------------------------------------------- gate_only

def test_gate_only_trainable_set(base, ids):
    m = make(base, "C_gate_only")
    assert not any(isinstance(x, LoRALinear) for x in m.hf.modules())
    assert {n for n, p in m.named_parameters() if p.requires_grad} == {"gate.w", "gate.b", "gate.alpha"}
    g = m.param_groups()
    assert g["lora"] == [] and len(g["new"]) == 3
    assert m.added_param_count() == m.d_model + 2
    assert set(m.trainable_state_dict()) == {"gate.w", "gate.b", "gate.alpha"}
    assert m.layer_passes_per_token == 32
    # same function as C when C's LoRA-B is zero (i.e. C at init with the same gate)
    perturb(m)
    sd = m.trainable_state_dict()
    go = logits(m, ids)
    c = make(base, "C")
    c.load_trainable_state_dict(sd, strict=False)
    assert torch.equal(logits(c, ids), go)
    m = make(base, "C_gate_only")
    m.train()
    m(ids, labels=ids, return_logits=False).loss.backward()
    assert float(m.gate.alpha.grad.abs()) > 0


# --------------------------------------------------------------------------- trainer interface

@pytest.mark.parametrize("cid", ["C_gate_only", "C_two_gate", "D_qkv"])
def test_trainer_runs_extra_models(base, ids, tmp_path, cid):
    """The real trainer runs two CPU steps on the extra models via `model_factory`."""
    from lab.train.train import train

    done = train(cid, 0, 2 * 2 * 20, tmp_path / cid, device="cpu", model_id=common.FALLBACK_MODEL,
                 model_factory=lambda c, s: make(base, c, seed=s), sequences=ids, seq_len=20, eff_batch=2,
                 micro_batch=1, warmup_steps=1, divergence_ref_step=1000)
    assert done["steps"] == 2 and not done["diverged"] and math.isfinite(done["final_loss"])
    sd = torch.load(tmp_path / cid / "trainable.pt", weights_only=True)
    m = make(base, cid)
    m.load_trainable_state_dict(sd, strict=True)
    alphas = [float(v) for k, v in sd.items() if k.endswith("alpha")]
    if alphas:
        assert any(a != 0 for a in alphas)       # the gate moved
    assert set(EXTRA_CONFIGS) == {"C_gate_only", "C_two_gate", "D_qkv"}

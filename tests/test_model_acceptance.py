"""Model acceptance and generation tests on the GPU. Run with `-s` to see the measured numbers.

One model alive at a time: the module-scoped `model` fixture is parametrised by config, so pytest
groups the tests per config and frees each model before building the next.
"""
from __future__ import annotations

import contextlib
import gc

import pytest
import torch

import lab.common as common
from lab.model import LoopDCAModel, build_model
from lab.model.lora import LoRALinear

CONFIGS = ["A", "B", "C", "D", "E", "A_naive_loop"]
TRAINED = ["B", "C", "D", "E"]
LOOPED = ["C", "E", "A_naive_loop"]

CODE = '''import math
from typing import List


def has_close_elements(numbers: List[float], threshold: float) -> bool:
    """Check if in given list of numbers, are any two numbers closer to each other than
    given threshold."""
    for idx, elem in enumerate(numbers):
        for idx2, elem2 in enumerate(numbers):
            if idx != idx2:
                distance = abs(elem - elem2)
                if distance < threshold:
                    return True
    return False


class Stack:
    def __init__(self):
        self.items = []

    def push(self, item):
        self.items.append(item)

    def pop(self):
        if not self.items:
            raise IndexError("pop from empty stack")
        return self.items.pop()


def fibonacci(n: int) -> int:
    a, b = 0, 1
    for _ in range(n):
        a, b = b, a + b
    return a


def is_prime(n):
    if n < 2:
        return False
    for i in range(2, int(math.sqrt(n)) + 1):
        if n % i == 0:
            return False
    return True
'''

PROMPTS = [
    "def add(a, b):\n    \"\"\"Return the sum of a and b.\"\"\"\n",
    "import os\n\n\ndef list_python_files(directory):\n    \"\"\"Return a sorted list of all .py files in directory.\"\"\"\n    result = []\n",
    "def factorial(n):\n    if n == 0:\n        return 1\n",
]

_REF: dict[str, torch.Tensor] = {}
_SEQ_LEN = 96


def _free():
    gc.collect()
    torch.cuda.empty_cache()


def _fixed_batch(tok) -> torch.Tensor:
    ids = tok(CODE, return_tensors="pt")["input_ids"][0]
    assert ids.numel() >= 2 * _SEQ_LEN, ids.numel()
    return torch.stack([ids[:_SEQ_LEN], ids[_SEQ_LEN : 2 * _SEQ_LEN]])


def _compute_ref(a_model: LoopDCAModel):
    """Reference logits; "hf" is a separately loaded plain HF model, freed right after."""
    from transformers import AutoModelForCausalLM

    batch = _fixed_batch(a_model.tokenizer).to(a_model.device)
    with torch.no_grad():
        _REF["A"] = a_model(batch).logits.float().cpu()
        _REF["hf_same_instance"] = a_model.hf(input_ids=batch).logits.float().cpu()
        plain = AutoModelForCausalLM.from_pretrained(a_model.model_id, dtype=torch.bfloat16, use_kernels=False)
        plain.to(a_model.device).eval()
        _REF["hf"] = plain(input_ids=batch).logits.float().cpu()
        del plain
        _free()
        # transformers' default (Hub kernels on), info only: differs by bf16 noise
        try:
            default = AutoModelForCausalLM.from_pretrained(a_model.model_id, dtype=torch.bfloat16)
            default.to(a_model.device).eval()
            _REF["hf_default_kernels"] = default(input_ids=batch).logits.float().cpu()
            del default
        except Exception as e:  # pragma: no cover
            print(f"default-kernels HF model unavailable: {e!r}")
        _free()


@pytest.fixture(scope="module", params=CONFIGS)
def model(request, gpu):
    m = build_model(request.param, seed=0)
    if request.param == "A":
        _compute_ref(m)
    yield m
    del m
    _free()


def _ref(current: LoopDCAModel) -> dict[str, torch.Tensor]:
    if "A" not in _REF:  # only when the A tests were deselected: briefly holds a second model
        a = build_model("A", seed=0)
        _compute_ref(a)
        del a
        _free()
    return _REF


def _perturb(model: LoopDCAModel, seed: int = 123, scale: float = 1.0):
    """Move every zero-initialised trainable parameter away from zero."""
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if name.endswith("lora_A"):
                continue
            if name.endswith("lora_B"):
                std = 0.02
            elif name == "gate.alpha":
                p.fill_(0.5)
                continue
            elif name == "gate.b":
                p.fill_(0.1)
                continue
            elif name == "gate.w":
                std = 0.02
            elif name.endswith(".u"):
                std = 0.002
            elif name.endswith(".c"):
                std = 0.03
            else:
                raise AssertionError(f"unexpected trainable parameter {name}")
            p.copy_((torch.randn(p.shape, generator=gen) * std * scale).to(p.device))


@contextlib.contextmanager
def perturbed(model: LoopDCAModel, scale: float = 1.0):
    saved = model.trainable_state_dict()
    _perturb(model, scale=scale)
    try:
        yield
    finally:
        model.load_trainable_state_dict(saved)
        model.zero_grad(set_to_none=True)
        model.eval()
        model.set_gradient_checkpointing(False)


def _n_layers(model):
    return len(model.hf.model.layers)


# ----------------------------------------------------------------------------- wrapper vs HF


def test_acceptance1_wrapper_A_matches_hf(model):
    """The wrapper with config A reproduces the plain Hugging Face forward."""
    if model.config_id != "A":
        pytest.skip("config A only")
    ref = _ref(model)
    diff = (ref["A"] - ref["hf"]).abs().max().item()
    same = (ref["A"] - ref["hf_same_instance"]).abs().max().item()
    print(f"\n[acceptance 1] max |logit(wrapper A) - logit(plain HF, separate instance)| = {diff:.3e}  "
          f"(wrapped instance: {same:.3e}; logit abs max {ref['hf'].abs().max():.1f})")
    if "hf_default_kernels" in ref:
        d = (ref["A"] - ref["hf_default_kernels"]).abs()
        print(f"[acceptance 1] info: vs HF with default Hub kernels: max {d.max():.3e} mean {d.mean():.3e}, "
              f"argmax agreement {(ref['A'].argmax(-1) == ref['hf_default_kernels'].argmax(-1)).float().mean():.3f}")
    assert torch.isfinite(ref["A"]).all()
    assert diff < 1e-2 and same < 1e-2


def test_acceptance1_loss_matches_hf(model):
    if model.config_id != "A":
        pytest.skip("config A only")
    batch = _fixed_batch(model.tokenizer).to(model.device)
    with torch.no_grad():
        ours = model(batch, labels=batch).loss.item()
        theirs = model.hf(input_ids=batch, labels=batch).loss.item()
        chunked = model(batch, labels=batch, return_logits=False, loss_chunk=40).loss.item()
    print(f"\n[acceptance 1] loss wrapper {ours:.5f}  HF {theirs:.5f}  chunked {chunked:.5f}")
    assert abs(ours - theirs) < 2e-3
    assert abs(ours - chunked) < 2e-3


# ----------------------------------------------------------------------------- identity at init


def test_acceptance2_identity_at_init(model):
    """At true init (no perturbation) every trained config gives A's logits (bf16, max abs < 1e-2)."""
    if model.config_id not in TRAINED:
        pytest.skip("trained configs only")
    ref = _ref(model)
    batch = _fixed_batch(model.tokenizer).to(model.device)
    with torch.no_grad():
        logits = model(batch).logits.float().cpu()
    diff = (logits - ref["A"]).abs().max().item()
    print(f"\n[acceptance 2] config {model.config_id}: max |logit - logit(A)| at init = {diff:.3e}")
    assert diff < 1e-2
    # and under bf16 autocast in train mode with checkpointing, as the trainer runs it
    model.train()
    model.set_gradient_checkpointing(True)
    try:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits2 = model(batch).logits.detach().float().cpu()
    finally:
        model.eval()
        model.set_gradient_checkpointing(False)
    diff2 = (logits2 - ref["A"]).abs().max().item()
    print(f"[acceptance 2] config {model.config_id}: same, train mode + autocast + grad-ckpt = {diff2:.3e}")
    assert diff2 < 1e-2


def test_naive_loop_differs_from_A(model):
    if model.config_id != "A_naive_loop":
        pytest.skip("A_naive_loop only")
    ref = _ref(model)
    batch = _fixed_batch(model.tokenizer).to(model.device)
    with torch.no_grad():
        logits = model(batch).logits.float().cpu()
    diff = (logits - ref["A"]).abs().max().item()
    print(f"\n[naive loop] max |logit - logit(A)| = {diff:.2f}")
    assert torch.isfinite(logits).all()
    assert diff > 0.5  # the second pass is really used (x2 = h2)


# ----------------------------------------------------------------------------- gradients


@pytest.mark.parametrize("grad_ckpt", [False, True])
def test_acceptance3_gradients(model, grad_ckpt):
    """Gradients reach every LoRA and every new parameter, and nothing else.

    Run perturbed: at true init alpha == 0 and LoRA-B == 0 make gate w/b, pass-two and LoRA-A grads zero."""
    base_names = {n for n, _ in model.named_parameters() if ".lora_" not in n and not n.startswith(("gate.", "dca."))}
    for n, p in model.named_parameters():
        if n in base_names:
            assert not p.requires_grad, f"base parameter {n} requires grad"
    groups = model.param_groups()
    trainable = [p for p in model.parameters() if p.requires_grad]
    assert {id(p) for p in groups["lora"]} | {id(p) for p in groups["new"]} == {id(p) for p in trainable}
    assert not ({id(p) for p in groups["lora"]} & {id(p) for p in groups["new"]})
    assert len(groups["lora"]) + len(groups["new"]) == len(trainable)

    if model.config_id not in TRAINED:
        assert trainable == [] and model.added_param_count() == 0
        assert model.trainable_state_dict() == {}
        return

    batch = _fixed_batch(model.tokenizer).to(model.device)
    with perturbed(model):
        model.train()
        model.set_gradient_checkpointing(grad_ckpt)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(batch, labels=batch, return_logits=not grad_ckpt)
        out.loss.backward()
        missing, zero, nonfinite = [], [], []
        for n, p in model.named_parameters():
            if p.requires_grad:
                assert p.dtype == torch.float32
                if p.grad is None:
                    missing.append(n)
                elif not torch.isfinite(p.grad).all():
                    nonfinite.append(n)
                elif p.grad.abs().max().item() == 0.0:
                    zero.append(n)
            else:
                assert p.grad is None, f"frozen parameter {n} received a gradient"
        # every row of every DCA u / c (one per history slot) must be reached too
        if model.dca is not None:
            for n, p in model.dca.named_parameters():
                per_slot = p.grad.reshape(p.shape[0], -1).abs().amax(-1)
                assert (per_slot > 0).all(), f"dca.{n}: history slots without gradient"
        print(f"\n[acceptance 3] config {model.config_id} grad_ckpt={grad_ckpt}: "
              f"{len(trainable)} trainable tensors, loss {out.loss.item():.4f}")
        assert not missing and not zero and not nonfinite, (missing[:5], zero[:5], nonfinite[:5])


# ----------------------------------------------------------------------------- layer passes


def test_acceptance4_layer_passes(model):
    """C, E (and the naive loop) run 38 layer passes (32 on the fallback); A, B, D run 28 (24)."""
    n = _n_layers(model)
    split = common.BLOCK_SPLIT[n]
    n_mid = split["middle"][1] - split["middle"][0] + 1
    expected = n + n_mid if model.config_id in LOOPED else n
    calls: list[int] = []
    hooks = [layer.register_forward_hook(lambda mod, a, o, i=i: calls.append(i))
             for i, layer in enumerate(model.hf.model.layers)]
    try:
        batch = _fixed_batch(model.tokenizer).to(model.device)
        with torch.no_grad():
            out = model(batch, return_traces=True)
    finally:
        for h in hooks:
            h.remove()
    print(f"\n[acceptance 4] config {model.config_id}: {len(calls)} layer passes (expected {expected})")
    assert len(calls) == expected == out.traces["layer_passes"] == model.layer_passes_per_token
    if n == 28:
        assert expected == (38 if model.config_id in LOOPED else 28)
    mid = list(range(split["middle"][0], split["middle"][1] + 1))
    order = list(range(0, split["middle"][0])) + mid * (2 if model.config_id in LOOPED else 1) \
        + list(range(split["coda"][0], n))
    assert calls == order


# ----------------------------------------------------------------------------- interface details

D_MODEL_LORA_1P5B = 10 * 16 * (2 * (1536 + 1536) + 2 * (1536 + 256) + 3 * (1536 + 8960))


def test_added_params_and_lora_placement(model):
    n = _n_layers(model)
    split = common.BLOCK_SPLIT[n]
    wrapped = [i for i, layer in enumerate(model.hf.model.layers)
               if any(isinstance(m, LoRALinear) for m in layer.modules())]
    count = model.added_param_count()
    print(f"\n[params] config {model.config_id}: added parameters = {count:,}")
    if model.config_id not in TRAINED:
        assert wrapped == [] and count == 0
        return
    assert wrapped == list(range(split["middle"][0], split["middle"][1] + 1))
    for i in wrapped:
        layer = model.hf.model.layers[i]
        assert sum(isinstance(m, LoRALinear) for m in layer.modules()) == 7
    for m in model.modules():
        if isinstance(m, LoRALinear):
            assert m.rank == 16 and m.scale == 2.0
            assert float(m.lora_B.detach().abs().max()) == 0.0 and float(m.lora_A.detach().abs().max()) > 0.0
    if n == 28 and model.d_model == 1536:
        d, lora = 1536, D_MODEL_LORA_1P5B
        gate = d + 2
        expected = {"B": lora, "C": lora + gate, "D": lora + 45 * (d + 1), "E": lora + 190 * (d + 1) + gate}
        assert count == expected[model.config_id]
    sd = model.trainable_state_dict()
    assert sum(v.numel() for v in sd.values()) == count
    assert all(v.device.type == "cpu" for v in sd.values())
    with pytest.raises(RuntimeError):
        model.load_trainable_state_dict({k: v for k, v in list(sd.items())[1:]})
    model.load_trainable_state_dict(sd)


def test_traces_and_stats(model):
    batch = _fixed_batch(model.tokenizer).to(model.device)
    cid = model.config_id
    with perturbed(model) if cid in TRAINED else contextlib.nullcontext():
        with torch.no_grad():
            out = model(batch, labels=batch, return_traces=True)
        tr, st = out.traces, model.stats()
    assert out.logits.shape[:2] == batch.shape and out.loss is not None
    b, t = batch.shape
    if cid in ("C", "E"):
        g = tr["gate"]
        assert g.shape == (b, t) and g.dtype == torch.float32 and g.device.type == "cpu"
        assert (g > 0).all() and (g < 0.5).all()  # alpha = 0.5 in the perturbation
        for k in ("gate_mean", "gate_p5", "gate_p25", "gate_p50", "gate_p75", "gate_p95", "alpha"):
            assert isinstance(st[k], float)
        assert st["gate_p5"] <= st["gate_p50"] <= st["gate_p95"]
        assert abs(st["gate_mean"] - g.mean().item()) < 1e-4 and abs(st["alpha"] - 0.5) < 1e-6
    else:
        assert tr["gate"] is None
    if cid in ("D", "E"):
        n_mid = len(model.middle_idx)
        passes = 2 if cid == "E" else 1
        assert len(tr["dca"]) == n_mid * passes
        for k, e in enumerate(tr["dca"]):
            assert e["pass"] == k // n_mid + 1 and e["layer"] == model.middle_idx[k % n_mid]
            assert e["weights"].shape == (b, t, k) and e["weights"].dtype == torch.float32
            if k:
                assert e["weights"].abs().max() > 0 and e["weights"].abs().max() < 1
        assert st["dca_u_norm"] > 0 and st["dca_c_norm"] > 0 and st["dca_abs_weight_mean"] > 0
    else:
        assert tr["dca"] is None
    if cid in ("A", "B", "A_naive_loop"):
        assert st == {}
    assert all(isinstance(v, float) for v in st.values())
    print(f"\n[stats] config {cid}: " + ", ".join(f"{k}={v:.4g}" for k, v in st.items()))


def test_lora_seed_and_tying(model):
    if model.config_id not in TRAINED:
        pytest.skip("trained configs only")
    # LoRA-A depends only on the seed (same stream for B, C, D, E), LoRA-B is zero.
    from lab.model.lora import LoRALinear as L
    gen0, gen1 = torch.Generator().manual_seed(0), torch.Generator().manual_seed(1)
    first = model.hf.model.layers[model.middle_idx[0]].self_attn.q_proj
    lin = torch.nn.Linear(first.lora_A.shape[1], first.lora_B.shape[0], bias=False)
    a0 = L(lin, lin.in_features, lin.out_features, 16, 32.0, gen0).lora_A
    a1 = L(lin, lin.in_features, lin.out_features, 16, 32.0, gen1).lora_A
    assert torch.equal(first.lora_A.detach().cpu(), a0.detach())
    assert not torch.equal(a0, a1)
    # weight tying: looped configs have exactly one LoRA module per projection (7 per middle layer)
    n_lora = sum(isinstance(m, L) for m in model.modules())
    assert n_lora == 7 * len(model.middle_idx)


# ----------------------------------------------------------------------------- generation


# bf16 noise floor (measured, plain HF): cached vs uncached up to 1.15 max abs, ~0.03 mean. A logic
# bug (wrong position, mask, cache slot) moves the mean to order 1, so bound the mean tightly and
# the max loosely; test_model_float32.py repeats both in float32 at 2e-3.
BF16_MAX_TOL = 8.0
BF16_MEAN_TOL = 0.1


def test_cached_matches_uncached(model):
    """Cached incremental decoding matches a full uncached forward (new params perturbed)."""
    ids = _fixed_batch(model.tokenizer)[:, :48].to(model.device)
    with perturbed(model, 0.25) if model.config_id in TRAINED else contextlib.nullcontext():
        with torch.inference_mode():
            full = model(ids).logits.float()
            state = model.new_cache_state()
            parts = [model.forward_cached(ids[:, :20], state).float()]
            for t in range(20, 40):
                parts.append(model.forward_cached(ids[:, t : t + 1], state).float())
            parts.append(model.forward_cached(ids[:, 40:], state).float())      # multi-token continuation
            inc = torch.cat(parts, dim=1)
    assert len(state.kvs) == model.layer_passes_per_token
    assert all(kv.k is not None and kv.k.shape[2] == 48 for kv in state.kvs)
    diff = (inc - full).abs().max().item()
    mean = (inc - full).abs().mean().item()
    agree = (inc.argmax(-1) == full.argmax(-1)).float().mean().item()
    print(f"\n[cache] config {model.config_id}: |cached - uncached| logits max {diff:.3e} mean {mean:.3e}, "
          f"argmax agreement {agree:.3f}")
    assert diff < BF16_MAX_TOL and mean < BF16_MEAN_TOL
    assert agree >= 0.95


def test_left_padded_batch_matches_single(model):
    """Left-padded batches give the same greedy output as batch size 1, up to bf16 near-ties."""
    tok = model.tokenizer
    assert tok.padding_side == "left" and tok.pad_token_id is not None
    n_new = 24
    with perturbed(model, 0.25) if model.config_id in TRAINED else contextlib.nullcontext():
        enc = tok(PROMPTS, return_tensors="pt", padding=True)
        assert (enc["attention_mask"] == 0).any()
        with torch.inference_mode():
            batched = model(enc["input_ids"], attention_mask=enc["attention_mask"]).logits[:, -1].float()
            singles = torch.cat([model(tok(p, return_tensors="pt")["input_ids"]).logits[:, -1].float()
                                 for p in PROMPTS])
        batch_ids = model.generate_ids(enc["input_ids"], enc["attention_mask"], n_new)
        single_ids = [model.generate_ids(tok(p, return_tensors="pt")["input_ids"], None, n_new)[0] for p in PROMPTS]
        batch_out = model.generate_batch(PROMPTS, max_new_tokens=n_new, stop=[])
        ties = 0
        for p, b_ids, s_ids in zip(PROMPTS, batch_ids, single_ids):
            if b_ids == s_ids:
                continue
            k = next(i for i, (x, y) in enumerate(zip(b_ids, s_ids)) if x != y)
            ctx = torch.tensor([tok(p)["input_ids"] + s_ids[:k]], device=model.device)
            with torch.inference_mode():
                lg = model(ctx).logits[0, -1].float()
            gap = abs(lg[b_ids[k]].item() - lg[s_ids[k]].item())
            print(f"\n[padding] config {model.config_id}: outputs diverge at new token {k}, logit gap {gap:.3f}")
            assert gap < 0.5, "batched and single greedy outputs differ beyond a bf16 near-tie"
            ties += 1
    diff = (batched - singles).abs().max().item()
    mean = (batched - singles).abs().mean().item()
    print(f"\n[padding] config {model.config_id}: last-token logits batch vs single max {diff:.3e} mean {mean:.3e}; "
          f"{len(PROMPTS) - ties}/{len(PROMPTS)} greedy outputs identical")
    print(f"[padding] sample: {batch_out[0]!r}")
    assert torch.isfinite(batched).all()
    assert diff < BF16_MAX_TOL and mean < BF16_MEAN_TOL
    assert batch_out == [tok.decode(i, skip_special_tokens=True) for i in batch_ids]


def test_generate_stop_and_strip(model):
    tok = model.tokenizer
    prompt = PROMPTS[2]
    free = model.generate_batch([prompt], max_new_tokens=32, stop=[])[0]
    assert isinstance(free, str) and len(free) > 0 and not free.startswith(prompt)
    # generation is greedy and deterministic
    assert model.generate_batch([prompt], max_new_tokens=32, stop=[])[0] == free
    # matches a plain argmax loop without any cache
    ids = tok(prompt, return_tensors="pt")["input_ids"].to(model.device)
    new = []
    with torch.inference_mode():
        for _ in range(8):
            nxt = model(ids).logits[0, -1].float().argmax().item()
            new.append(nxt)
            ids = torch.cat([ids, torch.tensor([[nxt]], device=ids.device)], dim=1)
    if tok.eos_token_id not in new:
        assert model.generate_batch([prompt], max_new_tokens=8, stop=[])[0] == tok.decode(new, skip_special_tokens=True)
    # stop strings: output is cut just before the earliest occurrence of any of them
    mid = free[len(free) // 2 :].strip()[:3] or free[:1]
    cut = model.generate_batch([prompt], max_new_tokens=32, stop=["\x00never", mid])[0]
    assert mid not in cut and cut == free[: free.find(mid)]
    assert model.generate_batch([], 4, []) == []


def test_quant_bits_argument():
    with pytest.raises(ValueError):
        build_model("A", 0, quant_bits=3)
    with pytest.raises(ValueError):
        build_model("Z", 0)

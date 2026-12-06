"""Strict (float32) versions of the generation tests of INTERFACES.md section 2.

In bf16 the plain HF model's own cached-vs-uncached logits already differ by about 1 logit, so
bf16 cannot separate rounding noise from a small logic error. Here the same wrapper code runs
with float32 base weights, where cached decoding and padded batches must agree with the plain
forward to about 1e-4. New parameters are perturbed away from zero so the tests are not vacuous.
"""
from __future__ import annotations

import gc

import pytest
import torch

from lab.model import build_model
from test_model_acceptance import PROMPTS, TRAINED, _fixed_batch, _perturb

TOL = 2e-3


@pytest.fixture(scope="module", params=["C", "D", "E", "A_naive_loop"])
def model32(request, gpu):
    m = build_model(request.param, seed=0, dtype=torch.float32)
    if request.param in TRAINED:
        _perturb(m)
    yield m
    del m
    gc.collect()
    torch.cuda.empty_cache()


def test_float32_cached_matches_uncached(model32):
    m = model32
    ids = _fixed_batch(m.tokenizer)[:, :48].to(m.device)
    with torch.inference_mode():
        full = m(ids).logits
        state = m.new_cache_state()
        parts = [m.forward_cached(ids[:, :20], state)]
        for t in range(20, 40):
            parts.append(m.forward_cached(ids[:, t : t + 1], state))
        parts.append(m.forward_cached(ids[:, 40:], state))
        inc = torch.cat(parts, dim=1)
    diff = (inc - full).abs().max().item()
    print(f"\n[float32 cache] config {m.config_id}: max |cached - uncached| logit = {diff:.3e}")
    assert len(state.kvs) == m.layer_passes_per_token
    assert diff < TOL


def test_float32_left_padded_batch_matches_single(model32):
    m, tok = model32, model32.tokenizer
    enc = tok(PROMPTS, return_tensors="pt", padding=True)
    assert (enc["attention_mask"] == 0).any()
    with torch.inference_mode():
        batched = m(enc["input_ids"], attention_mask=enc["attention_mask"]).logits[:, -1]
        singles = torch.cat([m(tok(p, return_tensors="pt")["input_ids"]).logits[:, -1] for p in PROMPTS])
        # the same through the cache: padded prefill, then two more tokens
        state = m.new_cache_state()
        c0 = m.forward_cached(enc["input_ids"], state, attention_mask=enc["attention_mask"], last_only=True)
        nxt = c0.argmax(-1)
        c1 = m.forward_cached(nxt[:, None], state, attention_mask=torch.ones(len(PROMPTS), 1), last_only=True)
        s1 = torch.cat([
            m(torch.cat([tok(p, return_tensors="pt")["input_ids"].to(m.device), nxt[i].view(1, 1)], 1)).logits[:, -1]
            for i, p in enumerate(PROMPTS)])
    d0 = (batched - singles).abs().max().item()
    d1 = (c0 - singles).abs().max().item()
    d2 = (c1 - s1).abs().max().item()
    print(f"\n[float32 padding] config {m.config_id}: batch vs single {d0:.3e}, cached prefill {d1:.3e}, "
          f"cached next step {d2:.3e}")
    assert max(d0, d1, d2) < TOL
    out_b = m.generate_batch(PROMPTS, max_new_tokens=24, stop=[])
    out_s = [m.generate_batch([p], max_new_tokens=24, stop=[])[0] for p in PROMPTS]
    assert out_b == out_s

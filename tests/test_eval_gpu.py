"""End-to-end checks of lab.eval against the real baseline model (needs the GPU; short).

Uses mbpp_dev tasks only. Generated code runs only in the sandbox.
"""
import math

import pytest

import lab.common as common

pytestmark = pytest.mark.skipif(not (common.ROOT / "lab" / "model" / "READY").exists(),
                                reason="lab.model not READY")


@pytest.fixture(scope="module")
def model_a(gpu):
    from lab.model import build_model

    model = build_model("A", 0)
    model.eval()
    yield model
    del model
    import torch

    torch.cuda.empty_cache()


def test_baseline_end_to_end_both_modes(model_a):
    from lab.eval import evaluate
    from lab.eval import prompts as P

    single = evaluate(model_a, "single", "mbpp_dev", limit=6)
    agent = evaluate(model_a, "agent", "mbpp_dev", limit=6)
    for r, mode in ((single, "single"), (agent, "agent")):
        assert r["suite"] == "mbpp_dev" and r["mode"] == mode and r["n_tasks"] == 6
        assert r["config_id"] == "A" and r["seed"] == 0 and r["batch_size"] == P.EVAL_BATCH_SIZE
        assert 0.0 <= r["score"] <= 1.0 and len(r["per_task"]) == 6
        for v in r["per_task"].values():
            assert set(v) == {"passed", "attempts", "visible_passed", "completions", "error"}
            assert len(v["completions"]) == v["attempts"] and 1 <= v["attempts"] <= 4
            assert all(c == "" or c[0].isspace() for c in v["completions"])   # body is indented
    assert single["mean_attempts"] == 1.0 and 1.0 <= agent["mean_attempts"] <= 4.0
    # the baseline is a competent code model: it must solve some of the first six dev tasks
    assert single["score"] > 0.0
    # attempt 1 is the same generation in both modes
    same = sum(single["per_task"][k]["completions"][0] == agent["per_task"][k]["completions"][0]
               for k in single["per_task"])
    assert same == 6
    # agent mode never ends worse on the visible test than its own first attempt
    for k, v in agent["per_task"].items():
        if v["attempts"] == 1:
            assert v["visible_passed"] is True
        if v["attempts"] < 4 and v["attempts"] > 1:
            assert v["visible_passed"] is True


def test_metrics_on_baseline(model_a):
    import torch

    from lab.eval import metrics

    d = metrics.speed(model_a, prompts=metrics.SPEED_PROMPTS[:3], new_tokens=32, warmup=1, details=True)
    assert d["exact"] and d["tokens"] == [32, 32, 32] and d["tokens_per_sec"] > 1.0
    # forced length really is exact: EOS does not end generation early
    text = model_a.generate_batch([metrics.SPEED_PROMPTS[0]], 48, [], ignore_eos=True)[0]
    assert len(text) > 0
    seqs = torch.randint(0, 1000, (2, 64))
    ppl_random = metrics.perplexity(model_a, sequences=seqs, batch_size=2)
    code = "def add(a, b):\n    return a + b\n\n\ndef sub(a, b):\n    return a - b\n" * 4
    ids = model_a.tokenizer(code, return_tensors="pt")["input_ids"][:, :64]
    ppl_code = metrics.perplexity(model_a, sequences=ids)
    assert math.isfinite(ppl_code) and 1.0 < ppl_code < 20.0 < ppl_random
    metrics.reset_peak_vram()
    model_a.generate_batch(["def f():\n"], 8, [])
    assert 2500 < metrics.peak_vram_mb() < 12000          # ~3 GB of bf16 weights plus activations
    assert model_a.added_param_count() == 0 and model_a.layer_passes_per_token in (24, 28)


def test_heldout_perplexity_uses_the_data_loader(model_a):
    if not (common.DATA_DIR / "heldout.bin").exists():
        pytest.skip("data_cache/heldout.bin not built yet")
    from lab.eval import metrics

    ppl = metrics.perplexity(model_a, n_seq=4)
    assert 1.0 < ppl < 50.0

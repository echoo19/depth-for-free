"""Mode 1 / Mode 2 logic, stop rule, evaluate() and run_eval plumbing with scripted fake models
(no GPU). The fake completions are fixed strings; they only ever run inside the sandbox."""
import json
import re

import pytest

from lab.eval import evaluate
from lab.eval import prompts as P
from lab.eval.generate import generate_completions, truncate_completion


class FakeTokenizer:
    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": list(range(len(text.split())))}


class ScriptedModel:
    """Returns scripted completions: script[entry_point] = list of completions per attempt."""
    config_id, seed = "A", 0
    tokenizer = FakeTokenizer()

    def __init__(self, script, default="    return None\n"):
        self.script, self.default = script, default
        self.calls = []          # (prompt, max_new_tokens, stop) per prompt
        self.batches = []

    def generate_batch(self, prompts, max_new_tokens, stop):
        self.batches.append(len(prompts))
        out = []
        for p in prompts:
            self.calls.append((p, max_new_tokens, tuple(stop)))
            name = p.rstrip().rsplit("def ", 1)[1].split("(")[0]
            nums = re.findall(r"# Attempt (\d+): rewritten from scratch", p)
            attempt = int(nums[-1]) - 1 if nums else 0          # 0-based attempt being generated
            seq = self.script.get(name)
            out.append(seq[min(attempt, len(seq) - 1)] if seq else self.default)
        return out


def task(name, body_doc="doc", visible=True, hidden=None):
    return {
        "task_id": f"T/{name}",
        "prompt": f'def {name}(x):\n    """{body_doc}"""\n',
        "entry_point": name,
        "visible_tests": [f"assert {name}(1) == 2"] if visible else [],
        "hidden_test": hidden or f"assert {name}(1) == 2\nassert {name}(5) == 6\n",
        "meta": {"suite": "fake"},
    }


GOOD = "    return x + 1\n"
VISIBLE_ONLY = "    return 2\n"          # passes the visible test, fails the hidden ones
BAD = "    return 0\n"
CRASH = "    return undefined_name\n"


# ------------------------------------------------------------------ stop rule
@pytest.mark.parametrize("text,expected", [
    ("    return 1\n\ndef other():\n    pass\n", "    return 1\n\n"),
    ("    return 1\n\nclass A:\n    pass\n", "    return 1\n\n"),
    ("    return 1\n\nif __name__ == '__main__':\n    main()\n", "    return 1\n\n"),
    ("    return 1\n\nprint(f(2))\n", "    return 1\n\n"),
    ("    x = 1\n    def inner():\n        print(x)\n    return inner\n", "    x = 1\n    def inner():\n        print(x)\n    return inner\n"),
    ("    if x:\n        return 1\n    print('a')\n", "    if x:\n        return 1\n    print('a')\n"),
    ("    return 1\n\n# comment\nassert f(1) == 1\n", "    return 1\n\n# comment\nassert f(1) == 1\n"),
    ("    return 1\n\ndefault = 3\nclassy = 2\nprinter = 1\n", "    return 1\n\ndefault = 3\nclassy = 2\nprinter = 1\n"),
    ("def g():\n    pass\n", ""),
    ("", ""),
])
def test_truncate_completion(text, expected):
    assert truncate_completion(text) == expected
    assert truncate_completion(truncate_completion(text)) == truncate_completion(text)


@pytest.mark.parametrize("text,expected", [
    ("x = 1\n    return x\n", "    x = 1\n    return x\n"),          # first line lost its indent
    ("    x = 1\n    return x\n", "    x = 1\n    return x\n"),      # already fine
    ("\n    return 1\n", "\n    return 1\n"),                        # starts with a newline
    ("\treturn 1\n", "\treturn 1\n"),
    ("", ""),
])
def test_first_line_indent_fix(text, expected):
    from lab.eval.generate import fix_first_line_indent

    assert fix_first_line_indent(text) == expected
    assert fix_first_line_indent(expected) == expected


def test_generation_applies_indent_fix_then_stop_rule_and_repair_stop():
    model = ScriptedModel({
        "a": ["y = x + 1\n    return y\n\nprint(a(1))\n"],
        "b": ["    return 1\n\n# Attempt 3: again\n# junk\n"],
    })
    prompts = [task("a")["prompt"], task("b")["prompt"]]
    out = generate_completions(model, prompts)
    assert out[0] == "    y = x + 1\n    return y\n\n"
    assert out[1].endswith("# junk\n")                                   # Mode 1: spec stops only
    out = generate_completions(model, prompts, extra_stop=(P.REPAIR_STOP,))
    assert out[1] == "    return 1\n"
    assert list(model.calls[-1][2]) == P.STOP_SEQUENCES + [P.REPAIR_STOP]
    assert list(model.calls[0][2]) == P.STOP_SEQUENCES


def test_batch_size_is_one_fixed_constant_and_is_recorded():
    import inspect

    assert P.EVAL_BATCH_SIZE == 8
    assert inspect.signature(evaluate).parameters["batch_size"].default is None
    model = ScriptedModel({})
    r = evaluate(model, "single", [task(f"f{i}") for i in range(10)])
    assert r["batch_size"] == 8 and model.batches == [8, 2]


def test_stop_sequences_and_settings_match_spec():
    assert P.STOP_SEQUENCES == ["\ndef ", "\nclass ", "\nif __name__", "\nprint("]
    assert P.MAX_NEW_TOKENS == 384 and P.MAX_REPAIR_ROUNDS == 3 and P.ERROR_CHARS == 400


def test_generate_completions_order_batching_and_arguments():
    names = [f"f{i}" for i in range(11)]
    model = ScriptedModel({n: [f"    return {i}\n\ndef junk():\n    pass\n"] for i, n in enumerate(names)})
    prompts = [task(n, body_doc="word " * (i * 3 % 7))["prompt"] for i, n in enumerate(names)]
    out = generate_completions(model, prompts, batch_size=4)
    assert out == [f"    return {i}\n\n" for i in range(11)]          # original order, truncated
    assert model.batches == [4, 4, 3]
    assert all(c[1] == 384 and list(c[2]) == P.STOP_SEQUENCES for c in model.calls)


# ------------------------------------------------------------------ modes
def test_single_mode_scores_on_hidden_tests():
    tasks = [task("a"), task("b"), task("c"), task("d")]
    model = ScriptedModel({"a": [GOOD], "b": [VISIBLE_ONLY], "c": [BAD], "d": [CRASH]})
    r = evaluate(model, "single", tasks)
    assert r["mode"] == "single" and r["n_tasks"] == 4 and r["score"] == 0.25
    assert r["mean_attempts"] == 1.0 and r["config_id"] == "A" and r["seed"] == 0
    assert r["prompts_hash"] == P.prompts_hash() and len(r["prompts_hash"]) == 64
    pt = r["per_task"]
    assert [pt[f"T/{n}"]["passed"] for n in "abcd"] == [True, False, False, False]
    assert all(v["attempts"] == 1 and v["visible_passed"] is None and len(v["completions"]) == 1
               for v in pt.values())
    assert pt["T/a"]["error"] == "" and "AssertionError" in pt["T/b"]["error"]
    assert "NameError" in pt["T/d"]["error"]
    assert len(model.calls) == 4                      # exactly one generation per task
    json.dumps(r)                                     # serialisable


def test_agent_mode_repairs_and_counts_attempts():
    tasks = [
        task("first_try"),                 # passes visible at once -> 1 attempt
        task("second_try"),                # fails, repaired on round 1 -> 2 attempts
        task("fourth_try"),                # fixed only on the 3rd repair -> 4 attempts
        task("never"),                     # never passes visible -> 4 attempts, fails
        task("visible_only"),              # passes visible, fails hidden -> 1 attempt, fails
        task("no_visible", visible=False), # no visible test -> one attempt, still counted
        task("no_visible_bad", visible=False),
    ]
    model = ScriptedModel({
        "first_try": [GOOD],
        "second_try": [BAD, GOOD],
        "fourth_try": [BAD, CRASH, BAD, GOOD],
        "never": [BAD, BAD, CRASH, BAD, GOOD],        # a 5th attempt would pass: must not happen
        "visible_only": [VISIBLE_ONLY, GOOD],
        "no_visible": [GOOD],
        "no_visible_bad": [BAD, GOOD],
    })
    r = evaluate(model, "agent", tasks)
    pt = {k.split("/")[1]: v for k, v in r["per_task"].items()}
    assert {k: v["attempts"] for k, v in pt.items()} == {
        "first_try": 1, "second_try": 2, "fourth_try": 4, "never": 4, "visible_only": 1,
        "no_visible": 1, "no_visible_bad": 1}
    assert {k: v["passed"] for k, v in pt.items()} == {
        "first_try": True, "second_try": True, "fourth_try": True, "never": False,
        "visible_only": False, "no_visible": True, "no_visible_bad": False}
    assert {k: v["visible_passed"] for k, v in pt.items()} == {
        "first_try": True, "second_try": True, "fourth_try": True, "never": False,
        "visible_only": True, "no_visible": None, "no_visible_bad": None}
    assert r["n_tasks"] == 7 and r["score"] == pytest.approx(4 / 7)
    assert r["mean_attempts"] == pytest.approx((1 + 2 + 4 + 4 + 1 + 1 + 1) / 7)
    assert pt["fourth_try"]["completions"] == [BAD, CRASH, BAD, GOOD]
    assert all(len(v["completions"]) == v["attempts"] for v in pt.values())
    assert max(v["attempts"] for v in pt.values()) == 1 + P.MAX_REPAIR_ROUNDS


def test_repair_prompt_contents_and_no_hidden_test_leak():
    secret = "assert leaky(123456789) == 123456790"
    t = task("leaky", hidden=f"assert leaky(1) == 2\n{secret}\n")
    long_crash = "    raise ValueError('" + "E" * 1000 + "TAILMARK')\n"
    model = ScriptedModel({"leaky": [long_crash, BAD, GOOD]})
    r = evaluate(model, "agent", [t])
    assert r["per_task"]["T/leaky"]["attempts"] == 3 and r["per_task"]["T/leaky"]["passed"]
    first, rep1, rep2 = (c[0] for c in model.calls)
    assert first == t["prompt"]
    for rep in (rep1, rep2):
        assert rep.endswith(t["prompt"])
        assert "123456789" not in rep                          # hidden test never shown
        assert "\nassert leaky(1) == 2\n" in rep
        assert all(c[1] == 384 for c in model.calls)
    # round 1: failed attempt 1 + its error, truncated to the LAST 400 characters
    assert P._comment((t["prompt"] + long_crash).rstrip()) in rep1     # failed attempt, commented out
    assert "TAILMARK" in rep1 and "Attempt 1 below is WRONG" in rep1 and "# Attempt 2: rewritten" in rep1
    err_text = rep1.split("\nError:\n\n")[1].split('\n"""\n')[0]
    assert len(err_text) <= P.ERROR_CHARS
    # the only live code in a repair prompt is the task prompt at the end
    assert rep1.count("\ndef ") == 1 and rep1.rstrip().endswith('"""doc"""')
    # round 2 carries the latest failed attempt only
    assert P._comment((t["prompt"] + BAD).rstrip()) in rep2 and "TAILMARK" not in rep2
    assert "AssertionError" in rep2 and "Attempt 2 below is WRONG" in rep2 and "# Attempt 3: rewritten" in rep2


def test_repair_template_is_one_constant_with_expected_fields():
    import string

    fields = {f for _, f, _, _ in string.Formatter().parse(P.REPAIR_TEMPLATE) if f}
    assert fields == {"n", "m", "attempt_commented", "tests_plain", "error_plain", "prompt"}
    assert P.REPAIR_TEMPLATE.rstrip().endswith("{prompt}")


def test_truncate_error_keeps_the_tail():
    assert P.truncate_error("a" * 500 + "END") == ("a" * 500 + "END")[-400:]
    assert P.truncate_error("  short  ") == "short"


def test_timeouts_and_infinite_loops_fail_the_task_only():
    tasks = [task("loop"), task("fine")]
    model = ScriptedModel({"loop": ["    while True:\n        pass\n"], "fine": [GOOD]})
    import lab.eval.sandbox as sb

    old = sb.DEFAULT_TIMEOUT
    r = evaluate(model, "single", tasks)
    assert sb.DEFAULT_TIMEOUT == old
    assert r["per_task"]["T/loop"]["passed"] is False and "TimeoutError" in r["per_task"]["T/loop"]["error"]
    assert r["per_task"]["T/fine"]["passed"] is True


def test_evaluate_limit_and_suite_by_name():
    model = ScriptedModel({})
    r = evaluate(model, "single", "mbpp_dev", limit=3)
    assert r["suite"] == "mbpp_dev" and r["n_tasks"] == 3 and r["score"] == 0.0
    assert list(r["per_task"]) == ["MBPP/602", "MBPP/603", "MBPP/604"]
    with pytest.raises(ValueError):
        evaluate(model, "both", "mbpp_dev", limit=1)


# ------------------------------------------------------------------ run_eval plumbing
def test_run_eval_writes_atomically_skips_existing_and_resumes(tmp_path, monkeypatch, capsys):
    from lab.eval import run_eval

    built = []

    def fake_load(config, seed, run_dir, quant_bits, adapter):
        built.append(config)
        return ScriptedModel({})

    monkeypatch.setattr(run_eval, "load_model", fake_load)
    monkeypatch.setenv("LAB_GPU_LOCK_HELD", "1")          # no real GPU use in this test
    args = ["--config", "A", "--suites", "mbpp_dev", "--modes", "single,agent", "--limit", "2",
            "--out-dir", str(tmp_path)]
    assert run_eval.main(args) == 0
    files = sorted(p.name for p in tmp_path.iterdir())
    assert files == ["eval_mbpp_dev_agent_limit2.json", "eval_mbpp_dev_single_limit2.json"]
    d = json.loads((tmp_path / files[0]).read_text())
    assert d["mode"] == "agent" and d["n_tasks"] == 2 and d["limit"] == 2 and "per_task" in d

    # second run: everything exists -> model is not even built
    assert run_eval.main(args) == 0
    assert built == ["A"]
    assert "nothing to do" in capsys.readouterr().out

    # a truncated (crashed) file is redone, the finished one is kept
    (tmp_path / files[0]).write_text("{ broken")
    keep = (tmp_path / files[1]).stat().st_mtime_ns
    assert run_eval.main(args) == 0
    assert built == ["A", "A"]
    assert json.loads((tmp_path / files[0]).read_text())["mode"] == "agent"
    assert (tmp_path / files[1]).stat().st_mtime_ns == keep
    assert not [p for p in tmp_path.iterdir() if ".tmp" in p.name]


def test_run_eval_default_output_locations():
    from pathlib import Path

    import lab.common as common
    from lab.eval.run_eval import default_out_dir

    assert default_out_dir("C", 1, None, None) == common.RUNS_DIR / "C_seed1"
    assert default_out_dir("C", 1, None, Path("x/y")) == Path("x/y")
    assert default_out_dir("C", 0, 8, None) == common.QUANT_DIR / "C_seed0_8bit"


def test_run_eval_trained_config_needs_trainable_pt(tmp_path):
    pytest.importorskip("torch")
    import os

    import lab.common as common
    from lab.eval import run_eval

    if not (common.ROOT / "lab" / "model" / "READY").exists():
        pytest.skip("lab.model not READY")
    os.environ["LAB_GPU_LOCK_HELD"] = "1"
    try:
        called = []
        import lab.model

        orig = lab.model.build_model
        lab.model.build_model = lambda *a, **k: called.append(a) or object()
        try:
            with pytest.raises(SystemExit) as e:
                run_eval.load_model("B", 0, tmp_path, None, False)
            assert "trainable.pt" in str(e.value)
        finally:
            lab.model.build_model = orig
    finally:
        os.environ.pop("LAB_GPU_LOCK_HELD", None)


# ------------------------------------------------------------------ metrics (CPU, tiny fake)
def test_perplexity_with_explicit_tensor_and_speed_with_fake_model():
    torch = pytest.importorskip("torch")
    import math
    from types import SimpleNamespace

    from lab.eval import metrics

    V = 7

    class Uniform(torch.nn.Module):
        device = torch.device("cpu")
        tokenizer = FakeTokenizer()

        def __init__(self):
            super().__init__()
            self.p = torch.nn.Parameter(torch.zeros(1))
            self.seen = []

        def forward(self, input_ids, labels=None, return_traces=False, attention_mask=None):
            logits = torch.zeros(*input_ids.shape, V)
            loss = torch.nn.functional.cross_entropy(logits[:, :-1].reshape(-1, V), labels[:, 1:].reshape(-1))
            return SimpleNamespace(logits=logits, loss=loss, traces=None)

        def generate_batch(self, prompts, max_new_tokens, stop, ignore_eos=False):
            self.seen.append((len(prompts), max_new_tokens, list(stop), ignore_eos))
            return ["x"] * len(prompts)

    m = Uniform()
    seqs = torch.randint(0, V, (5, 33))
    assert metrics.perplexity(m, sequences=seqs, batch_size=2) == pytest.approx(V, rel=1e-5)
    d = metrics.speed(m, details=True)
    assert d["exact"] and d["n_prompts"] == 20 and d["tokens"] == [256] * 20
    assert len(m.seen) == 22 and all(s == (1, 256, [], True) for s in m.seen)     # 2 warmup + 20
    assert d["tokens_per_sec"] > 0 and math.isfinite(d["tokens_per_sec"])
    assert len(set(metrics.SPEED_PROMPTS)) == 20

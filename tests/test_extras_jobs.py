"""CPU tests for the extras jobs (lab/extras/jobs.py, xcommon.py, scripts/extras/make_jobs.py).

Part 1 is logic on stubs and fake result dirs; part 2 runs the eval-only jobs on the small model
with a stubbed `evaluate` and two short perplexity windows. LAB_GPU_LOCK_HELD makes `gpu_lock()`
a no-op so no test ever waits on the queue's lock, and nothing touches CUDA.
"""
import json
import math
import sys
from pathlib import Path

import lab.common as common

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_extras_model import make, perturb  # noqa: E402
from test_train_logic import Tiny  # noqa: E402

from lab.extras import jobs as J  # noqa: E402
from lab.extras import xcommon as X  # noqa: E402
from lab.extras.model import XSpec  # noqa: E402
from lab.model.wrapper import build_model  # noqa: E402

torch.set_num_threads(6)


@pytest.fixture(autouse=True)
def _never_take_the_gpu_lock(monkeypatch):
    monkeypatch.setenv("LAB_GPU_LOCK_HELD", "1")


# =========================================================================== part 1: logic

def _fake_eval(path: Path, n_pass: int, n: int = 10, mode="agent"):
    path.parent.mkdir(parents=True, exist_ok=True)
    per = {f"t{i}": {"passed": i < n_pass, "attempts": 1, "completions": ["    pass\n"]} for i in range(n)}
    path.write_text(json.dumps({"score": n_pass / n, "n_tasks": n, "per_task": per, "mode": mode,
                                "prompts_hash": X.prompts_hash()}))


def _fake_runs(root: Path, table: dict):
    """table: {config: {seed: (humaneval passes, mbpp passes)}} out of 10 tasks each."""
    for cfg, seeds in table.items():
        for seed, (h, m) in seeds.items():
            _fake_eval(root / f"{cfg}_seed{seed}" / "eval_humaneval_agent.json", h)
            _fake_eval(root / f"{cfg}_seed{seed}" / "eval_mbpp_test_agent.json", m)


def test_resolve_ranking_tie_break_and_persistence(tmp_path):
    runs = tmp_path / "runs"
    _fake_runs(runs, {"C": {0: (5, 5), 1: (6, 6)}, "D": {0: (6, 5), 1: (5, 6)}, "E": {0: (4, 4), 1: (4, 5)},
                      "B": {0: (9, 9)}})
    sc = X.pooled_agent_scores(runs)
    assert sc["C"]["mean"] == pytest.approx(0.55) and sc["D"]["mean"] == pytest.approx(0.55)
    assert sc["C"]["n_tasks"] == 20 and set(sc) == {"C", "D", "E"}
    res = X.resolve(runs_dir=runs, path=tmp_path / "resolved.json", results_dir=tmp_path)
    assert res["ranking"] == ["C", "D", "E"] and res["winner"] == "C" and res["top_two"] == ["C", "D"]
    assert res["provisional"] is False
    # later results cannot move the target: seed 2 is ignored, the first resolution is read back
    _fake_runs(runs, {"E": {2: (10, 10)}})
    assert X.pooled_agent_scores(runs)["E"]["mean"] == pytest.approx(0.425)
    _fake_runs(runs, {"E": {0: (10, 10)}})
    assert X.rank(X.pooled_agent_scores(runs))[0] == "E"
    assert X.resolve(runs_dir=runs, path=tmp_path / "resolved.json", results_dir=tmp_path)["winner"] == "C"


def test_resolve_partial_and_missing(tmp_path):
    with pytest.raises(SystemExit):
        X.resolve(runs_dir=tmp_path / "none", path=tmp_path / "r.json", results_dir=tmp_path)
    runs = tmp_path / "runs"
    _fake_runs(runs, {"D": {0: (7, 7)}, "E": {0: (7, 8)}})
    _fake_eval(runs / "C_seed0" / "eval_humaneval_agent.json", 10)      # one suite only: not counted
    res = X.resolve(runs_dir=runs, path=tmp_path / "r.json", results_dir=tmp_path)
    assert res["ranking"] == ["E", "D"] and res["provisional"] is True


def test_span_grid_and_variants():
    assert len(J.span_grid(28)) == 28 * 29 // 2 == 406
    assert len(J.span_grid(28, [1, 2, 4, 6, 10, 14])) == 28 + 27 + 25 + 23 + 19 + 15
    assert J.span_grid(24, [24, 30]) == [(0, 24)]
    assert all(s + length <= 28 for s, length in J.span_grid(28))
    c = {v["name"]: v for v in J.pass_sweep_variants("C")}
    assert set(c) == {"k1", "k3_anchored", "k3_chained"}
    assert c["k1"]["modes"] == ["single", "agent"] and c["k3_chained"]["modes"] == ["single"]
    e = {v["name"]: v for v in J.pass_sweep_variants("E", all_modes=True)}
    assert set(e) == {"k1", "k3_anchored_shift", "k3_chained_shift", "k3_anchored_plain"}
    assert e["k3_anchored_plain"]["spec"].pass3_dca == "plain" and e["k3_chained_shift"]["modes"] == ["single", "agent"]
    with pytest.raises(SystemExit):
        J.pass_sweep_variants("D")


def test_quantile_thresholds():
    absg = torch.arange(1, 1001, dtype=torch.float32) / 1000
    thr = J.quantile_thresholds(absg, [0.1, 0.5, 0.9])
    for f, t in zip([0.1, 0.5, 0.9], thr):
        assert abs(float((absg < t).float().mean()) - f) < 0.002
    assert XSpec(exit_threshold=math.inf).to_json()["exit_threshold"] == "inf"


def test_quant_all_emits_only_missing_and_forces_backend(tmp_path, monkeypatch):
    monkeypatch.setattr(common, "RUNS_DIR", tmp_path / "runs")
    monkeypatch.setattr(common, "QUANT_DIR", tmp_path / "quant")
    monkeypatch.setattr(X, "EXTRAS_DIR", tmp_path / "extras")
    for cfg in ("B", "C", "E"):                       # D was never trained
        (tmp_path / "runs" / f"{cfg}_seed0").mkdir(parents=True)
        (tmp_path / "runs" / f"{cfg}_seed0" / "trainable.pt").write_bytes(b"x")
    (tmp_path / "quant" / "A_seed0_4bit").mkdir(parents=True)
    (tmp_path / "quant" / "A_seed0_4bit" / "metrics.json").write_text(json.dumps({"quant_backend": "rtn"}))
    calls = []

    def runner(cmd):
        calls.append(cmd)
        cfg = cmd[cmd.index("--config") + 1]
        d = tmp_path / "quant" / f"{cfg}_seed0_4bit"
        d.mkdir(parents=True, exist_ok=True)
        (d / "metrics.json").write_text(json.dumps({"quant_backend": "rtn"}))
        return 1 if cfg == "E" else 0

    assert J.quant_all(4, runner=runner) == 1        # one model failed -> the job fails, others still ran
    assert [c[c.index("--config") + 1] for c in calls] == ["B", "C", "E"]
    for c in calls:
        assert c[1:3] == ["-m", "lab.eval.run_eval"] and c[c.index("--quant-bits") + 1] == "4"
        assert c[c.index("--quant-backend") + 1] == "rtn" and "--metrics" in c and "--out-dir" not in c
    rec = json.loads((tmp_path / "extras" / "quant_all" / "job_4bit.json").read_text())
    assert rec["jobs"]["D"]["status"] == "skipped" and rec["jobs"]["E"]["status"] == "failed"
    assert rec["backends_consistent"] is True and rec["prompts_hash"] == X.prompts_hash()


def _tiny_kw():
    seqs = torch.randint(0, 64, (8, 12), generator=torch.Generator().manual_seed(7))
    return dict(seq_len=12, eff_batch=4, micro_batch=2, device="cpu", model_factory=Tiny, sequences=seqs,
                warmup_steps=3, lr_lora=1e-2, lr_new=1e-2)


def test_train_extra_halfway_checkpoint_is_exact(tmp_path):
    from lab.train.train import train
    tokens = 10 * 4 * 12                                      # 10 optimizer steps
    ref = train("B", 0, tokens, tmp_path / "ref", **_tiny_kw())
    half_ref = train("B", 0, tokens, tmp_path / "ref5", stop_after_steps=None, **_tiny_kw())
    assert ref["steps"] == half_ref["steps"] == 10
    done = X.train_extra("B", 0, tokens, tmp_path / "x" / "B_seed0", "test", halfway=True, **_tiny_kw())
    assert done["steps"] == 10 and not done["diverged"]
    out = tmp_path / "x" / "B_seed0"
    a = torch.load(tmp_path / "ref" / "trainable.pt", weights_only=True)
    b = torch.load(out / "trainable.pt", weights_only=True)
    assert all(torch.equal(a[k], b[k]) for k in a)            # stopping at the halfway point changed nothing
    half = torch.load(out / "half" / "trainable.pt", weights_only=True)
    assert json.loads((out / "half" / "half.json").read_text())["step"] == 5
    assert any(not torch.equal(half[k], b[k]) for k in b)
    # the halfway parameters are the state after exactly 5 steps of the 10-step schedule
    with pytest.raises(Exception):
        train("B", 0, tokens, tmp_path / "five", stop_after_steps=5, ckpt_every_steps=5, **_tiny_kw())
    ck = torch.load(tmp_path / "five" / "checkpoint.pt", weights_only=False)
    assert ck["step"] == 5 and all(torch.equal(ck["trainable"][k], half[k]) for k in half)
    # re-invoking is a no-op and keeps the files
    again = X.train_extra("B", 0, tokens, out, "test", halfway=True, **_tiny_kw())
    assert again["steps"] == 10


def test_train_extra_divergence_rule(tmp_path, monkeypatch):
    import lab.train.train as T
    calls = []

    def fake_train(config_id, seed, tokens, out_dir, **ov):
        calls.append(ov["lr_scale"])
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        (Path(out_dir) / "train_log.jsonl").write_text("{}\n")
        return {"diverged": ov["lr_scale"] == 1.0, "divergence_reason": "test", "steps": 7, "lr_scale": ov["lr_scale"]}

    monkeypatch.setattr(T, "train", fake_train)
    out = tmp_path / "exp" / "X_seed0"
    done = X.train_extra("X", 0, 1000, out, "test")
    assert calls == [1.0, 0.5] and done["lr_scale"] == 0.5
    assert (tmp_path / "exp" / "diverged" / "X_seed0_lr1.0" / "train_log.jsonl").exists()
    marker = json.loads((tmp_path / "exp" / "X_seed0.lr_scale.json").read_text())
    assert marker["lr_scale"] == 0.5 and marker["reason"] == "test"
    X.train_extra("X", 0, 1000, out, "test")                 # resumed job: straight to the halved rates
    assert calls == [1.0, 0.5, 0.5]
    monkeypatch.setattr(T, "train", lambda *a, **k: {"diverged": True})
    with pytest.raises(SystemExit) as e:
        X.train_extra("X", 0, 1000, out, "test")             # second divergence: give up, exit code 3
    assert e.value.code == T.EXIT_DIVERGED
    calls.clear()
    monkeypatch.setattr(T, "train", fake_train)
    X.train_extra("Y", 0, 1000, tmp_path / "exp" / "Y_seed0", "test", start_lr_scale=0.5)
    assert calls == [0.5]                                    # a model halved in the main plan starts halved


def test_settings_check_against_seed0(tmp_path, monkeypatch):
    monkeypatch.setattr(common, "RUNS_DIR", tmp_path)
    assert J._check_same_settings_as_seed0("B", 51_200_000, 1.0, "t") is None       # nothing to compare
    cfg = {"tokens_per_run": 51_200_000, "micro_batch": 1, "grad_ckpt": False, "seq_len": 1024, "eff_batch": 16,
           "lr_lora": 1e-4, "lr_new": 1e-3, "warmup_steps": 200, "model_id": common.MODEL_ID, "lr_scale": 1.0,
           "custom_model_factory": False}
    (tmp_path / "B_seed0").mkdir()
    (tmp_path / "B_seed0" / "config.json").write_text(json.dumps(cfg))
    assert J._check_same_settings_as_seed0("B", 51_200_000, 1.0, "t")["tokens_per_run"] == 51_200_000
    assert "note" in J._check_same_settings_as_seed0("B", 51_200_000, 0.5, "t")      # marker differs: follow it
    with pytest.raises(SystemExit):
        J._check_same_settings_as_seed0("B", 40_000_000, 1.0, "t")
    (tmp_path / "B_seed0" / "config.json").write_text(json.dumps({**cfg, "micro_batch": 2}))
    with pytest.raises(SystemExit):
        J._check_same_settings_as_seed0("B", 51_200_000, 1.0, "t")


def test_reproduce_check_compares_with_the_main_run(tmp_path, monkeypatch):
    import lab.eval.generate as G
    tok = build_tokenizer()
    tasks = X.first_batches("humaneval", tok, 2)
    assert len(tasks) == 16
    from lab.eval.suites import load_suite
    full = load_suite("humaneval")
    lens = sorted((len(tok(t["prompt"], add_special_tokens=False)["input_ids"]) for t in full), reverse=True)
    assert min(len(tok(t["prompt"], add_special_tokens=False)["input_ids"]) for t in tasks) >= lens[16]
    assert [t["task_id"] for t in tasks] == [t["task_id"] for t in full if t in tasks]      # suite order kept
    saved = {"prompts_hash": X.prompts_hash(),
             "per_task": {t["task_id"]: {"completions": [f"    return {i}\n", "x"]} for i, t in enumerate(tasks)}}
    (tmp_path / "eval_humaneval_single.json").write_text(json.dumps(saved))
    model = type("M", (), {"tokenizer": tok})()
    monkeypatch.setattr(G, "generate_completions", lambda m, prompts: [f"    return {i}\n" for i in range(len(prompts))])
    assert X.reproduce_check(model, tmp_path, "t")["identical"] == 16
    monkeypatch.setattr(G, "generate_completions", lambda m, prompts: ["    return 0\n"] * len(prompts))
    with pytest.raises(SystemExit):
        X.reproduce_check(model, tmp_path, "t")
    saved["prompts_hash"] = "other"
    (tmp_path / "eval_humaneval_single.json").write_text(json.dumps(saved))
    with pytest.raises(SystemExit):
        X.reproduce_check(model, tmp_path, "t")


_TOK = {}


def build_tokenizer():
    if "t" not in _TOK:
        from transformers import AutoTokenizer
        _TOK["t"] = AutoTokenizer.from_pretrained(common.FALLBACK_MODEL)
    return _TOK["t"]


def test_make_jobs_order_and_ids():
    sys.path.insert(0, str(common.ROOT / "scripts" / "extras"))
    import make_jobs
    jobs, info = make_jobs.build_jobs()
    ids = [j["id"] for j in jobs]
    assert all(i.startswith("x_") for i in ids) and len(set(ids)) == len(ids)
    groups = []
    for j in jobs:
        if not groups or groups[-1] != j["group"]:
            groups.append(j["group"])
    assert groups == ["pass_sweep", "where_to_loop", "quant_all", "early_exit", "seed2", "size_0p5b", "gate_only",
                      "double_budget", "dca_qkv", "two_gate", "plus_tests"]
    for j in jobs:
        assert (common.ROOT / j["cmd"][0]).exists() and j["hours_low"] <= j["hours_high"]
    assert len(make_jobs.build_jobs(with_optional=True)[0]) == len(jobs) + 2
    # every command line parses
    for j in jobs:
        if j["group"] == "plus_tests":
            continue
        name = Path(j["cmd"][0]).stem
        ap_argv = [name] + j["cmd"][1:] + ["--help"]
        with pytest.raises(SystemExit) as e:
            J.main(ap_argv)
        assert e.value.code == 0


# =========================================================================== part 2: small model

@pytest.fixture(scope="module")
def base():
    m = build_model("A", 0, model_id=common.FALLBACK_MODEL, device="cpu", dtype=torch.float32)
    return m.hf, m.tokenizer


@pytest.fixture()
def tiny_world(base, monkeypatch, tmp_path):
    """Jobs wrap the one loaded HF copy; evaluation and perplexity are tiny."""
    import lab.eval as E
    import lab.eval.metrics as M
    calls = {"evaluate": 0}
    tok = base[1]
    text = "def add(a, b):\n    return a + b\n\n\ndef sub(a, b):\n    return a - b\n\n\nprint(add(1, 2), sub(3, 4))\n"
    win = tok(text, return_tensors="pt")["input_ids"][:, :24]
    windows = torch.cat([win, win.flip(1)])

    def fake_build(config, seed, spec=None, model_id=None, device="cuda", dtype=None):
        assert device == "cpu"
        return make(base, config, spec, seed)

    def fake_evaluate(model, mode, suite, limit=None, batch_size=None, log=None):
        calls["evaluate"] += 1
        prompts = ["def add(a, b):\n    return", "import os\n\n\ndef names(root):\n    return"]
        texts = model.generate_batch(prompts, 4, [])
        name = suite if isinstance(suite, str) else "mbpp_dev"
        per = {f"{name}/{i}": {"passed": i == 0, "attempts": 1, "visible_passed": None, "completions": [t],
                               "error": ""} for i, t in enumerate(texts)}
        return {"suite": name, "mode": mode, "config_id": model.config_id, "seed": model.seed, "n_tasks": 2,
                "score": 0.5, "mean_attempts": 1.0, "prompts_hash": X.prompts_hash(), "per_task": per}

    monkeypatch.setattr(J, "build_extras", fake_build)
    monkeypatch.setattr(E, "evaluate", fake_evaluate)
    monkeypatch.setattr(X, "clean_windows", lambda n=None: (windows[:n] if n else windows, "testwin"))
    monkeypatch.setattr(M, "perplexity", lambda model, **kw: math.exp(sum(X.window_losses(model, windows)) / 2))
    monkeypatch.setattr(X, "EXTRAS_DIR", tmp_path / "extras")
    return calls


def _trained_run(base, tmp_path, config, sharpen_gate=False):
    m = perturb(make(base, config))
    if sharpen_gate:
        with torch.no_grad():
            m.gate.w.mul_(8.0)
    run = tmp_path / "runs" / f"{config}_seed0"
    run.mkdir(parents=True)
    torch.save(m.trainable_state_dict(), run / "trainable.pt")
    return run


@pytest.mark.parametrize("config", ["C", "E"])
def test_pass_sweep_job_small_model(base, tiny_world, tmp_path, config):
    run = _trained_run(base, tmp_path, config)
    out = tmp_path / "out"
    kw = dict(selfcheck=False, run_dir=run, out_root=out, suites=["mbpp_test"], device="cpu", dtype=torch.float32)
    assert J.pass_sweep(config, 0, **kw) == 0
    variants = {v["name"]: v for v in J.pass_sweep_variants(config)}
    ppl = {}
    for name in ["k2"] + list(variants):
        mc = json.loads((out / name / "metrics_clean.json").read_text())
        assert mc["extras"]["variant"] == name and mc["windows_id"] == "testwin" and mc["n_windows"] == 2
        assert mc["extras"]["source_run"] == run.as_posix() and mc["prompts_hash"] == X.prompts_hash()
        assert mc["layer_passes"] == {"k1": 24, "k2": 32}.get(name, 40)
        ppl[name] = mc["perplexity_clean"]
    assert len({round(v, 6) for v in ppl.values()}) == len(ppl)          # every variant is a different model
    assert not (out / "k2" / "eval_mbpp_test_single.json").exists()      # k = 2 scores are the main run's
    for name, v in variants.items():
        for mode in ("single", "agent"):
            p = out / name / f"eval_mbpp_test_{mode}.json"
            assert p.exists() == (mode in v["modes"])
            if p.exists():
                d = json.loads(p.read_text())
                assert d["extras"]["spec"] == v["spec"].to_json() and d["extras"]["semantics"]
                assert d["layer_passes"] == (24 if name == "k1" else 40) and d["model_source"] == "lab.extras"
    n = tiny_world["evaluate"]
    assert n == sum(len(v["modes"]) for v in variants.values())
    assert J.pass_sweep(config, 0, **kw) == 0 and tiny_world["evaluate"] == n         # resumable: nothing redone
    # a seed that was never trained is skipped loudly, not failed
    assert J.pass_sweep(config, 1, selfcheck=False, run_dir=tmp_path / "nope", out_root=tmp_path / "o2",
                        device="cpu") == 0
    assert (tmp_path / "o2" / "skipped.json").exists()


def test_where_to_loop_job_small_model(base, tiny_world, tmp_path):
    out = tmp_path / "wtl"
    kw = dict(n_windows=2, n_tasks=3, mode1_lengths=[8], ppl_lengths=[8, 24], selfcheck=False, out_root=out,
              device="cpu", dtype=torch.float32, max_ppl_factor=1e9)
    assert J.where_to_loop(budget_hours=0.0, **kw) == 0               # no budget: only the baseline
    st = json.loads((out / "cells.json").read_text())
    assert set(st["cells"]) == {"baseline|0|0"} and st["cut"]["finished"] is False
    assert st["cut"]["cells_without_perplexity"] == 2 * 18 and st["cut"]["mode1_cells_not_run_for_budget"] == 2 * 17
    base_ppl = st["cells"]["baseline|0|0"]["ppl"]
    assert st["cells"]["baseline|0|0"]["mode1"] == 0.5 and st["meta"]["task_suite"] == "mbpp_dev"
    assert len(st["meta"]["task_ids"]) == 3 and st["meta"]["middle_block"] == [8, 8]
    n0 = tiny_world["evaluate"]
    assert J.where_to_loop(budget_hours=1.0, **kw) == 0               # resumed with budget: completes
    st = json.loads((out / "cells.json").read_text())
    assert st["cut"]["finished"] is True and len(st["cells"]) == 1 + 2 * 18
    assert tiny_world["evaluate"] == n0 + 2 * 17                      # baseline Mode 1 not redone
    for key, c in st["cells"].items():
        if key.startswith("baseline"):
            continue
        assert c["layer_passes"] == 24 + c["length"] and c["ppl"] != base_ppl
        assert (c.get("mode1_status") == "done") == (c["length"] == 8)
    assert st["cells"]["naive|0|24"]["ppl"] != st["cells"]["gated|0|24"]["ppl"]
    assert (out / "mode1" / "naive_3_8.json").exists()
    d = json.loads((out / "mode1" / "gated_3_8.json").read_text())
    assert d["extras"] == {"experiment": "where_to_loop", "variant": "gated", "start": 3, "length": 8, "gate": 0.25}
    # cells above the perplexity cap are never generated for, and never scored
    out2 = tmp_path / "wtl2"
    kw2 = {**kw, "out_root": out2, "max_ppl_factor": 0.0, "ppl_lengths": [8]}
    assert J.where_to_loop(budget_hours=1.0, **kw2) == 0
    st2 = json.loads((out2 / "cells.json").read_text())
    assert all(c["mode1_status"] == "skipped_ppl" and "mode1" not in c
               for k, c in st2["cells"].items() if not k.startswith("baseline"))
    with pytest.raises(SystemExit):                                   # other settings on the same state file
        J.where_to_loop(budget_hours=1.0, **{**kw, "gate": 0.5})


def test_early_exit_job_small_model(base, tiny_world, tmp_path):
    run = _trained_run(base, tmp_path, "C", sharpen_gate=True)
    out = tmp_path / "ee"
    kw = dict(selfcheck=False, run_dir=run, out_root=out, suites=["mbpp_test"], device="cpu", dtype=torch.float32,
              n_cal_tasks=2)
    assert J.early_exit("C", 0, **kw) == 0
    cal = json.loads((out / "calibration.json").read_text())
    assert cal["calibration_suite"] == "mbpp_dev" and cal["n_tasks"] == 2 and cal["n_tokens"] > 20
    assert cal["fractions"] == [0.1, 0.25, 0.5, 0.75, 0.9] and cal["thresholds"] == sorted(cal["thresholds"])
    fr = []
    for f in (10, 25, 50, 75, 90):
        d = json.loads((out / f"q{f}" / "eval_mbpp_test_single.json").read_text())
        ex = d["exit"]
        assert ex["tokens"] > 0 and ex["exit_mode"] == "kv_passone"
        assert ex["avg_layer_passes"] == pytest.approx(24 + 8 * (1 - ex["skip_fraction"]))
        assert d["extras"]["threshold"] == ex["threshold"] and d["extras"]["target_skip_fraction"] == f / 100
        fr.append(ex["skip_fraction"])
        assert (out / f"q{f}" / "eval_mbpp_test_agent.json").exists() == (f in (25, 50, 75))
    assert fr == sorted(fr) and fr[0] < fr[-1]
    gz = json.loads((out / "q50_gate_zero" / "eval_mbpp_test_single.json").read_text())
    assert gz["exit"]["avg_layer_passes"] == 32.0 and gz["exit"]["exit_mode"] == "gate_zero"
    n = tiny_world["evaluate"]
    assert n == 5 + 3 + 1
    assert J.early_exit("C", 0, **kw) == 0 and tiny_world["evaluate"] == n


def test_size_selfchecks_on_small_model(base):
    """`size_0p5b` pre-checks: identity at init, and the 0.5B tokenizer matches the corpus's (1.5B) one."""
    for cfg in ("A", "B", "E"):
        assert X.identity_check(make(base, cfg), "t") == 0.0
    info = X.check_tokenizer_matches_corpus(make(base, "A"))
    assert info["same_vocab_as"] == common.PRIMARY_MODEL and info["eos_token_id"] == info["corpus_eos_token_id"]
    broken = perturb(make(base, "C"))
    with pytest.raises(SystemExit):
        X.identity_check(broken, "t")


def test_standard_eval_writes_main_format(base, tiny_world, tmp_path, monkeypatch):
    import lab.eval.metrics as M
    monkeypatch.setattr(M, "compute_metrics", lambda model: {
        "perplexity": 3.0, "tokens_per_sec": 1.0, "peak_vram_mb": 0.0, "added_params": model.added_param_count(),
        "layer_passes": model.layer_passes_per_token})
    m = perturb(make(base, "C_two_gate"))
    rec = {"experiment": "two_gate", "config_id": "C_two_gate", "seed": 0}
    X.standard_eval(m, tmp_path / "run", rec, "t")
    names = sorted(p.name for p in (tmp_path / "run").iterdir())
    assert names == ["eval_humaneval_agent.json", "eval_humaneval_single.json", "eval_mbpp_test_agent.json",
                     "eval_mbpp_test_single.json", "metrics.json", "metrics_clean.json"]
    met = json.loads((tmp_path / "run" / "metrics.json").read_text())
    assert met["extras"] == rec and met["layer_passes"] == 32 and met["prompts_hash"] == X.prompts_hash()
    ev = json.loads((tmp_path / "run" / "eval_humaneval_agent.json").read_text())
    assert {"suite", "mode", "config_id", "seed", "n_tasks", "score", "mean_attempts", "prompts_hash", "per_task",
            "extras", "model_id"} <= ev.keys() and ev["config_id"] == "C_two_gate"
    from lab.extras import report as R
    r = R.load_dir(tmp_path / "run")                        # the report reads what the jobs write
    assert r["pooled"]["agent"] == 0.5 and r["ppl_clean"] and r["extras"]["experiment"] == "two_gate"
    n = tiny_world["evaluate"]
    X.standard_eval(m, tmp_path / "run", rec, "t")
    assert tiny_world["evaluate"] == n

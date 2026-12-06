"""Aggregation and plots on fake data in a temp dir: full layout, partial layout, safety."""
import json
import shutil

import pytest

from lab import common
from lab.report import _fake, aggregate, plots


@pytest.fixture(scope="module")
def full(tmp_path_factory):
    d = tmp_path_factory.mktemp("fake_full") / "results"
    _fake.generate(d)
    return d


@pytest.fixture(scope="module")
def partial(tmp_path_factory):
    d = tmp_path_factory.mktemp("fake_partial") / "results"
    _fake.generate(d, partial=True)
    return d


def test_full_summary_is_complete(full):
    r = aggregate.run(full, n_boot=2000)
    S = json.loads(r["summary_path"].read_text(encoding="utf-8"))
    assert S["fake"] is True and S["missing"] == [] and S["warnings"] == []
    assert S["model_order"] == ["A", "A_naive_loop", "B", "C", "D", "E"]
    for cid in "BCDE":
        m = S["models"][cid]
        assert m["seeds_found"] == [0, 1]
        for scope in ("humaneval", "mbpp_test", "pooled"):
            for mode in ("single", "agent"):
                e = m["scores"][scope][mode]
                assert set(e["per_seed"]) == {"0", "1"}
                assert e["mean"] == pytest.approx(sum(e["per_seed"].values()) / 2)
                assert e["min"] <= e["mean"] <= e["max"]
        for k in aggregate.METRIC_KEYS:
            assert m["metrics"][k]["mean"] is not None
    raw = json.loads((full / "runs" / "C_seed1" / "eval_humaneval_agent.json").read_text())
    n_pass = sum(t["passed"] for t in raw["per_task"].values())
    assert S["models"]["C"]["scores"]["humaneval"]["agent"]["per_seed"]["1"] == pytest.approx(n_pass / 164)
    assert S["models"]["C"]["scores"]["humaneval"]["agent"]["n_tasks"] == 164
    assert S["models"]["A"]["scores"]["pooled"]["single"]["n_tasks"] == 164 + 257
    # naive loop: Mode 1 only
    assert S["models"]["A_naive_loop"]["scores"]["humaneval"]["agent"]["mean"] is None
    assert S["models"]["A_naive_loop"]["scores"]["humaneval"]["single"]["mean"] is not None
    # comparisons: C, D, E x 2 modes x (2 suites + pooled)
    keys = {(c["model"], c["mode"], c["scope"]) for c in S["comparisons"]}
    assert len(S["comparisons"]) == 18 and len(keys) == 18
    for c in S["comparisons"]:
        assert c["baseline"] == "B" and c["lo"] <= c["diff"] <= c["hi"]
        assert c["significant"] == (c["lo"] > 0 or c["hi"] < 0)
        assert c["n_resamples"] == 2000 and c["balanced_seeds"]
        mm = S["models"][c["model"]]["scores"][c["scope"]][c["mode"]]["mean"]
        bm = S["models"]["B"]["scores"][c["scope"]][c["mode"]]["mean"]
        assert c["diff"] == pytest.approx(mm - bm)
    assert S["winner"]["config"] == "E" and S["winner"]["provisional"] is False
    q = S["quantization"]
    assert [(r_["config"], r_["bits"]) for r_ in q["rows"]] == [("A", 8), ("A", 4), ("E", 8), ("E", 4)]
    assert q["simulated_memory"] is True
    for r_ in q["rows"]:
        e = r_["scores"]["pooled"]["agent"]
        assert e["drop"] == pytest.approx(e["full"] - e["quant"])
    assert len(S["training"]) == 8 and all(t["done"] and t["diverged"] is False for t in S["training"])
    assert S["gpu_budget"]["source"] == "gpu_budget.json" and 20 < S["gpu_budget"]["total_gpu_hours"] < 45
    assert set(S["traces"]) == {"C_seed0", "D_seed0", "E_seed0"}

    md = r["results_md"].read_text(encoding="utf-8")
    assert r["results_md"] == full / "RESULTS.md"
    assert "FAKE DATA" in md and "Status: **complete**" in md
    for cid in aggregate.MODEL_ORDER:
        assert aggregate.MODEL_LABEL[cid] in md
    # results table comes right after a two-line header
    lines = md.split("\n")
    assert lines[0].startswith("# ") and lines[1].startswith("Generated ") and lines[2] == ""
    assert lines[3].startswith("| Model | HumanEval Mode 1 | HumanEval Mode 2 |") and lines[5].startswith("| A Baseline |")
    assert md.index("| E Loop + DCA |") < md.index("## How to read this") < md.index("BEGIN HAND-WRITTEN: findings")
    for needle in ("## How to read this", "Mode 2 (agent loop", "is the headline number", "A is evaluated once",
                   "un-merged LoRA", "minimum and maximum over seeds", "DEVIATIONS item 12",
                   "## Pooled over both suites", "## GPU hours", "## Suspicious items (automatic checks)",
                   "## Evaluation health (automatic)", "## Held-out perplexity on overlap-free windows",
                   "primary comparison: pooled Mode 2", "secondary: per suite and per mode",
                   "6_training_loss" if (full / "plots" / "6_training_loss.png").exists() else "## Plots",
                   "## Paired bootstrap", "## Quantization footnote",
                   "## Training runs", "Total GPU time", "simulated, not realised",
                   "BEGIN HAND-WRITTEN: findings", "BEGIN HAND-WRITTEN: sandbox",
                   "BEGIN HAND-WRITTEN: suspicious", "## Missing"):
        assert needle in md, needle


def test_bootstrap_is_reproducible(full):
    a = aggregate.build_summary(full, n_boot=500)
    b = aggregate.build_summary(full, n_boot=500)
    assert a["comparisons"] == b["comparisons"]


def test_hand_written_notes_survive_regeneration(full):
    notes = full / "notes"
    notes.mkdir(exist_ok=True)
    (notes / "findings.md").write_text("1. A hand-written finding that must persist.\n", encoding="utf-8")
    try:
        for _ in range(2):
            md = aggregate.run(full, n_boot=200)["results_md"].read_text(encoding="utf-8")
            assert "1. A hand-written finding that must persist." in md
            assert md.count("BEGIN HAND-WRITTEN") == 3
            assert md.count("Not written yet") == 2     # the two other sections are placeholders
    finally:
        shutil.rmtree(notes)


def test_partial_results_render_with_gaps(partial):
    r = aggregate.run(partial, n_boot=500)
    S = r["summary"]
    assert S["models"]["D"]["seeds_found"] == [] and S["models"]["D"]["scores"]["pooled"]["agent"]["mean"] is None
    assert S["models"]["E"]["scores"]["humaneval"]["agent"]["mean"] is not None
    assert S["models"]["E"]["scores"]["mbpp_test"]["agent"]["mean"] is None
    assert S["models"]["E"]["scores"]["pooled"]["agent"]["mean"] is None
    got = {(c["model"], c["mode"], c["scope"]) for c in S["comparisons"]}
    assert ("C", "agent", "pooled") in got and ("E", "agent", "humaneval") in got
    assert ("E", "agent", "pooled") not in got and not any(g[0] == "D" for g in got)
    miss = "\n".join(S["missing"])
    for needle in ("runs/D_seed0: whole run missing", "runs/A_naive_loop_seed0: whole run missing",
                   "runs/E_seed0: eval_mbpp_test_agent.json", "runs/E_seed0: metrics.json",
                   "runs/B_seed1: train_done.json", "quant/A_seed*_4bit", "traces/E_seed*.json",
                   "gpu_budget.json"):
        assert needle in miss, needle
    assert S["winner"]["provisional"] is True
    unfinished = [t for t in S["training"] if t["run"] == "B_seed1"][0]
    assert unfinished["done"] is False and unfinished["final_loss"] is not None
    assert "sum of training runs only" in S["gpu_budget"]["source"]
    md = r["results_md"].read_text(encoding="utf-8")
    assert "PARTIAL" in md and "| D DCA | – | – |" in md and "Comparisons not available yet" in md
    assert "Provisional" in md


def test_empty_results_dir_does_not_crash(tmp_path):
    d = tmp_path / "empty"
    d.mkdir()
    r = aggregate.run(d, n_boot=100)
    assert r["summary"]["comparisons"] == [] and len(r["summary"]["missing"]) >= 10
    assert "No comparison possible yet" in r["results_md"].read_text(encoding="utf-8")
    paths = plots.render_all(d, summary=r["summary"])
    assert len(paths) == 12 and all(p.stat().st_size > 1000 for p in paths)


def test_automatic_checks_fire(tmp_path):
    d = tmp_path / "bad" / "results"
    _fake.generate(d)
    runs = d / "runs"
    # trained run identical to the baseline (weights not loaded)
    for f in ("eval_humaneval_single.json", "eval_mbpp_test_single.json"):
        shutil.copy(runs / "A_seed0" / f, runs / "D_seed0" / f)
    p = runs / "C_seed0" / "eval_humaneval_agent.json"
    ev = json.loads(p.read_text())
    ev["prompts_hash"] = "0" * 64
    for t in list(ev["per_task"])[:100]:
        del ev["per_task"][t]
    ev["score"] = 0.999
    p.write_text(json.dumps(ev))
    td = json.loads((runs / "E_seed1" / "train_done.json").read_text())
    td.update(diverged=True, tokens=123)
    (runs / "E_seed1" / "train_done.json").write_text(json.dumps(td))
    (runs / "B_seed1" / "metrics.json").write_text("{not json")
    S = aggregate.build_summary(d, n_boot=200)
    w = "\n".join(S["warnings"])
    for needle in ("D_seed0: per-task humaneval Mode 1 results are IDENTICAL to baseline A",
                   "DIFFERENT prompt files", "'score' field 0.9990 disagrees",
                   "humaneval/agent: task counts differ", "not 164", "E_seed1: training diverged",
                   "different token budgets", "could not read metrics.json in B_seed1",
                   "tasks not shared by both models were ignored"):
        assert needle in w, needle
    assert any("B_seed1: metrics.json" in m for m in S["missing"])


def test_plots_render_svg_and_png(full, partial):
    for d in (full, partial):
        paths = plots.render_all(d)
        names = sorted(p.name for p in paths)
        assert names == sorted(f"{s}.{e}" for s in plots.PLOT_STEMS for e in ("svg", "png"))
        for p in paths:
            assert p.parent == d / "plots" and p.stat().st_size > 3000
            head = p.read_bytes()[:300]
            assert head.startswith(b"\x89PNG") if p.suffix == ".png" else (b"<svg" in head or b"<?xml" in head)
    g = plots.load_gate_by_type(full)
    assert set(g) == {"C", "E"} and g["C"]["stats"]["identifier"]["mean"] > g["C"]["stats"]["whitespace"]["mean"]
    md = aggregate.run(full, n_boot=200)["results_md"].read_text(encoding="utf-8")
    assert "![Gate value by token type](plots/5_gate_by_token_type.png)" in md


def test_model_colours_are_fixed_per_model():
    assert len(set(plots.MODEL_COLOR.values())) == len(plots.MODEL_COLOR) == 6
    assert set(plots.MODEL_COLOR) == set(common.CONFIG_IDS)


def test_never_writes_fake_data_or_reports_into_real_locations(tmp_path, full):
    with pytest.raises(SystemExit):
        _fake.generate(common.RESULTS_DIR)
    with pytest.raises(SystemExit):
        _fake.generate(common.RESULTS_DIR / "runs")
    with pytest.raises(SystemExit):
        _fake.generate(common.ROOT / "somewhere_else_in_repo")
    with pytest.raises(SystemExit):
        aggregate.run(full, out=common.ROOT / "RESULTS.md")
    with pytest.raises(SystemExit):
        plots.render_all(full, out_dir=common.PLOTS_DIR)
    assert aggregate.default_out(common.RESULTS_DIR) == common.ROOT / "RESULTS.md"
    assert aggregate.default_out(full) == full / "RESULTS.md"
    real = tmp_path / "not_fake"
    (real / "runs").mkdir(parents=True)
    with pytest.raises(SystemExit):
        _fake.generate(real)                      # will not clean a dir that is not marked FAKE_DATA


# =========================================================================== real-format checks

def _copy_full(full, tmp_path, name="r"):
    d = tmp_path / name / "results"
    shutil.copytree(full, d, ignore=shutil.ignore_patterns("plots", "RESULTS.md", "summary.json"))
    return d


def _edit(path, **changes):
    j = json.loads(path.read_text(encoding="utf-8"))
    j.update(changes)
    path.write_text(json.dumps(j), encoding="utf-8")
    return j


def test_primary_comparison_bonferroni_sign_check_and_noise_floor(full):
    S = aggregate.build_summary(full, n_boot=2000)
    P = S["primary"]
    assert P["level"] == pytest.approx(1 - 0.05 / 3) and P["n_comparisons"] == 3
    assert [(r["model"], r["baseline"], r["scope"], r["mode"]) for r in P["rows"]] == \
        [(c, "B", "pooled", "agent") for c in "CDE"]
    for r in P["rows"]:
        assert r["level"] == pytest.approx(1 - 0.05 / 3) and r["seeds_model"] == r["seeds_baseline"] == [0, 1]
        assert set(r["per_seed_diff"]) == {"0", "1"} and r["n_tasks"] == 421
        assert r["diff"] == pytest.approx(sum(r["per_seed_diff"].values()) / 2)
        same = all(v > 0 for v in r["per_seed_diff"].values()) or all(v < 0 for v in r["per_seed_diff"].values())
        assert r["same_sign"] == same
        assert r["primary_real"] == (r["significant"] and same) == (r["verdict"] == "real")
        # corrected interval is wider than the secondary 95% one
        sec = [c for c in S["comparisons"] if (c["model"], c["scope"], c["mode"]) == (r["model"], "pooled", "agent")][0]
        assert sec["level"] == 0.95 and r["lo"] <= sec["lo"] and r["hi"] >= sec["hi"]
        assert r["diff"] == pytest.approx(sec["diff"])
    # noise floor: B seed 1 minus B seed 0, every mode/scope at 95% and pooled Mode 2 also at 98.33%
    nb = [r for r in S["noise_floor"] if r["config"] == "B"]
    assert len(nb) == 7 and {r["config"] for r in S["noise_floor"]} == {"B", "C", "D", "E"}
    pooled = [r for r in nb if (r["scope"], r["mode"]) == ("pooled", "agent")]
    assert sorted(round(r["level"], 4) for r in pooled) == [0.95, 0.9833]
    b = S["models"]["B"]["scores"]["pooled"]["agent"]["per_seed"]
    assert pooled[0]["diff"] == pytest.approx(b["1"] - b["0"])
    md = aggregate.render_markdown(S, full / "notes", "plots", None)
    assert "98.33% interval (pp)" in md and "Seed 0 alone (pp)" in md and "Seed 1 alone (pp)" in md
    assert "B seed 1 minus B seed 0" in md and "noise floor: B seed 1 minus B seed 0" in md
    assert "interval excludes zero (task sampling only)" in md or "interval includes zero" in md
    assert "MBPP carries 61%" in md and "selected post hoc" in md


def test_one_seed_is_never_a_real_primary_result_and_unequal_seeds_use_common_seeds(partial):
    S = aggregate.build_summary(partial, n_boot=500)
    rows = {r["model"]: r for r in S["primary"]["rows"]}
    assert set(rows) == {"C"}                                  # E has no MBPP yet, D no run
    assert rows["C"]["seeds_model"] == [0] and rows["C"]["primary_real"] is False
    assert "one seed only" in rows["C"]["verdict"]
    assert all(c["seeds_model"] == c["seeds_baseline"] for c in S["comparisons"])
    assert any("UNEQUAL seed sets among the trained models" in w for w in S["warnings"])
    assert S["noise_floor"] == []
    md = aggregate.render_markdown(S, partial / "notes", "plots", None)
    assert "Primary comparisons not available yet: D vs B, E vs B." in md
    assert "(needs two evaluated seeds of B)" in md
    assert "(single)" in md and "no interleaved Phase 5 measurement exists yet" in md


def test_mixed_learning_rates_are_never_averaged_and_control_is_used(full, tmp_path):
    d = _copy_full(full, tmp_path)
    runs = d / "runs"
    # C seed 1 rerun at halved rates, so C is mixed
    _edit(runs / "C_seed1" / "config.json", lr_scale=0.5)
    _edit(runs / "C_seed1" / "train_done.json", lr_scale=0.5)
    # D is halved in both seeds, and a halved control B exists for seed 0
    for k in (0, 1):
        _edit(runs / f"D_seed{k}" / "config.json", lr_scale=0.5)
        _edit(runs / f"D_seed{k}" / "train_done.json", lr_scale=0.5)
    shutil.copytree(runs / "B_seed0", runs / "B_lr0.5_seed0")
    _edit(runs / "B_lr0.5_seed0" / "config.json", lr_scale=0.5)
    _edit(runs / "B_lr0.5_seed0" / "train_done.json", lr_scale=0.5)
    (d / "lr_scale_D.json").write_text(json.dumps({"lr_scale": 0.5, "first_diverged": "D_seed0",
                                                   "reason": "running loss 2.1 > 2.0 x step-200 value", "steps": 412}))
    S = aggregate.build_summary(d, n_boot=300)
    c = S["models"]["C"]
    assert c["mixed_lr"] is True and c["lr_scale_by_seed"] == {"0": 1.0, "1": 0.5}
    e = c["scores"]["pooled"]["agent"]
    assert e["mean"] is None and e["not_averaged"] is True and set(e["per_seed"]) == {"0", "1"}
    assert c["metrics"]["perplexity"]["mean"] is None and len(c["metrics"]["perplexity"]["per_seed"]) == 2
    assert S["models"]["E"]["mixed_lr"] is False and S["models"]["E"]["scores"]["pooled"]["agent"]["mean"] is not None
    # C: one primary row per learning rate, neither can be "real"
    pc = [r for r in S["primary"]["rows"] if r["model"] == "C"]
    assert [(r["seeds_model"], r["lr_model"]) for r in pc] == [([1], 0.5), ([0], 1.0)]
    assert all(not r["primary_real"] and "different learning rates" in r["verdict"] for r in pc)
    # D: against B (flagged as not lr-matched) and against the halved control on its common seed
    pd_ = {r["baseline"]: r for r in S["primary"]["rows"] if r["model"] == "D"}
    assert set(pd_) == {"B", "B_lr0.5"}
    assert pd_["B"]["lr_matched"] is False and pd_["B"]["seeds_model"] == [0, 1]
    assert pd_["B_lr0.5"]["lr_matched"] is True and pd_["B_lr0.5"]["seeds_model"] == [0]
    assert pd_["B_lr0.5"]["is_control"] is True
    assert "B_lr0.5" in S["model_order"] and S["models"]["B_lr0.5"]["trained"] is True
    assert any(t["run"] == "B_lr0.5_seed0" and t["lr_scale"] == 0.5 for t in S["training"])
    assert S["lr_scale_markers"]["D"]["lr_scale"] == 0.5
    w = "\n".join(S["warnings"])
    for needle in ("C: seeds were trained at different lr_scale", "C vs B: seeds were trained at different lr_scale",
                   "D was trained at lr_scale 0.5, B at 1, so the difference mixes architecture with learning rate",
                   "lr_scale_D.json: every run of model D uses lr_scale 0.5",
                   "C: seeds were trained with different lr_scale values [0.5, 1.0]",
                   "C_seed0: lr_scale 1.0 does not match" if False else "D_seed0: trained with lr_scale=0.5"):
        assert needle in w, needle
    md = aggregate.render_markdown(S, d / "notes", "plots", None)
    assert "| C Loop | not averaged (s0: " in md and "B Control at learning rates x0.5" in md
    assert "D vs B (lr x0.5 vs x1)" in md and "D vs B_lr0.5" in md
    assert "**Model D uses lr_scale 0.5 for every seed**" in md
    paths = plots.render_all(d, out_dir=tmp_path / "plots_mixed", summary=S)
    assert len(paths) == 12


def test_diverged_and_skipped_markers_are_reported(partial, tmp_path):
    d = tmp_path / "m" / "results"
    shutil.copytree(partial, d, ignore=shutil.ignore_patterns("plots"))
    # as scripts/run_train.py leaves them
    keep = d / "diverged" / "E_seed0_lr1.0"
    keep.mkdir(parents=True)
    (keep / "config.json").write_text(json.dumps({"config_id": "E", "seed": 0, "lr_scale": 1.0, "total_steps": 3125}))
    (keep / "train_done.json").write_text(json.dumps({
        "config_id": "E", "seed": 0, "diverged": True, "steps": 431, "total_steps": 3125, "tokens": 431 * 16384,
        "final_loss": 2.31, "gpu_seconds": 1800.0, "lr_scale": 1.0,
        "divergence_reason": "running loss 2.3100 > 2.0 x step-200 value 0.9800 at step 431"}))
    with open(keep / "train_log.jsonl", "w") as f:
        for st in range(1, 432):
            f.write(json.dumps({"step": st, "tokens": st * 16384, "loss": 1.0 + st / 300, "running_loss": 1.0 + st / 330,
                                "grad_norm": 0.5 + st / 200, "gpu_seconds": st * 4.2}) + "\n")
        f.write('{"step": 432, "tokens": 70')                 # torn last line of a killed run
    (d / "lr_scale_E.json").write_text(json.dumps({"lr_scale": 0.5, "first_diverged": "E_seed0",
                                                   "reason": "running loss 2.31 > 2.0 x 0.98", "steps": 431}))
    (d / "skipped_D_seed1.json").write_text(json.dumps({"config": "D", "seed": 1, "reason": "GPU-hour cap",
                                                        "gpu_hours_used": 41.3, "cap": 45.0, "time": "2026-12-03 04:10"}))
    r = aggregate.run(d, n_boot=200)
    S = r["summary"]
    dv = S["diverged_runs"]
    assert len(dv) == 1 and dv[0]["dir"] == "diverged/E_seed0_lr1.0" and dv[0]["steps"] == 431
    assert dv[0]["lr_scale"] == 1.0 and dv[0]["gpu_hours"] == pytest.approx(0.5) and "2.0 x step-200" in dv[0]["reason"]
    assert S["lr_scale_markers"] == {"E": {"lr_scale": 0.5, "first_diverged": "E_seed0",
                                           "reason": "running loss 2.31 > 2.0 x 0.98", "steps": 431}}
    assert S["skipped_runs"][0]["config"] == "D" and S["skipped_runs"][0]["seed"] == 1
    assert any(m.startswith("runs/D_seed1: whole run missing - SKIPPED by the GPU-hour cap rule") for m in S["missing"])
    assert "runs/D_seed0: whole run missing" in S["missing"]
    w = "\n".join(S["warnings"])
    for needle in ("diverged/E_seed0_lr1.0: model E seed 0 DIVERGED at lr_scale 1", "lr_scale_E.json: every run",
                   "E_seed0: lr_scale 1.0 does not match the marker lr_scale_E.json (0.5)",
                   "skipped_D_seed1.json: run not started (GPU-hour cap"):
        assert needle in w, needle
    md = r["results_md"].read_text(encoding="utf-8")
    for needle in ("### Divergence, learning-rate changes and skipped runs", "| diverged/E_seed0_lr1.0 | E | 0 | 1 | 431 |",
                   "**D seed 1 was skipped**: GPU-hour cap (41.3 GPU-h used of 45.0", "**Model E uses lr_scale 0.5"):
        assert needle in md, needle
    # the diverged run is drawn in plot 6 (dotted) but is not a model result
    logs = {x["name"]: x for x in plots.load_train_logs(d)}
    assert logs["E_seed0_lr1.0"]["diverged"] is True and logs["E_seed0_lr1.0"]["n_steps"] == 431
    assert logs["B_seed1"]["done"] is False and logs["B_seed0"]["done"] is True
    assert len(plots.plot_training(d, tmp_path / "p6")) == 2


def test_in_progress_run_in_the_real_train_format(tmp_path):
    """A run dir mid-training: config + log only."""
    d = tmp_path / "live"
    rd = d / "runs" / "B_seed0"
    rd.mkdir(parents=True)
    (rd / "config.json").write_text(json.dumps({"config_id": "B", "seed": 0, "tokens_per_run": 51200000,
                                                "total_steps": 3125, "lr_lora": 1e-4, "lr_new": 1e-3, "lr_scale": 1.0}))
    with open(rd / "train_log.jsonl", "w") as f:
        for st in range(1, 61):
            f.write(json.dumps({"step": st, "tokens": st * 16384, "loss": 1.0, "running_loss": 0.97,
                                "grad_norm": 1.5 if st % 20 == 0 else 0.1, "gpu_seconds": 2.9 * st,
                                "lr_lora": 1e-6 * st, "lr": 1e-6 * st, "tok_per_s": 5800.0, "peak_vram_mb": 5152}) + "\n")
    (d / "gpu_budget.json").write_text(json.dumps({"total_gpu_seconds": 835.2, "jobs": {"eval_A_seed0": 675.2,
                                                   "train_B_seed0": 160.0}, "total_gpu_hours": 0.232,
                                                   "cap_gpu_hours": 45.0, "updated": "2026-12-02T00:54:17"}))
    (d / "PLAN_LOCK.json").write_text(json.dumps({"dev_gpu_hours_estimate": 2.2, "tokens_per_run": 51200000}))
    jobs = tmp_path / "jobs.yaml"
    jobs.write_text("jobs:\n- id: eval_A_seed0\n  cmd: [-m, x]\n  status: done\n  gpu_seconds: 675.2\n"
                    "- id: train_B_seed0\n  cmd: [x]\n  status: running\n- id: eval_B_seed0\n  cmd: [x]\n  status: pending\n"
                    "- id: eval_Z\n  cmd: [x]\n  status: failed\n")
    r = aggregate.run(d, n_boot=100, jobs_path=jobs)
    S = r["summary"]
    t = S["training"][0]
    assert t["run"] == "B_seed0" and t["done"] is False and t["state"] == "in progress" and t["diverged"] is None
    assert t["steps"] == 60 and t["total_steps"] == 3125 and t["tokens"] == 60 * 16384
    assert t["final_loss"] == 0.97 and t["gpu_hours"] == pytest.approx(2.9 * 60 / 3600) and t["lr_scale"] == 1.0
    assert t["clip_share"] == pytest.approx(3 / 60) and t["n_clipped"] == 3 and t["max_grad_norm"] == 1.5
    assert any("B_seed0: 5.0% of optimizer steps (3 of 60) had grad_norm > 1" in w for w in S["warnings"])
    gb = S["gpu_budget"]
    assert gb["queue_hours"] == pytest.approx(835.2 / 3600) and gb["dev_hours_estimate"] == 2.2
    assert gb["total_gpu_hours"] == pytest.approx(835.2 / 3600 + 2.2) and gb["jobs"]["train_B_seed0"] == pytest.approx(160 / 3600)
    q = S["queue"]
    assert q["counts"] == {"done": 1, "running": 1, "pending": 1, "failed": 1} and q["running"] == ["train_B_seed0"]
    assert any("queue job eval_Z FAILED" in w for w in S["warnings"])
    md = r["results_md"].read_text(encoding="utf-8")
    for needle in ("| B_seed0 | **in progress / unfinished** | 0.970 (running) | 60 of 3,125 |", "5.0% (max 1.50)",
                   "| Queue-tracked jobs (gpu_budget.json) | 0.23 |", "| **Total** | **2.43** |",
                   "**Total GPU time: 2.4 h of the 45 h cap** (0.23 h queue-tracked + 2.20 h development estimate)",
                   "Training 0.04 h (1 job)", "1 done, 1 running, 1 pending, 1 failed. Running: train_B_seed0. **Failed: eval_Z.**",
                   "No diverged runs, learning-rate changes or skipped runs are recorded"):
        assert needle in md, needle
    assert len(plots.render_all(d, summary=S)) == 12


def test_exit_like_completions_and_sandbox_failures_are_flagged(full, tmp_path):
    d = _copy_full(full, tmp_path)
    p = d / "runs" / "C_seed0" / "eval_mbpp_test_agent.json"
    ev = json.loads(p.read_text())
    ids = list(ev["per_task"])
    passing = [t for t in ids if ev["per_task"][t]["passed"]]
    failing = [t for t in ids if not ev["per_task"][t]["passed"]]
    ev["per_task"][passing[0]]["completions"][-1] = "    import sys\n    sys.exit(0)\n"
    ev["per_task"][passing[1]]["completions"][-1] = "    raise SystemExit\n"
    ev["per_task"][failing[0]]["completions"][-1] = "    quit()\n"
    ev["per_task"][failing[1]]["error"] = "Traceback ...\nTimeoutError: execution exceeded 10 seconds"
    ev["per_task"][failing[2]]["error"] = "SandboxError: OSError: could not create job object"
    ev["per_task"][failing[3]]["error"] = ""
    p.write_text(json.dumps(ev))
    S = aggregate.build_summary(d, n_boot=200)
    h = S["eval_health"]["runs/C_seed0"]
    assert h["exit_like"] == 3 and h["exit_like_passed"] == 2 and h["timeouts"] == 1
    assert h["sandbox_errors"] == 1 and h["no_error_text"] == 1 and h["n_final_attempts"] == 2 * (164 + 257)
    assert S["eval_health"]["runs/B_seed0"] == {"n_final_attempts": 842, "timeouts": 0, "sandbox_errors": 0,
                                               "memory_errors": 0, "no_error_text": 0, "exit_like": 0,
                                               "exit_like_passed": 0}
    w = "\n".join(S["warnings"])
    assert f"runs/C_seed0/eval_mbpp_test_agent.json: 2 PASSING final completion(s) contain an exit-like call" in w
    assert passing[0] in w and passing[1] in w
    assert "runs/C_seed0: 1 final attempt(s) timed out, 1 sandbox error(s), 0 memory error(s), 1 failure(s)" in w
    md = aggregate.render_markdown(S, d / "notes", "plots", None)
    assert "| runs/C_seed0 | 842 | 1 | 1 | 0 | 1 | 3 | **2** |" in md


def test_quantization_backends_reported_and_mixing_is_a_warning(tmp_path):
    d = tmp_path / "bnb" / "results"
    _fake.generate(d, quant_backend="bnb")
    S = aggregate.build_summary(d, n_boot=200)
    q = S["quantization"]
    assert q["backends"] == ["bnb"] and q["simulated_memory"] is False and S["warnings"] == []
    assert all(r["backend"] == "bnb" and r["simulated_memory"] is False for r in q["rows"])
    md = aggregate.render_markdown(S, d / "notes", "plots", None)
    assert "bitsandbytes (8-bit: `Linear8bitLt`; 4-bit: `Linear4bit`, NF4)" in md
    assert "simulated, not realised" not in md and "| A seed 0 | 8-bit | bnb |" in md
    # the winner's 4-bit job fell back to round-to-nearest
    qd = d / "quant" / "E_seed0_4bit"
    for f in qd.glob("*.json"):
        _edit(f, quant_backend="rtn", simulated_memory=True)
    # and one directory mixes backends internally (a resumed job)
    _edit(d / "quant" / "A_seed0_8bit" / "eval_humaneval_single.json", quant_backend="rtn", simulated_memory=True)
    S = aggregate.build_summary(d, n_boot=200)
    q = S["quantization"]
    assert q["backends"] == ["bnb", "rtn"] and q["simulated_memory"] is True
    row = {(r["config"], r["bits"]): r for r in q["rows"]}
    assert row[("E", 4)]["backend"] == "rtn" and row[("E", 4)]["simulated_memory"] is True
    assert row[("E", 8)]["backend"] == "bnb" and row[("A", 8)]["backend"] == "bnb+rtn"
    w = "\n".join(S["warnings"])
    assert "quantized runs used DIFFERENT backends" in w
    assert "quant/A_seed0_8bit: files in this directory were produced with DIFFERENT quantization backends" in w
    md = aggregate.render_markdown(S, d / "notes", "plots", None)
    assert "NOT all produced with the same backend" in md and "| E seed 0 | 4-bit | rtn (simulated memory) |" in md
    assert "simulated, not realised" in md and "Rows affected: A 8-bit, E 4-bit." in md


def test_clean_perplexity_and_interleaved_speed_are_preferred(full, tmp_path):
    S = aggregate.build_summary(full, n_boot=500)
    for cid in aggregate.MODEL_ORDER:
        m = S["models"][cid]
        assert m["speed_source"] == "median"
        v2 = json.loads((full / "runs" / f"{cid}_seed0" / "metrics_v2.json").read_text())
        assert m["metrics"]["tokens_per_sec_shown"]["per_seed"]["0"] == v2["tokens_per_sec_median"]
        assert m["metrics"]["perplexity_clean"]["per_seed"]["0"] == pytest.approx(v2["perplexity_clean"])
    cp = S["clean_perplexity"]
    assert cp["windows_id"] == "fakefakefakefake" and cp["n_windows"] == 60
    rows = {(r["model"], r["baseline"]): r for r in cp["rows"]}
    assert {("C", "B"), ("D", "B"), ("E", "B"), ("B", "A"), ("A_naive_loop", "A"), ("B", "B")} == set(rows)
    r = rows[("E", "B")]
    assert r["seeds"] == [0, 1] and r["lo"] <= r["diff"] <= r["hi"] and r["diff"] < 0 and r["significant"]
    import math
    assert r["ppl_ratio"] == pytest.approx(math.exp(r["diff"])) == pytest.approx(r["ppl_model"] / r["ppl_baseline"])
    md = aggregate.render_markdown(S, full / "notes", "plots", None)
    assert "Perplexity, clean held-out | Perplexity, overlapping (original 64 windows)" in md
    assert "median of the interleaved Phase 5 measurements" in md and "(single)" not in md
    # no metrics_v2 for one run: single measurement shown, labelled, and listed as missing
    d = _copy_full(full, tmp_path)
    (d / "runs" / "D_seed1" / "metrics_v2.json").unlink()
    _edit(d / "runs" / "C_seed0" / "metrics_v2.json", windows_id="another-selection")
    S = aggregate.build_summary(d, n_boot=200)
    assert S["models"]["D"]["speed_source"] == "mixed"
    one = json.loads((d / "runs" / "D_seed1" / "metrics.json").read_text())["tokens_per_sec"]
    assert S["models"]["D"]["metrics"]["tokens_per_sec_shown"]["per_seed"]["1"] == one
    assert any(m.startswith("runs/D_seed1: metrics_v2.json") for m in S["missing"])
    rows = {(r["model"], r["baseline"]): r for r in S["clean_perplexity"]["rows"]}
    assert rows[("D", "B")]["seeds"] == [0] and rows[("C", "B")]["seeds"] == [1]
    assert any("DIFFERENT clean-window selections" in w for w in S["warnings"])


def test_training_plot_and_compact_trace_files(full, tmp_path):
    logs = plots.load_train_logs(full)
    assert len(logs) == 8 and {x["config"] for x in logs} == set("BCDE")
    c = [x for x in logs if x["name"] == "C_seed0"][0]
    assert c["done"] and not c["diverged"] and len(c["tokens"]) == len(c["running_loss"]) == len(c["alpha"])
    assert c["alpha"][-1] > c["alpha"][0] > 0 and all(v is None for v in c["dca_u_norm"])
    e = [x for x in logs if x["name"] == "E_seed1"][0]
    assert e["dca_u_norm"][-1] > 0 and e["gate_mean"][-1] > 0
    b = [x for x in logs if x["name"] == "B_seed0"][0]
    assert all(v is None for v in b["alpha"]) and b["running_loss"][-1] < b["running_loss"][0]
    paths = plots.plot_training(full, tmp_path / "p6", fake=True)
    assert [p.name for p in paths] == ["6_training_loss.svg", "6_training_loss.png"]
    assert all(p.stat().st_size > 5000 for p in paths)
    svg = paths[0].read_text(encoding="utf-8")
    assert "Training loss" in svg and "Damp gate (C, E)" in svg and "DCA-lite weight norms (D, E)" in svg
    assert len(plots.plot_training(tmp_path / "nothing_here", tmp_path / "p6_empty")) == 2
    # compact companion must not be read as a second trace
    d = _copy_full(full, tmp_path)
    (d / "traces" / "C_seed0.compact.json").write_text(json.dumps({"schema": "compact", "config_id": "C"}))
    S = aggregate.build_summary(d, n_boot=100)
    assert set(S["traces"]) == {"C_seed0", "D_seed0", "E_seed0"}
    assert S["traces"]["C_seed0"]["compact"] == "C_seed0.compact.json" and S["traces"]["D_seed0"]["compact"] is None
    assert set(plots.load_gate_by_type(d)) == {"C", "E"} and S["warnings"] == []


def test_out_dir_keeps_everything_in_one_scratch_directory(full, tmp_path):
    out = tmp_path / "scratch"
    assert aggregate.main(["--results-dir", str(full), "--out-dir", str(out), "--n-boot", "100"]) == 0
    assert sorted(p.name for p in out.iterdir()) == ["RESULTS.md", "summary.json"]
    assert plots.main(["--results-dir", str(full), "--out-dir", str(out / "plots")]) == 0
    assert len(list((out / "plots").iterdir())) == 12
    aggregate.main(["--results-dir", str(full), "--out-dir", str(out), "--n-boot", "100"])
    assert "![Training loss, gate and DCA-lite weights during training](plots/6_training_loss.png)" in \
        (out / "RESULTS.md").read_text(encoding="utf-8")

"""lab/extras/report.py renders from nothing, from partial results and from a full fake tree
(written under tmp_path only).

    .venv\\Scripts\\python.exe -m pytest tests\\test_extras_report.py -o addopts=""
"""
import json
import random
from pathlib import Path

import lab.common  # noqa: F401

from lab.extras import report as R

H = "701b8d5bbd1beced87d6209b3a952be6bb19c5f96407ae4d76046f67e58d4f92"
N = {"humaneval": 164, "mbpp_test": 257}


def _w(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj), encoding="utf-8")


def fake_dir(d: Path, rate: float, seed: int, modes=("single", "agent"), extras=None, exit_=None, ppl=2.7):
    rng = random.Random(seed)
    for s, n in N.items():
        for m in modes:
            r = rate + (0.07 if m == "agent" else 0.0)
            per = {f"{s}/{i}": {"passed": rng.random() < r, "attempts": 1, "completions": ["    pass\n"]} for i in range(n)}
            e = {"suite": s, "mode": m, "n_tasks": n, "score": sum(v["passed"] for v in per.values()) / n,
                 "prompts_hash": H, "per_task": per}
            if extras:
                e["extras"] = extras
            if exit_:
                e["exit"] = exit_
            _w(d / f"eval_{s}_{m}.json", e)
    _w(d / "metrics.json", {"perplexity": ppl, "tokens_per_sec": 40.0, "peak_vram_mb": 3000, "added_params": 1000,
                            "layer_passes": 28})
    _w(d / "metrics_clean.json", {"perplexity_clean": ppl + 0.3, "n_windows": 300, "windows_id": "w", "extras": extras})


def full_tree(root: Path):
    rates = {"A": 0.5, "B": 0.52, "C": 0.55, "D": 0.53, "E": 0.54}
    for cfg, r in rates.items():
        for seed in ([0] if cfg == "A" else [0, 1]):
            fake_dir(root / "runs" / f"{cfg}_seed{seed}", r, "ABCDE".index(cfg) * 10 + seed)
        for bits in (8, 4):
            fake_dir(root / "quant" / f"{cfg}_seed0_{bits}bit", r - 0.01 * (12 - bits), bits)
            m = json.loads((root / "quant" / f"{cfg}_seed0_{bits}bit" / "metrics.json").read_text())
            _w(root / "quant" / f"{cfg}_seed0_{bits}bit" / "metrics.json", {**m, "quant_backend": "bnb"})
    fake_dir(root / "runs" / "B_seed2", 0.52, 77)
    fake_dir(root / "runs" / "C_seed2", 0.55, 78)
    x = root / "extras"
    _w(x / "resolved.json", {"ranking": ["C", "E", "D"], "winner": "C", "top_two": ["C", "E"], "resolved_at": "t",
                             "scores": {k: {"mean": rates[k] + 0.07} for k in "CDE"}, "provisional": False})
    for cfg in ("C", "E"):
        d = x / "pass_sweep" / f"{cfg}_seed0"
        _w(d / "selfcheck.json", {"k2_reproduces_main_run": {"identical": 16, "n": 16}})
        _w(d / "k2" / "metrics_clean.json", {"perplexity_clean": 3.0, "n_windows": 300, "extras": {"variant": "k2"}})
        names = ["k1", "k3_anchored", "k3_chained"] if cfg == "C" else \
            ["k1", "k3_anchored_shift", "k3_chained_shift", "k3_anchored_plain"]
        for i, v in enumerate(names):
            fake_dir(d / v, rates[cfg] - 0.03 * (i + 1), i, modes=("single", "agent") if i < 2 else ("single",),
                     extras={"variant": v})
        e = x / "early_exit" / f"{cfg}_seed0"
        _w(e / "calibration.json", {"fractions": [0.25, 0.5, 0.75], "thresholds": [0.1, 0.2, 0.3], "n_tokens": 9000,
                                    "alpha": 0.4, "abs_g_percentiles": {"5": 0.05, "50": 0.2, "95": 0.35}})
        for f in (25, 50, 75):
            fake_dir(e / f"q{f}", rates[cfg] - 0.0004 * f, f, extras={"target_skip_fraction": f / 100},
                     exit_={"threshold": f / 250, "exit_mode": "kv_passone", "tokens": 1000, "skipped": 10 * f,
                            "skip_fraction": f / 100, "avg_layer_passes": 38 - 10 * f / 100,
                            "one_pass_layer_passes": 28, "two_pass_layer_passes": 38})
        fake_dir(e / "q50_gate_zero", rates[cfg], 5, modes=("single",), extras={"target_skip_fraction": 0.5},
                 exit_={"threshold": 0.2, "exit_mode": "gate_zero", "tokens": 1000, "skipped": 500,
                        "skip_fraction": 0.5, "avg_layer_passes": 38.0, "one_pass_layer_passes": 28,
                        "two_pass_layer_passes": 38})
    cells = {"baseline|0|0": {"variant": "baseline", "start": 0, "length": 0, "ppl": 3.0, "mode1": 0.58,
                              "mode1_status": "done"}}
    rng = random.Random(0)
    for variant in ("naive", "gated"):
        for length in range(1, 29):
            for s in range(0, 29 - length):
                c = {"variant": variant, "start": s, "length": length, "layer_passes": 28 + length,
                     "ppl": 3.0 * (1 + rng.random() * length * (1.0 if variant == "naive" else 0.1))}
                if length in (10, 4):
                    if c["ppl"] > 24:
                        c["mode1_status"] = "skipped_ppl"
                    else:
                        c.update({"mode1": max(0.0, 0.58 - 0.02 * length * rng.random()), "mode1_status": "done"})
                cells[f"{variant}|{s}|{length}"] = c
    cells["naive|0|28"]["ppl"] = None
    _w(x / "where_to_loop" / "cells.json", {
        "meta": {"n_layers": 28, "middle_block": [9, 10], "gate": 0.25, "n_windows": 32, "n_tasks": 60,
                 "max_ppl_factor": 8.0}, "cells": cells, "gpu_seconds": 8000,
        "cut": {"cells_without_perplexity": 0, "mode1_cells_not_run_for_budget": 12,
                "mode1_only_for_lengths": [10, 4], "budget_hours": 2.4, "finished": False}})
    for run in ("A_seed0", "B_seed0", "C_seed0"):
        for s, n in N.items():
            for m in ("single", "agent"):
                _w(x / "plus_tests" / run / f"plus_{s}_{m}.json", {
                    "experiment": "plus_tests", "run": run, "suite": s, "mode": m, "n_tasks_base": n,
                    "n_tasks_plus": n - 5, "base_score_all": 0.6, "base_score_common": 0.61,
                    "plus_score": 0.5 + 0.01 * "ABC".index(run[0]), "excluded": {"x": "y"}, "per_task": {}})
    _w(x / "plus_tests" / "validation_humaneval.json", {"n_plus": 164, "n_valid": 163})
    _w(x / "seed2" / "control.json", {"config_id": "B", "run_dir": "results/runs/B_seed2", "lr_scale": 1.0})
    for cfg, r in (("A", 0.3), ("B", 0.33), ("C", 0.36)):
        fake_dir(x / "size_0p5b" / f"{cfg}_seed0", r, 5)
    fake_dir(x / "gate_only" / "C_gate_only_seed0", 0.51, 6)
    fake_dir(x / "dca_qkv" / "D_qkv_seed0", 0.54, 7)
    fake_dir(x / "two_gate" / "C_two_gate_seed0", 0.56, 8)
    for cfg in ("B", "C"):
        fake_dir(x / "double_budget" / f"{cfg}_seed0", rates[cfg] + 0.02, 9)
        fake_dir(x / "double_budget" / f"{cfg}_seed0" / "half", rates[cfg] + 0.01, 10)


def test_report_renders_from_nothing(tmp_path):
    S = R.run(tmp_path, tmp_path / "extras")
    md = (tmp_path / "extras" / "EXTRAS.md").read_text(encoding="utf-8")
    assert md.count("no results yet") >= 8 and "not resolved yet" in md
    for stem, _ in R.PLOTS:
        assert (tmp_path / "extras" / "plots" / f"{stem}.png").stat().st_size > 2000
        assert (tmp_path / "extras" / "plots" / f"{stem}.svg").exists()
    assert S["where_to_loop"] is None and S["pass_sweep"] == {}


def test_report_full_fake_tree(tmp_path):
    full_tree(tmp_path)
    S = R.run(tmp_path)
    md = (tmp_path / "extras" / "EXTRAS.md").read_text(encoding="utf-8")
    assert "no results yet" not in md and "matches PLAN_LOCK" in md
    assert "winner **C**" in md and "k3_anchored_shift" in md and "q50_gate_zero" in md
    assert "hatched" in md and "Ranking, pooled Mode 2" in md and "C two gates" in md and "2x budget, end" in md
    assert "Winner minus control at 2x" in md and "seed 2" in md
    assert set(S["pass_sweep"]) == {"C_seed0", "E_seed0"}
    assert S["pass_sweep"]["C_seed0"]["variants"]["k2"]["pooled"]["agent"] is not None       # from the main run
    assert len(S["where_to_loop"]["cells"]) == 1 + 2 * 406
    assert S["quant_all"]["E"]["4"]["pooled"]["agent"] is not None
    assert len(S["early_exit"]["C_seed0"]["points"]) == 4
    p50 = [p for p in S["early_exit"]["C_seed0"]["points"] if p["name"] == "q50"][0]
    assert p50["skip"] == 0.5 and p50["avg_passes"] == 33.0
    assert S["seed2"]["B"].keys() == {0, 1, 2} and set(S["double_budget"]) == {"B", "C"}
    assert S["size_0p5b"].keys() == {"A", "B", "C"} and S["gate_only"]["pooled"]["agent"] > 0
    json.loads((tmp_path / "extras" / "summary.json").read_text())
    for stem, _ in R.PLOTS:
        assert (tmp_path / "extras" / "plots" / f"{stem}.png").stat().st_size > 5000


def test_report_partial(tmp_path):
    full_tree(tmp_path)
    import shutil
    for name in ("early_exit", "double_budget", "where_to_loop", "resolved.json"):
        p = tmp_path / "extras" / name
        shutil.rmtree(p) if p.is_dir() else p.unlink()
    shutil.rmtree(tmp_path / "quant")
    shutil.rmtree(tmp_path / "runs" / "E_seed1")
    (tmp_path / "extras" / "pass_sweep" / "C_seed0" / "k1" / "eval_humaneval_agent.json").write_text("{broken")
    R.run(tmp_path)
    md = (tmp_path / "extras" / "EXTRAS.md").read_text(encoding="utf-8")
    assert md.count("no results yet") == 3 and "k3_anchored" in md   # double_budget now reads "Not run: cut"

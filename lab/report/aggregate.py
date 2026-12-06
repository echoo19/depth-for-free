"""Aggregate the results layout into summary.json and RESULTS.md.

    python -m lab.report.aggregate                       # results/ -> results/summary.json + RESULTS.md
    python -m lab.report.aggregate --results-dir results_fake --out results_fake/RESULTS.md
    python -m lab.report.aggregate --out-dir results_fake/real_check    # all outputs under that dir

Reads (every file optional; gaps are reported, never fatal):

    <results>/runs/<config>_seed<k>/   eval_<suite>_<mode>.json, metrics.json, train_done.json,
                                       config.json, train_log.jsonl, metrics_v2.json
    <results>/runs/B_lr<x>_seed<k>/    B at a halved learning rate, baseline for runs at that lr_scale
    <results>/quant/<config>_seed<k>_<bits>bit/   eval_<suite>_<mode>.json, metrics.json
    <results>/traces/<config>_seed<k>.json
    <results>/gpu_budget.json
    <results>/diverged/<config>_seed<k>_lr<x>/
    <results>/lr_scale_<config>.json
    <results>/skipped_<config>_seed<k>.json
    <results>/notes/{findings,sandbox,suspicious}.md  copied verbatim
    PLAN_LOCK.json        repo root for the real results dir, else <results>/PLAN_LOCK.json
    lab/queue/jobs.yaml   real results dir only, read-only

RESULTS.md at the repo root is written only for the real results dir.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import re
from pathlib import Path

from lab import common
from lab.report.stats import paired_bootstrap, per_task_mean

SCHEMA_VERSION = 1
SUITES = ["humaneval", "mbpp_test"]
MODES = ["single", "agent"]
SUITE_LABEL = {"humaneval": "HumanEval", "mbpp_test": "MBPP test", "pooled": "Pooled"}
MODE_LABEL = {"single": "Mode 1 (single shot)", "agent": "Mode 2 (agent loop)"}
MODEL_ORDER = ["A", "A_naive_loop", "B", "C", "D", "E"]
MODEL_LABEL = {
    "A": "A Baseline", "A_naive_loop": "A naive loop (diagnostic)", "B": "B Control",
    "C": "C Loop", "D": "D DCA", "E": "E Loop + DCA",
}
TRAINED = ["B", "C", "D", "E"]
CANDIDATES = ["C", "D", "E"]
EXPECTED_SEEDS = {"A": [0], "A_naive_loop": [0], "B": [0, 1], "C": [0, 1], "D": [0, 1], "E": [0, 1]}
EXPECTED_MODES = {"A_naive_loop": ["single"]}       # diagnostics: Mode 1 + perplexity only
METRIC_KEYS = ["perplexity", "tokens_per_sec", "peak_vram_mb", "added_params", "layer_passes"]
GPU_CAP_HOURS = 45.0
N_BOOT = 10_000
BOOT_SEED = 0
HUMANEVAL_TASKS = 164
NOTE_SECTIONS = [
    ("findings", "Findings"),
    ("sandbox", "Sandbox for generated code"),
    ("suspicious", "Suspicious items (hand-written)"),
]

HOW_TO_READ = (
    "Every score is the **percentage of a suite's tasks** whose final answer passes the full hidden tests "
    "(HumanEval 164 tasks, MBPP sanitized test 257; \"pooled\" counts every task of both suites once). "
    "**Mode 2 (agent loop: up to 3 repair rounds using only the visible tests) is the headline number**; "
    "Mode 1 is single-shot pass@1. "
    "A cell with two seeds shows the **mean over seeds** and then each seed in brackets (seed 0 / seed 1). "
    "Error bars in plots 1 and 2 are the **minimum and maximum over seeds**, not confidence intervals. "
    "**The one planned comparison is pooled Mode 2 of C, D and E against the control B**: its intervals are "
    "paired-bootstrap intervals over tasks (10,000 resamples) widened for three comparisons (98.33%), and a "
    "difference is called real only if that interval excludes zero and the difference has the same sign in "
    "each seed alone. All other intervals are 95%, uncorrected and secondary. Bootstrap intervals measure "
    "task-sampling uncertainty only; the noise-floor rows (seed 1 minus seed 0 of one model) show what "
    "training noise alone does. "
    "**A is evaluated once** (seed 0): it has no trained parameters and decoding is greedy, so a second seed "
    "would reproduce the same numbers (DEVIATIONS item 27). "
    "**Tokens/s of the trained models (B, C, D, E) includes the cost of un-merged LoRA** (DEVIATIONS item 12): "
    "B has A's architecture and is still slower than A, so compare the speed of C, D and E with B, not with A. "
    "Equal training tokens is not equal compute: C and E run 38 layer passes per token instead of 28. "
    "Peak VRAM is measured during the batch-1 speed run."
)

_RUN_RE = re.compile(r"^(A_naive_loop|[A-Z][A-Za-z0-9]*(?:_lr[0-9.]+)?)_seed(\d+)$")
_QUANT_RE = re.compile(r"^(A_naive_loop|[A-Z][A-Za-z0-9]*)_seed(\d+)_(\d+)bit$")
_DIVERGED_RE = re.compile(r"^(A_naive_loop|[A-Z][A-Za-z0-9]*)_seed(\d+)(?:_lr([0-9.]+))?$")
_SKIPPED_RE = re.compile(r"^skipped_(A_naive_loop|[A-Z][A-Za-z0-9]*)_seed(\d+)\.json$")
_LR_RE = re.compile(r"^lr_scale_(A_naive_loop|[A-Z][A-Za-z0-9]*)\.json$")
PRIMARY_N = 3                                   # C, D, E against B
PRIMARY_LEVEL = 1.0 - 0.05 / PRIMARY_N          # Bonferroni: 98.33% intervals
EXIT_PATTERNS = ("exit(", "quit(", "os._exit", "SystemExit")
GRAD_CLIP = 1.0
METRIC_V2_KEYS = ["perplexity_clean", "tokens_per_sec_median"]


def _base(cid: str) -> str:
    """'B_lr0.5' -> 'B' (a control run of B at another learning rate)."""
    return cid.split("_lr")[0] if "_lr" in cid else cid


def _name_lr(cid: str) -> float | None:
    try:
        return float(cid.split("_lr")[1]) if "_lr" in cid else None
    except ValueError:
        return None


EVAL_EXTRA_KEYS = ("n_no_visible_test", "batch_size", "wall_seconds", "quant_bits", "quant_backend",
                   "simulated_memory", "limit", "config_id", "seed", "model_source")


# --------------------------------------------------------------------------- reading

def _read_json(path: Path, warnings: list[str]):
    if not path.exists():
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:  # noqa: BLE001
        warnings.append(f"could not read {path.name} in {path.parent.name}: {type(e).__name__}: {e}")
        return None


def _last_jsonl(path: Path):
    if not path.exists():
        return None
    last = None
    try:
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        last = json.loads(line)
                    except json.JSONDecodeError:
                        pass
    except OSError:
        return None
    return last


def _log_stats(path: Path) -> dict | None:
    """Last train_log.jsonl record plus the share of logged steps with grad_norm above the clip."""
    if not path.exists():
        return None
    last, n, n_gn, clipped, mx = None, 0, 0, 0, None
    try:
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(r, dict):
                    continue
                last = r
                n += 1
                g = r.get("grad_norm")
                if isinstance(g, (int, float)):
                    n_gn += 1
                    clipped += g > GRAD_CLIP
                    mx = g if mx is None else max(mx, g)
    except OSError:
        return None
    if last is None:
        return None
    return {"last": last, "n": n, "n_grad_norm": n_gn, "n_clipped": int(clipped),
            "clip_share": (clipped / n_gn) if n_gn else None, "max_grad_norm": mx}


def _eval_health(per_task: dict) -> dict:
    """Counts over the final attempt of every task."""
    h = {"n_final_attempts": 0, "timeouts": 0, "sandbox_errors": 0, "memory_errors": 0,
         "no_error_text": 0, "exit_like": [], "exit_like_passed": []}
    for t, r in per_task.items():
        if not isinstance(r, dict):
            continue
        h["n_final_attempts"] += 1
        err = r.get("error") or ""
        passed = bool(r.get("passed"))
        if "TimeoutError: execution exceeded" in err:
            h["timeouts"] += 1
        if "SandboxError" in err:
            h["sandbox_errors"] += 1
        if "MemoryError" in err:
            h["memory_errors"] += 1
        if not passed and not err.strip():
            h["no_error_text"] += 1
        comps = r.get("completions")
        final = comps[-1] if isinstance(comps, list) and comps and isinstance(comps[-1], str) else ""
        if any(pat in final for pat in EXIT_PATTERNS):
            h["exit_like"].append(str(t))
            if passed:
                h["exit_like_passed"].append(str(t))
    return h


def _first(d: dict | None, *keys, default=None):
    if not isinstance(d, dict):
        return default
    for k in keys:
        if k in d and d[k] is not None:
            return d[k]
    return default


def _load_eval_dir(d: Path, warnings: list[str]) -> dict:
    """Everything aggregation needs from one run or quant directory."""
    out = {"dir": d, "evals": {}, "metrics": None, "train_done": None, "config": None,
           "log_last": None, "log_stats": None, "metrics_v2": None, "lr_scale": None}
    for suite in SUITES:
        for mode in MODES:
            ev = _read_json(d / f"eval_{suite}_{mode}.json", warnings)
            if ev is None:
                continue
            per_task = ev.get("per_task") or {}
            passed = {str(t): bool(r.get("passed")) for t, r in per_task.items()}
            attempts = [r.get("attempts") for r in per_task.values()
                        if isinstance(r.get("attempts"), (int, float))]
            score = ev.get("score")
            if passed:
                calc = sum(passed.values()) / len(passed)
                if isinstance(score, (int, float)) and abs(calc - score) > 1e-6:
                    warnings.append(
                        f"{d.name}/eval_{suite}_{mode}.json: 'score' field {score:.4f} disagrees "
                        f"with per-task pass rate {calc:.4f}; the per-task value is used")
                score = calc
            n_tasks = len(passed) if passed else ev.get("n_tasks")
            if passed and isinstance(ev.get("n_tasks"), int) and ev["n_tasks"] != len(passed):
                warnings.append(f"{d.name}/eval_{suite}_{mode}.json: n_tasks {ev['n_tasks']} but "
                                f"{len(passed)} per-task entries")
            mean_att = ev.get("mean_attempts")
            if attempts:
                mean_att = sum(attempts) / len(attempts)
            out["evals"][(suite, mode)] = {
                "score": score, "n_tasks": n_tasks, "passed": passed,
                "mean_attempts": mean_att, "prompts_hash": ev.get("prompts_hash"),
                "extra": {k: ev.get(k) for k in EVAL_EXTRA_KEYS},
                "health": _eval_health(per_task),
            }
    out["metrics"] = _read_json(d / "metrics.json", warnings)
    out["train_done"] = _read_json(d / "train_done.json", warnings)
    out["config"] = _read_json(d / "config.json", warnings)
    out["log_stats"] = _log_stats(d / "train_log.jsonl")
    out["log_last"] = out["log_stats"]["last"] if out["log_stats"] else None
    out["metrics_v2"] = _read_json(d / "metrics_v2.json", warnings)
    lr = _first(out["train_done"], "lr_scale", default=_first(out["config"], "lr_scale"))
    out["lr_scale"] = float(lr) if isinstance(lr, (int, float)) else None
    return out


def discover(results_dir: Path, warnings: list[str]) -> tuple[dict, dict]:
    """(runs, quants): runs[(config, seed)] and quants[(config, seed, bits)] -> loaded dir."""
    runs, quants = {}, {}
    rd = results_dir / "runs"
    if rd.is_dir():
        for d in sorted(rd.iterdir()):
            if not d.is_dir():
                continue
            m = _RUN_RE.match(d.name)
            if not m:
                warnings.append(f"runs/{d.name}: directory name not recognised, ignored")
                continue
            runs[(m.group(1), int(m.group(2)))] = _load_eval_dir(d, warnings)
    qd = results_dir / "quant"
    if qd.is_dir():
        for d in sorted(qd.iterdir()):
            if not d.is_dir():
                continue
            m = _QUANT_RE.match(d.name)
            if not m:
                warnings.append(f"quant/{d.name}: directory name not recognised, ignored")
                continue
            quants[(m.group(1), int(m.group(2)), int(m.group(3)))] = _load_eval_dir(d, warnings)
    return runs, quants


# --------------------------------------------------------------------------- per-model

def _agg(per_seed: dict[int, float]) -> dict:
    vals = [v for v in per_seed.values() if v is not None]
    return {
        "mean": (sum(vals) / len(vals)) if vals else None,
        "min": min(vals) if vals else None,
        "max": max(vals) if vals else None,
        "per_seed": {str(k): v for k, v in sorted(per_seed.items()) if v is not None},
    }


def _pooled_passed(run: dict, mode: str) -> dict[str, bool] | None:
    """Per-task results over both suites ("suite::task"), None unless both exist."""
    out = {}
    for suite in SUITES:
        ev = run["evals"].get((suite, mode))
        if ev is None or not ev["passed"]:
            return None
        for t, p in ev["passed"].items():
            out[f"{suite}::{t}"] = p
    return out


def _scope_passed(run: dict, scope: str, mode: str) -> dict[str, bool] | None:
    if scope == "pooled":
        return _pooled_passed(run, mode)
    ev = run["evals"].get((scope, mode))
    return ev["passed"] if ev is not None and ev["passed"] else None


def _lr(runs: dict, cid: str, seed: int) -> float:
    """lr_scale a run was trained with; 1.0 by default."""
    run = runs.get((cid, seed))
    v = run["lr_scale"] if run else None
    if v is None:
        v = _name_lr(cid)
    return 1.0 if v is None else float(v)


def _v2(run: dict, key: str):
    v = _first(run.get("metrics_v2"), key)
    return v if isinstance(v, (int, float)) else None


def _model_entry(cid: str, runs: dict) -> dict:
    seeds = sorted(s for (c, s) in runs if c == cid)
    trained = _base(cid) in TRAINED
    lr_by_seed = {s: (_lr(runs, cid, s) if trained else None) for s in seeds}
    # seeds trained at different learning rates are never averaged
    mixed = trained and len({v for v in lr_by_seed.values()}) > 1

    def agg(ps: dict) -> dict:
        a = _agg(ps)
        if mixed and len(a["per_seed"]) > 1:
            a.update({"mean": None, "min": None, "max": None, "not_averaged": True})
        return a

    scores: dict = {}
    for scope in SUITES + ["pooled"]:
        scores[scope] = {}
        for mode in MODES:
            ps, att, n_tasks = {}, {}, None
            for s in seeds:
                run = runs[(cid, s)]
                if scope == "pooled":
                    pooled = _pooled_passed(run, mode)
                    if pooled is None:
                        continue
                    ps[s] = sum(pooled.values()) / len(pooled)
                    n_tasks = len(pooled)
                    a = [run["evals"][(su, mode)]["mean_attempts"] for su in SUITES]
                    n = [run["evals"][(su, mode)]["n_tasks"] for su in SUITES]
                    if all(x is not None for x in a) and all(n):
                        att[s] = sum(x * k for x, k in zip(a, n)) / sum(n)
                else:
                    ev = run["evals"].get((scope, mode))
                    if ev is None or ev["score"] is None:
                        continue
                    ps[s] = ev["score"]
                    n_tasks = ev["n_tasks"]
                    if ev["mean_attempts"] is not None:
                        att[s] = ev["mean_attempts"]
            entry = agg(ps)
            entry["n_tasks"] = n_tasks
            a = agg(att)
            entry["mean_attempts"] = {k: a[k] for k in a if k in ("mean", "per_seed", "not_averaged")}
            scores[scope][mode] = entry
    metrics = {}

    def put(key: str, ps: dict) -> None:
        a = agg(ps)
        metrics[key] = {k: a[k] for k in a if k in ("mean", "per_seed", "not_averaged")}

    for key in METRIC_KEYS:
        ps = {}
        for s in seeds:
            v = _first(runs[(cid, s)]["metrics"], key)
            if isinstance(v, (int, float)):
                ps[s] = v
        put(key, ps)
    for key in METRIC_V2_KEYS:
        put(key, {s: _v2(runs[(cid, s)], key) for s in seeds if _v2(runs[(cid, s)], key) is not None})
    # shown speed: interleaved median when present, else the single run
    shown, src = {}, set()
    for s in seeds:
        med = _v2(runs[(cid, s)], "tokens_per_sec_median")
        single = _first(runs[(cid, s)]["metrics"], "tokens_per_sec")
        if med is not None:
            shown[s] = med
            src.add("median")
        elif isinstance(single, (int, float)):
            shown[s] = single
            src.add("single")
    put("tokens_per_sec_shown", shown)
    return {"config_id": cid, "label": MODEL_LABEL.get(cid) or _label(cid), "trained": trained,
            "seeds_found": seeds, "scores": scores, "metrics": metrics,
            "speed_source": None if not src else (src.pop() if len(src) == 1 else "mixed"),
            "lr_scale_by_seed": {str(s): v for s, v in lr_by_seed.items()}, "mixed_lr": mixed}


def _label(cid: str) -> str:
    lr = _name_lr(cid)
    if lr is not None and _base(cid) in MODEL_LABEL:
        return f"{MODEL_LABEL[_base(cid)]} at learning rates x{lr:g}"
    return cid


def _ps_mean(entry: dict) -> float | None:
    """Mean over the per-seed values even when the entry refuses to average (mixed lr)."""
    vals = list(entry.get("per_seed", {}).values())
    return (sum(vals) / len(vals)) if vals else None


# --------------------------------------------------------------------------- comparisons

def _boot_one(runs: dict, model: str, m_seeds: list[int], baseline: str, b_seeds: list[int],
              scope: str, mode: str, n_boot: int, boot_seed: int, level: float = 0.95) -> dict | None:
    """Paired bootstrap of (mean over m_seeds of model) minus (mean over b_seeds of baseline)."""
    ms = [s for s in m_seeds if _scope_passed(runs[(model, s)], scope, mode) is not None]
    bs = [s for s in b_seeds if _scope_passed(runs[(baseline, s)], scope, mode) is not None]
    if not ms or not bs:
        return None
    a = per_task_mean(_scope_passed(runs[(model, s)], scope, mode) for s in ms)
    b = per_task_mean(_scope_passed(runs[(baseline, s)], scope, mode) for s in bs)
    if not (set(a) & set(b)):
        return None
    r = paired_bootstrap(a, b, n=n_boot, seed=boot_seed, level=level)
    r.update({"model": model, "baseline": baseline, "mode": mode, "scope": scope,
              "seeds_model": ms, "seeds_baseline": bs, "balanced_seeds": ms == bs})
    return r


def _seeds_with(runs: dict, cid: str, scope: str, mode: str) -> list[int]:
    return [s for (c, s) in sorted(runs) if c == cid and _scope_passed(runs[(c, s)], scope, mode) is not None]


def _pair_groups(runs: dict, model: str, baseline: str, scope: str, mode: str) -> tuple[dict, list, list]:
    """Common seeds grouped by (lr_m, lr_b) so different learning rates are never averaged.
    Returns ({(lr_m, lr_b): [seeds]}, all model seeds, all baseline seeds)."""
    ms, bs = _seeds_with(runs, model, scope, mode), _seeds_with(runs, baseline, scope, mode)
    groups: dict = {}
    for s in sorted(set(ms) & set(bs)):
        groups.setdefault((_lr(runs, model, s), _lr(runs, baseline, s)), []).append(s)
    return groups, ms, bs


def _compare(runs: dict, model: str, baseline: str, modes: list[str], n_boot: int,
             boot_seed: int, level: float = 0.95, scopes: list[str] | None = None) -> list[dict]:
    rows = []
    for mode in modes:
        for scope in (scopes or SUITES + ["pooled"]):
            groups, ms, bs = _pair_groups(runs, model, baseline, scope, mode)
            for (lr_m, lr_b), seeds in sorted(groups.items()):
                r = _boot_one(runs, model, seeds, baseline, seeds, scope, mode, n_boot, boot_seed, level)
                if r is None:
                    continue
                trained_pair = _base(model) in TRAINED and _base(baseline) in TRAINED
                r.update({"lr_model": lr_m, "lr_baseline": lr_b,
                          "lr_matched": (lr_m == lr_b) if trained_pair else True,
                          "n_lr_groups": len(groups),
                          "seeds_model_all": ms, "seeds_baseline_all": bs})
                rows.append(r)
    return rows


def _seed_diff(runs: dict, model: str, baseline: str, seed: int, scope: str, mode: str) -> float | None:
    a, b = _scope_passed(runs[(model, seed)], scope, mode), _scope_passed(runs[(baseline, seed)], scope, mode)
    if not a or not b:
        return None
    tasks = sorted(set(a) & set(b))
    if not tasks:
        return None
    return sum(a[t] for t in tasks) / len(tasks) - sum(b[t] for t in tasks) / len(tasks)


def _primary(runs: dict, n_boot: int, boot_seed: int) -> dict:
    """Pooled Mode 2, each of C, D, E against B: Bonferroni interval plus same sign in every seed.
    A halved-LR model is also compared with B_lr<x> when that run exists."""
    rows = []
    for c in CANDIDATES:
        lrs = sorted({_lr(runs, c, s) for (cc, s) in runs if cc == c})
        baselines = ["B"] + [f"B_lr{lr:g}" for lr in lrs if lr != 1.0 and any(k[0] == f"B_lr{lr:g}" for k in runs)]
        for bl in baselines:
            for r in _compare(runs, c, bl, ["agent"], n_boot, boot_seed, PRIMARY_LEVEL, ["pooled"]):
                if bl != "B" and not r["lr_matched"]:
                    continue                    # a control only counts for seeds at its learning rate
                seeds = r["seeds_model"]
                per = {str(s): _seed_diff(runs, c, bl, s, "pooled", "agent") for s in seeds}
                vals = [v for v in per.values() if v is not None]
                same = len(vals) >= 2 and (all(v > 0 for v in vals) or all(v < 0 for v in vals))
                if r["n_lr_groups"] > 1:
                    verdict = "not established: seeds trained at different learning rates are not averaged"
                elif len(vals) < 2:
                    verdict = "not established: one seed only"
                elif r["significant"] and same:
                    verdict = "real"
                elif r["significant"]:
                    verdict = "not established: interval excludes zero but the seeds disagree in sign"
                elif same:
                    verdict = "not distinguishable (interval includes zero)"
                else:
                    verdict = "not distinguishable (interval includes zero, seeds disagree in sign)"
                r.update({"per_seed_diff": per, "same_sign": same, "verdict": verdict,
                          "primary_real": verdict == "real", "is_control": bl != "B"})
                rows.append(r)
    return {"level": PRIMARY_LEVEL, "n_comparisons": PRIMARY_N, "scope": "pooled", "mode": "agent",
            "rule": "real = Bonferroni-corrected interval excludes zero AND the difference has the same "
                    "sign in every seed taken alone (at least two seeds, all trained at one lr_scale)",
            "rows": rows}


def _noise_floor(runs: dict, n_boot: int, boot_seed: int) -> list[dict]:
    """Seed 1 minus seed 0 of the same model: what training noise alone produces."""
    rows = []
    for c in ["B"] + CANDIDATES:
        seeds = sorted(s for (cc, s) in runs if cc == c)
        if len(seeds) < 2:
            continue
        s0, s1 = seeds[0], seeds[1]
        for mode in MODES:
            for scope in SUITES + ["pooled"]:
                levels = [0.95] + ([PRIMARY_LEVEL] if (mode, scope) == ("agent", "pooled") else [])
                for level in levels:
                    r = _boot_one(runs, c, [s1], c, [s0], scope, mode, n_boot, boot_seed, level)
                    if r is None:
                        continue
                    r.update({"config": c, "seed_a": s1, "seed_b": s0,
                              "lr_a": _lr(runs, c, s1), "lr_b": _lr(runs, c, s0)})
                    rows.append(r)
    return rows


def _losses(run: dict | None):
    v2 = run.get("metrics_v2") if run else None
    if not isinstance(v2, dict) or not isinstance(v2.get("window_losses"), list) or not v2["window_losses"]:
        return None
    return v2


def _clean_ppl(runs: dict, n_boot: int, boot_seed: int, warnings: list[str]) -> dict:
    """Paired bootstrap over clean windows of mean loss (nats/token), model minus baseline."""
    import math

    ids = {}
    for (c, s), run in runs.items():
        v2 = _losses(run)
        if v2:
            ids.setdefault((v2.get("windows_id"), len(v2["window_losses"])), []).append(f"{c}_seed{s}")
    if len(ids) > 1:
        warnings.append("metrics_v2.json files were computed on DIFFERENT clean-window selections: "
                        + "; ".join(f"{k[0]} ({k[1]} windows): {', '.join(v)}" for k, v in sorted(ids.items(), key=str))
                        + "; only runs sharing a selection are compared")
    out = {"windows_id": None, "n_windows": None, "rows": []}
    if ids:
        (wid, n), _ = max(ids.items(), key=lambda kv: len(kv[1]))
        out.update({"windows_id": wid, "n_windows": n})

    def one(model, m_seeds, baseline, b_seeds, kind):
        va = [_losses(runs[(model, s)]) for s in m_seeds]
        vb = [_losses(runs[(baseline, s)]) for s in b_seeds]
        if not va or not vb or any(v is None for v in va + vb):
            return
        if len({(v.get("windows_id"), len(v["window_losses"])) for v in va + vb}) != 1:
            return
        n = len(va[0]["window_losses"])
        a = {str(i): sum(v["window_losses"][i] for v in va) / len(va) for i in range(n)}
        b = {str(i): sum(v["window_losses"][i] for v in vb) / len(vb) for i in range(n)}
        r = paired_bootstrap(a, b, n=n_boot, seed=boot_seed)
        out["rows"].append({
            "model": model, "baseline": baseline, "kind": kind, "seeds": list(m_seeds),
            "seeds_baseline": list(b_seeds), "diff": r["diff"], "lo": r["lo"], "hi": r["hi"],
            "significant": r["significant"], "level": r["level"], "n_windows": n,
            "ppl_model": math.exp(r["mean_a"]), "ppl_baseline": math.exp(r["mean_b"]),
            "ppl_ratio": math.exp(r["diff"]), "ppl_ratio_lo": math.exp(r["lo"]),
            "ppl_ratio_hi": math.exp(r["hi"])})

    def have(c):                                # runs measured on the selection most runs share
        return sorted(s for (cc, s) in runs if cc == c and _losses(runs[(cc, s)])
                      and (_losses(runs[(cc, s)]).get("windows_id"), len(_losses(runs[(cc, s)])["window_losses"]))
                      == (out["windows_id"], out["n_windows"]))

    for c in CANDIDATES:
        lrs = sorted({_lr(runs, c, s) for s in have(c)})
        for bl in ["B"] + [f"B_lr{lr:g}" for lr in lrs if lr != 1.0 and have(f"B_lr{lr:g}")]:
            groups: dict = {}
            for s in sorted(set(have(c)) & set(have(bl))):
                groups.setdefault((_lr(runs, c, s), _lr(runs, bl, s)), []).append(s)
            for (lr_m, lr_b), seeds in sorted(groups.items()):
                if bl != "B" and lr_m != lr_b:
                    continue
                one(c, seeds, bl, seeds, "vs B" if bl == "B" else "vs halved-LR control")
    if have("B") and have("A"):
        groups = {}
        for s in have("B"):
            groups.setdefault(_lr(runs, "B", s), []).append(s)
        for _lrv, seeds in sorted(groups.items()):
            one("B", seeds, "A", have("A")[:1], "context")
    if have("A_naive_loop") and have("A"):
        one("A_naive_loop", have("A_naive_loop")[:1], "A", have("A")[:1], "context")
    if len(have("B")) >= 2:
        one("B", have("B")[1:2], "B", have("B")[0:1], "noise floor (seed 1 minus seed 0)")
    return out


# --------------------------------------------------------------------------- other tables

TIE_BREAK = ("on an exact tie the earlier letter wins (C, then D, then E): C and D each add one "
             "mechanism, E adds both, so a tie goes to the simpler model")


def _winner(models: dict) -> dict:
    """Best of C, D, E by pooled Mode 2 solve rate, mean over the seeds each model has."""
    scores, basis = {}, "pooled Mode 2 solve rate, mean over available seeds"
    seeds: dict[str, list[int]] = {}
    for c in CANDIDATES:
        e = models[c]["scores"]["pooled"]["agent"] if c in models else None
        if e is not None and _ps_mean(e) is not None:
            scores[c] = _ps_mean(e)
            seeds[c] = sorted(int(k) for k in e["per_seed"])
    if not scores:
        basis = "mean of available per-suite Mode 2 solve rates (pooled not available)"
        for c in CANDIDATES:
            if c not in models:
                continue
            vals = [_ps_mean(models[c]["scores"][s]["agent"]) for s in SUITES]
            vals = [v for v in vals if v is not None]
            if vals:
                scores[c] = sum(vals) / len(vals)
                seeds[c] = sorted({int(k) for s in SUITES for k in models[c]["scores"][s]["agent"]["per_seed"]})
    if not scores:
        return {"config": None, "basis": "no Mode 2 results for C, D or E yet", "scores": {},
                "provisional": True, "tie_break": TIE_BREAK, "tied": [], "seeds": {},
                "balanced_seeds": True}
    top = max(scores.values())
    tied = [c for c in sorted(scores) if abs(scores[c] - top) < 1e-12]
    best = tied[0]
    complete = all(
        c in models and all(str(s) in models[c]["scores"]["pooled"]["agent"]["per_seed"]
                            for s in EXPECTED_SEEDS[c])
        for c in CANDIDATES)
    return {"config": best, "basis": basis, "scores": scores, "provisional": not complete,
            "tie_break": TIE_BREAK, "tied": tied if len(tied) > 1 else [], "seeds": seeds,
            "balanced_seeds": len({tuple(v) for v in seeds.values()}) <= 1}


def _quant_rows(runs: dict, quants: dict, warnings: list[str]) -> dict:
    rows, backends = [], set()
    for (cid, seed, bits), q in sorted(quants.items(), key=lambda kv: (kv[0][0], kv[0][1], -kv[0][2])):
        full = runs.get((cid, seed))
        name = f"quant/{cid}_seed{seed}_{bits}bit"
        seen_b, seen_sim = set(), set()
        mb = _first(q["metrics"], "quant_backend", "backend")
        if mb:
            seen_b.add(str(mb))
        ms = _first(q["metrics"], "simulated_memory")
        if ms is not None:
            seen_sim.add(bool(ms))
        for (suite, mode), ev in q["evals"].items():
            x = ev["extra"]
            if x.get("quant_backend"):
                seen_b.add(str(x["quant_backend"]))
            if x.get("simulated_memory") is not None:
                seen_sim.add(bool(x["simulated_memory"]))
            if x.get("quant_bits") is not None and x["quant_bits"] != bits:
                warnings.append(f"{name}/eval_{suite}_{mode}.json records quant_bits={x['quant_bits']}, "
                                f"not {bits}")
            if x.get("quant_bits") is None:
                warnings.append(f"{name}/eval_{suite}_{mode}.json records no quant_bits (was the model "
                                "quantized?)")
        if len(seen_b) > 1:
            warnings.append(f"{name}: files in this directory were produced with DIFFERENT quantization "
                            f"backends ({', '.join(sorted(seen_b))})")
        if (q["evals"] or q["metrics"]) and not seen_b:
            warnings.append(f"{name}: no file records the quantization backend")
        row = {"config": cid, "seed": seed, "bits": bits,
               "backend": "+".join(sorted(seen_b)) if seen_b else None,
               "scores": {}}
        backends |= seen_b
        if seen_sim:
            sim = True in seen_sim
        elif seen_b:
            sim = any(b.lower().startswith("rtn") for b in seen_b)
        else:
            sim = None
        row["simulated_memory"] = sim
        for scope in SUITES + ["pooled"]:
            row["scores"][scope] = {}
            for mode in MODES:
                qp = _scope_passed(q, scope, mode)
                fp = _scope_passed(full, scope, mode) if full else None
                qv = (sum(qp.values()) / len(qp)) if qp else None
                fv = (sum(fp.values()) / len(fp)) if fp else None
                if qp and fp and set(qp) != set(fp):
                    warnings.append(f"quant {cid}_seed{seed}_{bits}bit {scope}/{mode}: task set "
                                    "differs from the full-precision run")
                row["scores"][scope][mode] = {
                    "full": fv, "quant": qv,
                    "drop": (fv - qv) if (fv is not None and qv is not None) else None}
        for key in ("perplexity", "peak_vram_mb", "tokens_per_sec"):
            row[key] = {"full": _first(full["metrics"], key) if full else None,
                        "quant": _first(q["metrics"], key)}
        rows.append(row)
    if len(backends) > 1:
        per = "; ".join(f"{r['config']}_seed{r['seed']}_{r['bits']}bit: {r['backend']}" for r in rows)
        warnings.append("quantized runs used DIFFERENT backends, so their drops are not comparable "
                        f"between models ({per}). Re-run with one backend (run_eval --quant-backend).")
    sims = {r["simulated_memory"] for r in rows if r["simulated_memory"] is not None}
    simulated = None if not sims else (True in sims)
    return {"simulated_memory": simulated, "backends": sorted(backends), "rows": rows}


def _training_row(name: str, cid: str, seed: int, run: dict) -> dict:
    td, last, cfg = run["train_done"], run["log_last"], run["config"]
    ls = run.get("log_stats") or {}
    gpu_s = _first(td, "gpu_seconds", "elapsed_gpu_seconds", "gpu_s")
    if gpu_s is None:
        gpu_s = _first(last, "gpu_seconds", "elapsed_gpu_seconds", "elapsed")
    diverged = bool(_first(td, "diverged", default=False)) if td is not None else None
    state = "in progress" if td is None else ("diverged" if diverged else "finished")
    return {
        "run": name, "config": cid, "seed": seed,
        "done": td is not None,
        "state": state,
        # finished: final_loss from train_done; in progress: running loss from the log
        "final_loss": _first(td, "final_loss", "loss",
                             default=_first(last, "running_loss", "loss")),
        "steps": _first(td, "steps", "step", default=_first(last, "step")),
        "total_steps": _first(td, "total_steps", default=_first(cfg, "total_steps")),
        "tokens": _first(td, "tokens", "tokens_seen", default=_first(last, "tokens")),
        "gpu_hours": (gpu_s / 3600.0) if isinstance(gpu_s, (int, float)) else None,
        "diverged": diverged,
        "divergence_reason": _first(td, "divergence_reason"),
        "lr_scale": _first(td, "lr_scale", default=_first(cfg, "lr_scale")),
        "clip_share": ls.get("clip_share"), "n_clipped": ls.get("n_clipped"),
        "n_logged_steps": ls.get("n_grad_norm", 0), "max_grad_norm": ls.get("max_grad_norm"),
    }


def _training_rows(runs: dict) -> list[dict]:
    rows = []
    for (cid, seed), run in sorted(runs.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        if _base(cid) not in TRAINED:
            continue
        rows.append(_training_row(f"{cid}_seed{seed}", cid, seed, run))
    return rows


def _markers(results_dir: Path, warnings: list[str]) -> tuple[list[dict], dict, list[dict]]:
    """(diverged_runs, lr_scale_markers, skipped_runs) left by scripts/run_train.py."""
    diverged, lr_markers, skipped = [], {}, []
    dd = results_dir / "diverged"
    if dd.is_dir():
        for d in sorted(dd.iterdir()):
            if not d.is_dir():
                continue
            m = _DIVERGED_RE.match(d.name)
            if not m:
                warnings.append(f"diverged/{d.name}: directory name not recognised, ignored")
                continue
            run = {"train_done": _read_json(d / "train_done.json", warnings),
                   "config": _read_json(d / "config.json", warnings),
                   "log_stats": _log_stats(d / "train_log.jsonl")}
            run["log_last"] = run["log_stats"]["last"] if run["log_stats"] else None
            r = _training_row(d.name, m.group(1), int(m.group(2)), run)
            diverged.append({"dir": f"diverged/{d.name}", "config": r["config"], "seed": r["seed"],
                             "steps": r["steps"], "total_steps": r["total_steps"],
                             "reason": r["divergence_reason"], "gpu_hours": r["gpu_hours"],
                             "last_loss": r["final_loss"],
                             "lr_scale": r["lr_scale"] if r["lr_scale"] is not None
                             else (float(m.group(3)) if m.group(3) else None)})
    if results_dir.is_dir():
        for p in sorted(results_dir.iterdir()):
            if not p.is_file():
                continue
            m = _LR_RE.match(p.name)
            if m:
                j = _read_json(p, warnings)
                if isinstance(j, dict):
                    lr_markers[m.group(1)] = {k: j.get(k) for k in ("lr_scale", "first_diverged", "reason", "steps")}
                continue
            m = _SKIPPED_RE.match(p.name)
            if m:
                j = _read_json(p, warnings)
                j = j if isinstance(j, dict) else {}
                skipped.append({"config": m.group(1), "seed": int(m.group(2)),
                                "reason": j.get("reason"), "gpu_hours_used": j.get("gpu_hours_used"),
                                "cap": j.get("cap"), "time": j.get("time")})
    return diverged, lr_markers, skipped


def _plan_lock(results_dir: Path, warnings: list[str], path: Path | None = None) -> dict:
    if path is None:
        real = results_dir.resolve() == common.RESULTS_DIR.resolve()
        path = (common.ROOT / "PLAN_LOCK.json") if real else (results_dir / "PLAN_LOCK.json")
    j = _read_json(Path(path), warnings)
    return j if isinstance(j, dict) else {}


def _queue(results_dir: Path, warnings: list[str], jobs_path: Path | None = None) -> dict | None:
    """Job statuses from the queue file. No lock needed: the queue replaces it atomically."""
    if jobs_path is None:
        if results_dir.resolve() != common.RESULTS_DIR.resolve():
            return None
        jobs_path = common.ROOT / "lab" / "queue" / "jobs.yaml"
    jobs_path = Path(jobs_path)
    if not jobs_path.exists():
        return None
    try:
        import yaml

        data = yaml.safe_load(jobs_path.read_text(encoding="utf-8")) or {}
        jobs = data.get("jobs") or []
    except Exception as e:  # noqa: BLE001
        warnings.append(f"could not read the queue file {jobs_path.name}: {type(e).__name__}: {e}")
        return None
    counts: dict[str, int] = {}
    by: dict[str, list[str]] = {}
    for j in jobs:
        if not isinstance(j, dict):
            continue
        st = str(j.get("status", "unknown"))
        counts[st] = counts.get(st, 0) + 1
        by.setdefault(st, []).append(str(j.get("id")))
    for jid in by.get("failed", []):
        warnings.append(f"queue job {jid} FAILED (see logs/{jid}.log)")
    try:
        shown = Path(os.path.relpath(jobs_path, common.ROOT)).as_posix()
    except ValueError:
        shown = jobs_path.as_posix()
    return {"path": shown, "counts": counts, "n_jobs": sum(counts.values()),
            "running": by.get("running", []), "failed": by.get("failed", []),
            "pending": by.get("pending", []), "skipped": by.get("skipped", [])}


def _gpu_budget(results_dir: Path, training: list[dict], warnings: list[str],
                dev_hours: float | None = None) -> dict:
    """Queue-tracked hours plus the dev estimate (short dev sessions were not queue jobs)."""
    raw = _read_json(results_dir / "gpu_budget.json", warnings)
    out = {"total_gpu_hours": None, "queue_hours": None,
           "dev_hours_estimate": float(dev_hours) if isinstance(dev_hours, (int, float)) else None,
           "cap_hours": GPU_CAP_HOURS, "source": "none", "jobs": {}, "updated": None}
    if isinstance(raw, dict):
        out["updated"] = raw.get("updated")
        jobs = raw.get("jobs")
        if isinstance(jobs, dict):
            for k, v in jobs.items():
                sec = v if isinstance(v, (int, float)) else _first(v, "gpu_seconds", "seconds")
                if isinstance(sec, (int, float)):
                    out["jobs"][str(k)] = sec / 3600.0
        elif isinstance(jobs, list):
            for j in jobs:
                sec = _first(j, "gpu_seconds", "seconds")
                if isinstance(sec, (int, float)):
                    out["jobs"][str(_first(j, "id", default=len(out["jobs"])))] = sec / 3600.0
        # seconds first: the queue also writes total_gpu_hours, but rounded to 3 decimals
        total_s = _first(raw, "total_gpu_seconds", "gpu_seconds", "total_seconds", "seconds")
        total_h = _first(raw, "total_gpu_hours", "gpu_hours")
        if isinstance(total_s, (int, float)):
            out["queue_hours"], out["source"] = total_s / 3600.0, "gpu_budget.json"
        elif isinstance(total_h, (int, float)):
            out["queue_hours"], out["source"] = float(total_h), "gpu_budget.json"
        elif out["jobs"]:
            out["queue_hours"] = sum(out["jobs"].values())
            out["source"] = "gpu_budget.json (sum of jobs)"
        else:
            warnings.append("gpu_budget.json present but no total could be read from it")
        if out["queue_hours"] is not None and out["jobs"]:
            js = sum(out["jobs"].values())
            if abs(js - out["queue_hours"]) > 0.02 + 0.01 * out["queue_hours"]:
                warnings.append(f"gpu_budget.json: total {out['queue_hours']:.2f} h but its jobs sum to "
                                f"{js:.2f} h")
    if out["queue_hours"] is None:
        hrs = [r["gpu_hours"] for r in training if r["gpu_hours"] is not None]
        if hrs:
            out["queue_hours"] = sum(hrs)
            out["source"] = "sum of training runs only (gpu_budget.json absent; excludes evaluation)"
    if out["queue_hours"] is not None:
        out["total_gpu_hours"] = out["queue_hours"] + (out["dev_hours_estimate"] or 0.0)
    elif out["dev_hours_estimate"] is not None:
        out["total_gpu_hours"] = out["dev_hours_estimate"]
        out["source"] = "development estimate only"
    if out["total_gpu_hours"] is not None and out["total_gpu_hours"] > GPU_CAP_HOURS:
        warnings.append(f"GPU time {out['total_gpu_hours']:.1f} h exceeds the {GPU_CAP_HOURS:.0f} h cap")
    return out


def _traces(results_dir: Path, warnings: list[str]) -> dict:
    out = {}
    td = results_dir / "traces"
    if not td.is_dir():
        return out
    for p in sorted(td.glob("*.json")):
        if p.name.endswith(".compact.json"):
            continue
        t = _read_json(p, warnings)
        if not isinstance(t, dict):
            continue
        out[p.stem] = {k: t.get(k) for k in
                       ("config_id", "seed", "n_snippets", "n_tokens", "has_gate", "has_dca",
                        "gate_by_type")}
        out[p.stem]["size_mb"] = round(p.stat().st_size / 1e6, 2)
        comp = p.with_name(p.stem + ".compact.json")
        out[p.stem]["compact"] = comp.name if comp.exists() else None
        out[p.stem]["compact_size_mb"] = round(comp.stat().st_size / 1e6, 2) if comp.exists() else None
        cid, seed = t.get("config_id"), t.get("seed")
        if f"{cid}_seed{seed}" != p.stem:
            warnings.append(f"traces/{p.name}: file says config {cid!r} seed {seed!r}")
        if cid in ("C", "E") and not t.get("has_gate"):
            warnings.append(f"traces/{p.name}: config {cid} but no gate values in the trace")
        if cid in ("D", "E") and not t.get("has_dca"):
            warnings.append(f"traces/{p.name}: config {cid} but no DCA weights in the trace")
    return out


# --------------------------------------------------------------------------- checks

def _missing(runs: dict, quants: dict, traces: dict, winner: dict, results_dir: Path,
             skipped: list[dict] | None = None) -> list[str]:
    miss = []
    skip = {(k["config"], k["seed"]): k for k in (skipped or [])}
    for cid in MODEL_ORDER:
        for seed in EXPECTED_SEEDS[cid]:
            name = f"runs/{cid}_seed{seed}"
            run = runs.get((cid, seed))
            if run is None:
                if (cid, seed) in skip:
                    miss.append(f"{name}: whole run missing - SKIPPED by the GPU-hour cap rule "
                                f"(skipped_{cid}_seed{seed}.json: {skip[(cid, seed)].get('reason')})")
                else:
                    miss.append(f"{name}: whole run missing")
                continue
            for mode in EXPECTED_MODES.get(cid, MODES):
                for suite in SUITES:
                    if (suite, mode) not in run["evals"]:
                        miss.append(f"{name}: eval_{suite}_{mode}.json")
            if run["metrics"] is None:
                miss.append(f"{name}: metrics.json")
            else:
                gone = [k for k in METRIC_KEYS if not isinstance(run["metrics"].get(k), (int, float))]
                if gone:
                    miss.append(f"{name}: metrics.json lacks {', '.join(gone)}")
            if run["metrics"] is not None and not (
                    _v2(run, "perplexity_clean") is not None and _v2(run, "tokens_per_sec_median") is not None):
                miss.append(f"{name}: metrics_v2.json with perplexity_clean and tokens_per_sec_median "
                            "(Phase 5 job scripts/phase5_metrics.py)")
            if cid in TRAINED and run["train_done"] is None:
                miss.append(f"{name}: train_done.json (training not finished?)")
            if cid in TRAINED and run["train_done"] is not None and not (run["dir"] / "trainable.pt").exists() \
                    and not _first(run["train_done"], "diverged", default=False):
                miss.append(f"{name}: trainable.pt (training finished but no trained parameters saved)")
    want_q = ["A"] + ([winner["config"]] if winner["config"] else [])
    if not winner["config"]:
        miss.append("quant: winner of C/D/E not known yet, so its quantized runs cannot be checked")
    for cid in want_q:
        for bits in (8, 4):
            found = [k for k in quants if k[0] == cid and k[2] == bits]
            if not found:
                miss.append(f"quant/{cid}_seed*_{bits}bit: whole quantized eval missing")
                continue
            for k in found:
                for suite in SUITES:
                    for mode in MODES:
                        if (suite, mode) not in quants[k]["evals"]:
                            miss.append(f"quant/{k[0]}_seed{k[1]}_{k[2]}bit: eval_{suite}_{mode}.json")
    for cid in ("C", "D", "E"):
        if not any(k.startswith(f"{cid}_seed") for k in traces):
            miss.append(f"traces/{cid}_seed*.json")
    if not (results_dir / "gpu_budget.json").exists():
        miss.append("gpu_budget.json")
    return miss


def _eval_info(runs: dict, quants: dict, warnings: list[str], lock: dict) -> dict:
    """Checks on the extra fields real eval files carry; returns what the report prints."""
    batch: dict[int, list[str]] = {}
    no_vis: dict[str, set] = {}
    for where, table in (("runs", runs), ("quant", quants)):
        for key, run in table.items():
            name = f"{where}/" + (f"{key[0]}_seed{key[1]}" if where == "runs" else f"{key[0]}_seed{key[1]}_{key[2]}bit")
            for (suite, mode), ev in run["evals"].items():
                x, f = ev["extra"], f"{name}/eval_{suite}_{mode}.json"
                if x.get("batch_size") is not None:
                    batch.setdefault(x["batch_size"], []).append(f)
                if mode == "agent" and x.get("n_no_visible_test") is not None:
                    no_vis.setdefault(suite, set()).add(x["n_no_visible_test"])
                if x.get("config_id") is not None and x["config_id"] != key[0]:
                    warnings.append(f"{f}: file says config_id {x['config_id']!r}, directory says {key[0]!r}")
                if x.get("seed") is not None and x["seed"] != key[1]:
                    warnings.append(f"{f}: file says seed {x['seed']!r}, directory says {key[1]}")
                if x.get("limit") is not None:
                    warnings.append(f"{f}: produced with --limit {x['limit']} (not a full evaluation)")
                if where == "runs" and x.get("quant_bits") is not None:
                    warnings.append(f"{f}: a full-precision run directory holds a {x['quant_bits']}-bit result")
                if x.get("model_source") not in (None, "lab.model"):
                    warnings.append(f"{f}: evaluated through {x['model_source']!r}, not lab.model")
                want = lock.get("prompts_hash")
                if want and ev["prompts_hash"] and ev["prompts_hash"] != want:
                    warnings.append(f"{f}: prompts_hash {ev['prompts_hash'][:12]} differs from the one frozen in "
                                    f"PLAN_LOCK.json ({want[:12]})")
    if len(batch) > 1:
        warnings.append("evaluations used DIFFERENT generation batch sizes: "
                        + "; ".join(f"{b}: {len(v)} files (e.g. {v[0]})" for b, v in sorted(batch.items())))
    want_b = lock.get("eval_batch_size")
    if want_b is not None and batch and set(batch) != {want_b}:
        warnings.append(f"evaluation batch size {sorted(batch)} differs from PLAN_LOCK.json ({want_b})")
    for suite, vals in no_vis.items():
        if len(vals) > 1:
            warnings.append(f"{suite}: n_no_visible_test differs between runs ({sorted(vals)})")
    return {"batch_sizes": sorted(batch), "n_no_visible_test": {k: sorted(v) for k, v in sorted(no_vis.items())}}


def _sanity_warnings(runs: dict, quants: dict, models: dict, training: list[dict],
                     warnings: list[str]) -> None:
    # one prompt file for every evaluation
    hashes: dict[str, list[str]] = {}
    for where, table in (("runs", runs), ("quant", quants)):
        for key, run in table.items():
            name = "_".join(str(k) for k in key)
            for (suite, mode), ev in run["evals"].items():
                if ev["prompts_hash"]:
                    hashes.setdefault(ev["prompts_hash"], []).append(f"{where}/{name}:{suite}/{mode}")
    if len(hashes) > 1:
        parts = [f"{h[:12]} x{len(v)} (e.g. {v[0]})" for h, v in sorted(hashes.items())]
        warnings.append("evaluations used DIFFERENT prompt files (prompts_hash): " + "; ".join(parts))
    # same task set everywhere
    for suite in SUITES:
        for mode in MODES:
            counts: dict[int, list[str]] = {}
            for (cid, seed), run in runs.items():
                ev = run["evals"].get((suite, mode))
                if ev and ev["n_tasks"]:
                    counts.setdefault(ev["n_tasks"], []).append(f"{cid}_seed{seed}")
            if len(counts) > 1:
                warnings.append(f"{suite}/{mode}: task counts differ between runs: "
                                + "; ".join(f"{n} tasks: {', '.join(v)}" for n, v in sorted(counts.items())))
            if suite == "humaneval":
                for n, v in counts.items():
                    if n != HUMANEVAL_TASKS:
                        warnings.append(f"humaneval/{mode}: {', '.join(v)} evaluated on {n} tasks, "
                                        f"not {HUMANEVAL_TASKS} (a --limit run?)")
    # trained model indistinguishable from the baseline, or two seeds identical
    base = runs.get(("A", 0))
    for (cid, seed), run in sorted(runs.items()):
        if _base(cid) not in TRAINED:
            continue
        for suite in SUITES:
            ev = run["evals"].get((suite, "single"))
            bev = base["evals"].get((suite, "single")) if base else None
            if ev and bev and ev["passed"] and ev["passed"] == bev["passed"]:
                warnings.append(f"{cid}_seed{seed}: per-task {suite} Mode 1 results are IDENTICAL to "
                                "baseline A (were the trained weights loaded?)")
            other = runs.get((cid, seed + 1))
            oev = other["evals"].get((suite, "single")) if other else None
            if ev and oev and ev["passed"] and ev["passed"] == oev["passed"]:
                warnings.append(f"{cid}: seeds {seed} and {seed + 1} have IDENTICAL per-task {suite} "
                                "Mode 1 results (same weights evaluated twice?)")
    # agent loop clearly below single shot
    for cid, m in models.items():
        for suite in SUITES:
            s1, s2 = m["scores"][suite]["single"]["mean"], m["scores"][suite]["agent"]["mean"]
            if s1 is not None and s2 is not None and s2 < s1 - 0.02:
                warnings.append(f"{cid} {suite}: Mode 2 ({100 * s2:.1f}%) is more than 2 points below "
                                f"Mode 1 ({100 * s1:.1f}%)")
    # layer passes
    a_lp = models.get("A", {}).get("metrics", {}).get("layer_passes", {}).get("mean")
    for cid, m in models.items():
        lp = m["metrics"]["layer_passes"]["mean"]
        if lp is None or a_lp is None:
            continue
        looped = _base(cid) in ("C", "E", "A_naive_loop")
        if looped and lp <= a_lp:
            warnings.append(f"{cid}: layer_passes {lp:g} is not above baseline {a_lp:g} for a looped model")
        if not looped and lp != a_lp:
            warnings.append(f"{cid}: layer_passes {lp:g} differs from baseline {a_lp:g} for a non-looped model")
    # training fairness
    toks = {r["run"]: r["tokens"] for r in training if r["done"] and r["tokens"] is not None}
    if len(set(toks.values())) > 1:
        warnings.append("finished training runs used different token budgets: "
                        + ", ".join(f"{k}={v}" for k, v in sorted(toks.items())))
    for r in training:
        if r["diverged"]:
            warnings.append(f"{r['run']}: training diverged"
                            + (f" ({r['divergence_reason']})" if r.get("divergence_reason") else ""))
        if r["lr_scale"] not in (None, 1, 1.0):
            warnings.append(f"{r['run']}: trained with lr_scale={r['lr_scale']} (halve-and-rerun rule)")
        if r["done"] and not r["diverged"] and r["steps"] is not None and r["total_steps"] is not None \
                and r["steps"] != r["total_steps"]:
            warnings.append(f"{r['run']}: finished after {r['steps']} of {r['total_steps']} steps")
    scales: dict[str, set] = {}
    for r in training:
        if r["lr_scale"] is not None:
            scales.setdefault(r["config"], set()).add(float(r["lr_scale"]))
    for cid, v in sorted(scales.items()):
        if len(v) > 1:
            warnings.append(f"{cid}: seeds were trained with different lr_scale values {sorted(v)}")


# --------------------------------------------------------------------------- summary

def build_summary(results_dir: str | os.PathLike, n_boot: int = N_BOOT,
                  boot_seed: int = BOOT_SEED, jobs_path: str | os.PathLike | None = None,
                  plan_lock_path: str | os.PathLike | None = None) -> dict:
    results_dir = Path(results_dir)
    warnings: list[str] = []
    lock = _plan_lock(results_dir, warnings, Path(plan_lock_path) if plan_lock_path else None)
    runs, quants = discover(results_dir, warnings)
    cids = [c for c in MODEL_ORDER] + sorted({c for (c, _) in runs} - set(MODEL_ORDER))
    models = {c: _model_entry(c, runs) for c in cids}
    comparisons = []
    for c in CANDIDATES:
        comparisons += _compare(runs, c, "B", MODES, n_boot, boot_seed)
    primary = _primary(runs, n_boot, boot_seed)
    noise = _noise_floor(runs, n_boot, boot_seed)
    clean_ppl = _clean_ppl(runs, n_boot, boot_seed, warnings)
    # context rows. A has one seed, so trained seeds are grouped by lr_scale only.
    extra = []
    controls = sorted({c for (c, _s) in runs if _base(c) == "B" and c != "B"})
    for model in ["B"] + controls:
        by_lr: dict = {}
        for sd in sorted(s_ for (c, s_) in runs if c == model):
            by_lr.setdefault(_lr(runs, model, sd), []).append(sd)
        a_seeds = sorted(s_ for (c, s_) in runs if c == "A")
        for lr_v, sds in sorted(by_lr.items()):
            for mode in MODES:
                for scope in SUITES + ["pooled"]:
                    r = _boot_one(runs, model, sds, "A", a_seeds, scope, mode, n_boot, boot_seed) if a_seeds else None
                    if r is not None:
                        r.update({"lr_model": lr_v, "lr_baseline": None, "lr_matched": True, "n_lr_groups": len(by_lr)})
                        extra.append(r)
    extra += _compare(runs, "A_naive_loop", "A", ["single"], n_boot, boot_seed)
    for ctl in controls:
        extra += _compare(runs, ctl, "B", MODES, n_boot, boot_seed)
        for c in CANDIDATES:
            if any(_lr(runs, c, s_) == _name_lr(ctl) for (cc, s_) in runs if cc == c):
                extra += [r for r in _compare(runs, c, ctl, MODES, n_boot, boot_seed) if r["lr_matched"]]
    for r in comparisons + primary["rows"]:
        ms, bs = r.get("seeds_model_all", r["seeds_model"]), r.get("seeds_baseline_all", r["seeds_baseline"])
        if set(ms) != set(bs):
            warnings.append(f"{r['model']} vs {r['baseline']} ({r['scope']}, {r['mode']}): UNEQUAL seed sets "
                            f"({r['model']}: {ms}, {r['baseline']}: {bs}); the comparison uses only the "
                            f"common seeds {r['seeds_model']}")
        if r.get("n_lr_groups", 1) > 1:
            warnings.append(f"{r['model']} vs {r['baseline']}: seeds were trained at different lr_scale; they "
                            "are compared separately and never averaged")
        if not r.get("lr_matched", True):
            ctl = f"B_lr{r['lr_model']:g}"
            warnings.append(f"{r['model']} vs {r['baseline']} (seeds {r['seeds_model']}): {r['model']} was trained "
                            f"at lr_scale {r['lr_model']:g}, {r['baseline']} at {r['lr_baseline']:g}, so the "
                            "difference mixes architecture with learning rate"
                            + ("" if any(k[0] == ctl for k in runs) else f"; no control run {ctl}_seed<k> exists"))
        if r["n_dropped"]:
            warnings.append(f"{r['model']} vs {r['baseline']} ({r['scope']}, {r['mode']}): "
                            f"{r['n_dropped']} tasks not shared by both models were ignored")
    for c, m in models.items():
        if m["mixed_lr"]:
            warnings.append(f"{c}: seeds were trained at different lr_scale {m['lr_scale_by_seed']}; its "
                            "seeds are reported separately and no mean over seeds is shown")
    sets = {c: models[c]["seeds_found"] for c in TRAINED}
    if any(sets.values()) and len({tuple(v) for v in sets.values()}) > 1:
        warnings.append("UNEQUAL seed sets among the trained models: "
                        + ", ".join(f"{c}: {v}" for c, v in sets.items()))
    # evaluation health
    eval_health: dict = {}
    for where, table in (("runs", runs), ("quant", quants)):
        for key, run in sorted(table.items(), key=str):
            name = f"{where}/" + (f"{key[0]}_seed{key[1]}" if where == "runs" else f"{key[0]}_seed{key[1]}_{key[2]}bit")
            tot = {"n_final_attempts": 0, "timeouts": 0, "sandbox_errors": 0, "memory_errors": 0,
                   "no_error_text": 0, "exit_like": 0, "exit_like_passed": 0}
            for (suite, mode), ev in sorted(run["evals"].items()):
                h = ev["health"]
                for k in ("n_final_attempts", "timeouts", "sandbox_errors", "memory_errors", "no_error_text"):
                    tot[k] += h[k]
                tot["exit_like"] += len(h["exit_like"])
                tot["exit_like_passed"] += len(h["exit_like_passed"])
                if h["exit_like_passed"]:
                    warnings.append(
                        f"{name}/eval_{suite}_{mode}.json: {len(h['exit_like_passed'])} PASSING final completion(s) "
                        "contain an exit-like call (exit( / quit( / os._exit / SystemExit); a clean early exit "
                        "scores as a pass in the sandbox, so re-score by hand: "
                        + ", ".join(h["exit_like_passed"][:8]) + (" ..." if len(h["exit_like_passed"]) > 8 else ""))
            if run["evals"]:
                eval_health[name] = tot
                infra = tot["timeouts"] + tot["sandbox_errors"] + tot["memory_errors"] + tot["no_error_text"]
                if infra:
                    warnings.append(
                        f"{name}: {tot['timeouts']} final attempt(s) timed out, {tot['sandbox_errors']} sandbox "
                        f"error(s), {tot['memory_errors']} memory error(s), {tot['no_error_text']} failure(s) "
                        f"with no error text, out of {tot['n_final_attempts']} scored attempts; these count as "
                        "task failures and may come from machine load rather than from the model")
    winner = _winner(models)
    if winner["tied"]:
        warnings.append(f"winner: exact tie between {', '.join(winner['tied'])} on {winner['basis']}; "
                        f"{winner['config']} chosen ({TIE_BREAK})")
    if winner["config"] and not winner["balanced_seeds"]:
        warnings.append("winner: C, D and E are averaged over different seed sets ("
                        + ", ".join(f"{c}: {v}" for c, v in sorted(winner["seeds"].items())) + ")")
    training = _training_rows(runs)
    b_clip = {r["seed"]: r["clip_share"] for r in training if r["config"] == "B"}
    for r in training:
        if r["clip_share"]:
            ref = b_clip.get(r["seed"])
            warnings.append(
                f"{r['run']}: {100 * r['clip_share']:.1f}% of optimizer steps ({r['n_clipped']} of "
                f"{r['n_logged_steps']}) had grad_norm > {GRAD_CLIP:g} and were clipped (max {r['max_grad_norm']:.2f})"
                + (f"; B seed {r['seed']}: {100 * ref:.1f}%" if ref is not None and r["config"] != "B" else "")
                + ". One global norm covers LoRA and the new modules, so clipping scales the LoRA update too")
    diverged_runs, lr_markers, skipped = _markers(results_dir, warnings)
    for d in diverged_runs:
        warnings.append(f"{d['dir']}: model {d['config']} seed {d['seed']} DIVERGED at lr_scale "
                        f"{d['lr_scale'] if d['lr_scale'] is not None else '?'}"
                        + (f" ({d['reason']})" if d["reason"] else "") + "; kept for inspection")
    for cid, mk in sorted(lr_markers.items()):
        warnings.append(f"lr_scale_{cid}.json: every run of model {cid} uses lr_scale {mk.get('lr_scale')} "
                        f"after {mk.get('first_diverged')} diverged; the other models keep the spec rates, "
                        f"so {cid} is not trained with the same learning rates as B")
        for r in training:
            if r["config"] == cid and r["lr_scale"] is not None and mk.get("lr_scale") is not None \
                    and float(r["lr_scale"]) != float(mk["lr_scale"]):
                warnings.append(f"{r['run']}: lr_scale {r['lr_scale']} does not match the marker "
                                f"lr_scale_{cid}.json ({mk['lr_scale']})")
    for k in skipped:
        warnings.append(f"skipped_{k['config']}_seed{k['seed']}.json: run not started ({k.get('reason')}; "
                        f"{k.get('gpu_hours_used')} GPU-h used at {k.get('time')})")
    quant = _quant_rows(runs, quants, warnings)
    traces = _traces(results_dir, warnings)
    budget = _gpu_budget(results_dir, training, warnings, lock.get("dev_gpu_hours_estimate"))
    queue = _queue(results_dir, warnings, Path(jobs_path) if jobs_path else None)
    eval_info = _eval_info(runs, quants, warnings, lock)
    _sanity_warnings(runs, quants, models, training, warnings)
    want_tok = lock.get("tokens_per_run")
    for r in training:
        if want_tok and r["done"] and not r["diverged"] and r["tokens"] is not None and r["tokens"] != want_tok:
            warnings.append(f"{r['run']}: trained on {r['tokens']} tokens, PLAN_LOCK.json says {want_tok}")
    missing = _missing(runs, quants, traces, winner, results_dir, skipped)
    seen, uniq = set(), []
    for w in warnings:
        if w not in seen:
            seen.add(w)
            uniq.append(w)
    return {
        "schema_version": SCHEMA_VERSION,
        "generated_at": _dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "results_dir": str(results_dir),
        "fake": (results_dir / "FAKE_DATA").exists(),
        "suites": list(SUITES), "modes": list(MODES),
        "model_order": cids,
        "expected_seeds": EXPECTED_SEEDS,
        "models": models,
        "primary": primary,
        "noise_floor": noise,
        "comparisons": comparisons,
        "comparisons_extra": extra,
        "clean_perplexity": clean_ppl,
        "eval_health": eval_health,
        "bootstrap": {"n_resamples": n_boot, "seed": boot_seed, "level": 0.95},
        "winner": winner,
        "quantization": quant,
        "training": training,
        "diverged_runs": diverged_runs,
        "lr_scale_markers": lr_markers,
        "skipped_runs": skipped,
        "gpu_budget": budget,
        "queue": queue,
        "eval_info": eval_info,
        "traces": traces,
        "missing": missing,
        "warnings": uniq,
    }


# --------------------------------------------------------------------------- markdown

GAP = "–"


def _fmt(v, kind: str) -> str:
    if v is None:
        return GAP
    if kind == "pct":
        return f"{100 * v:.1f}"
    if kind == "f2":
        return f"{v:.2f}"
    if kind == "f3":
        return f"{v:.3f}"
    if kind == "f1":
        return f"{v:.1f}"
    if kind == "int":
        return f"{int(round(v)):,}"
    return str(v)


def _cell(entry: dict, seeds: list[int], kind: str) -> str:
    """'mean (seed0 / seed1)'; a single expected seed prints just the value."""
    ps = entry.get("per_seed", {})
    if entry.get("mean") is None and entry.get("not_averaged") and ps:
        return "not averaged (" + " / ".join(f"s{k}: {_fmt(v, kind)}" for k, v in sorted(ps.items())) + ")"
    if entry.get("mean") is None:
        return GAP
    if len(seeds) <= 1 and len(ps) <= 1:
        return _fmt(entry["mean"], kind)
    all_seeds = sorted(set(seeds) | {int(s) for s in ps})
    vals = [ps.get(str(s)) for s in all_seeds]
    if kind in ("int",) and len({v for v in vals if v is not None}) == 1 and None not in vals:
        return _fmt(entry["mean"], kind)            # constants: do not repeat per seed
    return f"**{_fmt(entry['mean'], kind)}** ({' / '.join(_fmt(v, kind) for v in vals)})"


def _table(header: list[str], rows: list[list[str]], align: str | None = None) -> str:
    align = align or ("l" + "r" * (len(header) - 1))
    sep = [":--" if a == "l" else "--:" for a in align]
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join(sep) + " |"]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def _pp(v) -> str:
    return GAP if v is None else f"{100 * v:+.1f}"


def _note_block(name: str, title: str, notes_dir: Path) -> str:
    p = notes_dir / f"{name}.md"
    body = None
    if p.exists():
        body = p.read_text(encoding="utf-8").strip()
    if not body:
        body = f"_Not written yet. Put the text in `{notes_dir.as_posix()}/{name}.md`; it is copied here verbatim on every regeneration._"
    return (f"## {title}\n\n<!-- BEGIN HAND-WRITTEN: {name} (source: {notes_dir.as_posix()}/{name}.md) -->\n"
            f"{body}\n<!-- END HAND-WRITTEN: {name} -->")


PLOT_LIST = [("1_solve_rate_by_model", "Solve rate by model, single shot next to agent loop"),
             ("2_solve_rate_vs_speed", "Solve rate against tokens per second"),
             ("3_vram_and_params", "Peak VRAM and added parameters by model"),
             ("4_quantization_drop", "Quantization drop, baseline against the winner"),
             ("5_gate_by_token_type", "Gate value by token type"),
             ("6_training_loss", "Training loss, gate and DCA-lite weights during training")]


def _job_group(job_id: str) -> str:
    j = job_id.lower()
    if "quant" in j or j.endswith("bit"):
        return "Quantized evaluation"
    if j.startswith("train"):
        return "Training"
    if j.startswith("eval"):
        return "Evaluation"
    if j.startswith("trace"):
        return "Traces"
    return "Other"


def render_markdown(summary: dict, notes_dir: Path, plots_rel: str | None, plots_dir: Path | None) -> str:
    S = summary
    models = S["models"]
    out: list[str] = []

    # ---- header and main table
    n_exp = sum(len(v) for v in S["expected_seeds"].values())
    n_have = sum(1 for c in S["expected_seeds"] for s in S["expected_seeds"][c]
                 if s in models.get(c, {}).get("seeds_found", []))
    state = "complete" if not S["missing"] else f"PARTIAL, {len(S['missing'])} items missing (listed at the end)"
    out.append("# Loop x DCA Lab: results" + (" (FAKE DATA)" if S["fake"] else ""))
    line2 = (f"Generated {S['generated_at']} by `python -m lab.report.aggregate` from "
             f"`{Path(S['results_dir']).as_posix()}`. Runs present: {n_have} of {n_exp}. Status: **{state}**.")
    if S["fake"]:
        line2 += " **FAKE DATA: synthetic development data, no number below is a real result.**"
    out.append(line2)
    out.append("")
    header = ["Model", "HumanEval Mode 1", "HumanEval Mode 2", "HE attempts", "MBPP Mode 1", "MBPP Mode 2",
              "MBPP attempts", "Perplexity, clean held-out", "Perplexity, overlapping (original 64 windows)",
              "Tokens/s", "Peak VRAM (MB)", "Added params", "Layer passes/token"]
    rows = []
    for cid in S["model_order"]:
        m = models[cid]
        seeds = S["expected_seeds"].get(cid, m["seeds_found"])
        sc, me = m["scores"], m["metrics"]
        rows.append([
            m["label"],
            _cell(sc["humaneval"]["single"], seeds, "pct"),
            _cell(sc["humaneval"]["agent"], seeds, "pct"),
            _cell(sc["humaneval"]["agent"]["mean_attempts"], seeds, "f2"),
            _cell(sc["mbpp_test"]["single"], seeds, "pct"),
            _cell(sc["mbpp_test"]["agent"], seeds, "pct"),
            _cell(sc["mbpp_test"]["agent"]["mean_attempts"], seeds, "f2"),
            _cell(me["perplexity_clean"], seeds, "f3"),
            _cell(me["perplexity"], seeds, "f3"),
            _cell(me["tokens_per_sec_shown"], seeds, "f1")
            + {"median": "", "single": " (single)", "mixed": " (mixed)"}.get(m.get("speed_source") or "median", ""),
            _cell(me["peak_vram_mb"], seeds, "int"),
            _cell(me["added_params"], seeds, "int"),
            _cell(me["layer_passes"], seeds, "int"),
        ])
    out.append(_table(header, rows))
    out.append("")

    # ---- how to read
    out.append("## How to read this")
    out.append("")
    out.append(HOW_TO_READ)
    out.append("")
    nt = []
    for suite in S["suites"]:
        ns = sorted({models[c]["scores"][suite][mo]["n_tasks"] for c in models for mo in S["modes"]
                     if models[c]["scores"][suite][mo]["n_tasks"]})
        txt = f"{SUITE_LABEL[suite]}: {', '.join(str(n) for n in ns) if ns else GAP} tasks"
        nv = (S.get("eval_info") or {}).get("n_no_visible_test", {}).get(suite)
        if nv and any(nv):
            txt += f" ({', '.join(str(n) for n in nv)} without a visible test: one attempt in Mode 2, still counted)"
        nt.append(txt)
    bs = (S.get("eval_info") or {}).get("batch_sizes") or []
    out.append("Task counts found in the result files: " + "; ".join(nt) + "."
               + (f" Generation batch size: {', '.join(str(b) for b in bs)}." if bs else "")
               + " Attempts = mean generations used per task in Mode 2 (1 to 4). The naive-loop diagnostic is "
               "evaluated in Mode 1 only.")
    out.append("")
    med = [c for c in S["model_order"] if models[c].get("speed_source") == "median"]
    sing = [c for c in S["model_order"] if models[c].get("speed_source") in ("single", "mixed")]
    out.append("**Tokens/s shown:** "
               + (f"median of the interleaved Phase 5 measurements (`metrics_v2.json`, all models measured back to "
                  f"back, 3 rounds) for {', '.join(med)}" if med else "no interleaved Phase 5 measurement exists yet")
               + (f"; for {', '.join(sing)} the single measurement taken inside the evaluation job, marked "
                  "\"(single)\": the same model varied by about 19% between two such runs, so treat those as "
                  "indicative only and use layer passes per token for cost" if sing else "") + ". "
               "**Perplexity:** \"clean\" is on held-out windows in which no 32-token span occurs verbatim in "
               "the training corpus (`data_cache/heldout_clean.json`"
               + (f", {S['clean_perplexity']['n_windows']} windows" if S["clean_perplexity"]["n_windows"] else "")
               + "); \"overlapping\" is the original metric on the first 64 held-out windows, of which only 22 "
               "pass that test, so it partly measures text the runs may have trained on.")
    out.append("")
    out.append(f"A gap is shown as {GAP}. Everything outside the HAND-WRITTEN blocks is regenerated on every "
               "run; edit the notes files, not this file.")
    out.append("")

    # ---- pooled
    out.append("## Pooled over both suites")
    out.append("")
    out.append("Every task counts once (421 tasks when both suites are complete). Pooled Mode 2 is the number "
               "that picks the winner among C, D and E.")
    out.append("")
    rows = []
    for cid in S["model_order"]:
        m = models[cid]
        seeds = S["expected_seeds"].get(cid, m["seeds_found"])
        rows.append([m["label"], _cell(m["scores"]["pooled"]["single"], seeds, "pct"),
                     _cell(m["scores"]["pooled"]["agent"], seeds, "pct"),
                     _cell(m["scores"]["pooled"]["agent"]["mean_attempts"], seeds, "f2")])
    out.append(_table(["Model", "Pooled Mode 1", "Pooled Mode 2", "Pooled attempts"], rows))
    out.append("")

    out.append(_note_block(*NOTE_SECTIONS[0], notes_dir))
    out.append("")

    # ---- primary comparison
    P, b = S["primary"], S["bootstrap"]

    def verdict95(r):
        return "interval excludes zero (task sampling only)" if r["significant"] else "interval includes zero"

    def lr_note(r):
        if r.get("lr_matched", True):
            return ""
        return f" (lr x{r['lr_model']:g} vs x{r['lr_baseline']:g})"

    out.append("## Paired bootstrap, primary comparison: pooled Mode 2, C, D, E against B")
    out.append("")
    out.append(f"Fixed in `PLAN_LOCK.md` (addendum) before any trained model was evaluated. Difference in "
               f"percentage points of the pooled Mode 2 solve rate (model minus B, mean over the seeds both "
               f"models have). Interval: paired bootstrap over tasks, {b['n_resamples']:,} resamples, "
               f"Bonferroni-corrected for {P['n_comparisons']} comparisons ({100 * P['level']:.2f}% percentile "
               "interval). **A difference is called real only if this interval excludes zero AND the "
               "difference has the same sign in seed 0 alone and in seed 1 alone.** Seeds trained at different "
               "learning rates are never averaged; a model trained at halved rates is also compared with the "
               "halved-rate control `B_lr0.5` when that run exists.")
    out.append("")
    if P["rows"]:
        all_seeds = sorted({int(k) for r in P["rows"] for k in r["per_seed_diff"]})
        rows = []
        for r in P["rows"]:
            rows.append([f"{r['model']} vs {r['baseline']}{lr_note(r)}", _pp(r["diff"]),
                         f"[{_pp(r['lo'])}, {_pp(r['hi'])}]"]
                        + [_pp(r["per_seed_diff"].get(str(sd))) for sd in all_seeds]
                        + ["yes" if r["same_sign"] else "no",
                           "**real**" if r["primary_real"] else r["verdict"],
                           ",".join(map(str, r["seeds_model"]))])
        out.append(_table(["Comparison", "Diff (pp)", f"{100 * P['level']:.2f}% interval (pp)"]
                          + [f"Seed {sd} alone (pp)" for sd in all_seeds]
                          + ["Same sign in every seed", "Verdict", "Seeds used"], rows,
                          "lrr" + "r" * len(all_seeds) + "lll"))
        out.append("")
    else:
        out.append("_No primary comparison possible yet: needs pooled Mode 2 results for B and at least one of "
                   "C, D, E in the same seed._")
        out.append("")
    have_p = {r["model"] for r in P["rows"] if r["baseline"] == "B"}
    if P["rows"] and len(have_p) < len(CANDIDATES):
        out.append("Primary comparisons not available yet: "
                   + ", ".join(f"{c} vs B" for c in CANDIDATES if c not in have_p) + ".")
        out.append("")
    nf = [r for r in S["noise_floor"] if r["mode"] == "agent" and r["scope"] == "pooled"
          and abs(r["level"] - P["level"]) < 1e-9]
    out.append("**Noise floor** (the same statistic between two seeds of ONE model, i.e. what training noise "
               "alone produces; compare every difference above with it):")
    out.append("")
    if nf:
        rows = [[f"{r['config']} seed {r['seed_a']} minus {r['config']} seed {r['seed_b']}"
                 + ("" if r["lr_a"] == r["lr_b"] else f" (lr x{r['lr_a']:g} vs x{r['lr_b']:g})"),
                 _pp(r["diff"]), f"[{_pp(r['lo'])}, {_pp(r['hi'])}]"] for r in nf]
        out.append(_table(["Pair", "Diff (pp)", f"{100 * P['level']:.2f}% interval (pp)"], rows, "lrr"))
    else:
        out.append(f"{GAP} (needs two evaluated seeds of B).")
    out.append("")
    out.append("The pooled score treats the 164 + 257 tasks as one pool, so MBPP carries 61% of it.")
    out.append("")

    # ---- secondary comparisons
    out.append("## Paired bootstrap, secondary: per suite and per mode (SPEC 8.6, uncorrected)")
    out.append("")
    out.append(f"Difference in percentage points (model minus B). Paired bootstrap over tasks, "
               f"{b['n_resamples']:,} resamples, {100 * b['level']:.0f}% percentile interval, RNG seed {b['seed']}. "
               "Each task's value is the mean of pass (0/1) over the seeds both models have; whole tasks are "
               "resampled and the same resample is applied to both models. **These rows are secondary: 18 "
               "intervals with no correction for multiple comparisons, so one excluding zero by chance is "
               "likely.** Seed-to-seed training variation is NOT in these intervals (they describe task "
               "sampling only); the noise-floor rows show its size.")
    out.append("")
    if S["comparisons"] or S["noise_floor"]:
        for mode in S["modes"]:
            rows = []
            for r in S["comparisons"]:
                if r["mode"] != mode:
                    continue
                rows.append([f"{r['model']} vs {r['baseline']}{lr_note(r)}", SUITE_LABEL[r["scope"]], _pp(r["diff"]),
                             f"[{_pp(r['lo'])}, {_pp(r['hi'])}]", verdict95(r),
                             str(r["n_tasks"]),
                             f"{','.join(map(str, r['seeds_model']))} / {','.join(map(str, r['seeds_baseline']))}"])
            for r in S["noise_floor"]:
                if r["mode"] != mode or abs(r["level"] - b["level"]) > 1e-9 or r["config"] != "B":
                    continue
                rows.append([f"noise floor: B seed {r['seed_a']} minus B seed {r['seed_b']}", SUITE_LABEL[r["scope"]],
                             _pp(r["diff"]), f"[{_pp(r['lo'])}, {_pp(r['hi'])}]", verdict95(r), str(r["n_tasks"]),
                             f"{r['seed_a']} / {r['seed_b']}"])
            out.append(f"**{MODE_LABEL[mode]}**")
            out.append("")
            if rows:
                out.append(_table(["Comparison", "Suite", "Diff (pp)", "95% interval (pp)", "Interval", "Tasks",
                                   "Seeds (model / B)"], rows, "llrrlrl"))
            else:
                out.append("_No comparison possible yet for this mode._")
            out.append("")
        have = {(r["model"], r["mode"], r["scope"]) for r in S["comparisons"]}
        gaps = [f"{c} vs B, {SUITE_LABEL[sc]}, {mo}" for c in CANDIDATES for mo in S["modes"]
                for sc in S["suites"] + ["pooled"] if (c, mo, sc) not in have]
        if gaps:
            out.append("Comparisons not available yet: " + "; ".join(gaps) + ".")
            out.append("")
    else:
        out.append("_No comparison possible yet: needs per-task results for B and at least one of C, D, E._")
        out.append("")
    other_nf = [r for r in S["noise_floor"] if r["config"] != "B" and abs(r["level"] - b["level"]) < 1e-9
                and r["scope"] == "pooled"]
    if other_nf:
        out.append("Seed 1 minus seed 0 of the other models (pooled, 95%): " + "; ".join(
            f"{r['config']} {MODE_LABEL[r['mode']].split(' (')[0]} {_pp(r['diff'])} [{_pp(r['lo'])}, {_pp(r['hi'])}]"
            for r in other_nf) + ".")
        out.append("")
    if S["comparisons_extra"]:
        out.append("Context only (not part of the spec's comparison set): did the extra training itself help, "
                   "what does looping without a gate do, and (if present) the halved-learning-rate control.")
        out.append("")
        rows = [[f"{r['model']} vs {r['baseline']}{lr_note(r)}", MODE_LABEL[r["mode"]], SUITE_LABEL[r["scope"]],
                 _pp(r["diff"]), f"[{_pp(r['lo'])}, {_pp(r['hi'])}]", verdict95(r),
                 ",".join(map(str, r["seeds_model"]))] for r in S["comparisons_extra"]]
        out.append(_table(["Comparison", "Mode", "Suite", "Diff (pp)", "95% interval (pp)", "Interval",
                           "Seeds (model)"], rows, "lllrrll"))
        out.append("")

    # ---- clean perplexity
    cp = S["clean_perplexity"]
    out.append("## Held-out perplexity on overlap-free windows")
    out.append("")
    out.append("Windows of 1,024 held-out tokens in which no 32-token span occurs verbatim in the training "
               "corpus, from as many distinct held-out files as possible (`scripts/phase5_metrics.py`, selection "
               "in `data_cache/heldout_clean.json`). Difference = mean next-token loss of the model minus the "
               "baseline, in nats per token (negative = the model is better), with a 95% paired bootstrap "
               "interval over windows; the perplexity ratio is exp(difference).")
    out.append("")
    if cp["rows"]:
        rows = [[f"{r['model']} vs {r['baseline']}", r["kind"], ",".join(map(str, r["seeds"])),
                 f"{r['ppl_model']:.3f}", f"{r['ppl_baseline']:.3f}", f"{r['diff']:+.4f}",
                 f"[{r['lo']:+.4f}, {r['hi']:+.4f}]",
                 f"{r['ppl_ratio']:.4f} [{r['ppl_ratio_lo']:.4f}, {r['ppl_ratio_hi']:.4f}]",
                 verdict95(r).replace("task sampling", "window sampling"), str(r["n_windows"])] for r in cp["rows"]]
        out.append(_table(["Comparison", "Kind", "Seeds", "Perplexity (model)", "Perplexity (baseline)",
                           "Loss diff (nats)", "95% interval", "Perplexity ratio [95%]", "Interval", "Windows"],
                          rows, "lllrrrrrlr"))
    else:
        out.append("_Not measured yet (Phase 5 job `scripts/phase5_metrics.py`)._")
    out.append("")

    # ---- quantization
    q = S["quantization"]
    w = S["winner"]
    out.append("## Quantization footnote")
    out.append("")
    if w["config"]:
        out.append(f"Winner among C, D, E by {w['basis']}: **{w['config']}** ("
                   + ", ".join(f"{c} {100 * v:.2f}% (seeds {','.join(map(str, w['seeds'].get(c, [])))})"
                               for c, v in sorted(w["scores"].items())) + "). Tie-break: " + w["tie_break"] + ". "
                   "The winner is selected post hoc on the same test results it is then reported on; it only "
                   "decides which model gets the quantization footnote.")
        if w.get("provisional"):
            out.append("")
            out.append("**Provisional:** not every seed of C, D and E has a complete Mode 2 evaluation yet, "
                       "so the winner may change.")
    else:
        out.append(f"Winner among C, D, E: {GAP} ({w['basis']}).")
    out.append("")
    scope_note = ("Only the linear weights of the transformer layers are quantized (all 28 layers); embeddings, "
                  "the output head, LoRA and the new modules keep their full-precision dtype.")
    names = {"bnb": "bitsandbytes (8-bit: `Linear8bitLt`; 4-bit: `Linear4bit`, NF4)",
             "rtn": "per-channel round-to-nearest in torch"}
    if not q["rows"]:
        out.append("Quantized evaluations record their backend: bitsandbytes when it works with the custom "
                   "forward pass, otherwise per-channel round-to-nearest for the whole model (SPEC 9). "
                   + scope_note)
    else:
        if q["backends"]:
            out.append("Backend recorded by the quantized runs: "
                       + "; ".join(names.get(x, x) for x in q["backends"]) + ". " + scope_note)
        else:
            out.append("**The quantized runs did not record their backend.** " + scope_note)
        if len(q["backends"]) > 1:
            out.append("")
            out.append("**Warning: the rows below were NOT all produced with the same backend, so drops are not "
                       "comparable between models.**")
        if q["simulated_memory"]:
            which = [f"{r['config']} {r['bits']}-bit" for r in q["rows"] if r["simulated_memory"]]
            out.append("")
            out.append("Round-to-nearest stores the weights de-quantized in bf16: the accuracy drop is measured, "
                       "but **memory savings are simulated, not realised** (peak VRAM of those rows is not a "
                       "saving). Rows affected: " + (", ".join(which) or "all") + ".")
    out.append("")
    if q["rows"]:
        out.append("Drop = full precision minus quantized, in percentage points (positive = quantization hurt), "
                   "for the same model and seed. Score cells: quantized score % (drop pp). Perplexity, VRAM and "
                   "tokens/s cells: quantized (full precision).")
        out.append("")
        rows = []
        for r in q["rows"]:
            def c(scope, mode, r=r):
                e = r["scores"][scope][mode]
                if e["quant"] is None:
                    return GAP
                return f"{100 * e['quant']:.1f} ({_pp(e['drop'])})"

            def pair(key, kind, r=r):
                e = r[key]
                if e["quant"] is None:
                    return GAP
                return f"{_fmt(e['quant'], kind)} ({_fmt(e['full'], kind)})"
            rows.append([f"{r['config']} seed {r['seed']}", f"{r['bits']}-bit",
                         (r["backend"] or GAP) + (" (simulated memory)" if r["simulated_memory"] else ""),
                         c("humaneval", "single"), c("humaneval", "agent"),
                         c("mbpp_test", "single"), c("mbpp_test", "agent"),
                         c("pooled", "single"), c("pooled", "agent"),
                         pair("perplexity", "f3"), pair("peak_vram_mb", "int"), pair("tokens_per_sec", "f1")])
        out.append(_table(["Model", "Bits", "Backend", "HE Mode 1", "HE Mode 2", "MBPP Mode 1", "MBPP Mode 2",
                           "Pooled Mode 1", "Pooled Mode 2", "Perplexity", "Peak VRAM (MB)", "Tokens/s"],
                          rows, "lllrrrrrrrrr"))
    else:
        out.append("_No quantized evaluations found yet._")
    out.append("")

    # ---- diagnostics
    out.append("## Diagnostics")
    out.append("")
    a, nl = models.get("A"), models.get("A_naive_loop")
    bits = []
    for suite in S["suites"]:
        x, y = a["scores"][suite]["single"]["mean"], nl["scores"][suite]["single"]["mean"]
        if x is not None and y is not None:
            bits.append(f"{SUITE_LABEL[suite]} Mode 1 {100 * x:.1f}% -> {100 * y:.1f}%")
    x, y = a["metrics"]["perplexity"]["mean"], nl["metrics"]["perplexity"]["mean"]
    if x is not None and y is not None:
        bits.append(f"perplexity {x:.3f} -> {y:.3f}")
    out.append("**Naive loop** (A with the middle block run twice, no gate, no training): "
               + ("; ".join(bits) + " (A -> naive loop)." if bits else f"{GAP} (not evaluated yet)."))
    out.append("")
    gate_rows = []
    types = ["keyword", "identifier", "punctuation", "number", "whitespace", "other"]
    for name, t in sorted(S["traces"].items()):
        g = t.get("gate_by_type")
        if not g:
            continue
        gate_rows.append([name] + [(f"{g[k]['mean']:.3f} (n={g[k]['n']})" if g.get(k) and g[k].get("mean") is not None
                                    else GAP) for k in types])
    if S["traces"]:
        out.append("**Traces** exported: " + ", ".join(
            f"{k} ({t.get('n_snippets')} snippets, {t.get('n_tokens')} tokens"
            f"{', gate' if t.get('has_gate') else ''}{', DCA' if t.get('has_dca') else ''}"
            f"{', ' + format(t['size_mb'], '.2f') + ' MB' if t.get('size_mb') is not None else ''}"
            f"{'; compact companion ' + format(t['compact_size_mb'], '.2f') + ' MB' if t.get('compact') else ''})"
            for k, t in sorted(S["traces"].items())) + ".")
        out.append("")
    else:
        out.append(f"**Traces**: {GAP} (none exported yet).")
        out.append("")
    if gate_rows:
        out.append("Mean damp-gate value `g` by token type (token types from Python's `tokenize`, mapped to model "
                   "tokens by character offsets):")
        out.append("")
        out.append(_table(["Trace"] + [t.capitalize() for t in types], gate_rows))
        out.append("")

    # ---- training
    out.append("## Training runs")
    out.append("")
    if S["training"]:
        rows = []
        for r in S["training"]:
            status = GAP if r["diverged"] is None else ("**DIVERGED**" if r["diverged"] else "no")
            steps = _fmt(r["steps"], "int") if isinstance(r["steps"], (int, float)) else GAP
            if isinstance(r.get("total_steps"), (int, float)) and isinstance(r["steps"], (int, float)) \
                    and r["steps"] != r["total_steps"]:
                steps += f" of {_fmt(r['total_steps'], 'int')}"
            loss = _fmt(r["final_loss"], "f3") if isinstance(r["final_loss"], (int, float)) else GAP
            if not r["done"] and loss != GAP:
                loss += " (running)"
            clip = GAP if r.get("clip_share") is None else \
                f"{100 * r['clip_share']:.1f}% (max {r['max_grad_norm']:.2f})"
            rows.append([r["run"], "yes" if r["done"] else "**in progress / unfinished**", loss, steps,
                         _fmt(r["tokens"], "int") if isinstance(r["tokens"], (int, float)) else GAP,
                         _fmt(r["gpu_hours"], "f2"), status,
                         GAP if r["lr_scale"] is None else f"{r['lr_scale']:g}", clip])
        out.append(_table(["Run", "Finished", "Loss", "Steps", "Tokens", "GPU hours", "Diverged", "LR scale",
                           "Steps clipped (grad norm > 1)"], rows, "llrrrrlrr"))
        out.append("")
        out.append("Loss = mean training loss over the last 50 optimizer steps (for an unfinished run: the "
                   "current running loss). LR scale multiplies both learning rates (1 = the spec rates). Steps clipped = "
                   "share of logged optimizer steps whose global gradient norm (LoRA and new modules together) "
                   "exceeded 1.0 and was scaled down, with the largest norm seen.")
    else:
        out.append("_No training runs found yet._")
    out.append("")
    dv, lm, sk = S.get("diverged_runs") or [], S.get("lr_scale_markers") or {}, S.get("skipped_runs") or []
    if dv or lm or sk:
        out.append("### Divergence, learning-rate changes and skipped runs")
        out.append("")
        if dv:
            rows = [[d["dir"], d["config"], str(d["seed"]),
                     GAP if d["lr_scale"] is None else f"{d['lr_scale']:g}",
                     (_fmt(d["steps"], "int") if isinstance(d["steps"], (int, float)) else GAP),
                     _fmt(d["gpu_hours"], "f2"), d["reason"] or GAP] for d in dv]
            out.append("Diverged runs kept for inspection (not part of any score above):")
            out.append("")
            out.append(_table(["Directory", "Model", "Seed", "LR scale", "Stopped at step", "GPU hours", "Reason"],
                              rows, "llrrrrl"))
            out.append("")
        for cid, mk in sorted(lm.items()):
            out.append(f"- **Model {cid} uses lr_scale {mk.get('lr_scale')} for every seed** (SPEC 7 "
                       f"halve-and-rerun rule; first divergence: {mk.get('first_diverged')}, "
                       f"step {mk.get('steps')}: {mk.get('reason')}). The other models keep the spec rates.")
        for k in sk:
            used = k.get("gpu_hours_used")
            out.append(f"- **{k['config']} seed {k['seed']} was skipped**: {k.get('reason')}"
                       + (f" ({used:.1f} GPU-h used of {k.get('cap')} at {k.get('time')})"
                          if isinstance(used, (int, float)) else "") + ".")
        if lm or sk:
            out.append("")
    else:
        out.append("No diverged runs, learning-rate changes or skipped runs are recorded "
                   "(`results/diverged/`, `lr_scale_<model>.json`, `skipped_<model>_seed<k>.json` all absent).")
        out.append("")

    # ---- GPU hours
    gb = S["gpu_budget"]
    out.append("## GPU hours")
    out.append("")
    if gb["total_gpu_hours"] is not None:
        rows = [[f"Queue-tracked jobs ({gb['source']})", _fmt(gb.get("queue_hours"), "f2")],
                ["Development, tests, prompt tuning, probes: estimate, not queue-tracked "
                 "(`PLAN_LOCK.json` `dev_gpu_hours_estimate`)", _fmt(gb.get("dev_hours_estimate"), "f2")],
                ["**Total**", f"**{gb['total_gpu_hours']:.2f}**"]]
        out.append(_table(["Item", "GPU hours"], rows))
        out.append("")
        out.append(f"**Total GPU time: {gb['total_gpu_hours']:.1f} h of the {gb['cap_hours']:.0f} h cap** "
                   f"({_fmt(gb.get('queue_hours'), 'f2')} h queue-tracked + "
                   f"{_fmt(gb.get('dev_hours_estimate'), 'f2')} h development estimate)."
                   + (f" Queue figure last updated {gb['updated']}." if gb.get("updated") else ""))
        if gb["jobs"]:
            groups: dict[str, list[float]] = {}
            for jid, h in gb["jobs"].items():
                groups.setdefault(_job_group(jid), []).append(h)
            out.append("")
            out.append("Queue-tracked hours by kind of job: " + "; ".join(
                f"{g} {sum(v):.2f} h ({len(v)} job{'s' if len(v) != 1 else ''})"
                for g, v in sorted(groups.items(), key=lambda kv: -sum(kv[1]))) + ".")
    else:
        out.append(f"**Total GPU time:** {GAP} (`gpu_budget.json` not found and no development estimate).")
    out.append("")
    qu = S.get("queue")
    if qu:
        order = ["done", "running", "pending", "failed", "skipped"]
        cnt = qu["counts"]
        parts = [f"{cnt[k]} {k}" for k in order if cnt.get(k)] + \
                [f"{v} {k}" for k, v in sorted(cnt.items()) if k not in order]
        out.append(f"Job queue (`{qu['path']}`, {qu['n_jobs']} jobs): " + (", ".join(parts) or "empty") + "."
                   + (f" Running: {', '.join(qu['running'])}." if qu["running"] else "")
                   + (f" **Failed: {', '.join(qu['failed'])}.**" if qu["failed"] else ""))
        out.append("")

    out.append(_note_block(*NOTE_SECTIONS[1], notes_dir))
    out.append("")

    # ---- plots
    out.append("## Plots")
    out.append("")
    any_plot = False
    for stem, title in PLOT_LIST:
        if plots_dir is not None and (plots_dir / f"{stem}.png").exists():
            any_plot = True
            out.append(f"**{title}** ([SVG]({plots_rel}/{stem}.svg))")
            out.append("")
            out.append(f"![{title}]({plots_rel}/{stem}.png)")
            out.append("")
    if not any_plot:
        out.append("_Not rendered yet. Run `python -m lab.report.plots` and then regenerate this file._")
        out.append("")
    out.append("Plot 1 error bars: whiskers span the minimum and maximum over seeds and the dots are the individual "
               "seeds; with one seed there is no whisker. They are not confidence intervals; the task-sampling "
               "uncertainty is in the bootstrap table above. Plot 6 shows the running training loss (mean of the "
               "last 50 optimizer steps) against training tokens for every run that has a log, including "
               "unfinished and diverged ones.")
    out.append("")

    # ---- evaluation health
    out.append("## Evaluation health (automatic)")
    out.append("")
    eh = S.get("eval_health") or {}
    if eh:
        out.append("Counts over the final attempt of every task, summed over a run's evaluation files. Timeouts and "
                   "sandbox errors are scored as task failures. \"Exit-like\" = the final completion contains "
                   "`exit(`, `quit(`, `os._exit` or `SystemExit`; a passing one must be re-scored by hand because "
                   "a clean early exit counts as a pass.")
        out.append("")
        rows = [[name, str(h["n_final_attempts"]), str(h["timeouts"]), str(h["sandbox_errors"]),
                 str(h["memory_errors"]), str(h["no_error_text"]), str(h["exit_like"]),
                 f"**{h['exit_like_passed']}**" if h["exit_like_passed"] else "0"] for name, h in sorted(eh.items())]
        out.append(_table(["Run", "Scored attempts", "Timeouts", "Sandbox errors", "Memory errors",
                           "Failures with no error text", "Exit-like completions", "Exit-like AND passing"], rows))
    else:
        out.append("_No evaluation files yet._")
    out.append("")

    # ---- suspicious
    out.append("## Suspicious items (automatic checks)")
    out.append("")
    if S["warnings"]:
        out += [f"- {w}" for w in S["warnings"]]
    else:
        out.append("- None of the automatic checks fired (prompt hash consistency and match with PLAN_LOCK, task "
                   "counts, score fields, batch size, file/directory identity, trained-equals-baseline, identical "
                   "seeds, Mode 2 below Mode 1, layer passes, token budgets, divergence and learning-rate "
                   "markers, mixed learning rates, unequal seed sets, gradient clipping, exit-like completions, "
                   "timeouts and sandbox errors, skipped runs, quantization backend consistency, clean-window "
                   "identity, failed queue jobs, GPU cap).")
    out.append("")
    out.append(_note_block(*NOTE_SECTIONS[2], notes_dir))
    out.append("")

    # ---- missing
    out.append("## Missing")
    out.append("")
    if S["missing"]:
        out += [f"- {m}" for m in S["missing"]]
    else:
        out.append("Nothing: every expected run, evaluation, metric, quantized evaluation and trace is present.")
    out.append("")
    return "\n".join(out)


# --------------------------------------------------------------------------- CLI

def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    os.replace(tmp, path)


def default_out(results_dir: Path) -> Path:
    """RESULTS.md at the repo root for the real results dir, otherwise inside the results dir."""
    if results_dir.resolve() == common.RESULTS_DIR.resolve():
        return common.ROOT / "RESULTS.md"
    return results_dir / "RESULTS.md"


def run(results_dir: str | os.PathLike | None = None, out: str | os.PathLike | None = None,
        summary_out: str | os.PathLike | None = None, notes_dir: str | os.PathLike | None = None,
        plots_dir: str | os.PathLike | None = None, n_boot: int = N_BOOT,
        boot_seed: int = BOOT_SEED, out_dir: str | os.PathLike | None = None,
        jobs_path: str | os.PathLike | None = None,
        plan_lock_path: str | os.PathLike | None = None) -> dict:
    """out_dir: scratch dir that RESULTS.md, summary.json and plots/ default to."""
    results_dir = Path(results_dir) if results_dir is not None else common.RESULTS_DIR
    if out_dir is not None:
        out_dir = Path(out_dir)
        out = out if out is not None else out_dir / "RESULTS.md"
        summary_out = summary_out if summary_out is not None else out_dir / "summary.json"
        plots_dir = plots_dir if plots_dir is not None else out_dir / "plots"
    out = Path(out) if out is not None else default_out(results_dir)
    summary_out = Path(summary_out) if summary_out is not None else results_dir / "summary.json"
    notes_dir = Path(notes_dir) if notes_dir is not None else results_dir / "notes"
    plots_dir = Path(plots_dir) if plots_dir is not None else results_dir / "plots"
    real = results_dir.resolve() == common.RESULTS_DIR.resolve()
    if not real and out.resolve() == (common.ROOT / "RESULTS.md").resolve():
        raise SystemExit("refusing to write the real RESULTS.md from a non-default results dir; pass --out")
    summary = build_summary(results_dir, n_boot=n_boot, boot_seed=boot_seed, jobs_path=jobs_path,
                            plan_lock_path=plan_lock_path)
    _atomic_write(summary_out, json.dumps(summary, indent=1, ensure_ascii=False) + "\n")
    plots_rel = Path(os.path.relpath(plots_dir, out.parent)).as_posix()
    try:
        notes_shown = Path(os.path.relpath(notes_dir, common.ROOT))
    except ValueError:
        notes_shown = notes_dir
    md = render_markdown(summary, notes_dir, plots_rel, plots_dir)
    md = md.replace(notes_dir.as_posix(), notes_shown.as_posix())
    _atomic_write(out, md)
    return {"summary": summary, "summary_path": summary_out, "results_md": out}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build summary.json and RESULTS.md from the results layout.")
    ap.add_argument("--results-dir", default=None, help="default: results/")
    ap.add_argument("--out", default=None, help="RESULTS.md path (default: repo root for the real results dir)")
    ap.add_argument("--summary-out", default=None, help="default: <results-dir>/summary.json")
    ap.add_argument("--notes-dir", default=None, help="default: <results-dir>/notes")
    ap.add_argument("--plots-dir", default=None, help="default: <results-dir>/plots")
    ap.add_argument("--out-dir", default=None,
                    help="scratch output directory: RESULTS.md, summary.json and plots/ default to it")
    ap.add_argument("--jobs", default=None, help="queue file (default: lab/queue/jobs.yaml for the real results dir)")
    ap.add_argument("--plan-lock", default=None, help="default: PLAN_LOCK.json at the repo root (real results dir)")
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    ap.add_argument("--boot-seed", type=int, default=BOOT_SEED)
    args = ap.parse_args(argv)
    r = run(args.results_dir, args.out, args.summary_out, args.notes_dir, args.plots_dir,
            args.n_boot, args.boot_seed, args.out_dir, args.jobs, args.plan_lock)
    s = r["summary"]
    print(f"wrote {r['summary_path']}")
    print(f"wrote {r['results_md']}")
    print(f"runs found: {sum(len(m['seeds_found']) for m in s['models'].values())}; "
          f"comparisons: {len(s['comparisons'])}; quant rows: {len(s['quantization']['rows'])}; "
          f"missing: {len(s['missing'])}; warnings: {len(s['warnings'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

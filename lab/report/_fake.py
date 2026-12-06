"""Fake-results generator for developing the report code. NOT real data.

    python -m lab.report._fake --out results_fake              # full layout
    python -m lab.report._fake --out results_fake_half --partial

Writes a `FAKE_DATA` marker so aggregate/plots stamp their output. Per-task results come
from a latent task difficulty vs model ability, so they correlate across models and seeds
like real ones (needed to exercise the paired bootstrap).
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np

from lab import common
from lab.report import traces as T

ABILITY = {"A": 0.10, "B": 0.26, "C": 0.40, "D": 0.31, "E": 0.50, "A_naive_loop": -1.9}
REPAIR = {"A": 0.16, "B": 0.17, "C": 0.20, "D": 0.18, "E": 0.22, "A_naive_loop": 0.05}
SUITE_SHIFT = {"humaneval": 0.25, "mbpp_test": 0.0}
N_TASKS = {"humaneval": 164, "mbpp_test": 257}
PPL = {"A": 2.951, "B": 2.624, "C": 2.581, "D": 2.603, "E": 2.556, "A_naive_loop": 9.87}
TPS = {"A": 41.2, "B": 40.6, "C": 30.4, "D": 37.3, "E": 27.6, "A_naive_loop": 30.9}
VRAM = {"A": 3950, "B": 3992, "C": 4310, "D": 4021, "E": 4352, "A_naive_loop": 4268}
LORA = 6_594_560
ADDED = {"A": 0, "A_naive_loop": 0, "B": LORA, "C": LORA + 1538, "D": LORA + 45 * 1537,
         "E": LORA + 1538 + 190 * 1537}
PASSES = {"A": 28, "B": 28, "D": 28, "C": 38, "E": 38, "A_naive_loop": 38}
GPU_H = {"B": 2.41, "C": 3.28, "D": 2.63, "E": 3.52}
TOKENS = 40_000_000
PROMPTS_HASH = "f" * 8 + "a" * 56          # obviously fake sha256


def _task_ids(suite: str) -> list[str]:
    if suite == "humaneval":
        return [f"HumanEval/{i}" for i in range(N_TASKS[suite])]
    return [f"Mbpp/{i}" for i in range(11, 11 + N_TASKS[suite])]


def _write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1), encoding="utf-8")


def _eval(rng_root: int, cid: str, seed: int, suite: str, mode: str, penalty: float = 0.0,
          bits: int | None = None, backend: str = "rtn") -> dict:
    """One fake eval_<suite>_<mode>.json. Agent results extend the single-shot ones."""
    ids = _task_ids(suite)
    diff = np.random.default_rng([rng_root, 1, sorted(N_TASKS).index(suite)]).normal(0, 1.6, len(ids))
    tag = sorted(ABILITY).index(cid)
    rs = np.random.default_rng([rng_root, 2, tag, seed, sorted(N_TASKS).index(suite), int(penalty * 1000)])
    noise = rs.normal(0, 0.45, len(ids))
    single = (ABILITY[cid] - penalty + SUITE_SHIFT[suite] - diff + noise) > 0
    rs.random(len(ids))                                        # keeps the random stream stable
    # which tasks lack a visible test is a property of the suite, the same for every model
    has_visible = np.random.default_rng([rng_root, 3, sorted(N_TASKS).index(suite)]).random(len(ids)) > (
        0.06 if suite == "humaneval" else 0.0)
    per_task = {}
    for i, t in enumerate(ids):
        passed, attempts, visible = bool(single[i]), 1, None
        if has_visible[i]:
            visible = passed or bool(rs.random() < 0.04)       # visible tests are weaker
        if mode == "agent" and has_visible[i] and not visible:
            p = REPAIR[cid] * (1.0 if diff[i] < 1.5 else 0.3) * (1.0 - min(0.6, penalty))
            for _ in range(3):
                attempts += 1
                if rs.random() < p:
                    visible = True
                    passed = bool(rs.random() < 0.9)
                    break
        per_task[t] = {"passed": passed, "attempts": attempts, "visible_passed": visible,
                       "completions": ["    pass  # fake completion\n"] * attempts,
                       "error": "" if passed else "AssertionError (fake)"}
    n = len(ids)
    out = {"suite": suite, "mode": mode, "config_id": cid, "seed": seed, "n_tasks": n,
           "score": sum(r["passed"] for r in per_task.values()) / n,
           "mean_attempts": sum(r["attempts"] for r in per_task.values()) / n,
           "prompts_hash": PROMPTS_HASH, "per_task": per_task,
           "n_no_visible_test": int((~has_visible).sum()), "batch_size": 8, "wall_seconds": 123.4,
           "timing": {"generate_s": 120.0, "sandbox_s": 3.4, "n_generations": n, "n_sandbox_runs": 2 * n},
           "quant_bits": bits, "limit": None, "model_source": "lab.model"}
    if bits is not None:
        out.update({"quant_backend": backend, "simulated_memory": backend == "rtn"})
    return out


def _metrics(cid: str, seed: int, bits: int | None = None, backend: str = "rtn") -> dict:
    j = 1.0 + 0.004 * seed
    m = {"perplexity": round(PPL[cid] * j, 4), "tokens_per_sec": round(TPS[cid] / j, 2),
         "peak_vram_mb": VRAM[cid], "added_params": ADDED[cid], "layer_passes": PASSES[cid],
         "details": {"speed_exact_256": True, "speed_seconds_per_prompt": [6.2] * 20,
                     "perplexity_n_seq": 64, "perplexity_seq_len": 1024,
                     "peak_vram_mb_perplexity": VRAM[cid] + 1700,
                     "peak_vram_definition": "torch.cuda.max_memory_allocated during the batch-1 speed run"}}
    if bits is not None:
        m["perplexity"] = round(m["perplexity"] * (1.004 if bits == 8 else 1.19), 4)
        m["quant_backend"] = backend
        m["quant_bits"] = bits
        m["simulated_memory"] = backend == "rtn"
        if backend != "rtn":
            m["peak_vram_mb"] = round(VRAM[cid] * (0.62 if bits == 8 else 0.45))
            m["tokens_per_sec"] = round(m["tokens_per_sec"] * (0.35 if bits == 8 else 0.8), 2)
        m["quant_info"] = {"requested_backend": "auto", "fallback": False, "n_modules": 196}
    return m


def _metrics_v2(cid: str, seed: int, n_windows: int = 60) -> dict:
    """metrics_v2.json: clean perplexity + interleaved speed."""
    base = np.random.default_rng([21]).normal(0.0, 0.25, n_windows)          # window difficulty, shared
    rng = np.random.default_rng([22, sorted(ABILITY).index(cid), seed])
    mean = float(np.log(PPL[cid] * 1.12 * (1.0 + 0.004 * seed)))
    losses = [round(float(mean + b + e), 5) for b, e in zip(base, rng.normal(0, 0.01, n_windows))]
    m = sum(losses) / len(losses)
    rounds = [round(TPS[cid] * f, 2) for f in (0.97, 1.0, 1.04)]
    return {"schema_version": 1, "config_id": cid, "seed": seed,
            "perplexity_clean": float(np.exp(m)), "clean_mean_loss": m, "n_windows": n_windows,
            "window_losses": losses, "windows_id": "fakefakefakefake", "seq_len": 1024, "shingle": 32,
            "speed_rounds": [{"round": i + 1, "tokens_per_sec": v, "exact": True, "seconds": 120.0}
                             for i, v in enumerate(rounds)],
            "tokens_per_sec_rounds": rounds, "tokens_per_sec_median": rounds[1],
            "tokens_per_sec_min": rounds[0], "tokens_per_sec_max": rounds[2], "n_speed_rounds": 3}


def _training(d: Path, cid: str, seed: int, done: bool = True) -> None:
    """config.json, train_log.jsonl, train_done.json and trainable.pt, with the training keys."""
    steps = TOKENS // (16 * 1024)
    rng = np.random.default_rng([7, sorted(ABILITY).index(cid), seed])
    final = 0.93 - 0.05 * ABILITY[cid] + 0.004 * seed
    _write_json(d / "config.json", {"config_id": cid, "seed": seed, "tokens_per_run": TOKENS,
                                    "total_steps": steps, "lr_lora": 1e-4, "lr_new": 1e-3, "lr_scale": 1.0,
                                    "model_id": common.PRIMARY_MODEL, "fake": True})
    last = steps if done else steps // 3
    window: list[float] = []
    with open(d / "train_log.jsonl", "w", encoding="utf-8") as f:
        for step in range(50, last + 1, 50):
            frac = step / steps
            loss = final + 0.35 * np.exp(-5 * frac) + rng.normal(0, 0.01)
            window = (window + [float(loss)])[-5:]
            rec = {"step": step, "tokens": step * 16 * 1024, "loss": round(float(loss), 4),
                   "running_loss": round(sum(window) / len(window), 4), "grad_norm": 0.1,
                   "gpu_seconds": round(GPU_H[cid] * 3600 * frac, 1), "lr_lora": 1e-4, "lr": 1e-4}
            if cid in ("C", "E"):
                alpha = 0.45 * (1 - np.exp(-4 * frac))
                rec.update({"lr_new": 1e-3, "alpha": round(float(alpha), 4),
                            "gate_mean": round(float(alpha * 0.4), 4), "gate_p50": round(float(alpha * 0.38), 4)})
            if cid in ("D", "E"):
                rec.update({"lr_new": 1e-3, "dca_u_norm": round(float(1.8 * frac ** 0.5), 4),
                            "dca_c_norm": round(float(0.3 * frac ** 0.5), 4),
                            "dca_abs_weight_mean": round(float(0.05 * frac ** 0.5), 4)})
            f.write(json.dumps(rec) + "\n")
    if done:
        _write_json(d / "train_done.json", {"config_id": cid, "seed": seed, "diverged": False,
                                            "steps": steps, "total_steps": steps,
                                            "tokens": steps * 16 * 1024,
                                            "final_loss": round(final, 4), "final_loss_window": 50,
                                            "last_step_loss": round(final, 4),
                                            "gpu_seconds": round(GPU_H[cid] * 3600 * (1 + 0.01 * seed), 1),
                                            "lr_scale": 1.0, "peak_vram_mb": 5600, "peak_reserved_mb": 6200})
        (d / "trainable.pt").write_bytes(b"FAKE - not a torch file\n")


# --------------------------------------------------------------------------- traces

_FUNCS = [
    "def add_{n}(values, offset={k}):\n    total = 0\n    for v in values:\n        if v > {k}:\n            total += v * 2 + offset\n    return total\n",
    "def find_{n}(items, target):\n    # linear scan\n    for i, item in enumerate(items):\n        if item == target:\n            return i\n    return -1\n",
    "class Counter{n}:\n    def __init__(self, start={k}):\n        self.count = start\n\n    def step(self):\n        self.count += 1\n        return self.count\n",
    "def scale_{n}(xs, factor={k}.5):\n    \"\"\"Scale every element.\"\"\"\n    return [x * factor for x in xs if x is not None]\n",
    "def parse_{n}(text):\n    parts = text.strip().split(',')\n    try:\n        return [int(p) for p in parts]\n    except ValueError:\n        return []\n",
    "import os\n\ndef list_{n}(path, limit={k}0):\n    names = sorted(os.listdir(path))\n    while len(names) > limit:\n        names.pop()\n    return names\n",
]


def _pseudo_tokens(text: str) -> list[str]:
    """Sub-word-like pieces with leading spaces, tiling the text exactly."""
    import re

    out = []
    for m in re.finditer(r" ?[A-Za-z_]+|\d+|\n[ ]*| +|.", text, flags=re.S):
        s = m.group()
        body = s.lstrip(" ")
        if body.isidentifier() and len(body) > 6:
            lead = s[: len(s) - len(body)]
            out.append(lead + body[:4])
            out += [body[i:i + 4] for i in range(4, len(body), 4)]
        else:
            out.append(s)
    return out


def _fake_trace(cid: str, seed: int, n_snippets: int = 50) -> dict:
    rng = np.random.default_rng([11, sorted(ABILITY).index(cid), seed])
    has_gate, has_dca = cid in ("C", "E"), cid in ("D", "E")
    base = {"keyword": 0.11, "identifier": 0.34, "punctuation": 0.07, "number": 0.22,
            "whitespace": 0.04, "other": 0.16}
    if cid == "E":
        base = {k: v * 1.25 for k, v in base.items()}
    passes = [1, 2] if cid == "E" else [1]
    items = []
    for i in range(n_snippets):
        text = _FUNCS[i % len(_FUNCS)].format(n=i, k=i % 9 + 1)
        tokens = _pseudo_tokens(text)
        types = T.classify_tokens(text, None, tokens)
        n = len(tokens)
        tr = {"layer_passes": PASSES[cid], "gate": None, "dca": None}
        if has_gate:
            g = np.array([base[t] for t in types]) * rng.lognormal(0, 0.35, n)
            tr["gate"] = np.clip(g, 0, 0.9)[None, :].astype(np.float32)
        if has_dca:
            calls, m = [], 0
            for p in passes:
                for layer in range(9, 19):
                    w = np.tanh(rng.normal(0, 0.05, (1, n, m)) + (0.08 if p == 2 else 0.0))
                    calls.append({"pass": p, "layer": layer, "weights": w.astype(np.float32)})
                    m += 1
            tr["dca"] = calls
        items.append({"text": text, "tokens": tokens, "offsets": None, "traces": tr})
    return T.build_trace_json(cid, seed, common.PRIMARY_MODEL + " (fake)", PASSES[cid], items)


# --------------------------------------------------------------------------- driver

def generate(out_dir: str | Path, partial: bool = False, rng_root: int = 1234, clean: bool = True,
             quant_backend: str = "rtn") -> Path:
    out = Path(out_dir).resolve()
    real = common.RESULTS_DIR.resolve()
    root, fake_root = common.ROOT.resolve(), (common.ROOT / "results_fake").resolve()
    if out == real or real in out.parents or out == root:
        raise SystemExit("refusing to write fake data into the real results directory or the repo root")
    if root in out.parents and not (out == fake_root or fake_root in out.parents):
        raise SystemExit("inside the repo, fake data may only go under results_fake/")
    if clean and out.exists():
        if not (out / "FAKE_DATA").exists():
            raise SystemExit(f"{out} exists and is not marked FAKE_DATA; refusing to delete it")
        for sub in ("runs", "quant", "traces", "plots", "diverged"):   # (a nested results_fake/partial is kept)
            shutil.rmtree(out / sub, ignore_errors=True)
        for f in ("gpu_budget.json", "summary.json", "RESULTS.md"):
            (out / f).unlink(missing_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    (out / "FAKE_DATA").write_text("Synthetic development data written by lab/report/_fake.py. Not results.\n",
                                   encoding="utf-8")
    suites, modes = ["humaneval", "mbpp_test"], ["single", "agent"]

    plan: list[tuple[str, int]] = [("A", 0), ("A_naive_loop", 0)]
    plan += [(c, s) for s in (0, 1) for c in ("B", "C", "D", "E")]
    if partial:      # roughly half: seed 0 of B, C, E plus an unbalanced B seed 1
        plan = [("A", 0), ("B", 0), ("C", 0), ("E", 0), ("B", 1)]
    for cid, seed in plan:
        d = out / "runs" / f"{cid}_seed{seed}"
        d.mkdir(parents=True, exist_ok=True)
        unfinished_eval = partial and cid == "E"           # E: evaluation still running
        unfinished_train = partial and (cid, seed) == ("B", 1)
        if cid in GPU_H:
            _training(d, cid, seed, done=not unfinished_train)
        if unfinished_train:
            continue
        for suite in suites:
            for mode in modes:
                if cid == "A_naive_loop" and mode == "agent":
                    continue
                if unfinished_eval and not (suite == "humaneval"):
                    continue
                _write_json(d / f"eval_{suite}_{mode}.json", _eval(rng_root, cid, seed, suite, mode))
        if not unfinished_eval:
            _write_json(d / "metrics.json", _metrics(cid, seed))
            if not partial:                                    # no metrics_v2 in "partial"
                _write_json(d / "metrics_v2.json", _metrics_v2(cid, seed))

    quant_plan = [("A", 0, 8), ("A", 0, 4), ("E", 0, 8), ("E", 0, 4)]
    if partial:
        quant_plan = [("A", 0, 8)]
    for cid, seed, bits in quant_plan:
        d = out / "quant" / f"{cid}_seed{seed}_{bits}bit"
        pen = (0.02 if bits == 8 else 0.38) * (1.25 if cid == "E" else 1.0)
        for suite in suites:
            for mode in modes:
                _write_json(d / f"eval_{suite}_{mode}.json",
                            _eval(rng_root, cid, seed, suite, mode, pen, bits, quant_backend))
        _write_json(d / "metrics.json", _metrics(cid, seed, bits, quant_backend))

    for cid in (("C",) if partial else ("C", "D", "E")):
        T.write_json(_fake_trace(cid, 0), out / "traces" / f"{cid}_seed0.json")

    if not partial:
        jobs = {}
        for cid, seed in plan:
            if cid in GPU_H:
                jobs[f"train_{cid}_seed{seed}"] = round(GPU_H[cid] * 3600 * (1 + 0.01 * seed), 1)
            jobs[f"eval_{cid}_seed{seed}"] = 1500.0
        jobs["quant_evals"] = 4 * 1700.0
        jobs["traces"] = 240.0
        _write_json(out / "gpu_budget.json", {"total_gpu_seconds": round(sum(jobs.values()), 1), "jobs": jobs})
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Write a fake results layout for developing the report code.")
    ap.add_argument("--out", default=str(common.ROOT / "results_fake"))
    ap.add_argument("--partial", action="store_true", help="write roughly half the runs, with gaps")
    ap.add_argument("--seed", type=int, default=1234)
    args = ap.parse_args(argv)
    out = generate(args.out, args.partial, args.seed)
    print(f"wrote fake results to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

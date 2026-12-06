"""The extra experiments as queue jobs, one function each.

    python -m lab.extras.jobs pass_sweep --config C --seed 0
    python -m lab.extras.jobs where_to_loop
    python -m lab.extras.jobs quant_all --bits 8
    python -m lab.extras.jobs early_exit --config C --seed 0
    python -m lab.extras.jobs seed2 --slot control|top1|top2
    python -m lab.extras.jobs size_0p5b --which A|control|winner
    python -m lab.extras.jobs new_arch --experiment gate_only|dca_qkv|two_gate
    python -m lab.extras.jobs double_budget --which control|winner

Each job holds the GPU lock, self-checks first, skips outputs that already exist and writes under
results/extras/ (seed2 and quant_all use the main layout). Data-driven choices use mbpp_dev only.
"""
from __future__ import annotations

import lab.common as common  # first: pins HF caches

import argparse
import math
import shutil
import subprocess
import sys
import time
from pathlib import Path

from lab.extras import xcommon as X
from lab.extras.model import XSpec, build_extras

SEMANTICS = {
    "k1": "1 pass: the coda receives h1 (pass two is not executed)",
    "k2": "2 passes: the coda receives h1 + g*(h2 - h1); this is the trained model (main run)",
    "k3_anchored": "3 passes, anchored: h3 = block(h2); the coda receives h1 + g*(h3 - h1), g = gate(h1)",
    "k3_chained": "3 passes, chained: x2 = h1 + g*(h2 - h1); the coda receives x2 + g'*(block(x2) - x2), g' = gate(x2)",
    "dca_shift": "pass three reuses the pass-two DCA-lite parameters with the history shifted by one pass "
                 "(slot 0 = block entry, then the pass-two states, then the pass-three states so far)",
    "dca_plain": "pass three runs without DCA-lite routing (no trained parameters exist for it)",
}


def _dtype(name: str):
    import torch
    return {"bf16": torch.bfloat16, "float32": torch.float32}[name]


def _ctx(a) -> dict:
    return {"device": a.device, "dtype": _dtype(a.dtype), "model_id": a.model_id}


# =========================================================================== pass_sweep

def pass_sweep_variants(config: str, all_modes: bool = False) -> list[dict]:
    full, single = list(X.MODES), (list(X.MODES) if all_modes else ["single"])
    if config == "C":
        return [
            {"name": "k1", "spec": XSpec(n_passes=1), "modes": full, "semantics": SEMANTICS["k1"]},
            {"name": "k3_anchored", "spec": XSpec(n_passes=3, pass3="anchored"), "modes": full,
             "semantics": SEMANTICS["k3_anchored"]},
            {"name": "k3_chained", "spec": XSpec(n_passes=3, pass3="chained"), "modes": single,
             "semantics": SEMANTICS["k3_chained"]},
        ]
    if config == "E":
        return [
            {"name": "k1", "spec": XSpec(n_passes=1), "modes": full,
             "semantics": SEMANTICS["k1"] + "; pass-one DCA-lite routing as trained"},
            {"name": "k3_anchored_shift", "spec": XSpec(n_passes=3, pass3="anchored", pass3_dca="shift"),
             "modes": full, "semantics": SEMANTICS["k3_anchored"] + "; " + SEMANTICS["dca_shift"]},
            {"name": "k3_chained_shift", "spec": XSpec(n_passes=3, pass3="chained", pass3_dca="shift"),
             "modes": single, "semantics": SEMANTICS["k3_chained"] + "; " + SEMANTICS["dca_shift"]},
            {"name": "k3_anchored_plain", "spec": XSpec(n_passes=3, pass3="anchored", pass3_dca="plain"),
             "modes": single, "semantics": SEMANTICS["k3_anchored"] + "; " + SEMANTICS["dca_plain"]},
        ]
    raise SystemExit("pass_sweep is defined for the loop models C and E")


def pass_sweep(config: str, seed: int, all_modes: bool = False, selfcheck: bool = True, run_dir=None,
               out_root=None, suites=None, device="cuda", dtype=None, model_id=None) -> int:
    tag = f"pass_sweep {config} seed {seed}"
    run_dir = Path(run_dir) if run_dir else common.run_dir(config, seed)
    out_root = Path(out_root) if out_root else X.EXTRAS_DIR / "pass_sweep" / f"{config}_seed{seed}"
    if not (run_dir / "trainable.pt").exists():
        X.log(tag, f"SKIPPED: {run_dir / 'trainable.pt'} does not exist (this seed was not trained)")
        X.atomic_json(out_root / "skipped.json", {"reason": "no trainable.pt", "run_dir": str(run_dir), "time": X.now()})
        return 0
    base = {"experiment": "pass_sweep", "config_id": config, "seed": seed, "source_run": run_dir.as_posix()}
    with common.gpu_lock():
        kw = {"device": device, "model_id": model_id}
        if dtype is not None:
            kw["dtype"] = dtype
        model = X.load_trained(build_extras(config, seed, **kw), run_dir)
        sc_path = out_root / "selfcheck.json"
        if selfcheck and not X.read_json(sc_path):
            sc = {"k2_reproduces_main_run": X.reproduce_check(model, run_dir, tag),
                  "k2_perplexity": X.ppl_check(model, run_dir, tag), "time": X.now()}
            X.atomic_json(sc_path, sc)
        # k2 is the main run: perplexity only
        X.ppl_part(model, out_root / "k2", {**base, "variant": "k2", "spec": XSpec().to_json(),
                                           "semantics": SEMANTICS["k2"], "scores_in": run_dir.as_posix()}, tag)
        for v in pass_sweep_variants(config, all_modes):
            model.set_spec(v["spec"])
            rec = {**base, "variant": v["name"], "spec": v["spec"].to_json(), "semantics": v["semantics"]}
            X.ppl_part(model, out_root / v["name"], rec, tag)
            X.eval_parts(model, out_root / v["name"], rec, suites=suites or X.SUITES, modes=v["modes"], tag=tag)
        X.free_model(model)
    X.log(tag, "done")
    return 0


# =========================================================================== where_to_loop

def span_grid(n_layers: int, lengths=None) -> list[tuple[int, int]]:
    """(start, length) cells: the full triangle, or all starts for the given lengths."""
    lengths = list(range(1, n_layers + 1)) if lengths is None else sorted({int(v) for v in lengths})
    return [(s, length) for length in lengths if 1 <= length <= n_layers for s in range(0, n_layers - length + 1)]


def _cell_key(variant: str, s: int, length: int) -> str:
    return f"{variant}|{s}|{length}"


def where_to_loop(n_windows: int = 32, n_tasks: int = 60, mode1_lengths=(10, 4, 1, 2, 6, 14), ppl_lengths=None,
                  gate: float = 0.25, budget_hours: float = 2.4, max_ppl_factor: float = 8.0,
                  selfcheck: bool = True, out_root=None, device="cuda", dtype=None, model_id=None) -> int:
    """Baseline A with layers s..s+L-1 run twice, for every (start, length).

    Perplexity for every cell (naive and gated), then Mode 1 on mbpp_dev for `mode1_lengths`.
    Cells above `max_ppl_factor` x baseline perplexity skip generation (garbage is the slowest
    case). Stops starting cells after `budget_hours` of GPU time, summed over resumes."""
    import torch

    from lab.eval import evaluate
    from lab.eval.suites import load_suite
    tag = "where_to_loop"
    out_root = Path(out_root) if out_root else X.EXTRAS_DIR / "where_to_loop"
    state_path = out_root / "cells.json"
    state = X.read_json(state_path) or {"cells": {}, "gpu_seconds": 0.0}
    with common.gpu_lock():
        kw = {"device": device, "model_id": model_id}
        if dtype is not None:
            kw["dtype"] = dtype
        model = build_extras("A", 0, **kw)
        n_layers = len(model.hf.model.layers)
        split = common.BLOCK_SPLIT[n_layers]["middle"]
        mid = (split[0], split[1] - split[0] + 1)
        seqs, wid = X.clean_windows(n_windows)
        tasks = load_suite("mbpp_dev")[:n_tasks]
        meta = {
            "experiment": "where_to_loop", "config_id": "A", "seed": 0, "model_id": model.model_id,
            "n_layers": n_layers, "middle_block": list(mid), "gate": gate, "n_windows": int(seqs.shape[0]),
            "windows_id": wid, "task_suite": "mbpp_dev", "n_tasks": len(tasks),
            "task_ids": [t["task_id"] for t in tasks], "prompts_hash": X.prompts_hash(),
            "variants": {"naive": "layers s..s+L-1 run twice, the rest of the model receives h2",
                         "gated": f"the rest of the model receives h1 + {gate}*(h2 - h1)"},
            "max_ppl_factor": max_ppl_factor, "budget_hours": budget_hours,
            "mode1_lengths": list(mode1_lengths), "ppl_lengths": "all" if ppl_lengths is None else list(ppl_lengths),
        }
        old = state.get("meta")
        if old and any(old.get(k) != meta[k] for k in ("windows_id", "task_ids", "gate", "prompts_hash", "model_id")):
            raise SystemExit(f"[{tag}] {state_path} was made with other windows / tasks / gate / prompts; "
                             "move it away before running with new settings")
        state["meta"] = meta
        t_start, prior = time.time(), float(state.get("gpu_seconds", 0.0))

        def used() -> float:
            return prior + time.time() - t_start

        def save():
            state["gpu_seconds"] = round(used(), 1)
            X.atomic_json(state_path, state)

        def set_cell(variant, s, length):
            model.set_spec(XSpec() if variant == "baseline" else
                           XSpec(loop_span=(s, length), span_gate=None if variant == "naive" else gate))

        def ppl_cell(variant, s, length):
            key = _cell_key(variant, s, length)
            cell = state["cells"].setdefault(key, {"variant": variant, "start": s, "length": length})
            if "ppl" not in cell:
                set_cell(variant, s, length)
                losses = X.window_losses(model, seqs)
                p = X.ppl_from_losses(losses)
                cell["ppl"] = p if (p is not None and math.isfinite(p)) else None
                cell["mean_loss"] = (sum(losses) / len(losses)) if p is not None else None
                cell["ppl_finite"] = p is not None and math.isfinite(p)
                cell["layer_passes"] = int(model.layer_passes_per_token)
            return cell

        def mode1_cell(variant, s, length, ppl_cap):
            key = _cell_key(variant, s, length)
            cell = ppl_cell(variant, s, length)
            if cell.get("mode1_status") in ("done", "skipped_ppl"):
                return cell
            if variant != "baseline" and (cell["ppl"] is None or cell["ppl"] > ppl_cap):
                cell["mode1_status"] = "skipped_ppl"
                return cell
            set_cell(variant, s, length)
            t0 = time.time()
            res = evaluate(model, "single", tasks)
            res.update({"extras": {"experiment": "where_to_loop", "variant": variant, "start": s, "length": length,
                                   "gate": None if variant != "gated" else gate}, "model_id": model.model_id})
            X.atomic_json(out_root / "mode1" / (key.replace("|", "_") + ".json"), res)
            cell.update({"mode1": res["score"], "mode1_n": res["n_tasks"], "mode1_status": "done",
                         "mode1_seconds": round(time.time() - t0, 1)})
            return cell

        # ---- self-check: unlooped == A, middle-block cell == A_naive_loop
        base_cell = ppl_cell("baseline", 0, 0)
        if selfcheck and "selfcheck" not in state:
            sc = {"A": X.ppl_check(model, common.run_dir("A", 0), tag)}
            naive_dir = common.run_dir("A_naive_loop", 0)
            if (naive_dir / "metrics.json").exists():
                model.set_spec(XSpec(loop_span=mid))
                sc["A_naive_loop"] = X.ppl_check(model, naive_dir, tag)
            if sc["A"] is None:
                raise SystemExit(f"[{tag}] SELF-CHECK impossible: results/runs/A_seed0/metrics.json missing")
            state["selfcheck"] = sc
        if not base_cell.get("ppl"):
            raise SystemExit(f"[{tag}] SELF-CHECK FAILED: baseline perplexity is not finite")
        ppl_cap = max_ppl_factor * base_cell["ppl"]
        mode1_cell("baseline", 0, 0, ppl_cap)
        save()
        X.log(tag, f"baseline: clean ppl {base_cell['ppl']:.4f} on {seqs.shape[0]} windows, Mode 1 "
                   f"{base_cell.get('mode1')} on {len(tasks)} mbpp_dev tasks; Mode 1 skipped above ppl {ppl_cap:.1f}")

        budget_s = budget_hours * 3600.0
        cut = {"ppl": 0, "mode1": 0}
        last_save = time.time()
        for variant in ("naive", "gated"):
            for s, length in span_grid(n_layers, ppl_lengths):
                if "ppl" in state["cells"].get(_cell_key(variant, s, length), {}):
                    continue
                if used() > budget_s:
                    cut["ppl"] += 1
                    continue
                ppl_cell(variant, s, length)
                if time.time() - last_save > 60:
                    save()
                    last_save = time.time()
                    X.log(tag, f"perplexity {variant}: at start {s} length {length}, {used() / 60:.1f} min used")
            save()
        for length in mode1_lengths:
            for variant in ("naive", "gated"):
                for s, ln in span_grid(n_layers, [length]):
                    if state["cells"].get(_cell_key(variant, s, ln), {}).get("mode1_status"):
                        continue
                    if used() > budget_s:
                        cut["mode1"] += 1
                        continue
                    c = mode1_cell(variant, s, ln, ppl_cap)
                    save()
                    X.log(tag, f"Mode 1 {variant} start {s} length {ln}: ppl {c['ppl']}, "
                               f"{c.get('mode1', c['mode1_status'])} ({used() / 60:.1f} min used)")
        state["cut"] = {"cells_without_perplexity": cut["ppl"], "mode1_cells_not_run_for_budget": cut["mode1"],
                        "mode1_only_for_lengths": list(mode1_lengths),
                        "budget_hours": budget_hours, "finished": cut["ppl"] == 0 and cut["mode1"] == 0}
        save()
        X.free_model(model)
    X.log(tag, f"done: {len(state['cells'])} cells, {used() / 3600:.2f} GPU-h, cut {state['cut']}")
    return 0


# =========================================================================== quant_all

def quant_all(bits: int, configs=("B", "C", "D", "E"), seed: int = 0, python: str | None = None, runner=None) -> int:
    """8/4-bit eval of every trained model via run_eval into results/quant/, filling only what is
    missing. A's quant backend is forced for all so the models are comparable."""
    tag = f"quant_all {bits}bit"
    runner = runner or (lambda cmd: subprocess.run(cmd, cwd=str(common.ROOT)).returncode)
    a_met = X.read_json(common.QUANT_DIR / f"A_seed0_{bits}bit" / "metrics.json") or {}
    backend = a_met.get("quant_backend")
    record = {"experiment": "quant_all", "bits": bits, "seed": seed, "backend_forced": backend,
              "prompts_hash": X.prompts_hash(), "jobs": {}, "time": X.now(),
              "note": "outputs are in results/quant/<config>_seed<k>_<bits>bit (standard layout)"}
    failed = False
    with common.gpu_lock():
        for cfg in configs:
            if not (common.run_dir(cfg, seed) / "trainable.pt").exists():
                record["jobs"][cfg] = {"status": "skipped", "reason": "no trainable.pt"}
                X.log(tag, f"{cfg}: SKIPPED, no trainable.pt")
                continue
            cmd = [python or common.PYTHON, "-m", "lab.eval.run_eval", "--config", cfg, "--seed", str(seed),
                   "--quant-bits", str(bits), "--suites", ",".join(X.SUITES), "--modes", ",".join(X.MODES),
                   "--metrics"]
            if backend:
                cmd += ["--quant-backend", backend]
            X.log(tag, f"{cfg}: " + " ".join(cmd[1:]))
            rc = runner(cmd)
            met = X.read_json(common.QUANT_DIR / f"{cfg}_seed{seed}_{bits}bit" / "metrics.json") or {}
            if backend is None and met.get("quant_backend"):
                backend = met["quant_backend"]        # no A result yet: first model fixes it
                record["backend_forced"] = backend
            record["jobs"][cfg] = {"status": "done" if rc == 0 else "failed", "returncode": rc,
                                   "quant_backend": met.get("quant_backend")}
            failed = failed or rc != 0
    record["backends_consistent"] = len({j.get("quant_backend") for j in record["jobs"].values()
                                         if j.get("quant_backend")} | ({backend} if backend else set())) <= 1
    X.atomic_json(X.EXTRAS_DIR / "quant_all" / f"job_{bits}bit.json", record)
    return 1 if failed else 0


# =========================================================================== early_exit

EXIT_FRACTIONS = (0.10, 0.25, 0.50, 0.75, 0.90)
EXIT_MODE2_FRACTIONS = (0.25, 0.50, 0.75)


def quantile_thresholds(absg, fractions) -> list[float]:
    """Threshold t_f with  P(|g| < t_f) ~ f  on the calibration tokens."""
    import torch
    q = torch.quantile(absg.double(), torch.tensor(list(fractions), dtype=torch.float64))
    return [float(v) for v in q]


def early_exit(config: str, seed: int, fractions=EXIT_FRACTIONS, mode2_fractions=EXIT_MODE2_FRACTIONS,
               gate_zero_fractions=(0.50,), n_cal_tasks: int | None = None, selfcheck: bool = True,
               run_dir=None, out_root=None, suites=None, device="cuda", dtype=None, model_id=None) -> int:
    """Gate value as an exit rule. Thresholds are |g| quantiles over mbpp_dev Mode 1 generation;
    each threshold reports score, skip fraction and average layer passes per token."""
    import torch

    from lab.eval.generate import generate_completions
    from lab.eval.suites import load_suite
    tag = f"early_exit {config} seed {seed}"
    run_dir = Path(run_dir) if run_dir else common.run_dir(config, seed)
    out_root = Path(out_root) if out_root else X.EXTRAS_DIR / "early_exit" / f"{config}_seed{seed}"
    if not (run_dir / "trainable.pt").exists():
        X.log(tag, f"SKIPPED: {run_dir / 'trainable.pt'} does not exist")
        X.atomic_json(out_root / "skipped.json", {"reason": "no trainable.pt", "run_dir": str(run_dir), "time": X.now()})
        return 0
    base = {"experiment": "early_exit", "config_id": config, "seed": seed, "source_run": run_dir.as_posix()}
    with common.gpu_lock():
        kw = {"device": device, "model_id": model_id}
        if dtype is not None:
            kw["dtype"] = dtype
        model = X.load_trained(build_extras(config, seed, **kw), run_dir)
        n_layers, n_mid = len(model.hf.model.layers), len(model.middle_idx)

        sc_path = out_root / "selfcheck.json"
        if selfcheck and not X.read_json(sc_path):
            model.set_spec(XSpec(exit_threshold=-math.inf))
            sc = {"threshold_minus_inf_reproduces_main_run": X.reproduce_check(model, run_dir, tag)}
            tasks = X.first_batches("humaneval", model.tokenizer, 1)
            prompts = [t["prompt"] for t in tasks]
            model.set_spec(XSpec(exit_threshold=math.inf))
            all_skipped = generate_completions(model, prompts)
            model.set_spec(XSpec(n_passes=1))
            one_pass = generate_completions(model, prompts)
            same = sum(a == b for a, b in zip(all_skipped, one_pass))
            X.log(tag, f"self-check threshold +inf == 1 pass: {same}/{len(prompts)} completions identical")
            if same != len(prompts):
                raise SystemExit(f"[{tag}] SELF-CHECK FAILED: skipping every token differs from the 1-pass model")
            sc["threshold_plus_inf_equals_one_pass"] = {"n": len(prompts), "identical": same}
            sc["time"] = X.now()
            X.atomic_json(sc_path, sc)

        cal_path = out_root / "calibration.json"
        cal = X.read_json(cal_path)
        if not cal:
            model.set_spec(XSpec())
            model.track_gate = model.collect_g = True
            model.reset_exit_counts()
            dev = load_suite("mbpp_dev")[:n_cal_tasks]
            generate_completions(model, [t["prompt"] for t in dev])
            absg = torch.cat(model.g_values)
            model.collect_g = False
            model.reset_exit_counts()
            fr = sorted(set(fractions) | set(mode2_fractions) | set(gate_zero_fractions))
            cal = {**base, "calibration_suite": "mbpp_dev", "n_tasks": len(dev), "n_tokens": int(absg.numel()),
                   "rule": "skip pass two where |g| < threshold", "fractions": fr,
                   "thresholds": quantile_thresholds(absg, fr),
                   "abs_g_percentiles": {str(p): v for p, v in zip(
                       range(0, 101, 5), quantile_thresholds(absg, [p / 100 for p in range(0, 101, 5)]))},
                   "abs_g_mean": float(absg.mean()), "alpha": float(model.gate.alpha),
                   "prompts_hash": X.prompts_hash(), "time": X.now()}
            X.atomic_json(cal_path, cal)
            X.log(tag, f"calibration on {len(dev)} mbpp_dev tasks, {absg.numel()} tokens: "
                       f"thresholds {dict(zip(fr, [round(t, 5) for t in cal['thresholds']]))}")
        thr_of = dict(zip(cal["fractions"], cal["thresholds"]))
        model.track_gate = True

        def annotate(res):
            c = dict(model.exit_counts)
            res["exit"] = {"threshold": model.x.exit_threshold, "exit_mode": model.x.exit_mode,
                           "tokens": c["tokens"], "skipped": c["skipped"],
                           "skip_fraction": (c["skipped"] / c["tokens"]) if c["tokens"] else None,
                           "avg_layer_passes": model.effective_layer_passes()
                           if model.x.exit_mode == "kv_passone" else float(n_layers + n_mid),
                           "one_pass_layer_passes": n_layers, "two_pass_layer_passes": n_layers + n_mid}

        seen_thr = set()
        plan = [(f, "kv_passone") for f in sorted(set(fractions) | set(mode2_fractions))] \
            + [(f, "gate_zero") for f in gate_zero_fractions]
        for f, mode in plan:
            thr = thr_of[f]
            name = f"q{round(100 * f):02d}" + ("" if mode == "kv_passone" else "_gate_zero")
            if (thr, mode) in seen_thr:
                X.log(tag, f"{name}: same threshold as an earlier fraction (degenerate gate distribution); skipped")
                X.atomic_json(out_root / name / "duplicate.json", {"threshold": thr, "fraction": f})
                continue
            seen_thr.add((thr, mode))
            model.set_spec(XSpec(exit_threshold=thr, exit_mode=mode))
            rec = {**base, "variant": name, "target_skip_fraction": f, "threshold": thr, "exit_mode": mode,
                   "spec": model.x.to_json(),
                   "semantics": ("skipped tokens keep h1 and expose their pass-one key/values to pass-two attention "
                                 "(real compute saving, simulated exactly)") if mode == "kv_passone" else
                                "everything computed, g set to 0 for skipped tokens (no compute saving)"}
            modes = list(X.MODES) if (mode == "kv_passone" and f in mode2_fractions) else ["single"]
            X.eval_parts(model, out_root / name, rec, suites=suites or X.SUITES, modes=modes, tag=tag,
                         annotate=annotate)
        X.free_model(model)
    X.log(tag, "done")
    return 0


# =========================================================================== seed2

SEED2 = 2


def _check_same_settings_as_seed0(config: str, tokens: int, lr_scale: float, tag: str) -> dict | None:
    """Compare training settings against <config>_seed0/config.json."""
    from lab.train.train import DEFAULTS
    ref = X.read_json(common.run_dir(config, 0) / "config.json")
    if not ref:
        X.log(tag, f"self-check: no {config}_seed0/config.json to compare against")
        return None
    want = {"tokens_per_run": int(tokens), "micro_batch": DEFAULTS["micro_batch"], "grad_ckpt": DEFAULTS["grad_ckpt"],
            "seq_len": DEFAULTS["seq_len"], "eff_batch": DEFAULTS["eff_batch"], "lr_lora": DEFAULTS["lr_lora"],
            "lr_new": DEFAULTS["lr_new"], "warmup_steps": DEFAULTS["warmup_steps"], "model_id": common.MODEL_ID,
            "lr_scale": lr_scale, "custom_model_factory": False}
    diff = {k: (ref.get(k), v) for k, v in want.items() if ref.get(k) != v}
    if set(diff) == {"lr_scale"}:
        # diverged first on a later seed, so seed 0 ran at full rates; follow the marker like run_train.py
        X.log(tag, f"self-check NOTE: {config}_seed0 ran at lr_scale {ref.get('lr_scale')}, the marker says "
                   f"{lr_scale}; using the marker")
        want["note"] = f"seed 0 lr_scale {ref.get('lr_scale')} != marker {lr_scale}"
        return want
    if diff:
        raise SystemExit(f"[{tag}] SELF-CHECK FAILED: settings differ from {config}_seed0 (seed 0, now): {diff}")
    X.log(tag, f"self-check: settings equal to {config}_seed0 ({want['tokens_per_run']:,} tokens, lr_scale {lr_scale})")
    return want


def seed2(slot: str, python: str | None = None) -> int:
    """Third seed for the control and the top two of C, D, E, trained like run_train.py.
    A first divergence reruns once at half rates into <config>_lr0.5_seed2."""
    from lab.train.train import EXIT_DIVERGED, train
    tag = f"seed2 {slot}"
    res = X.resolve()
    if slot == "control":
        config = "B"
    else:
        i = {"top1": 0, "top2": 1}[slot]
        if len(res["top_two"]) <= i:
            raise SystemExit(f"[{tag}] only {res['top_two']} of C, D, E have results; no {slot}")
        config = res["top_two"][i]
    tokens = int(X.plan_lock()["tokens_per_run"])
    rec_path = X.EXTRAS_DIR / "seed2" / f"{slot}.json"
    rec = X.read_json(rec_path) or {"experiment": "seed2", "slot": slot, "config_id": config, "seed": SEED2,
                                    "resolved": {k: res[k] for k in ("ranking", "top_two", "winner", "resolved_at")},
                                    "tokens_per_run": tokens, "lr_scale": X.main_lr_scale(config),
                                    "run_dir": common.run_dir(config, SEED2).as_posix()}
    if rec["config_id"] != config:
        raise SystemExit(f"[{tag}] {rec_path} was made for config {rec['config_id']}, now resolved {config}")
    out = Path(rec["run_dir"]) if Path(rec["run_dir"]).is_absolute() else common.ROOT / rec["run_dir"]
    rec["settings_check"] = _check_same_settings_as_seed0(config, tokens, X.main_lr_scale(config), tag)
    X.atomic_json(rec_path, rec)
    with common.gpu_lock():
        done = train(config, SEED2, tokens, out, lr_scale=rec["lr_scale"])
        if done.get("diverged"):
            if rec["lr_scale"] != 1.0:
                X.log(tag, "diverged at halved learning rates; giving up on this run")
                return EXIT_DIVERGED
            keep = X.EXTRAS_DIR / "seed2" / "diverged" / f"{config}_seed{SEED2}_lr1.0"
            keep.parent.mkdir(parents=True, exist_ok=True)
            if keep.exists():
                shutil.rmtree(keep)
            shutil.move(str(out), str(keep))
            out = common.RUNS_DIR / f"{config}_lr0.5_seed{SEED2}"
            rec.update({"lr_scale": 0.5, "run_dir": out.as_posix(), "diverged_at_full_rates": {
                "reason": done.get("divergence_reason"), "steps": done.get("steps"), "kept_at": keep.as_posix()}})
            X.atomic_json(rec_path, rec)
            X.log(tag, f"{config} seed {SEED2} diverged; rerunning once at lr_scale 0.5 into {out}")
            done = train(config, SEED2, tokens, out, lr_scale=0.5)
            if done.get("diverged"):
                return EXIT_DIVERGED
        rec["train_done"] = done
        X.atomic_json(rec_path, rec)
        cmd = [python or common.PYTHON, "-m", "lab.eval.run_eval", "--config", config, "--seed", str(SEED2),
               "--run-dir", str(out), "--suites", ",".join(X.SUITES), "--modes", ",".join(X.MODES), "--metrics"]
        X.log(tag, "evaluating: " + " ".join(cmd[1:]))
        rc = subprocess.run(cmd, cwd=str(common.ROOT)).returncode
    rec["eval_returncode"] = rc
    rec["finished"] = X.now()
    X.atomic_json(rec_path, rec)
    return rc


# =========================================================================== trained extras

def _eval_trained(build, out: Path, record: dict, tag: str, weights: Path | None = None) -> None:
    model = build()
    X.load_trained(model, weights.parent if weights else out, weights.name if weights else "trainable.pt")
    X.standard_eval(model, out, record, tag)
    X.free_model(model)


def size_0p5b(which: str, device="cuda") -> int:
    """Control, winner and untrained baseline on the 0.5B model, with the main runs' training
    settings. Learning rates start at the defaults whatever the 1.5B model needed."""
    from lab.model import build_model
    mid = common.FALLBACK_MODEL
    tokens = int(X.plan_lock()["tokens_per_run"])
    if which == "A":
        config = "A"
    else:
        config = "B" if which == "control" else X.resolve()["winner"]
    tag = f"size_0p5b {config}"
    out = X.EXTRAS_DIR / "size_0p5b" / f"{config}_seed0"
    record = {"experiment": "size_0p5b", "which": which, "config_id": config, "seed": 0, "model_id": mid,
              "tokens_per_run": tokens if config != "A" else 0,
              "resolved": None if which != "winner" else X.resolve()["winner"]}
    with common.gpu_lock():
        if config == "A":
            model = build_extras("A", 0, model_id=mid, device=device)
            if not X.read_json(out / "selfcheck.json"):
                sc = {"wrapper_vs_plain_hf_max_logit_diff": X.identity_check(model, tag),
                      "tokenizer": X.check_tokenizer_matches_corpus(model), "time": X.now()}
                X.atomic_json(out / "selfcheck.json", sc)
            X.standard_eval(model, out, record, tag)
            X.free_model(model)
            return 0

        def factory(c, s):
            m = build_model(c, s, model_id=mid, device=device)
            sc = {"identity_at_init_max_logit_diff": X.identity_check(m, tag),
                  "tokenizer": X.check_tokenizer_matches_corpus(m), "time": X.now()}
            X.atomic_json(out.with_name(out.name + ".selfcheck.json"), sc)
            return m

        done = X.train_extra(config, 0, tokens, out, tag, model_id=mid, model_factory=factory, device=device)
        record["lr_scale"] = done.get("lr_scale")
        _eval_trained(lambda: build_model(config, 0, model_id=mid, device=device), out, record, tag)
    return 0


NEW_ARCH = {
    "gate_only": ("C_gate_only", "loop model C with no LoRA modules: only the damp gate (w, b, alpha) is trained; "
                                 "functionally identical to C with LoRA frozen at its zero init"),
    "dca_qkv": ("D_qkv", "full DCA: separate DCA-lite mixes for the attention's query, key and value inputs; "
                         "residual and MLP path use the plain stream (spec stretch S1)"),
    "two_gate": ("C_two_gate", "loop with one gate per pass: x1 = h0 + (1-d1)*(block(h0)-h0), "
                               "x2 = x1 + g2*(block(x1)-x1) (spec stretch S3)"),
}


def new_arch(experiment: str, device="cuda") -> int:
    config, what = NEW_ARCH[experiment]
    tag = f"{experiment} {config}"
    tokens = int(X.plan_lock()["tokens_per_run"])
    out = X.EXTRAS_DIR / experiment / f"{config}_seed0"
    record = {"experiment": experiment, "config_id": config, "seed": 0, "model_id": common.MODEL_ID,
              "tokens_per_run": tokens, "what": what}
    with common.gpu_lock():
        def factory(c, s):
            m = build_extras(c, s, device=device)
            X.atomic_json(out.with_name(out.name + ".selfcheck.json"),
                          {"identity_at_init_max_logit_diff": X.identity_check(m, tag), "time": X.now(),
                           "trainable": sorted({n.split(".")[0] if ".lora_" not in n else "lora"
                                                for n in m.trainable_state_dict()})})
            return m

        done = X.train_extra(config, 0, tokens, out, tag, model_factory=factory, device=device)
        record["lr_scale"] = done.get("lr_scale")
        _eval_trained(lambda: build_extras(config, 0, device=device), out, record, tag)
    return 0


def double_budget(which: str, device="cuda") -> int:
    """Control / winner trained fresh for 2x tokens, evaluated at the end and halfway.
    The halfway checkpoint is not the 1x run: same data, but higher rates on the longer cosine."""
    from lab.data.loader import num_train_windows
    from lab.model import build_model
    config = "B" if which == "control" else X.resolve()["winner"]
    tag = f"double_budget {config}"
    lock = X.plan_lock()
    tokens = 2 * int(lock["tokens_per_run"])
    need, have = tokens // int(lock["seq_len"]), num_train_windows(int(lock["seq_len"]))
    if need > have:
        raise SystemExit(f"[{tag}] SELF-CHECK FAILED: needs {need} sequences, corpus has {have}; data would repeat")
    lr0 = X.main_lr_scale(config)
    _check_same_settings_as_seed0(config, int(lock["tokens_per_run"]), lr0, tag)
    out = X.EXTRAS_DIR / "double_budget" / f"{config}_seed0"
    record = {"experiment": "double_budget", "which": which, "config_id": config, "seed": 0,
              "model_id": common.MODEL_ID, "tokens_per_run": tokens, "budget_factor": 2,
              "resolved": None if which != "winner" else X.resolve()["winner"]}
    with common.gpu_lock():
        done = X.train_extra(config, 0, tokens, out, tag, start_lr_scale=lr0, halfway=True, device=device)
        record["lr_scale"] = done.get("lr_scale")
        build = lambda: build_model(config, 0, device=device)  # noqa: E731
        _eval_trained(build, out, {**record, "checkpoint": "final"}, tag)
        half = out / "half" / "trainable.pt"
        _eval_trained(build, out / "half", {**record, "checkpoint": "half", "tokens_seen": tokens // 2,
                                             "note": "halfway through the 2x schedule; not the 1x run"}, tag, half)
    return 0


# =========================================================================== CLI

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="job", required=True)

    def common_args(p):
        p.add_argument("--device", default="cuda")
        p.add_argument("--dtype", default="bf16", choices=["bf16", "float32"])
        p.add_argument("--model-id", default=None)
        p.add_argument("--no-selfcheck", action="store_true", help="development only")

    p = sub.add_parser("pass_sweep")
    p.add_argument("--config", required=True, choices=["C", "E"])
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--all-modes", action="store_true", help="Mode 2 also for the secondary variants")
    common_args(p)
    p = sub.add_parser("where_to_loop")
    p.add_argument("--n-windows", type=int, default=32)
    p.add_argument("--n-tasks", type=int, default=60)
    p.add_argument("--mode1-lengths", default="10,4,1,2,6,14")
    p.add_argument("--ppl-lengths", default="all", help='"all" (full triangle) or e.g. 1,2,4,6,10,14')
    p.add_argument("--gate", type=float, default=0.25)
    p.add_argument("--budget-hours", type=float, default=2.4)
    p.add_argument("--max-ppl-factor", type=float, default=8.0)
    common_args(p)
    p = sub.add_parser("quant_all")
    p.add_argument("--bits", type=int, required=True, choices=[4, 8])
    p.add_argument("--configs", default="B,C,D,E")
    p = sub.add_parser("early_exit")
    p.add_argument("--config", required=True, choices=["C", "E"])
    p.add_argument("--seed", type=int, required=True)
    common_args(p)
    p = sub.add_parser("seed2")
    p.add_argument("--slot", required=True, choices=["control", "top1", "top2"])
    p = sub.add_parser("size_0p5b")
    p.add_argument("--which", required=True, choices=["A", "control", "winner"])
    p = sub.add_parser("new_arch")
    p.add_argument("--experiment", required=True, choices=sorted(NEW_ARCH))
    p = sub.add_parser("double_budget")
    p.add_argument("--which", required=True, choices=["control", "winner"])
    a = ap.parse_args(argv)

    if a.job == "pass_sweep":
        return pass_sweep(a.config, a.seed, all_modes=a.all_modes, selfcheck=not a.no_selfcheck, **_ctx(a))
    if a.job == "where_to_loop":
        return where_to_loop(
            n_windows=a.n_windows, n_tasks=a.n_tasks, mode1_lengths=[int(v) for v in a.mode1_lengths.split(",") if v],
            ppl_lengths=None if a.ppl_lengths == "all" else [int(v) for v in a.ppl_lengths.split(",") if v],
            gate=a.gate, budget_hours=a.budget_hours, max_ppl_factor=a.max_ppl_factor,
            selfcheck=not a.no_selfcheck, **_ctx(a))
    if a.job == "quant_all":
        return quant_all(a.bits, configs=[c for c in a.configs.split(",") if c])
    if a.job == "early_exit":
        return early_exit(a.config, a.seed, selfcheck=not a.no_selfcheck, **_ctx(a))
    if a.job == "seed2":
        return seed2(a.slot)
    if a.job == "size_0p5b":
        return size_0p5b(a.which)
    if a.job == "new_arch":
        return new_arch(a.experiment)
    if a.job == "double_budget":
        return double_budget(a.which)
    return 2


if __name__ == "__main__":
    sys.exit(main())

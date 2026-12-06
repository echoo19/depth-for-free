"""Print (never run) the queue lines for the extra experiments in run order, with GPU-hour estimates.

    python scripts/extras/make_jobs.py                  # everything
    python scripts/extras/make_jobs.py --with-optional  # also the optional seed-1 early-exit jobs
    python scripts/extras/make_jobs.py --json           # machine-readable

Winner-dependent jobs resolve the winner at run time; the current standing only tightens the
estimates. Estimates use measured train/eval times where they exist, else A's eval scaled by layer
passes and LoRA overhead. "~" marks extrapolations.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import lab.common as common  # noqa: E402
from lab.extras import xcommon as X  # noqa: E402

PY = r".venv\Scripts\python.exe"
PLAN_TRAIN_H = {"B": 2.2, "C": 3.4, "D": 2.6, "E": 3.5}
A_MODE1_S, A_MODE2_S, A_SPEED_S = 144.0, 394.0, 150.0      # measured on A (speed incl. warm-up + perplexity)
LORA = 1.22
PASSES = {"A": 28, "B": 28, "C": 38, "D": 28, "E": 38}
DCA = {"D": 1.10, "E": 1.10}                                # routing overhead in decoding (estimate)


def _yaml_jobs() -> dict:
    try:
        import yaml
        data = yaml.safe_load((common.ROOT / "lab" / "queue" / "jobs.yaml").read_text(encoding="utf-8")) or {}
        return {str(j.get("id")): j for j in (data.get("jobs") or []) if isinstance(j, dict)}
    except Exception:  # noqa: BLE001
        return {}


def train_hours(config: str) -> tuple[float, str]:
    d = X.read_json(common.run_dir(config, 0) / "train_done.json")
    if d and d.get("gpu_seconds") and not d.get("diverged"):
        return d["gpu_seconds"] / 3600.0, "measured (train_done.json)"
    log = common.run_dir(config, 0) / "train_log.jsonl"
    try:
        last = json.loads(log.read_text(encoding="utf-8").strip().splitlines()[-1])
        if last["step"] >= 100:
            total = X.plan_lock()["tokens_per_run"]
            return last["gpu_seconds"] / last["tokens"] * total / 3600.0, f"extrapolated from step {last['step']}"
    except (OSError, ValueError, KeyError, IndexError):
        pass
    return PLAN_TRAIN_H[config], "PLAN_LOCK estimate"


def eval_scale(config: str, passes: int | None = None, lora: bool = True) -> float:
    return (passes or PASSES[config]) / 28.0 * (LORA if lora else 1.0) * DCA.get(config, 1.0)


def eval_hours(config: str, jobs: dict) -> float:
    j = jobs.get(f"eval_{config}_seed0")
    if j and j.get("status") == "done" and j.get("gpu_seconds"):
        return j["gpu_seconds"] / 3600.0
    return (A_MODE1_S + A_MODE2_S + A_SPEED_S) * eval_scale(config) / 3600.0 + 0.03


def standing() -> dict:
    cur = X.read_json(X.RESOLVED_PATH)
    if cur and cur.get("ranking"):
        return {"ranking": cur["ranking"], "source": "results/extras/resolved.json"}
    sc = X.pooled_agent_scores()
    if len(sc) == 3:
        return {"ranking": X.rank(sc), "source": "current results (not final until both seeds are evaluated)"}
    return {"ranking": None, "source": "unknown (C, D, E not all evaluated yet)"}


def build_jobs(with_optional: bool = False) -> tuple[list[dict], dict]:
    jobs_yaml = _yaml_jobs()
    st = standing()
    th = {c: train_hours(c) for c in "BCDE"}
    eh = {c: eval_hours(c, jobs_yaml) for c in "BCDE"}

    def over(cands, f):
        """(low, high) of f over the candidate configs."""
        vals = [f(c) for c in cands]
        return min(vals), max(vals)

    rk = st["ranking"]
    win = [rk[0]] if rk else ["C", "D", "E"]
    top2 = rk[:2] if rk else None
    m1 = lambda c, p=None: A_MODE1_S * eval_scale(c, p) / 3600.0      # noqa: E731
    m2 = lambda c, p=None: A_MODE2_S * eval_scale(c, p) / 3600.0      # noqa: E731
    out: list[dict] = []

    def add(jid, script, args, est, note, group, optional=False):
        if optional and not with_optional:
            return
        lo, hi = est if isinstance(est, tuple) else (est, est)
        out.append({"id": jid, "cmd": [f"scripts/extras/{script}.py"] + args, "hours_low": round(lo, 2),
                    "hours_high": round(hi, 2), "note": note, "group": group, "optional": optional})

    # ---- eval only
    for cfg in ("C", "E"):
        for seed in (0, 1):
            sec = 3 if cfg == "C" else 4
            est = (m1(cfg, 28) + m2(cfg, 28)) + (m1(cfg, 48) + m2(cfg, 48)) + (sec - 2) * m1(cfg, 48) + 0.12
            add(f"x_pass_sweep_{cfg}_seed{seed}", "pass_sweep", ["--config", cfg, "--seed", str(seed)], est,
                "1 and 3 passes (anchored: both modes; chained"
                + (", no-routing" if cfg == "E" else "") + ": Mode 1), clean perplexity; self-check: 2 passes = main run",
                "pass_sweep")
    add("x_where_to_loop", "where_to_loop", [], 2.4,
        "hard budget 2.4 h inside the job (records what it cut): perplexity for the full start x length triangle, "
        "naive and gated 0.25 (812 cells x 32 windows, ~0.6 h); Mode 1 on 60 mbpp_dev tasks for lengths "
        "10, 4, 1, 2, 6, 14 in that order", "where_to_loop")
    for bits in (8, 4):
        cands = ["B", "C", "D", "E"]
        full = sum(eh[c] for c in cands)
        lo = full - max(eh[c] for c in (win if rk else cands))
        hi = full - min(eh[c] for c in (win if rk else cands))
        add(f"x_quant_all_{bits}bit", "quant_all", ["--bits", str(bits)], (lo, hi),
            "B, C, D, E seed 0 through the frozen run_eval CLI into results/quant/; files that exist (the Phase 5 "
            "winner job) are skipped, so estimate = three models", "quant_all")
    for cfg in ("C", "E"):
        est = 0.1 + 6 * m1(cfg) + 3 * m2(cfg)
        add(f"x_early_exit_{cfg}_seed0", "early_exit", ["--config", cfg, "--seed", "0"], est,
            "thresholds from mbpp_dev gate quantiles; skip fractions 10/25/50/75/90% Mode 1, 25/50/75% also Mode 2, "
            "plus the no-saving gate-zero variant at 50% (Mode 1)", "early_exit")
        add(f"x_early_exit_{cfg}_seed1", "early_exit", ["--config", cfg, "--seed", "1"], est, "optional: seed 1",
            "early_exit", optional=True)

    # ---- training
    add("x_seed2_control", "seed2", ["--slot", "control"], th["B"][0] + eh["B"],
        f"B seed 2 -> results/runs/B_seed2 (train {th['B'][0]:.1f} h, {th['B'][1]})", "seed2")
    cand2 = [[top2[0]], [top2[1]]] if top2 else [["C", "D", "E"], ["C", "D", "E"]]
    for i, cands in enumerate(cand2):
        add(f"x_seed2_top{i + 1}", "seed2", ["--slot", f"top{i + 1}"], over(cands, lambda c: th[c][0] + eh[c]),
            f"seed 2 of the {'best' if i == 0 else 'second best'} of C, D, E (resolved at run time"
            + (f"; currently {cands[0]}" if top2 else "") + ") -> results/runs/<config>_seed2", "seed2")
    small_train, small_eval = 0.40, 0.70       # 0.5B cost relative to 1.5B (guess)
    add("x_size_0p5b_A", "size_0p5b", ["--which", "A"], small_eval * 0.2,
        "~ untrained 0.5B baseline, standard evaluation; self-check: wrapper = plain HF, same tokenizer", "size_0p5b")
    add("x_size_0p5b_control", "size_0p5b", ["--which", "control"], small_train * th["B"][0] + small_eval * eh["B"],
        "~ B on 0.5B, same token budget", "size_0p5b")
    add("x_size_0p5b_winner", "size_0p5b", ["--which", "winner"],
        over(win, lambda c: small_train * th[c][0] + small_eval * eh[c]), "~ winner on 0.5B (resolved at run time)",
        "size_0p5b")
    # gate only: forward through 38 layer passes, backward through the coda only (no LoRA in the block)
    go = th["B"][0] * (38 + 2 * 9) / (28 + 2 * 19)
    add("x_gate_only", "new_arch", ["--experiment", "gate_only"], go + eh["C"] / LORA,
        "~ C without LoRA, only the gate trains (3 tensors); compare with A and C", "gate_only")
    add("x_double_budget_control", "double_budget", ["--which", "control"], 2 * th["B"][0] + 2 * eh["B"],
        "B for 2 x TOKENS_PER_RUN, evaluated at the end and at the halfway checkpoint", "double_budget")
    add("x_double_budget_winner", "double_budget", ["--which", "winner"],
        over(win, lambda c: 2 * th[c][0] + 2 * eh[c]), "winner for 2 x TOKENS_PER_RUN (resolved at run time)",
        "double_budget")
    add("x_dca_qkv", "new_arch", ["--experiment", "dca_qkv"], th["B"][0] + 3 * (th["D"][0] - th["B"][0]) + 0.1 + eh["D"],
        "~ sixth model: separate q/k/v routing (three mixer sets: B + 3 x (D - B))", "dca_qkv")
    add("x_two_gate", "new_arch", ["--experiment", "two_gate"], th["C"][0] + eh["C"],
        "~ seventh model: one gate per pass (cost of C)", "two_gate")
    add("x_plus_tests", "plus_tests", ["--scan-extras"], 0.0,
        "CPU only, no GPU work, but about 10 minutes per run directory (measured on A: 620 s, mostly 60 s timeouts), "
        "so with every extras directory it can hold the queue for hours; it is last for that reason. Better run "
        "by hand while the GPU trains; resumable", "plus_tests")
    for j in out:
        j["already_in_queue"] = jobs_yaml.get(j["id"], {}).get("status")
    info = {"standing": st, "train_hours": {c: {"hours": round(v[0], 2), "basis": v[1]} for c, v in th.items()},
            "eval_hours": {c: round(v, 2) for c, v in eh.items()}}
    return out, info


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--with-optional", action="store_true")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    jobs, info = build_jobs(a.with_optional)
    if a.json:
        print(json.dumps({"jobs": jobs, **info}, indent=1))
        return 0
    print("# Extra experiments: queue lines, in run order. Nothing is executed by this script.")
    print(f"# Winner / top two of C, D, E for the estimates: {info['standing']['ranking']} "
          f"[{info['standing']['source']}]. The jobs resolve them at run time.")
    print("# Training hours used: " + ", ".join(f"{c} {v['hours']:.2f} h ({v['basis']})"
                                                for c, v in info["train_hours"].items()))
    print("# Evaluation hours used (both modes, both suites, metrics): "
          + ", ".join(f"{c} {v:.2f}" for c, v in info["eval_hours"].items()))
    print("#")
    group, tot_lo, tot_hi, sub = None, 0.0, 0.0, {}
    for j in jobs:
        if j["group"] != group:
            group = j["group"]
            print(f"\n# --- {group}")
        est = (f"{j['hours_low']:.1f} h" if j["hours_low"] == j["hours_high"]
               else f"{j['hours_low']:.1f}-{j['hours_high']:.1f} h")
        print(f"# {j['id']}: {est}. {j['note']}")
        mark = f"   # ALREADY IN QUEUE ({j['already_in_queue']}): do not add again" if j["already_in_queue"] else ""
        print(f"{PY} -m lab.queue add {j['id']} -- " + " ".join(j["cmd"]) + mark)
        tot_lo += j["hours_low"]
        tot_hi += j["hours_high"]
        s = sub.setdefault(group, [0.0, 0.0])
        s[0] += j["hours_low"]
        s[1] += j["hours_high"]
    print("\n# --- GPU-hour estimate per experiment")
    for g, (lo, hi) in sub.items():
        print(f"#   {g:14s} {lo:5.1f} h" + (f" to {hi:.1f} h" if hi - lo > 0.05 else ""))
    eval_only = ("pass_sweep", "where_to_loop", "quant_all", "early_exit")
    e_lo = sum(v[0] for g, v in sub.items() if g in eval_only)
    e_hi = sum(v[1] for g, v in sub.items() if g in eval_only)
    print(f"#   eval-only subtotal {e_lo:.1f} to {e_hi:.1f} h; training subtotal {tot_lo - e_lo:.1f} to {tot_hi - e_hi:.1f} h")
    print(f"#   TOTAL {tot_lo:.1f} to {tot_hi:.1f} GPU-hours")
    print("# plus_tests needs no GPU; by hand:  " + PY + " scripts/extras/plus_tests.py --scan-extras")
    print("# Report (CPU, any time):            " + PY + " -m lab.extras.report")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Print (never run) the queue commands for quantized eval of A and the winner, traces, and metrics.

    python scripts/phase5_jobs.py                       # winner from the current results/
    python scripts/phase5_jobs.py --summary results/summary.json
    python scripts/phase5_jobs.py --winner E            # override

Winner: best of C, D, E by pooled Mode 2 solve rate, from `lab.report.aggregate`; exact ties go
to the earlier letter. Exit code 2 if no winner is known yet.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import lab.common as common  # noqa: E402

from lab.report import aggregate as agg  # noqa: E402

PY = r".venv\Scripts\python.exe"
SUITES = "humaneval,mbpp_test"
MODES = "single,agent"


def queue_line(job_id: str, cmd: list[str]) -> str:
    return f"{PY} -m lab.queue add {job_id} -- " + " ".join(cmd)


def quant_cmd(config: str, seed: int, bits: int) -> tuple[str, list[str]]:
    return (f"quant_{config}_seed{seed}_{bits}bit",
            ["-m", "lab.eval.run_eval", "--config", config, "--seed", str(seed), "--quant-bits", str(bits),
             "--suites", SUITES, "--modes", MODES, "--metrics"])


def trace_cmd(config: str, seed: int) -> tuple[str, list[str]]:
    return f"trace_{config}_seed{seed}", ["-m", "lab.report.traces", "--config", config, "--seed", str(seed)]


def existing_jobs(jobs_path: Path) -> dict[str, str]:
    """{job id: status} from the queue file (read-only)."""
    try:
        import yaml

        data = yaml.safe_load(jobs_path.read_text(encoding="utf-8")) or {}
        return {str(j.get("id")): str(j.get("status")) for j in (data.get("jobs") or []) if isinstance(j, dict)}
    except Exception:  # noqa: BLE001
        return {}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results-dir", default=str(common.RESULTS_DIR))
    ap.add_argument("--summary", default=None, help="use this summary.json instead of re-aggregating")
    ap.add_argument("--winner", default=None, choices=agg.CANDIDATES, help="override the computed winner")
    ap.add_argument("--seed", type=int, default=0, help="seed whose weights are quantized (default 0)")
    ap.add_argument("--jobs", default=str(common.ROOT / "lab" / "queue" / "jobs.yaml"))
    a = ap.parse_args(argv)
    results = Path(a.results_dir)

    if a.summary:
        S = json.loads(Path(a.summary).read_text(encoding="utf-8"))
        src = f"{a.summary} (generated {S.get('generated_at')})"
    else:
        S = agg.build_summary(results, n_boot=200)        # bootstrap not needed here
        src = f"aggregated now from {results}"
    W, models = S["winner"], S["models"]

    print(f"# Phase 5 jobs. Source: {src}")
    print("#")
    print("# Winner = best of C, D, E by pooled Mode 2 solve rate (HumanEval + MBPP test, 421 tasks),")
    print("# mean over the seeds each model has.")
    print(f"# Tie-break: {W.get('tie_break', agg.TIE_BREAK)}.")
    print("#")
    print("#   model   pooled Mode 2 mean   per seed                      tasks   lr_scale per seed")
    for c in agg.CANDIDATES:
        e = models[c]["scores"]["pooled"]["agent"]
        per = e.get("per_seed", {})
        mean = (sum(per.values()) / len(per)) if per else None
        n = e.get("n_tasks")
        per_txt = ", ".join(f"seed {k}: {100 * v:.2f}%" + (f" ({round(v * n)}/{n})" if n else "")
                            for k, v in sorted(per.items())) or "no complete Mode 2 evaluation"
        lr = models[c].get("lr_scale_by_seed") or {}
        print(f"#   {c}       {('%6.2f%%' % (100 * mean)) if mean is not None else '     - '}"
              f"              {per_txt:28s}  {n or '-':>5}   {lr or '-'}")
    b = models["B"]["scores"]["pooled"]["agent"].get("per_seed", {})
    a_ = models["A"]["scores"]["pooled"]["agent"].get("per_seed", {})
    print("#   (for reference: B " + (", ".join(f"seed {k}: {100 * v:.2f}%" for k, v in sorted(b.items())) or "-")
          + "; A " + (", ".join(f"{100 * v:.2f}%" for _k, v in sorted(a_.items())) or "-") + ")")
    print("#")

    winner = a.winner or W.get("config")
    notes = []
    if a.winner and a.winner != W.get("config"):
        notes.append(f"OVERRIDE: --winner {a.winner}; the computed winner is {W.get('config')}")
    if W.get("tied"):
        notes.append(f"exact tie between {', '.join(W['tied'])}; the tie-break chose {W['config']}")
    if W.get("provisional"):
        notes.append("PROVISIONAL: not every seed of C, D, E has a complete Mode 2 evaluation; the winner can still change")
    if not W.get("balanced_seeds", True):
        notes.append(f"C, D, E are averaged over different seed sets: {W.get('seeds')}")
    for c in agg.CANDIDATES:
        if models[c].get("mixed_lr"):
            notes.append(f"{c}: seeds trained at different lr_scale {models[c]['lr_scale_by_seed']}; its mean mixes them")
    if W.get("basis") and "pooled Mode 2" not in W["basis"] and W.get("config"):
        notes.append(f"basis is NOT the pooled score: {W['basis']}")
    if winner:
        print(f"# WINNER: {winner}" + (f"  ({100 * W['scores'][winner]:.2f}%)" if winner in W.get("scores", {}) else ""))
    else:
        print("# WINNER: not known yet (no Mode 2 results for C, D or E). Quantization commands for the winner")
        print("# are omitted; re-run this script when at least one of C, D, E has both suites in Mode 2.")
    for n in notes:
        print(f"#   note: {n}")
    if winner and not (common.run_dir(winner, a.seed) / "trainable.pt").exists() \
            and results.resolve() == common.RESULTS_DIR.resolve():
        print(f"#   note: {common.run_dir(winner, a.seed) / 'trainable.pt'} does not exist yet; the job would fail")
    print("#")

    have = existing_jobs(Path(a.jobs))
    jobs: list[tuple[str, list[str], str]] = []
    for bits in (8, 4):
        for cfg in ["A"] + ([winner] if winner else []):
            jid, cmd = quant_cmd(cfg, a.seed if cfg != "A" else 0, bits)
            jobs.append((jid, cmd, "quant"))
    for cfg in agg.CANDIDATES:
        jid, cmd = trace_cmd(cfg, 0)
        jobs.append((jid, cmd, "trace"))
    jobs.append(("phase5_metrics", ["scripts/phase5_metrics.py"], "metrics"))

    def show(kind: str, title: str) -> None:
        print(f"# {title}")
        for jid, cmd, k in jobs:
            if k == kind:
                mark = f"   # ALREADY IN QUEUE ({have[jid]}): do not add again" if jid in have else ""
                print(queue_line(jid, cmd) + mark)
        print()

    show("quant", "Quantized evaluation: A and the winner (seed 0), 8 and 4 bit, both modes, both suites, with metrics.\n"
                  "# Backend: bitsandbytes if it passes its self-tests, else round-to-nearest for the whole model; the\n"
                  "# backend used is written to results/quant/<run>/metrics.json (quant_backend). All four jobs must\n"
                  "# report the SAME backend; if one fell back, re-run the others with `--quant-backend rtn` appended\n"
                  "# (after moving their output directory away), or RESULTS.md will carry a warning.")
    show("trace", "Trace export for C, D, E seed 0 -> results/traces/<config>_seed0.json and .compact.json")
    show("metrics", "Overlap-free perplexity and interleaved speed for every model with weights on disk (run it LAST,\n"
                    "# after all training is finished; it is resumable and picks up models added later).")
    print("# Then start the queue if it is not running, and rebuild the report when the jobs are done:")
    print(f"{PY} -m lab.queue start")
    print(f"{PY} -m lab.report.plots")
    print(f"{PY} -m lab.report.aggregate")
    return 0 if winner else 2


if __name__ == "__main__":
    sys.exit(main())

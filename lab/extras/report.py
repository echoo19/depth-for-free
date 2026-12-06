"""Report for the extra experiments: results/extras/ -> EXTRAS.md, summary.json, plots/.

    python -m lab.extras.report                       # results/extras -> results/extras/EXTRAS.md
    python -m lab.extras.report --results-dir DIR     # DIR/extras, DIR/runs, DIR/quant

CPU only; renders whatever exists. Exploratory: test-suite scores, no multiple-comparison
correction; intervals are 95% paired bootstrap over tasks (one seed).
"""
from __future__ import annotations

import lab.common as common  # first

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from lab.report import plots as MP  # noqa: E402
from lab.report.stats import paired_bootstrap  # noqa: E402

SUITES, MODES = ["humaneval", "mbpp_test"], ["single", "agent"]
GAP = "–"
N_BOOT = 10_000
XCOLOR = {**MP.MODEL_COLOR, "C_gate_only": "#b5532a", "C_two_gate": "#c2185b", "D_qkv": "#00796b"}
XLABEL = {"A": "A Baseline", "B": "B Control", "C": "C Loop", "D": "D DCA", "E": "E Loop + DCA",
          "C_gate_only": "C gate only (no LoRA)", "C_two_gate": "C two gates", "D_qkv": "D q/k/v routing"}
PLOTS = [("x1_pass_count", "Solve rate against the number of middle-block passes at inference"),
         ("x2_where_to_loop", "Where to loop: perplexity and Mode 1 by block start and length (baseline A)"),
         ("x3_quant_all", "Quantization drop for all five models"),
         ("x4_plus_tests", "Base tests against EvalPlus tests"),
         ("x5_early_exit", "Early exit: solve rate against average layer passes per token"),
         ("x6_seed2", "Pooled Mode 2 solve rate per seed, with the third seed"),
         ("x7_size", "Model size: 1.5B against 0.5B"),
         ("x8_extra_models", "Extra trained models next to the main five (seed 0)")]


def _read(path: Path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def pct(v, digits=1) -> str:
    return GAP if v is None else f"{100 * v:.{digits}f}%"


def num(v, digits=3) -> str:
    if v is None:
        return GAP
    if isinstance(v, float) and (math.isinf(v) or math.isnan(v)):
        return "inf"
    return f"{v:.{digits}f}"


def table(header: list[str], rows: list[list[str]]) -> str:
    if not rows:
        return "_no results yet_\n"
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out) + "\n"


# --------------------------------------------------------------------------- loading

def load_dir(d: Path) -> dict | None:
    """One evaluation directory (main-run format): scores, pooled scores, per-task passes, metrics."""
    d = Path(d)
    out = {"dir": d.as_posix(), "scores": {}, "passed": {}, "hashes": set(), "extras": None, "exit": {}}
    found = False
    for s in SUITES:
        for m in MODES:
            e = _read(d / f"eval_{s}_{m}.json")
            if not e or "per_task" not in e:
                continue
            found = True
            out["scores"][(s, m)] = e["score"]
            out["passed"][(s, m)] = {f"{s}:{t}": bool(r["passed"]) for t, r in e["per_task"].items()}
            out["hashes"].add(e.get("prompts_hash"))
            out["extras"] = e.get("extras") or out["extras"]
            if e.get("exit"):
                out["exit"][(s, m)] = e["exit"]
    for name in ("metrics", "metrics_clean", "metrics_v2"):
        met = _read(d / f"{name}.json")
        if met:
            found = True
            out[name] = met
            out["extras"] = met.get("extras") or out["extras"]
    if not found:
        return None
    out["pooled"], out["pooled_passed"] = {}, {}
    for m in MODES:
        if all((s, m) in out["passed"] for s in SUITES):
            pp = {}
            for s in SUITES:
                pp.update(out["passed"][(s, m)])
            out["pooled_passed"][m] = pp
            out["pooled"][m] = sum(pp.values()) / len(pp)
    out["ppl_clean"] = (out.get("metrics_clean") or {}).get("perplexity_clean") or \
        (out.get("metrics_v2") or {}).get("perplexity_clean")
    out["ppl_64"] = (out.get("metrics") or {}).get("perplexity") or (out.get("metrics_clean") or {}).get("perplexity_64")
    out["tokens_per_sec"] = (out.get("metrics") or {}).get("tokens_per_sec")
    out["added_params"] = (out.get("metrics") or {}).get("added_params")
    out["hashes"] = sorted(h for h in out["hashes"] if h)
    return out


def diff_ci(a: dict | None, b: dict | None, mode: str = "agent") -> str:
    """a minus b, pooled, in percentage points with a 95% paired-bootstrap interval over tasks."""
    if not a or not b or mode not in a["pooled_passed"] or mode not in b["pooled_passed"]:
        return GAP
    r = paired_bootstrap(a["pooled_passed"][mode], b["pooled_passed"][mode], n=N_BOOT, seed=0)
    return f"{100 * r['diff']:+.1f} [{100 * r['lo']:+.1f}, {100 * r['hi']:+.1f}]"


def score_cells(r: dict | None) -> list[str]:
    if not r:
        return [GAP] * 6
    return [pct(r["scores"].get((s, m))) for m in MODES for s in SUITES] + [pct(r["pooled"].get("single")),
                                                                           pct(r["pooled"].get("agent"))]


SCORE_HEAD = ["M1 HumanEval", "M1 MBPP", "M2 HumanEval", "M2 MBPP", "M1 pooled", "M2 pooled"]


class Ctx:
    def __init__(self, results_dir: Path):
        self.results = Path(results_dir)
        self.extras = self.results / "extras"
        self.runs = self.results / "runs"
        self.quant = self.results / "quant"
        self._cache: dict[str, dict | None] = {}
        self.resolved = _read(self.extras / "resolved.json") or {}

    def main(self, config: str, seed: int = 0) -> dict | None:
        key = f"{config}_seed{seed}"
        if key not in self._cache:
            self._cache[key] = load_dir(self.runs / key)
        return self._cache[key]

    def seeds(self, config: str) -> list[int]:
        return [s for s in range(0, 6) if self.main(config, s) and self.main(config, s)["pooled"]]


# --------------------------------------------------------------------------- sections

def sec_pass_sweep(c: Ctx) -> tuple[str, dict]:
    root = c.extras / "pass_sweep"
    rows, data = [], {}
    for d in sorted(root.glob("*_seed*")) if root.is_dir() else []:
        cfg, seed = d.name.rsplit("_seed", 1)
        seed = int(seed)
        if (d / "skipped.json").exists():
            continue
        sc = _read(d / "selfcheck.json") or {}
        variants = {}
        for v in sorted(p.name for p in d.iterdir() if p.is_dir()):
            r = load_dir(d / v)
            if not r:
                continue
            if v == "k2":
                mainr = c.main(cfg, seed)
                if mainr:
                    r = {**mainr, "ppl_clean": r["ppl_clean"], "extras": r["extras"]}
            variants[v] = r
        data[d.name] = {"config": cfg, "seed": seed, "variants": variants, "selfcheck": sc}
        for v in sorted(variants, key=lambda n: (n[1], n)):
            r = variants[v]
            passes = {"k1": 1, "k2": 2}.get(v, 3)
            rows.append([d.name, v + (" (main run)" if v == "k2" else ""), passes, num(r["ppl_clean"], 4)]
                        + score_cells(r) + [diff_ci(r, variants.get("k2")) if v != "k2" else "0"])
    md = ("Trained loop models run with 1, 2 or 3 passes of the middle block at inference. 2 passes is the "
          "trained model (scores from the main run). `anchored`: coda gets `h1 + g*(h3 - h1)`; `chained`: the "
          "2-pass step applied twice (`x3 = x2 + g'*(block(x2) - x2)`). For E, `shift` reuses the pass-two "
          "routing parameters for pass three with the history shifted by one pass, `plain` runs pass three "
          "without routing. Secondary variants have Mode 1 only.\n\n"
          + table(["run", "variant", "passes", "clean ppl"] + SCORE_HEAD + ["M2 pooled vs 2 passes (pp, 95%)"], rows))
    checks = [f"{k}: 2-pass self-check {v['selfcheck'].get('k2_reproduces_main_run', {}).get('identical', '?')}/"
              f"{v['selfcheck'].get('k2_reproduces_main_run', {}).get('n', '?')} completions identical to the main run"
              for k, v in data.items() if v["selfcheck"]]
    if checks:
        md += "\nSelf-checks: " + "; ".join(checks) + ".\n"
    return md, data


def plot_pass_sweep(data: dict, out_dir: Path):
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.9), sharey=True)
    any_data = False
    for ax, mode in zip(axes, MODES):
        for name, d in sorted(data.items()):
            cfg, col = d["config"], XCOLOR.get(d["config"], "#888")
            main3 = "k3_anchored" if cfg == "C" else "k3_anchored_shift"
            pts = [(k, d["variants"].get(v, {}).get("pooled", {}).get(mode)) for k, v in ((1, "k1"), (2, "k2"), (3, main3))]
            pts = [(k, 100 * v) for k, v in pts if v is not None]
            if pts:
                any_data = True
                ax.plot([p[0] for p in pts], [p[1] for p in pts], color=col, marker=MP.MODEL_MARKER.get(cfg, "o"),
                        linewidth=1.6, markersize=6, linestyle="-" if d["seed"] == 0 else "--", zorder=3)
                ax.annotate(f"{cfg} s{d['seed']}", pts[-1], textcoords="offset points", xytext=(6, 0), fontsize=7.5,
                            color=col, va="center")
            for v, mk in (("k3_chained", "x"), ("k3_chained_shift", "x"), ("k3_anchored_plain", "+")):
                val = d["variants"].get(v, {}).get("pooled", {}).get(mode)
                if val is not None:
                    ax.plot([3.12], [100 * val], color=col, marker=mk, markersize=7, linestyle="none", zorder=4)
        ax.set_xticks([1, 2, 3])
        ax.set_xticklabels(["1 pass", "2 passes\n(trained)", "3 passes"])
        ax.set_xlim(0.7, 3.6)
        ax.set_title("Mode 1 single shot" if mode == "single" else "Mode 2 agent loop", fontsize=9)
        if not any_data:
            MP._no_data(ax)
    axes[0].set_ylabel("Pooled solve rate (%)")
    fig.legend(handles=[Line2D([], [], color="#444", linestyle="-", label="seed 0"),
                        Line2D([], [], color="#444", linestyle="--", label="seed 1"),
                        Line2D([], [], color="#444", marker="x", linestyle="none", label="3 passes, chained"),
                        Line2D([], [], color="#444", marker="+", linestyle="none", label="3 passes, no routing (E)")],
               loc="upper left", bbox_to_anchor=(0.08, 1.0), ncol=4)
    fig.subplots_adjust(left=0.09, right=0.98, top=0.86, wspace=0.05)
    return MP._finish(fig, "Pooled over HumanEval + MBPP test (421 tasks). Lines: 3 passes anchored (coda receives "
                           "h1 + g*(h3 - h1)); for E pass three reuses the pass-two routing. The models were trained "
                           "with 2 passes only. Exploratory, one evaluation per point.", False, out_dir, PLOTS[0][0])


def sec_where(c: Ctx) -> tuple[str, dict | None]:
    st = _read(c.extras / "where_to_loop" / "cells.json")
    if not st or not st.get("cells"):
        return "_no results yet_\n", None
    meta, cells = st["meta"], st["cells"]
    base = cells.get("baseline|0|0", {})
    md = (f"Baseline A ({meta['n_layers']} layers) with layers `start .. start+length-1` run twice. `naive`: the "
          f"rest of the model receives the second-pass output; `gated`: it receives `h1 + {meta['gate']}*(h2 - h1)`. "
          f"Perplexity on {meta['n_windows']} overlap-free held-out windows; Mode 1 on the first {meta['n_tasks']} "
          f"`mbpp_dev` tasks (not a test suite). Unlooped baseline: perplexity {num(base.get('ppl'), 4)}, Mode 1 "
          f"{pct(base.get('mode1'))}. The experiment's own block is start {meta['middle_block'][0]}, length "
          f"{meta['middle_block'][1]}.\n\n")
    for variant in ("naive", "gated"):
        vc = [v for v in cells.values() if v["variant"] == variant and v.get("ppl") is not None]
        best = sorted(vc, key=lambda v: v["ppl"])[:8]
        md += f"**{variant}: lowest perplexity cells** ({len(vc)} cells with finite perplexity)\n\n"
        md += table(["start", "length", "layers", "perplexity", "vs baseline", "Mode 1 (dev)"],
                    [[v["start"], v["length"], f"{v['start']}-{v['start'] + v['length'] - 1}", num(v["ppl"], 4),
                      f"{v['ppl'] / base['ppl']:.3f}x" if base.get("ppl") else GAP,
                      pct(v.get("mode1")) if v.get("mode1_status") == "done" else (v.get("mode1_status") or GAP)]
                     for v in best]) + "\n"
        m1 = [v for v in cells.values() if v["variant"] == variant and v.get("mode1_status") == "done"]
        bestm = sorted(m1, key=lambda v: -v["mode1"])[:8]
        md += f"**{variant}: best Mode 1 cells** ({len(m1)} cells generated for)\n\n"
        md += table(["start", "length", "perplexity", "Mode 1 (dev)"],
                    [[v["start"], v["length"], num(v["ppl"], 4), pct(v["mode1"])] for v in bestm]) + "\n"
    cut = st.get("cut") or {}
    n_skip = sum(1 for v in cells.values() if v.get("mode1_status") == "skipped_ppl")
    md += (f"What was cut: Mode 1 only for lengths {cut.get('mode1_only_for_lengths')}; "
           f"{cut.get('mode1_cells_not_run_for_budget', '?')} Mode 1 cells and "
           f"{cut.get('cells_without_perplexity', '?')} perplexity cells not run for the {cut.get('budget_hours')} h "
           f"budget; {n_skip} cells not generated for because their perplexity was above "
           f"{meta['max_ppl_factor']}x the baseline (shown hatched, not as a score). "
           f"GPU time used: {st.get('gpu_seconds', 0) / 3600:.2f} h.\n")
    return md, st


def plot_where(st: dict | None, out_dir: Path):
    import numpy as np
    fig, axes = plt.subplots(2, 2, figsize=(9.6, 7.6))
    if not st:
        for ax in axes.flat:
            MP._no_data(ax)
            ax.grid(False)
        return MP._finish(fig, "No where-to-loop results yet.", False, out_dir, PLOTS[1][0])
    meta, cells = st["meta"], st["cells"]
    n = meta["n_layers"]
    base = cells.get("baseline|0|0", {})
    mid = meta["middle_block"]
    for ci, variant in enumerate(("naive", "gated")):
        P = np.full((n, n), np.nan)
        M = np.full((n, n), np.nan)
        skipped = []
        for v in cells.values():
            if v["variant"] != variant:
                continue
            r, col = v["length"] - 1, v["start"]
            if v.get("ppl") is not None and base.get("ppl"):
                P[r, col] = math.log10(max(v["ppl"] / base["ppl"], 1e-3))
            elif "ppl" in v:
                P[r, col] = 3.0
            if v.get("mode1_status") == "done":
                M[r, col] = 100 * v["mode1"]
            elif v.get("mode1_status") == "skipped_ppl":
                skipped.append((r, col))
        ax = axes[0][ci]
        im = ax.imshow(np.clip(P, -0.05, 1.5), origin="lower", aspect="auto", cmap="viridis_r", vmin=-0.05, vmax=1.5)
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02, ticks=[0, 0.30103, 0.69897, 1.0, 1.5])
        cb.ax.set_yticklabels(["1x", "2x", "5x", "10x", ">30x"])
        cb.set_label("perplexity / baseline", fontsize=8)
        ax.set_title(f"Perplexity, {variant}" + (f" (strength {meta['gate']})" if variant == "gated" else " (x = h2)"),
                     fontsize=9)
        ax2 = axes[1][ci]
        im2 = ax2.imshow(M, origin="lower", aspect="auto", cmap="magma", vmin=0,
                         vmax=max(100 * (base.get("mode1") or 0.6) + 5, 10))
        for r, col in skipped:
            ax2.add_patch(plt.Rectangle((col - 0.5, r - 0.5), 1, 1, fill=False, hatch="////", edgecolor="#b0b0b0",
                                        linewidth=0))
        cb2 = fig.colorbar(im2, ax=ax2, fraction=0.046, pad=0.02)
        cb2.set_label("Mode 1 pass@1 on mbpp_dev subset (%)", fontsize=8)
        ax2.set_title(f"Mode 1, {variant} (baseline {pct(base.get('mode1'))})", fontsize=9)
        for a in (ax, ax2):
            a.grid(False)
            a.set_xlabel("First looped layer (start)")
            a.set_ylabel("Block length (layers)")
            a.set_yticks([t for t in (0, 3, 5, 9, 13, 19, 23, 27) if t < n])
            a.set_yticklabels([str(t + 1) for t in (0, 3, 5, 9, 13, 19, 23, 27) if t < n])
            a.plot([mid[0]], [mid[1] - 1], marker="s", markersize=9, markerfacecolor="none",
                   markeredgecolor="#ff2d55", markeredgewidth=1.5)
    fig.subplots_adjust(left=0.07, right=0.93, top=0.95, hspace=0.3, wspace=0.34)
    return MP._finish(fig, f"Untrained baseline A with one contiguous block run twice. Top: perplexity relative to "
                           f"the unlooped model on {meta['n_windows']} overlap-free windows (log colour scale). "
                           f"Bottom: Mode 1 on {meta['n_tasks']} mbpp_dev tasks; blank = not run, hatched = not "
                           "generated for (perplexity far above baseline). Red square: the block used by models C "
                           "and E.", False, out_dir, PLOTS[1][0])


def sec_quant(c: Ctx) -> tuple[str, dict]:
    rows, data = [], {}
    for cfg in "ABCDE":
        full = c.main(cfg, 0)
        data[cfg] = {"full": full}
        r = [XLABEL[cfg]] + [pct((full or {}).get("pooled", {}).get(m)) for m in MODES]
        for bits in (8, 4):
            q = load_dir(c.quant / f"{cfg}_seed0_{bits}bit")
            data[cfg][bits] = q
            for m in MODES:
                a, b = (q or {}).get("pooled", {}).get(m), (full or {}).get("pooled", {}).get(m)
                r.append(GAP if a is None else (pct(a) + (f" ({100 * (a - b):+.1f})" if b is not None else "")))
            r.append(((q or {}).get("metrics") or {}).get("quant_backend") or GAP)
        rows.append(r)
    have = any(data[cfg][b] for cfg in data for b in (8, 4))
    md = ("Pooled solve rate (HumanEval + MBPP test), seed 0; in brackets the change from full precision in "
          "percentage points. Outputs live in the standard `results/quant/` layout.\n\n"
          + (table(["model", "full M1", "full M2", "8-bit M1", "8-bit M2", "8-bit backend", "4-bit M1", "4-bit M2",
                    "4-bit backend"], rows) if have else "_no results yet_\n"))
    return md, data


def plot_quant(data: dict, out_dir: Path):
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.8), sharey=True)
    any_data = False
    for ax, mode in zip(axes, MODES):
        for bi, bits in enumerate((8, 4)):
            for k, cfg in enumerate("ABCDE"):
                q, full = data[cfg].get(bits), data[cfg].get("full")
                x = bi + (k - 2) * 0.16
                a, b = (q or {}).get("pooled", {}).get(mode), (full or {}).get("pooled", {}).get(mode)
                if a is None or b is None:
                    ax.text(x, 0.1, "no\ndata", ha="center", va="bottom", fontsize=6, color=MP.TEXT2)
                    continue
                any_data = True
                v = 100 * (b - a)
                ax.bar(x, v, width=0.145, color=XCOLOR[cfg], linewidth=0, zorder=2)
                ax.text(x, v + (0.15 if v >= 0 else -0.15), f"{v:+.1f}", ha="center", va="bottom" if v >= 0 else "top",
                        fontsize=7)
        ax.axhline(0, color=MP.TEXT2, linewidth=0.8, zorder=3)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["8-bit weights", "4-bit weights"])
        ax.set_xlim(-0.6, 1.6)
        ax.set_title("Mode 1 single shot" if mode == "single" else "Mode 2 agent loop", fontsize=9)
    axes[0].set_ylabel("Drop from full precision\n(percentage points, pooled)")
    fig.legend(handles=[Patch(facecolor=XCOLOR[cfg], label=XLABEL[cfg]) for cfg in "ABCDE"], loc="upper left",
               bbox_to_anchor=(0.08, 1.0), ncol=5)
    fig.subplots_adjust(left=0.11, right=0.985, top=0.86, wspace=0.05)
    return MP._finish(fig, "Drop = full-precision minus quantized pooled solve rate, same weights (seed 0); positive = "
                           "quantization hurt." + ("" if any_data else " No quantized evaluation yet."), False, out_dir,
                      PLOTS[2][0])


def sec_plus(c: Ctx) -> tuple[str, dict]:
    root = c.extras / "plus_tests"
    data: dict[str, dict] = {}
    for p in sorted(root.glob("*/plus_*.json")) if root.is_dir() else []:
        d = _read(p)
        if d:
            data.setdefault(p.parent.name, {})[(d["suite"], d["mode"])] = d
    rows = []
    for run, parts in data.items():
        for (s, m), d in sorted(parts.items()):
            rows.append([run, s, m, d["n_tasks_base"], d["n_tasks_plus"], pct(d["base_score_all"]),
                         pct(d["base_score_common"]), pct(d["plus_score"]),
                         f"{100 * (d['plus_score'] - d['base_score_common']):+.1f}", len(d.get("excluded") or {})])
    md = ("Saved final completions of every run rescored with the EvalPlus tests (HumanEval+, MBPP+: base + many "
          "more tests per task), in the same sandbox with a longer timeout. `common` = tasks that map onto the "
          "plus dataset and whose canonical solution passes its own plus tests in our harness.\n\n"
          + table(["run", "suite", "mode", "tasks (base)", "tasks (common)", "base, all tasks", "base, common",
                   "plus, common", "change (pp)", "excluded"], rows))
    # ranking: pooled Mode 2 over common tasks, main configs, mean over seeds
    rank_rows, per_cfg = [], {}
    for run, parts in data.items():
        if "_seed" not in run or "__" in run:
            continue
        cfg = run.rsplit("_seed", 1)[0]
        if not all((s, "agent") in parts for s in SUITES):
            continue
        nb = sum(parts[(s, "agent")]["n_tasks_plus"] for s in SUITES)
        base = sum(parts[(s, "agent")]["base_score_common"] * parts[(s, "agent")]["n_tasks_plus"] for s in SUITES) / nb
        plus = sum(parts[(s, "agent")]["plus_score"] * parts[(s, "agent")]["n_tasks_plus"] for s in SUITES) / nb
        per_cfg.setdefault(cfg, []).append((base, plus))
    means = {cfg: (sum(b for b, _ in v) / len(v), sum(p for _, p in v) / len(v), len(v)) for cfg, v in per_cfg.items()}
    by_base = sorted(means, key=lambda k: -means[k][0])
    by_plus = sorted(means, key=lambda k: -means[k][1])
    for cfg in by_base:
        b, p, n = means[cfg]
        rank_rows.append([cfg, n, pct(b), by_base.index(cfg) + 1, pct(p), by_plus.index(cfg) + 1])
    if rank_rows:
        md += ("\n**Ranking, pooled Mode 2 over the common tasks, mean over seeds**\n\n"
               + table(["model", "seeds", "base tests", "rank (base)", "plus tests", "rank (plus)"], rank_rows))
    val = {s: _read(root / f"validation_{s}.json") for s in SUITES}
    for s, v in val.items():
        if v:
            keys = {k: v[k] for k in v if isinstance(v[k], (int, float, str)) and k not in ("created", "time")}
            md += f"\nValidation `{s}`: " + ", ".join(f"{k} = {x}" for k, x in list(keys.items())[:12]) + ".\n"
    return md, {"runs": data, "ranking": means}


def plot_plus(data: dict, out_dir: Path):
    fig, ax = plt.subplots(figsize=(7.6, 3.9))
    means = data["ranking"]
    if not means:
        runs = data["runs"]
        pts = [(run, parts) for run, parts in runs.items()]
        if not pts:
            MP._no_data(ax)
        labels, base, plus = [], [], []
        for run, parts in pts:
            for (s, m), d in sorted(parts.items()):
                labels.append(f"{run}\n{s[:5]} {'M1' if m == 'single' else 'M2'}")
                base.append(100 * d["base_score_common"])
                plus.append(100 * d["plus_score"])
    else:
        order = sorted(means, key=lambda k: -means[k][0])
        labels = [XLABEL.get(k, k).replace(" ", "\n", 1) for k in order]
        base, plus = [100 * means[k][0] for k in order], [100 * means[k][1] for k in order]
    xs = range(len(labels))
    if labels:
        ax.bar([x - 0.2 for x in xs], base, width=0.38, color="#9a9a9a", label="base tests", zorder=2)
        ax.bar([x + 0.2 for x in xs], plus, width=0.38, color="#257de0", label="base + plus tests (EvalPlus)", zorder=2)
        for x, (b, p) in enumerate(zip(base, plus)):
            ax.text(x - 0.2, b + 0.6, f"{b:.1f}", ha="center", fontsize=7.5)
            ax.text(x + 0.2, p + 0.6, f"{p:.1f}", ha="center", fontsize=7.5)
        ax.set_xticks(list(xs))
        ax.set_xticklabels(labels, fontsize=7.5)
        ax.set_ylim(0, max(base + plus) * 1.18)
        ax.legend(loc="upper right")
    ax.set_ylabel("Solve rate on the common tasks (%)")
    fig.subplots_adjust(left=0.1, right=0.98, top=0.95)
    cap = ("Pooled Mode 2 solve rate over the tasks common to our suites and EvalPlus, mean over seeds."
           if means else "Per run, suite and mode (not all models have a complete Mode 2 rescoring yet).")
    return MP._finish(fig, cap + " Same saved completions, stricter tests.", False, out_dir, PLOTS[3][0])


def sec_exit(c: Ctx, pass_data: dict) -> tuple[str, dict]:
    root = c.extras / "early_exit"
    md, data = "", {}
    for d in sorted(root.glob("*_seed*")) if root.is_dir() else []:
        cfg, seed = d.name.rsplit("_seed", 1)
        seed = int(seed)
        cal = _read(d / "calibration.json")
        if not cal:
            continue
        pts = []
        mainr = c.main(cfg, seed)
        full_passes = one_passes = None
        for v in sorted(p.name for p in d.iterdir() if p.is_dir()):
            r = load_dir(d / v)
            if not r or not r["exit"]:
                continue
            ex = list(r["exit"].values())
            tok = sum(e["tokens"] for k, e in r["exit"].items() if k[1] == "single")
            skp = sum(e["skipped"] for k, e in r["exit"].items() if k[1] == "single")
            full_passes, one_passes = ex[0]["two_pass_layer_passes"], ex[0]["one_pass_layer_passes"]
            frac = skp / tok if tok else None
            gz = v.endswith("_gate_zero")
            avg = full_passes if gz else (one_passes + (full_passes - one_passes) * (1 - frac) if frac is not None else None)
            pts.append({"name": v, "threshold": ex[0]["threshold"], "target": (r["extras"] or {}).get("target_skip_fraction"),
                        "skip": frac, "avg_passes": avg, "gate_zero": gz, "run": r})
        k1 = (pass_data.get(d.name) or {}).get("variants", {}).get("k1")
        data[d.name] = {"config": cfg, "seed": seed, "points": pts, "main": mainr, "k1": k1,
                        "full_passes": full_passes, "one_passes": one_passes, "calibration": cal}
        rows = []
        if mainr:
            rows.append(["no exit (main run)", GAP, "0%", "0.0%", full_passes or GAP] + score_cells(mainr))
        for p in sorted(pts, key=lambda p: (p["gate_zero"], p["skip"] or 0)):
            rows.append([p["name"], num(p["threshold"], 5), pct(p["target"], 0), pct(p["skip"]),
                         num(p["avg_passes"], 2)] + score_cells(p["run"]))
        if k1:
            rows.append(["all skipped (= 1 pass, pass_sweep)", GAP, "100%", "100.0%", one_passes or GAP] + score_cells(k1))
        md += (f"**{d.name}** (alpha {num(cal.get('alpha'), 4)}; |g| on mbpp_dev: median "
               f"{num(cal['abs_g_percentiles'].get('50'), 4)}, 5th-95th percentile "
               f"{num(cal['abs_g_percentiles'].get('5'), 4)}-{num(cal['abs_g_percentiles'].get('95'), 4)}, "
               f"{cal['n_tokens']} tokens)\n\n"
               + table(["variant", "threshold on abs(g)", "target skip", "actual skip (Mode 1)", "avg layer passes / token"]
                       + SCORE_HEAD, rows) + "\n")
    head = ("A token whose gate magnitude |g| is below the threshold skips pass two: the coda gets its pass-one "
            "state and later tokens see its pass-one key/values in the pass-two attention (what a real "
            "implementation would have; simulated exactly, so nothing is actually faster here). Thresholds are "
            "quantiles of |g| on `mbpp_dev` generations. Average layer passes = one-pass count + middle-block "
            "layers x share of tokens that ran pass two, over prompt and generated tokens. `gate_zero` is the "
            "no-saving variant (everything computed, g set to 0).\n\n")
    return head + (md or "_no results yet_\n"), data


def plot_exit(data: dict, out_dir: Path):
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.9), sharey=True)
    any_data = False
    for ax, mode in zip(axes, MODES):
        for name, d in sorted(data.items()):
            col = XCOLOR.get(d["config"], "#888")
            pts = [(p["avg_passes"], p["run"]["pooled"].get(mode)) for p in d["points"] if not p["gate_zero"]]
            if d["main"] and d["full_passes"]:
                pts.append((d["full_passes"], d["main"]["pooled"].get(mode)))
            if d["k1"] and d["one_passes"]:
                pts.append((d["one_passes"], d["k1"]["pooled"].get(mode)))
            pts = sorted((x, 100 * y) for x, y in pts if x is not None and y is not None)
            if pts:
                any_data = True
                ax.plot([p[0] for p in pts], [p[1] for p in pts], color=col, marker=MP.MODEL_MARKER.get(d["config"], "o"),
                        linewidth=1.6, markersize=5.5, linestyle="-" if d["seed"] == 0 else "--", zorder=3)
                ax.annotate(f"{d['config']} s{d['seed']}", pts[-1], textcoords="offset points", xytext=(5, -9),
                            fontsize=7.5, color=col)
            for p in d["points"]:
                y = p["run"]["pooled"].get(mode)
                if p["gate_zero"] and y is not None and p["avg_passes"]:
                    ax.plot([p["avg_passes"]], [100 * y], color=col, marker="x", markersize=7, linestyle="none")
        ax.set_xlabel("Average layer passes per token")
        ax.set_title("Mode 1 single shot" if mode == "single" else "Mode 2 agent loop", fontsize=9)
        if not any_data:
            MP._no_data(ax)
    axes[0].set_ylabel("Pooled solve rate (%)")
    fig.subplots_adjust(left=0.09, right=0.98, top=0.92, wspace=0.05)
    return MP._finish(fig, "Left end of each line: every token skips pass two (the 1-pass model); right end: no "
                           "exit (the trained model). Points between: gate thresholds chosen on mbpp_dev. Layer "
                           "passes are computed from the measured share of skipping tokens; the saving is "
                           "simulated, not timed. Cross: everything computed, gate zeroed (no saving).",
                      False, out_dir, PLOTS[4][0])


def sec_seed2(c: Ctx) -> tuple[str, dict]:
    recs = {p.stem: _read(p) for p in sorted((c.extras / "seed2").glob("*.json"))} if (c.extras / "seed2").is_dir() else {}
    rows, data = [], {}
    for cfg in "BCDE":
        per = {s: c.main(cfg, s)["pooled"].get("agent") for s in c.seeds(cfg)}
        data[cfg] = per
        if not per:
            continue
        m2 = [per[s] for s in (0, 1) if s in per]
        rows.append([XLABEL[cfg]] + [pct(per.get(s)) for s in (0, 1, 2)]
                    + [pct(sum(m2) / len(m2)) if m2 else GAP, pct(sum(per.values()) / len(per)),
                       f"{100 * (max(per.values()) - min(per.values())):.1f}"])
    md = ("Seed 2 replicates use the main trainer and layout (`results/runs/<config>_seed2`), so the main report "
          "also picks them up. Pooled Mode 2 solve rate per seed.\n\n"
          + table(["model", "seed 0", "seed 1", "seed 2", "mean seeds 0-1", "mean all seeds", "range (pp)"], rows))
    for slot, r in recs.items():
        if r:
            md += (f"\n- `{slot}`: config {r.get('config_id')}, run `{r.get('run_dir')}`, lr_scale {r.get('lr_scale')}"
                   + (", diverged at full rates and was rerun at half" if r.get("diverged_at_full_rates") else "") + ".")
    return md + "\n", data


def plot_seed2(data: dict, out_dir: Path):
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    any_data = False
    for i, cfg in enumerate("BCDE"):
        per = data.get(cfg) or {}
        for s, v in per.items():
            any_data = True
            ax.plot([i + (s - 1) * 0.12], [100 * v], marker="o" if s < 2 else "D", markersize=7,
                    color=XCOLOR[cfg], markerfacecolor=XCOLOR[cfg] if s < 2 else "white", linestyle="none", zorder=3)
            ax.annotate(f"s{s}", (i + (s - 1) * 0.12, 100 * v), textcoords="offset points", xytext=(0, 7),
                        ha="center", fontsize=7, color=MP.TEXT2)
        if per:
            mean = 100 * sum(per.values()) / len(per)
            ax.plot([i - 0.25, i + 0.25], [mean, mean], color=XCOLOR[cfg], linewidth=2, zorder=2)
    ax.set_xticks(range(4))
    ax.set_xticklabels([MP.MODEL_TICK[c] for c in "BCDE"])
    ax.set_ylabel("Pooled Mode 2 solve rate (%)")
    if not any_data:
        MP._no_data(ax)
    fig.subplots_adjust(left=0.12, right=0.98, top=0.95)
    return MP._finish(fig, "One dot per training seed (hollow diamond: seed 2, the extra replicate); bar: mean of the "
                           "seeds shown. Only the control and the top two of C, D, E get a third seed.", False,
                      out_dir, PLOTS[5][0])


def _extra_run(c: Ctx, exp: str, name: str) -> dict | None:
    return load_dir(c.extras / exp / name)


def sec_size(c: Ctx) -> tuple[str, dict]:
    root = c.extras / "size_0p5b"
    small = {d.name.rsplit("_seed", 1)[0]: load_dir(d) for d in sorted(root.glob("*_seed0"))} if root.is_dir() else {}
    small = {k: v for k, v in small.items() if v}
    rows = []
    for cfg in ["A", "B"] + [k for k in small if k not in ("A", "B")]:
        big, sm = c.main(cfg, 0), small.get(cfg)
        rows.append([XLABEL.get(cfg, cfg), "1.5B (main, seed 0)", num((big or {}).get("ppl_clean"), 4)] + score_cells(big)
                    + [diff_ci(big, c.main("B", 0)) if cfg != "B" else "0"])
        rows.append([XLABEL.get(cfg, cfg), "0.5B", num((sm or {}).get("ppl_clean"), 4)] + score_cells(sm)
                    + [diff_ci(sm, small.get("B")) if cfg != "B" else "0"])
    md = ("Control and winner retrained on Qwen2.5-Coder-0.5B (24 layers; prelude 0-7, block 8-15, coda 16-23), same "
          "token budget, seed 0, plus the untrained 0.5B baseline.\n\n"
          + (table(["model", "size", "clean ppl"] + SCORE_HEAD + ["M2 pooled vs B same size (pp, 95%)"], rows)
             if small else "_no results yet_\n"))
    return md, {"small": small}


def plot_size(c: Ctx, data: dict, out_dir: Path):
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.8), sharey=True)
    small = data["small"]
    cfgs = ["A", "B"] + [k for k in small if k not in ("A", "B")]
    for ax, mode in zip(axes, MODES):
        for si, (label, get) in enumerate((("1.5B", lambda k: c.main(k, 0)), ("0.5B", lambda k: small.get(k)))):
            for k, cfg in enumerate(cfgs):
                r = get(cfg)
                v = (r or {}).get("pooled", {}).get(mode)
                x = si + (k - (len(cfgs) - 1) / 2) * 0.22
                if v is None:
                    ax.text(x, 1, "no\ndata", ha="center", va="bottom", fontsize=6.5, color=MP.TEXT2)
                    continue
                ax.bar(x, 100 * v, width=0.2, color=XCOLOR.get(cfg, "#888"), zorder=2)
                ax.text(x, 100 * v + 0.6, f"{100 * v:.1f}", ha="center", fontsize=7.5)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Qwen2.5-Coder-1.5B", "Qwen2.5-Coder-0.5B"])
        ax.set_xlim(-0.6, 1.6)
        ax.set_title("Mode 1 single shot" if mode == "single" else "Mode 2 agent loop", fontsize=9)
    axes[0].set_ylabel("Pooled solve rate (%)")
    fig.legend(handles=[Patch(facecolor=XCOLOR.get(k, "#888"), label=XLABEL.get(k, k)) for k in cfgs], loc="upper left",
               bbox_to_anchor=(0.08, 1.0), ncol=len(cfgs))
    fig.subplots_adjust(left=0.09, right=0.985, top=0.86, wspace=0.05)
    return MP._finish(fig, "Seed 0 for both sizes; same token budget and training settings. The winner is the best of "
                           "C, D, E on the 1.5B model (chosen after the fact on test results).", False, out_dir, PLOTS[6][0])


def sec_models(c: Ctx) -> tuple[str, str, str, dict]:
    """gate_only, double_budget, and the sixth / seventh model rows."""
    A, B, C, D = (c.main(k, 0) for k in "ABCD")
    go = _extra_run(c, "gate_only", "C_gate_only_seed0")
    qkv = _extra_run(c, "dca_qkv", "D_qkv_seed0")
    two = _extra_run(c, "two_gate", "C_two_gate_seed0")
    head = ["model", "trained", "added params", "clean ppl"] + SCORE_HEAD

    def row(label, r, trained, *diffs):
        return [label, trained, (r or {}).get("added_params", GAP) if r else GAP, num((r or {}).get("ppl_clean"), 4)] \
            + score_cells(r) + list(diffs)

    md_gate = ("Loop model C trained with no LoRA modules at all, so only the gate (`w`, `b`, `alpha`) learns. This "
               "is the same function as C with LoRA frozen at its zero init. It separates \"a second pass through "
               "unchanged layers helps\" from \"the layers adapted to being looped\".\n\n"
               + (table(head + ["M2 pooled vs A (pp, 95%)", "M2 pooled vs C"], [
                   row("A Baseline", A, "nothing", "0", diff_ci(A, C)),
                   row("C gate only", go, "gate only", diff_ci(go, A), diff_ci(go, C)),
                   row("B Control (seed 0)", B, "LoRA", diff_ci(B, A), diff_ci(B, C)),
                   row("C Loop (seed 0)", C, "LoRA + gate", diff_ci(C, A), "0")]) if go else "_no results yet_\n"))
    md_new = ("Sixth model `D_qkv`: three separate DCA-lite mixes feed the attention's query, key and value "
              "projections; residual and MLP path use the plain stream. Seventh model `C_two_gate`: one gate per "
              "pass, `x1 = h0 + (1 - d1)*(block(h0) - h0)`, `x2 = x1 + g2*(block(x1) - x1)`. Seed 0 each, same "
              "budget.\n\n"
              + (table(head + ["M2 pooled vs B seed 0 (pp, 95%)", "vs its one-mix / one-gate parent"], [
                  row("B Control (seed 0)", B, "LoRA", "0", GAP),
                  row("D DCA (seed 0)", D, "LoRA + routing", diff_ci(D, B), "0"),
                  row("D q/k/v routing", qkv, "LoRA + 3x routing", diff_ci(qkv, B), diff_ci(qkv, D)),
                  row("C Loop (seed 0)", C, "LoRA + gate", diff_ci(C, B), "0"),
                  row("C two gates", two, "LoRA + 2 gates", diff_ci(two, B), diff_ci(two, C))])
                 if (qkv or two) else "_Not run: cut from the queue at the user's request on 2026-12-04 (DEVIATIONS 38)._\n"))
    root = c.extras / "double_budget"
    rows, dbl = [], {}
    for d in sorted(root.glob("*_seed0")) if root.is_dir() else []:
        cfg = d.name.rsplit("_seed", 1)[0]
        one, half, full = c.main(cfg, 0), load_dir(d / "half"), load_dir(d)
        dbl[cfg] = {"1x": one, "half": half, "2x": full}
        rows += [[XLABEL.get(cfg, cfg), "1x budget (main run, seed 0)", num((one or {}).get("ppl_clean"), 4)]
                 + score_cells(one) + ["0"],
                 [XLABEL.get(cfg, cfg), "2x run at its halfway checkpoint", num((half or {}).get("ppl_clean"), 4)]
                 + score_cells(half) + [diff_ci(half, one)],
                 [XLABEL.get(cfg, cfg), "2x budget, end", num((full or {}).get("ppl_clean"), 4)] + score_cells(full)
                 + [diff_ci(full, one)]]
    md_dbl = ("Fresh runs with 2 x TOKENS_PER_RUN (102.4M tokens; the corpus has 130M, so nothing repeats). The cosine "
              "schedule depends on the total, so the halfway checkpoint of the 2x run has seen the same data as the 1x "
              "run but at higher learning rates; it is not a reproduction of the 1x run.\n\n"
              + (table(["model", "run", "clean ppl"] + SCORE_HEAD + ["M2 pooled vs 1x (pp, 95%)"], rows)
                 if rows else "_Not run: cut from the queue at the user's request on 2026-12-04 (DEVIATIONS 38)._\n"))
    if len(dbl) == 2 and all(v["2x"] for v in dbl.values()):
        other = [k for k in dbl if k != "B"][0]
        md_dbl += (f"\nWinner minus control at 2x: {diff_ci(dbl[other]['2x'], dbl['B']['2x'])} pp pooled Mode 2 "
                   f"(at 1x, seed 0: {diff_ci(dbl[other]['1x'], dbl['B']['1x'])}).\n")
    return md_gate, md_dbl, md_new, {"gate_only": go, "D_qkv": qkv, "C_two_gate": two, "double": dbl}


def plot_models(c: Ctx, data: dict, out_dir: Path):
    fig, ax = plt.subplots(figsize=(9.2, 4.0))
    bars = [(XLABEL[k].replace(" ", "\n", 1), c.main(k, 0), XCOLOR[k], False) for k in "ABCDE"]
    bars += [("C gate\nonly", data["gate_only"], XCOLOR["C_gate_only"], True),
             ("C two\ngates", data["C_two_gate"], XCOLOR["C_two_gate"], True),
             ("D q/k/v\nrouting", data["D_qkv"], XCOLOR["D_qkv"], True)]
    for cfg, v in data["double"].items():
        bars.append((f"{cfg} 2x\nbudget", v["2x"], XCOLOR.get(cfg, "#888"), True))
    any_data = False
    for i, (label, r, col, extra) in enumerate(bars):
        for k, mode in enumerate(MODES):
            v = (r or {}).get("pooled", {}).get(mode)
            x = i + (k - 0.5) * 0.36
            if v is None:
                continue
            any_data = True
            ax.bar(x, 100 * v, width=0.34, color=MP._tint(col, 0.55) if mode == "single" else col, zorder=2,
                   hatch="//" if extra else None, edgecolor="white", linewidth=0.5)
            ax.text(x, 100 * v + 0.5, f"{100 * v:.1f}", ha="center", fontsize=7)
        if r is None:
            ax.text(i, 2, "no data", ha="center", fontsize=7, color=MP.TEXT2, rotation=90, va="bottom")
    ax.set_xticks(range(len(bars)))
    ax.set_xticklabels([b[0] for b in bars], fontsize=7.5)
    ax.set_ylabel("Pooled solve rate (%)")
    ax.legend(handles=[Patch(facecolor="#bbbbbb", label="Mode 1 single shot"), Patch(facecolor="#555555", label="Mode 2 agent loop"),
                       Patch(facecolor="white", edgecolor="#555", hatch="//", label="extra experiment")], loc="upper left",
              ncol=3, bbox_to_anchor=(0, 1.12))
    if not any_data:
        MP._no_data(ax)
    fig.subplots_adjust(left=0.07, right=0.99, top=0.88)
    return MP._finish(fig, "Seed 0 only for every bar (the main five are shown at seed 0 for a like-for-like "
                           "comparison, not as the seed means of the main report). Hatched: extra experiments, "
                           "one run each.", False, out_dir, PLOTS[7][0])


# --------------------------------------------------------------------------- driver

def run(results_dir=None, out_dir=None) -> dict:
    c = Ctx(Path(results_dir) if results_dir else common.RESULTS_DIR)
    out_dir = Path(out_dir) if out_dir else c.extras
    plots_dir = out_dir / "plots"
    MP._style()
    md_pass, d_pass = sec_pass_sweep(c)
    md_where, d_where = sec_where(c)
    md_quant, d_quant = sec_quant(c)
    md_plus, d_plus = sec_plus(c)
    md_exit, d_exit = sec_exit(c, d_pass)
    md_seed, d_seed = sec_seed2(c)
    md_size, d_size = sec_size(c)
    md_gate, md_dbl, md_new, d_models = sec_models(c)
    plot_pass_sweep(d_pass, plots_dir)
    plot_where(d_where, plots_dir)
    plot_quant(d_quant, plots_dir)
    plot_plus(d_plus, plots_dir)
    plot_exit(d_exit, plots_dir)
    plot_seed2(d_seed, plots_dir)
    plot_size(c, d_size, plots_dir)
    plot_models(c, d_models, plots_dir)

    hashes = set()
    for p in c.extras.rglob("eval_*.json") if c.extras.is_dir() else []:
        e = _read(p)
        if e and e.get("prompts_hash"):
            hashes.add(e["prompts_hash"])
    lock_hash = (_read(common.ROOT / "PLAN_LOCK.json") or {}).get("prompts_hash")
    res = c.resolved
    lines = ["# Extra experiments", "",
             "Exploratory analyses queued after the main five-model comparison was locked. They run on the test "
             "suites after the fact, one run (seed 0) unless stated, with no correction for the number of "
             "comparisons: treat differences of a few points as noise unless an interval says otherwise "
             "(intervals are 95% paired bootstrap over the 421 pooled tasks, task sampling only). Nothing here "
             "changes the main results. Tuning data, where needed, is `mbpp_dev`.", ""]
    if res.get("ranking"):
        sc = ", ".join(f"{k} {100 * v['mean']:.2f}%" for k, v in res["scores"].items())
        lines += [f"Winner / top two of C, D, E as resolved at run time ({res.get('resolved_at')}): winner "
                  f"**{res['winner']}**, top two {res['top_two']} (pooled Mode 2, mean over main seeds: {sc})"
                  + ("; provisional, not every main seed was evaluated" if res.get("provisional") else "") + ".", ""]
    else:
        lines += ["Winner / top two: not resolved yet (no winner-dependent job has run).", ""]
    if hashes:
        ok = hashes == {lock_hash}
        lines += [f"Prompt hash of every extras evaluation: {'matches PLAN_LOCK' if ok else 'MISMATCH: ' + str(sorted(hashes))}.", ""]
    secs = [("1. Pass count at inference (`pass_sweep`)", md_pass, 0), ("2. Where to loop (`where_to_loop`)", md_where, 1),
            ("3. Quantization, all five models (`quant_all`)", md_quant, 2),
            ("4. EvalPlus rescoring (`plus_tests`)", md_plus, 3), ("5. Early exit on the gate (`early_exit`)", md_exit, 4),
            ("6. Third seed (`seed2`)", md_seed, 5), ("7. Smaller model (`size_0p5b`)", md_size, 6),
            ("8. Gate only (`gate_only`)", md_gate, 7), ("9. Double budget (`double_budget`)", md_dbl, None),
            ("10-11. Sixth and seventh model (`dca_qkv`, `two_gate`)", md_new, None)]
    for title, md, pi in secs:
        lines += [f"## {title}", "", md.rstrip(), ""]
        if pi is not None:
            lines += [f"![{PLOTS[pi][1]}](plots/{PLOTS[pi][0]}.png)", ""]
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "EXTRAS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    def slim(r):
        if not r:
            return None
        return {"dir": r["dir"], "scores": {f"{s}/{m}": v for (s, m), v in r["scores"].items()}, "pooled": r["pooled"],
                "perplexity_clean": r.get("ppl_clean"), "perplexity_64": r.get("ppl_64"),
                "tokens_per_sec": r.get("tokens_per_sec"), "added_params": r.get("added_params"),
                "prompts_hash": r.get("hashes"), "extras": r.get("extras")}

    summary = {
        "schema_version": 1, "resolved": res or None, "prompts_hashes": sorted(hashes), "plan_lock_prompts_hash": lock_hash,
        "pass_sweep": {k: {"selfcheck": v["selfcheck"], "variants": {n: slim(r) for n, r in v["variants"].items()}}
                       for k, v in d_pass.items()},
        "where_to_loop": None if not d_where else {"meta": d_where["meta"], "cut": d_where.get("cut"),
                                                   "gpu_seconds": d_where.get("gpu_seconds"),
                                                   "cells": list(d_where["cells"].values())},
        "quant_all": {cfg: {str(b): slim(v.get(b)) for b in (8, 4)} | {"full": slim(v.get("full"))}
                      for cfg, v in d_quant.items()},
        "plus_tests": {run: {f"{s}/{m}": {k: d[k] for k in ("n_tasks_base", "n_tasks_plus", "base_score_all",
                                                           "base_score_common", "plus_score")}
                             for (s, m), d in parts.items()} for run, parts in d_plus["runs"].items()},
        "early_exit": {k: {"calibration": {kk: v["calibration"][kk] for kk in ("fractions", "thresholds", "n_tokens", "alpha")},
                           "points": [{kk: p[kk] for kk in ("name", "threshold", "target", "skip", "avg_passes", "gate_zero")}
                                      | {"run": slim(p["run"])} for p in v["points"]]} for k, v in d_exit.items()},
        "seed2": d_seed,
        "size_0p5b": {k: slim(v) for k, v in d_size["small"].items()},
        "gate_only": slim(d_models["gate_only"]), "dca_qkv": slim(d_models["D_qkv"]), "two_gate": slim(d_models["C_two_gate"]),
        "double_budget": {cfg: {k: slim(r) for k, r in v.items()} for cfg, v in d_models["double"].items()},
    }
    tmp = out_dir / "summary.json.tmp"
    tmp.write_text(json.dumps(summary, indent=1), encoding="utf-8")
    tmp.replace(out_dir / "summary.json")
    return summary


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results-dir", default=None)
    ap.add_argument("--out", default=None, help="output directory (default <results>/extras)")
    a = ap.parse_args(argv)
    run(a.results_dir, a.out)
    out = Path(a.out) if a.out else (Path(a.results_dir) if a.results_dir else common.RESULTS_DIR) / "extras"
    print(f"[extras.report] wrote {out / 'EXTRAS.md'}, {out / 'summary.json'}, {out / 'plots'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

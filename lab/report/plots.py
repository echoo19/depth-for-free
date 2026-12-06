"""The six report plots as SVG and PNG (matplotlib, Agg).

    python -m lab.report.plots                                  # results/ -> results/plots/
    python -m lab.report.plots --results-dir results_fake       # -> results_fake/plots/

With two seeds a std or CI over seeds means little, so bars are the mean over seeds and
whiskers span min to max. Task-sampling uncertainty lives in the bootstrap table instead.
One fixed colour per model across all plots, never reassigned when a model is missing.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import to_rgb  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from lab import common  # noqa: E402
from lab.report import aggregate as agg  # noqa: E402

MODEL_COLOR = {
    "A": "#555555", "A_naive_loop": "#9a9a9a",
    "B": "#257de0", "C": "#f47230", "D": "#00b894", "E": "#f2a600",
}
MODEL_MARKER = {"A": "o", "A_naive_loop": "X", "B": "s", "C": "^", "D": "D", "E": "P"}
MODEL_TICK = {"A": "A\nBaseline", "A_naive_loop": "A x2\nNaive loop", "B": "B\nControl", "C": "C\nLoop",
              "D": "D\nDCA", "E": "E\nLoop + DCA"}
MODEL_SHORT = {"A": "A Baseline", "A_naive_loop": "A naive loop", "B": "B Control", "C": "C Loop",
               "D": "D DCA", "E": "E Loop + DCA"}
TEXT, TEXT2, GRID, AXIS = "#191919", "#666666", "#e6e6e6", "#b0b0b0"
PLOT_STEMS = ["1_solve_rate_by_model", "2_solve_rate_vs_speed", "3_vram_and_params",
              "4_quantization_drop", "5_gate_by_token_type", "6_training_loss"]
TOKEN_TYPES_PLOT = ["keyword", "identifier", "punctuation", "number", "whitespace", "other"]


def _style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9, "text.color": TEXT,
        "axes.edgecolor": AXIS, "axes.labelcolor": TEXT, "axes.titlesize": 10,
        "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.labelsize": 9,
        "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
        "axes.grid": True, "axes.grid.axis": "y", "axes.axisbelow": True,
        "grid.color": GRID, "grid.linewidth": 0.7, "grid.linestyle": "-",
        "xtick.color": TEXT2, "ytick.color": TEXT2, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
        "xtick.major.size": 0, "ytick.major.size": 0,
        "legend.frameon": False, "legend.fontsize": 8.5,
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
        "svg.fonttype": "none", "figure.dpi": 100,
    })


def _tint(color: str, amount: float = 0.6) -> tuple:
    r, g, b = to_rgb(color)
    return (r + (1 - r) * amount, g + (1 - g) * amount, b + (1 - b) * amount)


def _finish(fig, caption: str, fake: bool, out_dir: Path, stem: str, axis_room: float = 0.62) -> list[Path]:
    """Caption below the axes, fake-data stamp, save. axis_room: inches left for tick labels."""
    import textwrap

    w, h = fig.get_size_inches()
    lines: list[str] = []
    for para in caption.splitlines():
        lines += textwrap.wrap(para, width=int(w * 15.5)) or [""]
    line_h = 0.15
    fig.subplots_adjust(bottom=(axis_room + 0.12 + line_h * len(lines)) / h)
    fig.text(0.012, 0.08 / h, chr(10).join(lines), ha="left", va="bottom", fontsize=7.5, color=TEXT2,
             linespacing=1.3)
    if fake:
        fig.text(0.99, 0.985, "FAKE DATA - development only", ha="right", va="top", fontsize=8,
                 color="#b3261e", fontweight="bold")
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for ext in ("svg", "png"):
        p = out_dir / f"{stem}.{ext}"
        fig.savefig(p, dpi=200 if ext == "png" else None)
        paths.append(p)
    plt.close(fig)
    return paths


def _no_data(ax, msg: str = "no data yet") -> None:
    ax.text(0.5, 0.5, msg, transform=ax.transAxes, ha="center", va="center", color=TEXT2, fontsize=10)


def _seed_vals(entry: dict) -> list[float]:
    return [v for _, v in sorted(entry.get("per_seed", {}).items())]


def _models_present(S: dict, pred) -> list[str]:
    return [c for c in S["model_order"] if c in MODEL_COLOR and pred(S["models"][c])]


# --------------------------------------------------------------------------- plot 1

def plot_solve_rate(S: dict, out_dir: Path) -> list[Path]:
    suites = S["suites"]
    order = [c for c in S["model_order"] if c in MODEL_COLOR]
    fig, axes = plt.subplots(1, len(suites), figsize=(10.5, 4.6), sharey=True)
    width, gap = 0.37, 0.03
    any_data, n_seeds_max, top = False, 1, 0.0
    for ax, suite in zip(axes, suites):
        for i, cid in enumerate(order):
            m = S["models"][cid]
            for k, mode in enumerate(S["modes"]):
                e = m["scores"][suite][mode]
                x = i + (k - 0.5) * (width + gap)
                if e["mean"] is None and e.get("not_averaged"):
                    # seeds trained at different learning rates: dots only, never a mean bar
                    vals = [100 * v for v in _seed_vals(e)]
                    any_data = True
                    ax.scatter([x] * len(vals), vals, s=16, facecolor="white", edgecolor=TEXT,
                               linewidth=0.9, zorder=4)
                    ax.text(x, max(vals) + 1.2, "not\navg", ha="center", va="bottom", fontsize=6.5, color=TEXT2)
                    top = max(top, max(vals) + 4)
                    continue
                if e["mean"] is None:
                    if not (cid == "A_naive_loop" and mode == "agent"):
                        ax.text(x, 1.0, "no\ndata", ha="center", va="bottom", fontsize=6.5, color=TEXT2)
                    else:
                        ax.text(x, 1.0, "not\nrun", ha="center", va="bottom", fontsize=6.5, color=TEXT2)
                    continue
                any_data = True
                mean = 100 * e["mean"]
                col = MODEL_COLOR[cid] if mode == "agent" else _tint(MODEL_COLOR[cid])
                ax.bar(x, mean, width=width, color=col, linewidth=0, zorder=2)
                vals = [100 * v for v in _seed_vals(e)]
                n_seeds_max = max(n_seeds_max, len(vals))
                hi = max(vals)
                if len(vals) > 1:
                    ax.plot([x, x], [min(vals), hi], color=TEXT, linewidth=1.1, zorder=3)
                    for y in (min(vals), hi):
                        ax.plot([x - 0.06, x + 0.06], [y, y], color=TEXT, linewidth=1.1, zorder=3)
                    ax.scatter([x] * len(vals), vals, s=13, facecolor="white", edgecolor=TEXT,
                               linewidth=0.8, zorder=4)
                ax.text(x, hi + 1.2, f"{mean:.1f}", ha="center", va="bottom", fontsize=7.5,
                        color=TEXT, fontweight="bold" if mode == "agent" else "normal")
                top = max(top, hi)
        ax.set_title(agg.SUITE_LABEL[suite])
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels([MODEL_TICK[c] for c in order])
        ax.set_xlim(-0.6, len(order) - 0.4)
        ax.axhline(0, color=AXIS, linewidth=0.8)
    for ax in axes:
        ax.set_ylim(0, max(10.0, min(104.0, top + 9)))
        if not any_data:
            _no_data(ax)
    axes[0].set_ylabel("Tasks solved on hidden tests (%)")
    handles = [Patch(facecolor=_tint("#555555"), label="Mode 1: single shot (pass@1)"),
               Patch(facecolor="#555555", label="Mode 2: agent loop (solve rate)"),
               Line2D([0], [0], marker="o", color=TEXT, markerfacecolor="white", markersize=4.5,
                      linewidth=1.1, label="one seed; whisker = min to max over seeds")]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.055, 0.985), ncol=3,
               handlelength=1.4, columnspacing=1.6)
    fig.subplots_adjust(left=0.065, right=0.99, top=0.84, bottom=0.2, wspace=0.05)
    cap = ("Bars: mean over seeds. Whiskers: minimum and maximum over seeds (not a confidence interval); "
           "dots: individual seeds. A and the naive loop are untrained and have one seed.\n"
           "Light bar = single shot, solid bar = agent loop (up to 3 repair rounds on visible tests), "
           "both scored on the full hidden tests. The naive loop is evaluated in Mode 1 only.")
    if any(S["models"][c].get("mixed_lr") for c in order):
        cap += " 'not avg': that model's seeds were trained at different learning rates and are not averaged."
    return _finish(fig, cap, S["fake"], out_dir, PLOT_STEMS[0])


# --------------------------------------------------------------------------- plot 2

def plot_speed(S: dict, out_dir: Path) -> list[Path]:
    fig, ax = plt.subplots(figsize=(6.6, 4.8))
    ax.grid(True, axis="both")
    pts, scope = [], "pooled"
    if not any(S["models"][c]["scores"]["pooled"]["agent"]["mean"] is not None for c in S["models"]):
        for s in S["suites"]:
            if any(S["models"][c]["scores"][s]["agent"]["mean"] is not None for c in S["models"]):
                scope = s
                break
    skipped = []
    for cid in S["model_order"]:
        if cid not in MODEL_COLOR or cid == "A_naive_loop":
            continue
        m = S["models"][cid]
        # interleaved median when it exists, otherwise the single eval-job measurement
        e, sp = m["scores"][scope]["agent"], m["metrics"].get("tokens_per_sec_shown", m["metrics"]["tokens_per_sec"])
        if e["mean"] is None or sp["mean"] is None:
            if m["seeds_found"]:
                skipped.append(cid)
            continue
        ys = [100 * v for v in _seed_vals(e)]
        xs = _seed_vals(sp)
        x, y = sp["mean"], 100 * e["mean"]
        if len(ys) > 1:
            ax.plot([x, x], [min(ys), max(ys)], color=MODEL_COLOR[cid], linewidth=1.2, zorder=2)
        if len(xs) > 1:
            ax.plot([min(xs), max(xs)], [y, y], color=MODEL_COLOR[cid], linewidth=1.2, zorder=2)
        ax.scatter([x], [y], s=95, color=MODEL_COLOR[cid], marker=MODEL_MARKER[cid], edgecolor="white",
                   linewidth=1.5, zorder=3)
        pts.append((x, y, cid, max(ys) if ys else y))
    if pts:
        xs, ys = [p[0] for p in pts], [p[1] for p in pts]
        xr, yr = max(xs) - min(xs) or 1.0, max(max(p[3] for p in pts) - min(ys), 1.0)
        ax.set_xlim(min(xs) - 0.14 * xr, max(xs) + 0.2 * xr)
        ax.set_ylim(min(ys) - 0.25 * yr, max(p[3] for p in pts) + 0.3 * yr)
        for x, y, cid, _ in pts:
            ax.annotate(MODEL_SHORT[cid], (x, y), xytext=(8, 7), textcoords="offset points", fontsize=8.5,
                        color=TEXT, ha="left", va="bottom")
    else:
        _no_data(ax)
    ax.set_xlabel("Generation speed (tokens per second; batch 1, greedy, 256 new tokens)  -> faster")
    ax.set_ylabel(f"Mode 2 solve rate, {agg.SUITE_LABEL[scope].lower()} (%)")
    ax.set_title("Solve rate against speed")
    fig.subplots_adjust(left=0.11, right=0.97, top=0.92, bottom=0.21)
    srcs = {S["models"][p_[2]].get("speed_source") for p_ in pts}
    if srcs == {"median"}:
        speed_note = "Speed: median of 3 interleaved measurements of all models (Phase 5 job)."
    elif srcs <= {"single", None}:
        speed_note = ("Speed: one measurement inside each evaluation job (about 19% run-to-run variation "
                      "was seen on one model), indicative only.")
    else:
        speed_note = "Speed: interleaved median for some models, single measurement for others (see RESULTS.md)."
    cap = ("One point per model: mean over seeds. Thin lines: minimum to maximum over seeds on each axis "
           "(not a confidence interval). " + speed_note + "\n"
           + ("Solve rate pooled over HumanEval and MBPP test (every task counts once)." if scope == "pooled"
              else f"Solve rate on {agg.SUITE_LABEL[scope]} only (pooled score not available yet).")
           + " The y axis does not start at zero."
           + (f" Not shown (incomplete): {', '.join(skipped)}." if skipped else ""))
    return _finish(fig, cap, S["fake"], out_dir, PLOT_STEMS[1])


# --------------------------------------------------------------------------- plot 3

def plot_vram_params(S: dict, out_dir: Path) -> list[Path]:
    order = [c for c in S["model_order"] if c in MODEL_COLOR]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    specs = [("peak_vram_mb", "Peak inference VRAM (MB)", 1.0, "{:,.0f}"),
             ("added_params", "Added (trainable) parameters (millions)", 1e-6, "{:.2f}")]
    for ax, (key, label, scale, fmt) in zip(axes, specs):
        top, any_data = 0.0, False
        for i, cid in enumerate(order):
            v = S["models"][cid]["metrics"][key]["mean"]
            if v is None:
                ax.text(i, 0, "no\ndata", ha="center", va="bottom", fontsize=7, color=TEXT2)
                continue
            any_data = True
            ax.bar(i, v * scale, width=0.62, color=MODEL_COLOR[cid], linewidth=0, zorder=2)
            ax.text(i, v * scale, fmt.format(v * scale), ha="center", va="bottom", fontsize=8, color=TEXT)
            top = max(top, v * scale)
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels([MODEL_TICK[c] for c in order])
        ax.set_title(label)
        ax.set_ylim(0, top * 1.12 if top > 0 else 1)
        ax.axhline(0, color=AXIS, linewidth=0.8)
        if not any_data:
            _no_data(ax)
    fig.subplots_adjust(left=0.055, right=0.99, top=0.9, bottom=0.2, wspace=0.14)
    cap = ("Left: peak GPU memory during the speed benchmark (bf16 weights). Right: parameters added to the "
           "frozen base model (LoRA rank 16 on the middle block, plus gate and DCA-lite modules); A adds none.\n"
           "Values are means over seeds (both quantities are the same for every seed of a model up to "
           "measurement noise).")
    return _finish(fig, cap, S["fake"], out_dir, PLOT_STEMS[2])


# --------------------------------------------------------------------------- plot 4

def plot_quant(S: dict, out_dir: Path) -> list[Path]:
    rows = S["quantization"]["rows"]
    chosen: dict[tuple[str, int], dict] = {}
    for r in sorted(rows, key=lambda r: (r["config"], r["bits"], r["seed"])):
        chosen.setdefault((r["config"], r["bits"]), r)             # lowest seed per config/bits
    cfgs = [c for c in S["model_order"] if any(k[0] == c for k in chosen)]
    bits_list = [8, 4]
    suites, modes = S["suites"], S["modes"]
    fig, axes = plt.subplots(len(suites), len(modes), figsize=(8.6, 6.2), sharey=True, squeeze=False)
    lo, hi = 0.0, 1.0
    width = 0.8 / max(1, len(cfgs))
    for ri, suite in enumerate(suites):
        for ci, mode in enumerate(modes):
            ax = axes[ri][ci]
            any_data = False
            for bi, bits in enumerate(bits_list):
                for k, cid in enumerate(cfgs):
                    r = chosen.get((cid, bits))
                    x = bi + (k - (len(cfgs) - 1) / 2) * width
                    d = r["scores"][suite][mode]["drop"] if r else None
                    if d is None:
                        ax.text(x, 0.15, "no\ndata", ha="center", va="bottom", fontsize=7, color=TEXT2)
                        continue
                    any_data = True
                    v = 100 * d
                    ax.bar(x, v, width=width * 0.9, color=MODEL_COLOR.get(cid, "#888888"), linewidth=0, zorder=2)
                    ax.text(x, v + (0.25 if v >= 0 else -0.25), f"{v:+.1f}", ha="center",
                            va="bottom" if v >= 0 else "top", fontsize=8, color=TEXT)
                    lo, hi = min(lo, v), max(hi, v)
            ax.axhline(0, color=TEXT2, linewidth=0.8, zorder=3)
            ax.set_xticks(range(len(bits_list)))
            ax.set_xticklabels([f"{b}-bit weights" for b in bits_list])
            ax.set_xlim(-0.6, len(bits_list) - 0.4)
            ax.set_title(f"{agg.SUITE_LABEL[suite]}, {'Mode 1 single shot' if mode == 'single' else 'Mode 2 agent loop'}",
                         fontsize=9)
            if ci == 0:
                ax.set_ylabel("Drop from full precision\n(percentage points)")
            if not any_data and not cfgs:
                _no_data(ax)
    pad = 0.18 * (hi - lo)
    for ax in axes.flat:
        ax.set_ylim(lo - (pad if lo < 0 else 0), hi + pad + 0.5)
    if cfgs:
        fig.legend(handles=[Patch(facecolor=MODEL_COLOR.get(c, "#888888"), label=MODEL_SHORT.get(c, c)) for c in cfgs],
                   loc="upper left", bbox_to_anchor=(0.09, 0.995), ncol=len(cfgs))
    fig.subplots_adjust(left=0.11, right=0.985, top=0.9, bottom=0.14, hspace=0.38, wspace=0.06)
    sim = S["quantization"]["simulated_memory"]
    seeds = sorted({r["seed"] for r in chosen.values()})
    cap = ("Drop = full-precision score minus quantized score for the same model and seed"
           + (f" (seed {seeds[0]})" if len(seeds) == 1 else "") + "; positive = quantization hurt. "
           "Only transformer-layer linear weights are quantized.\n"
           + ("No quantized evaluation yet." if not rows
              else ("Backend: " + (", ".join(S["quantization"]["backends"]) or "not recorded") + "."
                    + (" Round-to-nearest rows: memory savings are simulated, not realised." if sim else "")))
           + (f" Winner among C, D, E by Mode 2 solve rate: {S['winner']['config']}"
                f"{' (provisional)' if S['winner'].get('provisional') else ''}." if S["winner"]["config"] else ""))
    return _finish(fig, cap, S["fake"], out_dir, PLOT_STEMS[3])


# --------------------------------------------------------------------------- plot 5

def load_gate_by_type(results_dir: Path) -> dict[str, dict]:
    """Per gated config: g values by token type, pooled over the seeds with trace files."""
    import numpy as np

    out: dict[str, dict] = {}
    td = Path(results_dir) / "traces"
    if not td.is_dir():
        return out
    for p in sorted(td.glob("*.json")):
        if p.name.endswith(".compact.json"):
            continue
        try:
            t = json.loads(p.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            continue
        if not t.get("has_gate"):
            continue
        cid = t.get("config_id")
        e = out.setdefault(cid, {"seeds": [], "n_snippets": 0, "by_type": {}})
        e["seeds"].append(t.get("seed"))
        e["n_snippets"] = max(e["n_snippets"], len(t.get("snippets", [])))
        for s in t.get("snippets", []):
            if s.get("gate") is None:
                continue
            for ty, g in zip(s["types"], s["gate"]):
                e["by_type"].setdefault(ty, []).append(g)
    for e in out.values():
        e["stats"] = {}
        for ty, vals in e["by_type"].items():
            a = np.asarray(vals, dtype=float)
            p25, p50, p75 = np.percentile(a, [25, 50, 75])
            e["stats"][ty] = {"n": int(a.size), "mean": float(a.mean()), "p25": float(p25),
                              "p50": float(p50), "p75": float(p75)}
    return out


def plot_gate(S: dict, results_dir: Path, out_dir: Path) -> list[Path]:
    data = load_gate_by_type(results_dir)
    cfgs = [c for c in S["model_order"] if c in data]
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    types = [t for t in TOKEN_TYPES_PLOT]
    top = 0.0
    step = 0.26
    for k, cid in enumerate(cfgs):
        for i, ty in enumerate(types):
            st = data[cid]["stats"].get(ty)
            if not st:
                continue
            x = i + (k - (len(cfgs) - 1) / 2) * step
            ax.plot([x, x], [st["p25"], st["p75"]], color=MODEL_COLOR[cid], linewidth=5, alpha=0.35,
                    solid_capstyle="butt", zorder=2)
            ax.scatter([x], [st["mean"]], s=60, color=MODEL_COLOR[cid], marker=MODEL_MARKER[cid],
                       edgecolor="white", linewidth=1.2, zorder=3)
            ax.text(x, st["p75"], f"{st['mean']:.2f}", ha="center", va="bottom", fontsize=7.5, color=TEXT)
            top = max(top, st["p75"])
    labels = []
    for ty in types:
        ns = [str(data[c]["stats"][ty]["n"]) if ty in data[c]["stats"] else "0" for c in cfgs]
        labels.append(f"{ty}\n" + (f"n = {' / '.join(ns)}" if cfgs else ""))
    ax.set_xticks(range(len(types)))
    ax.set_xticklabels(labels)
    ax.set_xlim(-0.6, len(types) - 0.4)
    ax.set_ylim(0, top * 1.18 if top > 0 else 1)
    ax.axhline(0, color=AXIS, linewidth=0.8)
    ax.set_ylabel("Damp-gate value g per token\n(0 = second pass ignored)")
    ax.set_title("How much of the second pass each token type lets through")
    if cfgs:
        ax.legend(handles=[Line2D([0], [0], marker=MODEL_MARKER[c], color=_tint(MODEL_COLOR[c], 0.5), linewidth=5,
                                  markerfacecolor=MODEL_COLOR[c], markeredgecolor="white", markersize=8,
                                  label=MODEL_SHORT[c]) for c in cfgs],
                  loc="upper right", ncol=len(cfgs))
    else:
        _no_data(ax, "no gate traces yet")
    fig.subplots_adjust(left=0.115, right=0.98, top=0.92, bottom=0.25)
    src = "; ".join(f"{c}: seed{'s' if len(data[c]['seeds']) > 1 else ''} "
                    f"{', '.join(str(s) for s in sorted(data[c]['seeds']))}, {data[c]['n_snippets']} snippets"
                    for c in cfgs)
    cap = ("Marker: mean of g over tokens of that type. Bar: 25th to 75th percentile over tokens. "
           "n = tokens per model (in legend order).\n"
           "Held-out Python snippets; token types from Python's tokenize, assigned to model tokens by character "
           "overlap; 'other' = strings and comments."
           + (f"\nSource: {src}." if src else ""))
    return _finish(fig, cap, S["fake"], out_dir, PLOT_STEMS[4], axis_room=0.7)


# --------------------------------------------------------------------------- plot 6

LOSS_WINDOW = 50          # train.py's running-loss window (steps); used when a log lacks running_loss
TRAIN_SERIES = ("running_loss", "loss", "alpha", "gate_mean", "dca_u_norm", "dca_c_norm",
                "dca_abs_weight_mean")


def load_train_logs(results_dir: Path, max_points: int = 500) -> list[dict]:
    """One entry per run with a train_log.jsonl (runs/ and diverged/), thinned to `max_points`.

    Unreadable lines are skipped: a log still being written can end in a partial line.
    """
    out = []
    for sub, rx in (("runs", agg._RUN_RE), ("diverged", agg._DIVERGED_RE)):
        base = Path(results_dir) / sub
        if not base.is_dir():
            continue
        for d in sorted(base.iterdir()):
            m = rx.match(d.name) if d.is_dir() else None
            log = d / "train_log.jsonl"
            if not m or not log.exists():
                continue
            recs = []
            try:
                with open(log, "r", encoding="utf-8") as f:
                    for line in f:
                        try:
                            r = json.loads(line)
                        except ValueError:
                            continue
                        if isinstance(r, dict) and isinstance(r.get("tokens"), (int, float)):
                            recs.append(r)
            except OSError:
                continue
            if not recs:
                continue
            if not any(isinstance(r.get("running_loss"), (int, float)) for r in recs):
                win: list[float] = []
                for r in recs:
                    if isinstance(r.get("loss"), (int, float)):
                        win.append(float(r["loss"]))
                        win = win[-LOSS_WINDOW:]
                        r["running_loss"] = sum(win) / len(win)
            n = len(recs)
            stride = max(1, -(-n // max_points))
            keep = recs[::stride]
            if keep[-1] is not recs[-1]:
                keep.append(recs[-1])
            done = None
            try:
                done = json.loads((d / "train_done.json").read_text(encoding="utf-8"))
            except (OSError, ValueError):
                pass
            e = {"name": d.name, "config": m.group(1), "seed": int(m.group(2)),
                 "diverged": sub == "diverged" or bool(done and done.get("diverged")),
                 "done": done is not None, "n_steps": int(recs[-1].get("step", n)),
                 "tokens": [float(r["tokens"]) for r in keep],
                 "step": [r.get("step") for r in keep]}
            for k in TRAIN_SERIES:
                e[k] = [float(r[k]) if isinstance(r.get(k), (int, float)) and r[k] == r[k]
                        and abs(r[k]) != float("inf") else None for r in keep]
            out.append(e)
    return out


def _xy(run: dict, key: str) -> tuple[list[float], list[float]]:
    pts = [(t / 1e6, v) for t, v in zip(run["tokens"], run[key]) if v is not None]
    return [p[0] for p in pts], [p[1] for p in pts]


def _run_style(run: dict) -> dict:
    return {"color": MODEL_COLOR.get(run["config"], "#888888"),
            "linestyle": ":" if run["diverged"] else ("-" if run["seed"] == 0 else "--"),
            "linewidth": 1.5 if run["seed"] == 0 and not run["diverged"] else 1.2}


def plot_training(results_dir: Path, out_dir: Path, fake: bool = False,
                  runs: list[dict] | None = None) -> list[Path]:
    runs = load_train_logs(results_dir) if runs is None else runs
    order = {c: i for i, c in enumerate(agg.MODEL_ORDER)}
    runs = sorted(runs, key=lambda r: (order.get(r["config"], 99), r["seed"], r["diverged"]))
    fig = plt.figure(figsize=(10.5, 5.4))
    gs = fig.add_gridspec(2, 3, left=0.065, right=0.985, top=0.9, bottom=0.2, wspace=0.32, hspace=0.5)
    ax = fig.add_subplot(gs[:, :2])
    ax_g = fig.add_subplot(gs[0, 2])
    ax_d = fig.add_subplot(gs[1, 2])

    # ---- loss
    lo, hi, any_loss, x_max = None, None, False, 0.0
    for r in runs:
        x, y = _xy(r, "running_loss")
        if not x:
            continue
        any_loss = True
        x_max = max(x_max, x[-1])
        ax.plot(x, y, zorder=3 if not r["diverged"] else 2, **_run_style(r))
        label = f"{r['config']} s{r['seed']}" + (" diverged" if r["diverged"] else ("" if r["done"] else " (running)"))
        ax.annotate(label, (x[-1], y[-1]), xytext=(4, 0), textcoords="offset points", fontsize=7.5,
                    color=TEXT, va="center", ha="left")
        if r["diverged"]:
            ax.scatter([x[-1]], [y[-1]], marker="x", s=38, color=MODEL_COLOR.get(r["config"], "#888888"), zorder=4)
            continue                                    # a diverged run must not set the y range
        # the first LOSS_WINDOW steps average over fewer than LOSS_WINDOW losses: noisy, not for scaling
        steady = [v for st, v in zip(r["step"], r["running_loss"])
                  if v is not None and (st is None or st >= LOSS_WINDOW)] or y
        lo = min(steady) if lo is None else min(lo, min(steady))
        hi = max(steady) if hi is None else max(hi, max(steady))
    if any_loss:
        if lo is not None:
            pad = max(0.02, 0.12 * (hi - lo))
            ax.set_ylim(lo - pad, hi + pad)
        ax.set_xlim(0, x_max * 1.13 if x_max > 0 else 1)
    else:
        _no_data(ax, "no training logs yet")
    ax.set_title("Training loss")
    ax.set_xlabel("Training tokens processed (millions)")
    ax.set_ylabel(f"Running loss (mean of last {LOSS_WINDOW} steps, nats per token)")

    # ---- gate and DCA panels
    def small(axis, title, keys, labels, configs, empty):
        got = False
        for r in runs:
            if r["config"] not in configs:
                continue
            for key, ls in zip(keys, ("-", "--")):
                x, y = _xy(r, key)
                if not x:
                    continue
                got = True
                st = _run_style(r)
                axis.plot(x, y, color=st["color"], linestyle=":" if r["diverged"] else ls,
                          linewidth=1.3 if r["seed"] == 0 else 0.9, alpha=1.0 if r["seed"] == 0 else 0.6)
        axis.set_title(title, fontsize=9)
        axis.set_xlabel("Tokens (millions)", fontsize=8)
        if got:
            axis.set_xlim(0, x_max if x_max > 0 else None)
            axis.legend(handles=[Line2D([0], [0], color=TEXT2, linestyle=ls, linewidth=1.2, label=lb)
                                 for ls, lb in zip(("-", "--"), labels)],
                        loc="best", fontsize=7, handlelength=2.2)
        else:
            _no_data(axis, empty)
        return got

    small(ax_g, "Damp gate (C, E)", ("alpha", "gate_mean"), ("alpha (gate ceiling)", "mean g over tokens"),
          ("C", "E"), "no C or E log yet")
    small(ax_d, "DCA-lite weight norms (D, E)", ("dca_u_norm", "dca_c_norm"),
          ("||u|| (token-dependent part)", "||c|| (constant part)"), ("D", "E"), "no D or E log yet")

    cfgs = [c for c in agg.MODEL_ORDER if any(r["config"] == c for r in runs)]
    handles = [Line2D([0], [0], color=MODEL_COLOR[c], linewidth=2, label=MODEL_SHORT[c]) for c in cfgs
               if c in MODEL_COLOR]
    if handles:
        handles += [Line2D([0], [0], color=TEXT2, linestyle="-", linewidth=1.3, label="seed 0"),
                    Line2D([0], [0], color=TEXT2, linestyle="--", linewidth=1.3, label="seed 1")]
        if any(r["diverged"] for r in runs):
            handles.append(Line2D([0], [0], color=TEXT2, linestyle=":", marker="x", linewidth=1.3,
                                  label="diverged run (kept)"))
        fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.06, 0.995), ncol=len(handles),
                   handlelength=1.8, columnspacing=1.4)
    unfinished = [r["name"] for r in runs if not r["done"]]
    cap = ("Left: running training loss of every run with a log; all runs of one seed see the same sequences in "
           "the same order, so curves of one line style are directly comparable. The y axis does not start at "
           "zero and ignores diverged runs.\n"
           "Right: alpha is the trained ceiling of the damp gate and g = alpha x sigmoid(...) its per-token "
           "value (both start at 0 = second pass ignored); DCA-lite norms start at 0 = no routing. "
           "In the small panels thin lines are seed 1."
           + (f"\nStill training or stopped early: {', '.join(unfinished)}." if unfinished else ""))
    return _finish(fig, cap, fake, out_dir, PLOT_STEMS[5], axis_room=0.55)


# --------------------------------------------------------------------------- driver

def render_all(results_dir: str | os.PathLike | None = None, out_dir: str | os.PathLike | None = None,
               summary: dict | None = None, n_boot: int = 200) -> list[Path]:
    """Render the six plots. Bootstrap rows are unused here, so a small `n_boot` keeps it fast."""
    results_dir = Path(results_dir) if results_dir is not None else common.RESULTS_DIR
    out_dir = Path(out_dir) if out_dir is not None else results_dir / "plots"
    real = results_dir.resolve() == common.RESULTS_DIR.resolve()
    if not real and out_dir.resolve() == common.PLOTS_DIR.resolve():
        raise SystemExit("refusing to write into the real plots dir from a non-default results dir")
    _style()
    S = summary if summary is not None else agg.build_summary(results_dir, n_boot=n_boot)
    paths = []
    paths += plot_solve_rate(S, out_dir)
    paths += plot_speed(S, out_dir)
    paths += plot_vram_params(S, out_dir)
    paths += plot_quant(S, out_dir)
    paths += plot_gate(S, results_dir, out_dir)
    paths += plot_training(results_dir, out_dir, fake=S["fake"])
    return paths


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Render the six report plots as SVG and PNG.")
    ap.add_argument("--results-dir", default=None, help="default: results/")
    ap.add_argument("--out", "--out-dir", dest="out", default=None,
                    help="plots directory (default: <results-dir>/plots)")
    args = ap.parse_args(argv)
    for p in render_all(args.results_dir, args.out):
        print(f"wrote {p} ({p.stat().st_size / 1024:.0f} kB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

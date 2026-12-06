"""Overlap-free held-out perplexity and interleaved speed for every model.

    python scripts/phase5_metrics.py --select-only     # CPU: choose the clean windows, no model
    python scripts/phase5_metrics.py --dry-run         # CPU: list what the job would do
    python scripts/phase5_metrics.py                   # GPU queue job

Clean windows: 1,024-token held-out windows with no 32-token span found verbatim in train.bin,
selected once on CPU into data_cache/heldout_clean.json. Perplexity is exp(mean per-window loss).
Speed is the median of --rounds interleaved rounds of `lab.eval.metrics.speed`, each on a freshly
loaded model. Results go to <run dir>/metrics_v2.json after every step; reruns resume.
"""
import argparse
import datetime as _dt
import gc
import json
import math
import os
import re
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import lab.common as common  # noqa: E402  (first: pins HF caches)

import numpy as np  # noqa: E402

from lab.report import clean_windows as cw  # noqa: E402

CLEAN_NAME = "heldout_clean.json"
OUT_NAME = "metrics_v2.json"
_RUN_RE = re.compile(r"^([B-E])(?:_lr([0-9.]+))?_seed(\d+)$")


def _now() -> str:
    return _dt.datetime.now().isoformat(timespec="seconds")


def _atomic_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _read(path: Path) -> dict:
    try:
        d = json.loads(path.read_text(encoding="utf-8"))
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


# --------------------------------------------------------------------------- step 0

def _memmaps(data_dir: Path):
    meta = json.loads((data_dir / "meta.json").read_text(encoding="utf-8"))
    dtype = np.dtype(meta.get("dtype", "uint32"))
    train = np.memmap(data_dir / "train.bin", dtype=dtype, mode="r")
    held = np.memmap(data_dir / "heldout.bin", dtype=dtype, mode="r")
    return meta, train, held


def select_windows(data_dir: Path, n_max: int, seq_len: int, shingle: int, force: bool = False) -> dict:
    out = data_dir / CLEAN_NAME
    if out.exists() and not force:
        sel = json.loads(out.read_text(encoding="utf-8"))
        print(f"[phase5_metrics] {out} exists ({sel['n_windows']} windows); use --force-select to redo")
        return sel
    meta, train, held = _memmaps(data_dir)
    last = [0.0]

    def progress(done, total):
        if time.time() - last[0] > 5 or done == total:
            last[0] = time.time()
            print(f"[phase5_metrics] hashing train.bin: {done / 1e6:.0f}M / {total / 1e6:.0f}M tokens", flush=True)

    sel = cw.select(np.asarray(held), train, int(meta["eos_token_id"]), seq_len, shingle, n_max,
                    progress=progress)
    sel["created"] = _now()
    cw.write_json(sel, out)
    s = sel["stats"]
    print(f"[phase5_metrics] wrote {out}")
    print(f"  held-out {shingle}-token spans found verbatim in train.bin: {s['heldout_spans_hit']:,} of "
          f"{s['heldout_spans']:,} ({100 * s['hit_share']:.1f}%)")
    print(f"  clean windows on the fixed {seq_len}-token grid: {s['grid_windows_clean']} of {s['grid_windows']} "
          f"(of the original 64 perplexity windows: {s['original_64_windows_clean']} clean)")
    print(f"  most non-overlapping clean windows that fit at any offset: {s['max_nonoverlapping_clean_windows']}")
    print(f"  held-out files: {s['heldout_files']}; with a clean window inside the file: "
          f"{s['files_with_clean_window_inside']}; with a clean window starting in it: "
          f"{s['files_with_any_clean_window']}")
    print(f"  selected: {sel['n_windows']} windows from {sel['n_files']} distinct files "
          f"({sum(w['inside_file'] for w in sel['windows'])} inside one file)")
    print(f"  {s['seconds']} s, peak RSS {s['peak_rss_mb']} MB")
    return sel


# --------------------------------------------------------------------------- models and plan

def discover_models(runs_dir: Path) -> list[dict]:
    """A, the naive loop, then every trained run with a trainable.pt (sorted by name)."""
    models = [{"name": "A_seed0", "config": "A", "seed": 0, "run_dir": runs_dir / "A_seed0"},
              {"name": "A_naive_loop_seed0", "config": "A_naive_loop", "seed": 0,
               "run_dir": runs_dir / "A_naive_loop_seed0"}]
    if runs_dir.is_dir():
        for d in sorted(runs_dir.iterdir()):
            m = _RUN_RE.match(d.name) if d.is_dir() else None
            if m and (d / "trainable.pt").exists():
                models.append({"name": d.name, "config": m.group(1), "seed": int(m.group(3)), "run_dir": d})
    return models


def needs(model: dict, windows_id: str, rounds: int) -> dict:
    """{"ppl": bool, "speed": [round numbers still missing]}"""
    cur = _read(model["run_dir"] / OUT_NAME)
    ppl = not (isinstance(cur.get("perplexity_clean"), (int, float)) and cur.get("windows_id") == windows_id)
    have = len(cur.get("speed_rounds") or [])
    return {"ppl": ppl, "speed": list(range(have + 1, rounds + 1))}


def print_plan(models: list[dict], windows_id: str, rounds: int, n_windows: int) -> int:
    todo = 0
    print(f"[phase5_metrics] {len(models)} models, {n_windows} clean windows (id {windows_id}), {rounds} speed rounds")
    for m in models:
        nd = needs(m, windows_id, rounds)
        parts = (["clean perplexity"] if nd["ppl"] else []) + [f"speed round {r}" for r in nd["speed"]]
        todo += len(parts)
        print(f"  {m['name']:22s} config {m['config']:13s} seed {m['seed']}  -> "
              + (", ".join(parts) if parts else "nothing (complete)")
              + f"   [{(m['run_dir'] / OUT_NAME).as_posix()}]")
    return todo


# --------------------------------------------------------------------------- measurements

def window_losses(model, sequences) -> list[float]:
    """Mean next-token loss per window, batch 1. `sequences`: [n, T]."""
    import torch

    out = []
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            for i in range(sequences.shape[0]):
                ids = sequences[i:i + 1]
                loss = float(model.forward(ids, labels=ids).loss.float())
                if not math.isfinite(loss):
                    raise RuntimeError(f"non-finite loss on window {i}")
                out.append(loss)
    finally:
        model.train(was_training)
    return out


def summarise_speed(cur: dict, rounds: int) -> None:
    vals = [r["tokens_per_sec"] for r in cur.get("speed_rounds") or []]
    cur["tokens_per_sec_rounds"] = vals
    cur["n_speed_rounds"] = len(vals)
    if vals:
        cur["tokens_per_sec_min"], cur["tokens_per_sec_max"] = min(vals), max(vals)
    if len(vals) >= rounds:
        cur["tokens_per_sec_median"] = statistics.median(vals)
    else:
        cur.pop("tokens_per_sec_median", None)       # no median of too few rounds


def run_model(model: dict, do_ppl: bool, speed_round: int | None, sequences, sel: dict, windows_id: str,
              rounds: int, loader=None, speed_fn=None) -> dict:
    """Load one model, do the requested steps, save after each, free the model."""
    import torch

    if loader is None:
        from lab.eval.run_eval import load_model

        def loader(config, seed, run_dir):
            return load_model(config, seed, run_dir, None, False)
    if speed_fn is None:
        from lab.eval.metrics import speed as speed_fn

    path = model["run_dir"] / OUT_NAME
    t0 = time.time()
    m = loader(model["config"], model["seed"], model["run_dir"])
    print(f"[phase5_metrics] {model['name']}: loaded in {time.time() - t0:.1f}s", flush=True)
    try:
        cur = _read(path)
        cur.update({"schema_version": 1, "config_id": model["config"], "seed": model["seed"],
                    "run_dir": model["run_dir"].as_posix()})
        if speed_round is not None:
            t1 = time.time()
            sp = speed_fn(m, details=True)
            cur.setdefault("speed_rounds", []).append({
                "round": speed_round, "tokens_per_sec": sp["tokens_per_sec"], "exact": sp["exact"],
                "seconds": round(sum(sp["seconds"]), 2), "measured_at": _now()})
            summarise_speed(cur, rounds)
            _atomic_json(path, cur)
            print(f"[phase5_metrics] {model['name']}: speed round {speed_round}: "
                  f"{sp['tokens_per_sec']:.2f} tok/s ({time.time() - t1:.0f}s)", flush=True)
        if do_ppl:
            t1 = time.time()
            losses = window_losses(m, sequences)
            mean = sum(losses) / len(losses)
            cur.update({"perplexity_clean": math.exp(mean), "clean_mean_loss": mean, "n_windows": len(losses),
                        "window_losses": losses, "windows_id": windows_id, "seq_len": sel["seq_len"],
                        "shingle": sel["shingle"], "perplexity_measured_at": _now()})
            _atomic_json(path, cur)
            print(f"[phase5_metrics] {model['name']}: clean perplexity {math.exp(mean):.4f} over "
                  f"{len(losses)} windows ({time.time() - t1:.0f}s)", flush=True)
        return cur
    finally:
        del m
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def run_all(models: list[dict], sequences, sel: dict, rounds: int, loader=None, speed_fn=None) -> None:
    wid = cw.windows_id(sel)
    for rnd in range(1, rounds + 1):
        for model in models:
            nd = needs(model, wid, rounds)
            do_speed = rnd in nd["speed"] and (not nd["speed"] or nd["speed"][0] == rnd)
            do_ppl = nd["ppl"] and rnd == 1
            if not do_speed and not do_ppl:
                continue
            run_model(model, do_ppl, rnd if do_speed else None, sequences, sel, wid, rounds, loader, speed_fn)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--select-only", action="store_true", help="CPU: choose the clean windows and stop")
    ap.add_argument("--force-select", action="store_true", help="redo the selection even if the file exists")
    ap.add_argument("--dry-run", action="store_true", help="list what would be done; no GPU, no model")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--n-windows", type=int, default=cw.DEFAULT_N_MAX)
    ap.add_argument("--seq-len", type=int, default=cw.DEFAULT_SEQ_LEN)
    ap.add_argument("--shingle", type=int, default=cw.DEFAULT_SHINGLE)
    ap.add_argument("--data-dir", default=str(common.DATA_DIR))
    ap.add_argument("--runs-dir", default=str(common.RUNS_DIR))
    ap.add_argument("--only", default=None, help="comma-separated run names (e.g. A_seed0,B_seed0)")
    a = ap.parse_args(argv)
    data_dir, runs_dir = Path(a.data_dir), Path(a.runs_dir)

    if a.select_only:
        select_windows(data_dir, a.n_windows, a.seq_len, a.shingle, force=a.force_select)
        return 0

    clean_path = data_dir / CLEAN_NAME
    models = discover_models(runs_dir)
    if a.only:
        keep = {x for x in a.only.split(",") if x}
        models = [m for m in models if m["name"] in keep]
    if not clean_path.exists():
        msg = f"{clean_path} not found: run `python scripts/phase5_metrics.py --select-only` first (CPU)"
        if a.dry_run:
            print("[phase5_metrics] " + msg)
            print_plan(models, "none", a.rounds, 0)
            return 0
        raise SystemExit(msg)
    _meta, _train, held = _memmaps(data_dir)
    windows, sel = cw.load_windows(clean_path, np.asarray(held))
    wid = cw.windows_id(sel)
    todo = print_plan(models, wid, a.rounds, windows.shape[0])
    if a.dry_run:
        print(f"[phase5_metrics] dry run: {todo} steps to do, nothing executed")
        return 0
    if todo == 0:
        print("[phase5_metrics] nothing to do")
        return 0

    import torch

    sequences = torch.from_numpy(windows)
    with common.gpu_lock():
        run_all(models, sequences, sel, a.rounds)
    print("[phase5_metrics] done")
    return 0


if __name__ == "__main__":
    sys.exit(main())

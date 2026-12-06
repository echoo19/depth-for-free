"""Shared helpers for the extra experiments: paths, JSON, winner resolution, model loading,
self-checks, the evaluation writer and the training wrapper. Writes under results/extras/ only.
"""
from __future__ import annotations

import lab.common as common  # first: pins HF caches

import datetime as _dt
import json
import math
import os
import shutil
import time
from pathlib import Path

EXTRAS_DIR = common.RESULTS_DIR / "extras"
RESOLVED_PATH = EXTRAS_DIR / "resolved.json"
SUITES = ["humaneval", "mbpp_test"]
MODES = ["single", "agent"]
MAIN_SEEDS = (0, 1)
CANDIDATES = ["C", "D", "E"]


def now() -> str:
    return _dt.datetime.now().isoformat(timespec="seconds")


def atomic_json(path: Path, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def read_json(path: Path, default=None):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def plan_lock() -> dict:
    return json.loads((common.ROOT / "PLAN_LOCK.json").read_text(encoding="utf-8"))


def prompts_hash() -> str:
    from lab.eval import prompts as P
    return P.prompts_hash()


def log(tag: str, msg: str) -> None:
    print(f"[{tag}] {msg}", flush=True)


# --------------------------------------------------------------------------- winner / top two

def pooled_agent_scores(runs_dir: Path | None = None, seeds=MAIN_SEEDS) -> dict:
    """Pooled Mode 2 solve rate of C, D, E over both suites, averaged over the main seeds.
    Seed 2 is ignored so queueing it cannot change which models the extras target."""
    runs_dir = Path(runs_dir) if runs_dir else common.RUNS_DIR
    out = {}
    for c in CANDIDATES:
        per_seed, n_tasks = {}, None
        for s in seeds:
            passed, ok = [], True
            for suite in SUITES:
                d = read_json(runs_dir / f"{c}_seed{s}" / f"eval_{suite}_agent.json")
                if not d or "per_task" not in d:
                    ok = False
                    break
                passed += [bool(r["passed"]) for r in d["per_task"].values()]
            if ok and passed:
                per_seed[int(s)] = sum(passed) / len(passed)
                n_tasks = len(passed)
        if per_seed:
            out[c] = {"mean": sum(per_seed.values()) / len(per_seed), "per_seed": per_seed, "n_tasks": n_tasks}
    return out


def rank(scores: dict) -> list[str]:
    """Best first; exact ties go to the earlier letter."""
    return sorted(scores, key=lambda c: (-round(scores[c]["mean"], 12), c))


def resolve(runs_dir: Path | None = None, path: Path | None = None, results_dir: Path | None = None) -> dict:
    """Winner and top two of C, D, E, resolved once and then read back from resolved.json so all
    extras agree. Cross-checked against `lab.report.aggregate` when available."""
    path = Path(path) if path else RESOLVED_PATH
    cur = read_json(path)
    if cur and cur.get("ranking"):
        return cur
    scores = pooled_agent_scores(runs_dir)
    if not scores:
        raise SystemExit("cannot resolve the winner: no complete Mode 2 evaluation (both suites) for any of "
                         "C, D, E under results/runs/. Run the main plan first.")
    ranking = rank(scores)
    res = {
        "rule": "pooled Mode 2 solve rate over HumanEval + MBPP test, mean over the available main seeds "
                "(0, 1); exact ties to the earlier letter (same rule as scripts/phase5_jobs.py)",
        "resolved_at": now(), "scores": scores, "ranking": ranking, "winner": ranking[0],
        "top_two": ranking[:2],
        "provisional": any(sorted(scores.get(c, {}).get("per_seed", {})) != list(MAIN_SEEDS) for c in CANDIDATES),
        "selected_post_hoc_on_test_results": True,
    }
    try:
        from lab.report import aggregate as agg
        S = agg.build_summary(results_dir or common.RESULTS_DIR, n_boot=200)
        res["aggregate_winner"] = S["winner"].get("config")
        res["aggregate_winner_scores"] = S["winner"].get("scores")
        if res["aggregate_winner"] != res["winner"]:
            res["note"] = ("lab.report.aggregate names a different winner (it averages over every seed on "
                           "disk, including seed 2 if present); the extras use the main-seed ranking above")
    except Exception as e:  # noqa: BLE001  (the cross-check must never block a job)
        res["aggregate_winner_error"] = f"{type(e).__name__}: {e}"
    if len(ranking) < 2:
        res["note_top_two"] = "fewer than two of C, D, E have Mode 2 results"
    atomic_json(path, res)
    log("extras", f"resolved winner {res['winner']}, top two {res['top_two']} "
                  f"(scores {({c: round(v['mean'], 4) for c, v in scores.items()})}) -> {path}")
    return res


def main_lr_scale(config: str) -> float:
    m = read_json(common.RESULTS_DIR / f"lr_scale_{config}.json")
    return float(m["lr_scale"]) if m and "lr_scale" in m else 1.0


# --------------------------------------------------------------------------- models and data

def free_model(model) -> None:
    import gc

    import torch
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def load_trained(model, run_dir: Path, name: str = "trainable.pt"):
    import torch
    path = Path(run_dir) / name
    if not path.exists():
        raise SystemExit(f"{path} not found")
    model.load_trainable_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
    model.eval()
    return model


def clean_windows(n: int | None = None):
    """(LongTensor [n, 1024], windows_id): the saved overlap-free held-out windows. Never re-selects."""
    import numpy as np
    import torch

    from lab.data.loader import _memmap
    from lab.report import clean_windows as cw
    path = common.DATA_DIR / "heldout_clean.json"
    if not path.exists():
        raise SystemExit(f"{path} not found: run `python scripts/phase5_metrics.py --select-only` first (CPU)")
    windows, sel = cw.load_windows(path, np.asarray(_memmap("heldout.bin")))
    wid = cw.windows_id(sel)
    if n is not None:
        windows = windows[:n]
        wid = f"{wid}[:{n}]"
    return torch.from_numpy(windows), wid


def window_losses(model, sequences) -> list[float]:
    """Mean next-token loss per window, batch 1."""
    import torch
    out = []
    was = model.training
    model.eval()
    try:
        with torch.no_grad():
            for i in range(sequences.shape[0]):
                ids = sequences[i:i + 1]
                loss = float(model.forward(ids, labels=ids).loss.float())
                out.append(loss)      # may be inf/nan; caller decides
    finally:
        model.train(was)
    return out


def ppl_from_losses(losses: list[float]) -> float | None:
    if not losses or not all(math.isfinite(v) for v in losses):
        return None
    m = sum(losses) / len(losses)
    return math.exp(m) if m < 700 else float("inf")


def clean_ppl_record(model, n: int | None = None) -> dict:
    seqs, wid = clean_windows(n)
    losses = window_losses(model, seqs)
    ppl = ppl_from_losses(losses)
    return {"perplexity_clean": ppl, "clean_mean_loss": (sum(losses) / len(losses)) if ppl is not None else None,
            "n_windows": len(losses), "windows_id": wid, "seq_len": int(seqs.shape[1]), "window_losses": losses}


def check_tokenizer_matches_corpus(model) -> dict:
    """Another model id may reuse the tokenized corpus only if its tokenizer is the same."""
    from lab.data.loader import load_meta
    meta = load_meta()
    tok = model.tokenizer
    probe = "def add(a, b):\n    \"\"\"Add two numbers.\"\"\"\n    return a + b  # résumé ✓\n"
    info = {"corpus_tokenizer": meta.get("tokenizer") or meta.get("tokenizer_id") or meta.get("model_id"),
            "model_id": model.model_id, "vocab_size": len(tok), "eos_token_id": tok.eos_token_id,
            "corpus_eos_token_id": meta.get("eos_token_id")}
    if meta.get("eos_token_id") is not None and int(meta["eos_token_id"]) != tok.eos_token_id:
        raise SystemExit(f"tokenizer mismatch: corpus EOS {meta['eos_token_id']} vs model EOS {tok.eos_token_id}")
    ref_id = info["corpus_tokenizer"] if isinstance(info["corpus_tokenizer"], str) else common.PRIMARY_MODEL
    if ref_id != model.model_id:
        from transformers import AutoTokenizer
        ref = AutoTokenizer.from_pretrained(ref_id)
        if ref.get_vocab() != tok.get_vocab() or ref(probe)["input_ids"] != tok(probe)["input_ids"]:
            raise SystemExit(f"tokenizer of {model.model_id} differs from the corpus tokenizer {ref_id}")
        info["same_vocab_as"] = ref_id
    return info


# --------------------------------------------------------------------------- self-checks

def identity_check(model, tag: str, tol: float = 1e-2) -> float:
    """Wrapper logits vs plain HF forward at init (zero-init LoRA-B / gates / DCA add nothing)."""
    import torch
    text = ("def fib(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n    a, b = 0, 1\n"
            "    for _ in range(n):\n        a, b = b, a + b\n    return a\n\n\nclass Stack:\n"
            "    def __init__(self):\n        self.items = []\n")
    ids = model.tokenizer(text, return_tensors="pt")["input_ids"].to(model.device)
    was = model.training
    model.eval()
    with torch.no_grad():
        ref = model.hf(input_ids=ids).logits.float()
        got = model(ids).logits.float()
    model.train(was)
    diff = float((ref - got).abs().max())
    log(tag, f"self-check identity at init: max |logit diff| vs plain HF = {diff:.3g} (tolerance {tol})")
    if not (diff <= tol):
        raise SystemExit(f"[{tag}] SELF-CHECK FAILED: model is not the base model at init (diff {diff})")
    return diff


def first_batches(suite: str, tokenizer, n_batches: int = 2):
    """Tasks of the first `n_batches` batches of a full-suite run, in suite order. Generation sorts
    by prompt length, so these reproduce the main run's batches and left-padding."""
    from lab.eval import prompts as P
    from lab.eval.suites import load_suite
    tasks = load_suite(suite)
    lengths = [len(tokenizer(t["prompt"], add_special_tokens=False)["input_ids"]) for t in tasks]
    order = sorted(range(len(tasks)), key=lambda i: -lengths[i])
    keep = sorted(order[: n_batches * P.EVAL_BATCH_SIZE])
    return [tasks[i] for i in keep]


def reproduce_check(model, main_run_dir: Path, tag: str, suite: str = "humaneval", n_batches: int = 2,
                    min_match: float = 0.9) -> dict:
    """Greedy Mode 1 first attempts of the first batches must match the main run's saved ones."""
    from lab.eval.generate import generate_completions
    saved = read_json(Path(main_run_dir) / f"eval_{suite}_single.json")
    if not saved:
        raise SystemExit(f"[{tag}] SELF-CHECK impossible: {main_run_dir}/eval_{suite}_single.json missing")
    if saved.get("prompts_hash") != prompts_hash():
        raise SystemExit(f"[{tag}] SELF-CHECK FAILED: main-run prompts_hash differs from lab/eval/prompts.py")
    tasks = first_batches(suite, model.tokenizer, n_batches)
    t0 = time.time()
    got = generate_completions(model, [t["prompt"] for t in tasks])
    want = [saved["per_task"][t["task_id"]]["completions"][0] for t in tasks]
    same = sum(a == b for a, b in zip(got, want))
    rec = {"suite": suite, "n": len(tasks), "identical": same, "seconds": round(time.time() - t0, 1),
           "mismatched_tasks": [t["task_id"] for t, a, b in zip(tasks, got, want) if a != b]}
    log(tag, f"self-check reproduce main run: {same}/{len(tasks)} first-attempt completions identical "
             f"({rec['seconds']} s)")
    if same < min_match * len(tasks):
        raise SystemExit(f"[{tag}] SELF-CHECK FAILED: only {same}/{len(tasks)} completions match "
                         f"{main_run_dir} (need {min_match:.0%})")
    return rec


def ppl_check(model, main_run_dir: Path, tag: str, rel_tol: float = 2e-3) -> dict | None:
    """Perplexity on the original 64 windows against the main run's metrics.json."""
    from lab.eval.metrics import perplexity
    saved = read_json(Path(main_run_dir) / "metrics.json")
    if not saved or "perplexity" not in saved:
        log(tag, f"self-check perplexity skipped: no metrics.json in {main_run_dir}")
        return None
    got = perplexity(model)
    rel = abs(got - saved["perplexity"]) / saved["perplexity"]
    log(tag, f"self-check perplexity: {got:.5f} vs main run {saved['perplexity']:.5f} (rel diff {rel:.2e})")
    if rel > rel_tol:
        raise SystemExit(f"[{tag}] SELF-CHECK FAILED: perplexity {got} != main run {saved['perplexity']}")
    return {"perplexity_64": got, "main_run": saved["perplexity"], "rel_diff": rel}


# --------------------------------------------------------------------------- evaluation writer

def _valid(path: Path) -> bool:
    return read_json(path) is not None


def eval_parts(model, out_dir: Path, record: dict, suites=SUITES, modes=MODES, tag: str = "extras",
               annotate=None, limit: int | None = None) -> None:
    """Write eval_<suite>_<mode>.json (main format plus an "extras" record), skipping existing
    files. `annotate(result)` may add fields before the write. Caller holds the GPU lock."""
    from lab.eval import evaluate
    out_dir = Path(out_dir)
    for s in suites:
        for m in modes:
            # `limit` is dev only; the file name says so
            path = out_dir / (f"eval_{s}_{m}.json" if limit is None else f"eval_{s}_{m}_limit{limit}.json")
            if _valid(path):
                log(tag, f"skip {path.relative_to(common.ROOT) if path.is_relative_to(common.ROOT) else path} (exists)")
                continue
            t0 = time.time()
            if hasattr(model, "reset_exit_counts"):
                model.reset_exit_counts()
            res = evaluate(model, m, s, limit=limit, log=lambda msg, s=s, m=m: log(tag, f"{s}/{m}: {msg}"))
            res.update({"quant_bits": None, "limit": limit, "model_source": "lab.extras",
                        "model_id": getattr(model, "model_id", None), "extras": dict(record),
                        "layer_passes": int(model.layer_passes_per_token)})
            if annotate is not None:
                annotate(res)
            atomic_json(path, res)
            log(tag, f"{out_dir.name}/{path.name}: score {res['score']:.4f} "
                     f"({sum(r['passed'] for r in res['per_task'].values())}/{res['n_tasks']}), "
                     f"{time.time() - t0:.0f}s")


def ppl_part(model, out_dir: Path, record: dict, tag: str = "extras", with_64: bool = True) -> dict:
    """metrics_clean.json: perplexity on the overlap-free windows (and on the original 64)."""
    from lab.eval.metrics import perplexity
    path = Path(out_dir) / "metrics_clean.json"
    cur = read_json(path)
    if cur and cur.get("n_windows"):
        return cur
    rec = clean_ppl_record(model)
    if with_64:
        try:
            rec["perplexity_64"] = perplexity(model)
        except (ValueError, OverflowError):
            rec["perplexity_64"] = None
    rec.update({"extras": dict(record), "layer_passes": int(model.layer_passes_per_token),
                "added_params": int(model.added_param_count()), "model_id": model.model_id,
                "prompts_hash": prompts_hash()})
    atomic_json(path, rec)
    log(tag, f"{Path(out_dir).name}/metrics_clean.json: clean ppl {rec['perplexity_clean']}, "
             f"64-window ppl {rec.get('perplexity_64')}")
    return rec


def metrics_part(model, out_dir: Path, record: dict, tag: str = "extras") -> None:
    """metrics.json in the main runs' format (speed, peak VRAM, 64-window perplexity)."""
    from lab.eval.metrics import compute_metrics
    path = Path(out_dir) / "metrics.json"
    if _valid(path):
        return
    met = compute_metrics(model)
    met.update({"extras": dict(record), "model_id": model.model_id, "prompts_hash": prompts_hash()})
    atomic_json(path, met)
    log(tag, f"{Path(out_dir).name}/metrics.json: ppl {met['perplexity']:.4f}, {met['tokens_per_sec']:.1f} tok/s")


def standard_eval(model, out_dir: Path, record: dict, tag: str = "extras") -> None:
    """Metrics, clean perplexity, both modes, both suites."""
    metrics_part(model, out_dir, record, tag)
    ppl_part(model, out_dir, record, tag, with_64=False)
    eval_parts(model, out_dir, record, tag=tag)


# --------------------------------------------------------------------------- training wrapper

def train_extra(config_id: str, seed: int, tokens: int, out_dir: Path, tag: str, start_lr_scale: float = 1.0,
                halfway: bool = False, **overrides) -> dict:
    """The main trainer plus the divergence rule: on divergence at lr_scale 1.0, move the run to
    diverged/, halve the rates and rerun once (remembered in <out_dir>.lr_scale.json).
    halfway=True first trains to half the steps, saves half/trainable.pt, then resumes."""
    import torch

    from lab.train.train import EXIT_DIVERGED, SimulatedCrash, train
    out_dir = Path(out_dir)
    marker = out_dir.with_name(out_dir.name + ".lr_scale.json")
    m = read_json(marker)
    lr_scale = float(m["lr_scale"]) if m else float(start_lr_scale)

    def once(scale: float) -> dict:
        if halfway and not (out_dir / "train_done.json").exists():
            half_path = out_dir / "half" / "trainable.pt"
            if not half_path.exists():
                hp_seq, hp_eff = int(overrides.get("seq_len", 1024)), int(overrides.get("eff_batch", 16))
                half = (int(tokens) // (hp_eff * hp_seq)) // 2
                ck_path = out_dir / "checkpoint.pt"

                def ck_step():
                    if not ck_path.exists():
                        return None
                    return torch.load(ck_path, map_location="cpu", weights_only=False)

                ck = ck_step()
                if ck is None or ck["step"] < half:
                    del ck
                    try:
                        d = train(config_id, seed, tokens, out_dir, lr_scale=scale, ckpt_every_steps=half,
                                  stop_after_steps=half, **overrides)
                        if d.get("diverged"):
                            return d
                    except SimulatedCrash:
                        pass
                    ck = ck_step()
                if ck is None or ck["step"] != half:
                    raise SystemExit(f"[{tag}] halfway checkpoint not at step {half} "
                                     f"(found {None if ck is None else ck['step']}); refusing to guess")
                half_path.parent.mkdir(parents=True, exist_ok=True)
                tmp = half_path.with_name(half_path.name + ".tmp")
                torch.save(ck["trainable"], tmp)
                os.replace(tmp, half_path)
                atomic_json(half_path.with_name("half.json"), {"step": half, "gpu_seconds": ck["gpu_seconds"],
                                                              "tokens": half * hp_eff * hp_seq, "lr_scale": scale})
                log(tag, f"halfway parameters saved at step {half} -> {half_path}")
                del ck
        return train(config_id, seed, tokens, out_dir, lr_scale=scale, **overrides)

    done = once(lr_scale)
    if not done.get("diverged"):
        return done
    if lr_scale != 1.0:
        log(tag, "diverged again at halved learning rates; giving up on this run")
        raise SystemExit(EXIT_DIVERGED)
    keep = out_dir.parent / "diverged" / f"{out_dir.name}_lr1.0"
    keep.parent.mkdir(parents=True, exist_ok=True)
    if keep.exists():
        shutil.rmtree(keep)
    shutil.move(str(out_dir), str(keep))
    atomic_json(marker, {"lr_scale": 0.5, "reason": done.get("divergence_reason"), "steps": done.get("steps"),
                         "diverged_run_kept_at": str(keep), "time": now()})
    log(tag, f"{config_id} seed {seed} diverged ({done.get('divergence_reason')}); rerunning once with lr_scale 0.5")
    done = once(0.5)
    if done.get("diverged"):
        raise SystemExit(EXIT_DIVERGED)
    return done

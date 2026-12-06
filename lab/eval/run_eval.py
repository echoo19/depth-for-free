"""Evaluation CLI used by the job queue, one process per evaluated model.

    python -m lab.eval.run_eval --config C --seed 0 [--run-dir results/runs/C_seed0]
        [--suites humaneval,mbpp_test] [--modes single,agent] [--metrics] [--limit N]
        [--quant-bits 8] [--quant-backend auto|bnb|rtn] [--out-dir DIR] [--batch-size 8] [--adapter]

Writes `eval_<suite>_<mode>.json` and (with --metrics) `metrics.json` atomically; existing
files are skipped, so a crashed job resumes. --limit adds a `_limit<N>` suffix.
--quant-bits writes to results/quant/<config>_seed<k>_<bits>bit and records the backend actually
used; results from different backends are never mixed in one dir.
"""
from __future__ import annotations

import lab.common as common  # first: pins HF caches

import argparse
import json
import os
import sys
import time
from pathlib import Path


def atomic_write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _valid_json(path: Path) -> bool:
    try:
        json.loads(path.read_text(encoding="utf-8"))
        return True
    except (OSError, ValueError):
        return False


def default_out_dir(config: str, seed: int, quant_bits: int | None, run_dir: Path | None) -> Path:
    if quant_bits:
        return common.QUANT_DIR / f"{config}_seed{seed}_{quant_bits}bit"
    return run_dir if run_dir is not None else common.run_dir(config, seed)


def load_model(config: str, seed: int, run_dir: Path, quant_bits: int | None, adapter: bool):
    """Build the model (GPU lock must be held) and load trained parameters when needed."""
    if adapter:
        if config != "A" or quant_bits:
            raise SystemExit("--adapter only supports config A without quantization")
        from lab.eval._hf_adapter import HFAdapter

        return HFAdapter()
    import torch

    from lab.model import build_model

    # Build (quantizes the frozen base) then load trained params: quantization only replaces
    # base linears, so trainable.pt names are unchanged (the strict load checks). Trained params
    # are never quantized.
    model = build_model(config, seed, quant_bits=quant_bits) if quant_bits else build_model(config, seed)
    if quant_bits and not getattr(model, "quant_info", None):
        raise SystemExit("--quant-bits given but the model reports no quant_info: not quantized")
    if config in common.TRAINED_IDS:
        path = run_dir / "trainable.pt"
        if not path.exists():
            raise SystemExit(f"{path} not found: config {config} needs trained parameters")
        state = torch.load(path, map_location="cpu", weights_only=True)
        model.load_trainable_state_dict(state, strict=True)
    model.eval()
    return model


def quant_fields(model, quant_bits: int | None) -> dict:
    """From what quantization actually did."""
    if not quant_bits:
        return {}
    qi = getattr(model, "quant_info", None) or {}
    if qi.get("bits") != quant_bits:
        raise SystemExit(f"model.quant_info {qi.get('bits')!r} bit does not match --quant-bits {quant_bits}")
    return {"quant_backend": qi.get("backend"), "quant_bits": int(quant_bits),
            "simulated_memory": qi.get("simulated_memory")}


def existing_quant_backends(out_dir: Path) -> dict[str, str]:
    """{file name: quant_backend} for result files already in a quantized out dir."""
    found = {}
    if out_dir.is_dir():
        for p in sorted(out_dir.glob("*.json")):
            try:
                b = json.loads(p.read_text(encoding="utf-8")).get("quant_backend")
            except (OSError, ValueError, AttributeError):
                continue
            if b:
                found[p.name] = str(b)
    return found


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, choices=common.CONFIG_IDS)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--run-dir", default=None)
    ap.add_argument("--suites", default="humaneval,mbpp_test")
    ap.add_argument("--modes", default="single,agent")
    ap.add_argument("--metrics", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--quant-bits", type=int, default=None, choices=[4, 8])
    ap.add_argument("--quant-backend", default=None, choices=["auto", "bnb", "rtn"],
                    help="with --quant-bits: force the backend (default auto = bitsandbytes if it "
                         "works, else round-to-nearest for the whole model)")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--batch-size", type=int, default=None,
                    help="development only; default is prompts.EVAL_BATCH_SIZE, the fixed constant")
    ap.add_argument("--adapter", action="store_true",
                    help="development only: plain HF model instead of lab.model (config A)")
    args = ap.parse_args(argv)

    from lab.eval.suites import SUITE_NAMES

    suites = [s for s in args.suites.split(",") if s]
    modes = [m for m in args.modes.split(",") if m]
    for s in suites:
        if s not in SUITE_NAMES:
            raise SystemExit(f"unknown suite {s!r}; expected one of {SUITE_NAMES}")
    for m in modes:
        if m not in ("single", "agent"):
            raise SystemExit(f"unknown mode {m!r}")

    run_dir = Path(args.run_dir) if args.run_dir else common.run_dir(args.config, args.seed)
    out_dir = Path(args.out_dir) if args.out_dir else default_out_dir(
        args.config, args.seed, args.quant_bits, Path(args.run_dir) if args.run_dir else None)
    suffix = f"_limit{args.limit}" if args.limit is not None else ""

    parts = [(s, m, out_dir / f"eval_{s}_{m}{suffix}.json") for s in suites for m in modes]
    todo = [(s, m, p) for s, m, p in parts if not _valid_json(p)]
    for s, m, p in parts:
        if (s, m, p) not in todo:
            print(f"[run_eval] skip {p.name} (exists)", flush=True)
    metrics_path = out_dir / "metrics.json"
    need_metrics = args.metrics and not _valid_json(metrics_path)
    if args.metrics and not need_metrics:
        print("[run_eval] skip metrics.json (exists)", flush=True)
    if not todo and not need_metrics:
        print("[run_eval] nothing to do", flush=True)
        return 0

    from lab.eval import evaluate

    if args.quant_backend:
        if not args.quant_bits:
            raise SystemExit("--quant-backend needs --quant-bits")
        os.environ["LAB_QUANT_BACKEND"] = args.quant_backend   # read by quantize_model_

    t_start = time.time()
    with common.gpu_lock():
        model = load_model(args.config, args.seed, run_dir, args.quant_bits, args.adapter)
        print(f"[run_eval] model {args.config} seed {args.seed} loaded in {time.time() - t_start:.1f}s",
              flush=True)
        qf = quant_fields(model, args.quant_bits)
        if qf:
            qi = model.quant_info
            print(f"[run_eval] quantized: backend {qf['quant_backend']}, {qf['quant_bits']} bit, "
                  f"{qi.get('n_modules')} modules, simulated_memory {qf['simulated_memory']}, "
                  f"fallback {qi.get('fallback')}, bnb: {qi.get('bnb_message')!r}, "
                  f"self-test {qi.get('self_test')}", flush=True)
            other = {n: b for n, b in existing_quant_backends(out_dir).items() if b != qf["quant_backend"]}
            if other:
                raise SystemExit(f"{out_dir} already holds results from another quantization backend "
                                 f"({other}); this run used {qf['quant_backend']!r}. Refusing to mix: "
                                 "move the old files away or force --quant-backend.")
        if need_metrics:
            from lab.eval.metrics import compute_metrics

            t0 = time.time()
            metrics = compute_metrics(model)
            if qf:
                qi = model.quant_info
                metrics.update(qf)
                metrics["quant_info"] = {k: qi.get(k) for k in (
                    "requested_backend", "fallback", "bnb_message", "n_modules", "n_params", "scope",
                    "group_size", "self_test", "max_abs_err", "mean_abs_err") if k in qi}
            atomic_write_json(metrics_path, metrics)
            print(f"[run_eval] metrics.json: ppl {metrics['perplexity']:.4f}, "
                  f"{metrics['tokens_per_sec']:.1f} tok/s, {metrics['peak_vram_mb']:.0f} MiB "
                  f"({time.time() - t0:.1f}s)", flush=True)
        for s, m, path in todo:
            t0 = time.time()
            result = evaluate(model, m, s, limit=args.limit, batch_size=args.batch_size,
                              log=lambda msg, s=s, m=m: print(f"[run_eval] {s}/{m}: {msg}", flush=True))
            result["quant_bits"] = args.quant_bits
            if qf:
                result.update(qf)
            result["limit"] = args.limit
            result["model_source"] = "hf_adapter" if args.adapter else "lab.model"
            atomic_write_json(path, result)
            print(f"[run_eval] {path.name}: score {result['score']:.4f} "
                  f"({sum(r['passed'] for r in result['per_task'].values())}/{result['n_tasks']}), "
                  f"mean attempts {result['mean_attempts']:.2f}, {time.time() - t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

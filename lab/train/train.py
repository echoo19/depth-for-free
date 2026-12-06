"""Resumable continued-training loop, same settings for B, C, D, E.

    python -m lab.train.train --config B --seed 0 --tokens 40000000 --out results/runs/B_seed0

The trajectory depends only on (config, seed, step) plus checkpoint.pt, so rerunning the same
command after a crash continues exactly.
"""
from __future__ import annotations

import lab.common as common

import argparse
import collections
import gc
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

EXIT_DIVERGED = 3

DEFAULTS = dict(
    seq_len=1024,
    eff_batch=16,
    # fastest setting that fits E on the 12 GB card (6.4 GB peak; 2 hits 9.8 GB)
    micro_batch=1,
    grad_ckpt=False,
    lr_lora=1e-4,
    lr_new=1e-3,
    lr_scale=1.0,              # multiplies both LRs (halved on rerun after divergence)
    warmup_steps=200,
    min_lr_frac=0.1,
    betas=(0.9, 0.95),
    weight_decay=0.0,
    adam_eps=1e-8,
    grad_clip=1.0,
    ckpt_minutes=30.0,
    ckpt_every_steps=None,
    log_every=1,
    print_every=10,
    divergence_window=50,      # running loss over the last 50 steps
    divergence_ref_step=200,
    divergence_factor=2.0,
    model_id=None,             # None -> lab.common.MODEL_ID
    device="cuda",
    data_dir=None,
    stop_after_steps=None,     # testing: simulated crash
    model_factory=None,        # testing: callable(config_id, seed) -> model
    sequences=None,            # testing: LongTensor [n, T] cycled instead of the corpus
)
# These don't affect the trajectory, so resume may change them.
_RESUME_FREE = {"ckpt_minutes", "ckpt_every_steps", "log_every", "print_every", "stop_after_steps",
                "data_dir"}
_NOT_SERIALISED = {"model_factory", "sequences"}


class SimulatedCrash(RuntimeError):
    """stop_after_steps test hook: dies without a final save."""


def lr_factor(step: int, total_steps: int, warmup_steps: int, min_frac: float = 0.1) -> float:
    """Linear warmup, then cosine to min_frac. `step` is 0-indexed."""
    if step < warmup_steps:
        return (step + 1) / warmup_steps
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    progress = min(1.0, progress)
    return min_frac + (1.0 - min_frac) * 0.5 * (1.0 + math.cos(math.pi * progress))


def _atomic_torch_save(obj, path: Path) -> None:
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _atomic_json(obj, path: Path) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1), encoding="utf-8")
    os.replace(tmp, path)


def _rng_state(device) -> dict:
    st = {"torch": torch.get_rng_state(), "numpy": np.random.get_state(),
          "python": random.getstate()}
    if torch.device(device).type == "cuda":
        st["cuda"] = torch.cuda.get_rng_state_all()
    return st


def _set_rng_state(st: dict, device) -> None:
    torch.set_rng_state(st["torch"])
    np.random.set_state(st["numpy"])
    random.setstate(st["python"])
    if "cuda" in st and torch.device(device).type == "cuda":
        torch.cuda.set_rng_state_all(st["cuda"])


def _truncate_log(log_path: Path, max_step: int) -> None:
    """Drop log lines past the checkpoint we resume from."""
    if not log_path.exists():
        return
    kept = []
    for line in log_path.read_text(encoding="utf-8").splitlines():
        try:
            if json.loads(line)["step"] <= max_step:
                kept.append(line)
        except (json.JSONDecodeError, KeyError):
            continue  # torn last line from a crash
    tmp = log_path.with_name(log_path.name + ".tmp")
    tmp.write_text("".join(k + "\n" for k in kept), encoding="utf-8")
    os.replace(tmp, log_path)


def loss_kwargs(model) -> dict:
    """`return_logits=False` (chunked loss, far less VRAM) when the model supports it."""
    import inspect

    try:
        if "return_logits" in inspect.signature(model.forward).parameters:
            return {"return_logits": False}
    except (TypeError, ValueError):
        pass
    return {}


def build_optimizer(model, hp: dict) -> torch.optim.Optimizer:
    groups = model.param_groups()
    pg = []
    for name, base_lr in (("lora", hp["lr_lora"]), ("new", hp["lr_new"])):
        params = list(groups.get(name) or [])
        if params:
            peak = base_lr * hp["lr_scale"]
            pg.append({"params": params, "lr": peak, "peak_lr": peak, "name": name})
    if not pg:
        raise ValueError("model has no trainable parameters")
    return torch.optim.AdamW(pg, betas=tuple(hp["betas"]), weight_decay=hp["weight_decay"],
                             eps=hp["adam_eps"])


def train(config_id: str, seed: int, tokens_per_run: int, out_dir, **overrides) -> dict:
    unknown = set(overrides) - set(DEFAULTS)
    if unknown:
        raise TypeError(f"unknown train() overrides: {sorted(unknown)}")
    hp = {**DEFAULTS, **overrides}
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    done_path = out_dir / "train_done.json"
    if done_path.exists():
        done = json.loads(done_path.read_text(encoding="utf-8"))
        print(f"[train] {out_dir} already finished (train_done.json); no-op", flush=True)
        return done

    seq_len, eff_batch, micro = int(hp["seq_len"]), int(hp["eff_batch"]), int(hp["micro_batch"])
    if eff_batch % micro:
        raise ValueError(f"micro_batch {micro} must divide the effective batch {eff_batch}")
    accum = eff_batch // micro
    total_steps = int(tokens_per_run) // (eff_batch * seq_len)
    if total_steps < 1:
        raise ValueError("tokens_per_run is smaller than one optimizer step")
    model_id = hp["model_id"] or common.MODEL_ID
    device = hp["device"]
    is_cuda = torch.device(device).type == "cuda"

    config = {
        "config_id": config_id, "seed": int(seed), "tokens_per_run": int(tokens_per_run),
        "total_steps": total_steps, "tokens_used": total_steps * eff_batch * seq_len,
        "accum_steps": accum, "model_id": model_id, "autocast": "bf16" if is_cuda else "off",
        "objective": "next-token cross-entropy", "optimizer": "AdamW",
        **{k: (list(v) if isinstance(v, tuple) else (str(v) if isinstance(v, Path) else v))
           for k, v in hp.items() if k not in _NOT_SERIALISED and k != "model_id"},
        "custom_model_factory": hp["model_factory"] is not None,
        "fixed_sequences": None if hp["sequences"] is None else int(len(hp["sequences"])),
        "torch": torch.__version__,
    }
    cfg_path = out_dir / "config.json"
    if cfg_path.exists():
        old = json.loads(cfg_path.read_text(encoding="utf-8"))
        diff = {k: (old.get(k), config[k]) for k in config
                if k not in _RESUME_FREE and k != "torch" and old.get(k) != config[k]}
        if diff and (out_dir / "checkpoint.pt").exists():
            raise ValueError(f"{out_dir} holds a run with different settings (old, new): {diff}")

    lock = common.gpu_lock() if is_cuda else None
    if lock is not None:
        lock.__enter__()
    model = opt = None
    try:
        t_start = time.time()
        if is_cuda:
            torch.cuda.reset_peak_memory_stats()
        torch.manual_seed(1_000_003 + int(seed))
        np.random.seed(1_000_003 + int(seed))
        random.seed(1_000_003 + int(seed))

        if hp["model_factory"] is not None:
            model = hp["model_factory"](config_id, seed)
        else:
            from lab.model import build_model
            model = build_model(config_id, seed, model_id=model_id, device=device)
        model.set_gradient_checkpointing(bool(hp["grad_ckpt"]))
        model.train()
        opt = build_optimizer(model, hp)
        params = [p for g in opt.param_groups for p in g["params"]]
        fwd_kw = loss_kwargs(model)
        config["forward_kwargs"] = fwd_kw
        config["trainable_params"] = int(sum(p.numel() for p in params))
        config["trainable_dtypes"] = sorted({str(p.dtype) for p in params})
        config["param_group_sizes"] = {g["name"]: int(sum(p.numel() for p in g["params"]))
                                       for g in opt.param_groups}
        _atomic_json(config, cfg_path)

        step, prior_seconds, ref_loss = 0, 0.0, None
        window = collections.deque(maxlen=int(hp["divergence_window"]))
        ckpt_path = out_dir / "checkpoint.pt"
        log_path = out_dir / "train_log.jsonl"
        if ckpt_path.exists():
            ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            model.load_trainable_state_dict(ck["trainable"], strict=True)
            opt.load_state_dict(ck["optimizer"])
            _set_rng_state(ck["rng"], device)
            step, prior_seconds, ref_loss = ck["step"], ck["gpu_seconds"], ck["ref_loss"]
            window.extend(ck["loss_window"])
            del ck
            print(f"[train] resumed {config_id} seed {seed} from step {step}/{total_steps} "
                  f"({prior_seconds:.0f} GPU s so far)", flush=True)
        else:
            print(f"[train] starting {config_id} seed {seed}: {total_steps} steps, "
                  f"micro-batch {micro} x {accum}, seq_len {seq_len}, "
                  f"{config['trainable_params']:,} trainable params", flush=True)
        _truncate_log(log_path, step)

        def gpu_seconds() -> float:
            return prior_seconds + (time.time() - t_start)

        def save_checkpoint() -> None:
            _atomic_torch_save({
                "step": step, "trainable": model.trainable_state_dict(),
                "optimizer": opt.state_dict(), "rng": _rng_state(device),
                "gpu_seconds": gpu_seconds(), "loss_window": list(window), "ref_loss": ref_loss,
                "config": config,
            }, ckpt_path)

        if hp["sequences"] is not None:
            fixed = hp["sequences"]

            def batch_iter(start_seq):
                s = start_seq
                while True:
                    idx = [(s + i) % len(fixed) for i in range(micro)]
                    yield fixed[idx]
                    s += micro
            batches = batch_iter(step * eff_batch)
        else:
            from lab.data.loader import num_train_windows, train_batches
            n_win = num_train_windows(seq_len, hp["data_dir"])
            if total_steps * eff_batch > n_win:
                print(f"[train] WARNING: run needs {total_steps * eff_batch} sequences but the "
                      f"corpus has {n_win}; data will repeat", flush=True)
            batches = train_batches(seed, seq_len=seq_len, micro_batch=micro,
                                    start_seq=step * eff_batch, data_dir=hp["data_dir"])

        diverged, reason = False, None
        last_ckpt_time = time.time()
        t_rate, step_rate = time.time(), step
        log_f = open(log_path, "a", encoding="utf-8")
        try:
            while step < total_steps:
                opt.zero_grad(set_to_none=True)
                step_loss = 0.0
                for _ in range(accum):
                    x = next(batches).to(device, non_blocking=True)
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=is_cuda):
                        out = model(x, labels=x, **fwd_kw)
                    loss = out.loss.float()
                    (loss / accum).backward()
                    step_loss += loss.item() / accum
                    del out, loss
                grad_norm = float(torch.nn.utils.clip_grad_norm_(params, hp["grad_clip"]))
                if not (math.isfinite(step_loss) and math.isfinite(grad_norm)):
                    diverged, reason = True, f"non-finite loss/grad at step {step + 1}"
                    break
                f = lr_factor(step, total_steps, int(hp["warmup_steps"]), hp["min_lr_frac"])
                for g in opt.param_groups:
                    g["lr"] = g["peak_lr"] * f
                opt.step()
                step += 1
                window.append(step_loss)
                running = sum(window) / len(window)
                if step == int(hp["divergence_ref_step"]):
                    ref_loss = running

                if step % int(hp["log_every"]) == 0 or step == total_steps:
                    now = time.time()
                    rec = {"step": step, "tokens": step * eff_batch * seq_len,
                           "loss": step_loss, "running_loss": running, "grad_norm": grad_norm,
                           "gpu_seconds": round(gpu_seconds(), 2)}
                    for g in opt.param_groups:
                        rec[f"lr_{g['name']}"] = g["lr"]
                    rec["lr"] = opt.param_groups[0]["lr"]
                    if now > t_rate and step > step_rate:
                        rec["tok_per_s"] = round((step - step_rate) * eff_batch * seq_len
                                                 / (now - t_rate), 1)
                    t_rate, step_rate = now, step
                    if is_cuda:
                        rec["peak_vram_mb"] = round(torch.cuda.max_memory_allocated() / 2**20)
                        rec["peak_reserved_mb"] = round(torch.cuda.max_memory_reserved() / 2**20)
                    for k, v in (model.stats() or {}).items():
                        try:
                            rec[k] = float(v)
                        except (TypeError, ValueError):
                            pass
                    log_f.write(json.dumps(rec) + "\n")
                    log_f.flush()
                    if step % int(hp["print_every"]) == 0 or step == total_steps:
                        print(f"[train] step {step}/{total_steps} loss {step_loss:.4f} "
                              f"(run {running:.4f}) lr {rec['lr']:.2e} gn {grad_norm:.2f} "
                              f"{rec.get('tok_per_s', 0):.0f} tok/s "
                              f"{rec['gpu_seconds']:.0f}s", flush=True)

                if ref_loss is not None and running > hp["divergence_factor"] * ref_loss:
                    diverged = True
                    reason = (f"running loss {running:.4f} > {hp['divergence_factor']} x step-"
                              f"{hp['divergence_ref_step']} value {ref_loss:.4f} at step {step}")
                    break

                due_time = (time.time() - last_ckpt_time) >= float(hp["ckpt_minutes"]) * 60.0
                due_step = hp["ckpt_every_steps"] and step % int(hp["ckpt_every_steps"]) == 0
                if (due_time or due_step) and step < total_steps:
                    save_checkpoint()
                    last_ckpt_time = time.time()
                if hp["stop_after_steps"] is not None and step >= hp["stop_after_steps"] \
                        and step < total_steps:
                    raise SimulatedCrash(f"stop_after_steps={hp['stop_after_steps']}")
        finally:
            log_f.close()

        done = {
            "config_id": config_id, "seed": int(seed), "diverged": diverged,
            "steps": step, "total_steps": total_steps, "tokens": step * eff_batch * seq_len,
            "final_loss": (sum(window) / len(window)) if window else None,
            "final_loss_window": len(window),
            "last_step_loss": window[-1] if window else None,
            "gpu_seconds": round(gpu_seconds(), 1),
            "lr_scale": hp["lr_scale"],
        }
        if is_cuda:
            done["peak_vram_mb"] = round(torch.cuda.max_memory_allocated() / 2**20)
            done["peak_reserved_mb"] = round(torch.cuda.max_memory_reserved() / 2**20)
        if diverged:
            done["divergence_reason"] = reason
            print(f"[train] DIVERGED: {reason}", flush=True)
        else:
            save_checkpoint()
            _atomic_torch_save(model.trainable_state_dict(), out_dir / "trainable.pt")
            print(f"[train] finished {config_id} seed {seed}: {step} steps, final loss "
                  f"{done['final_loss']:.4f}, {done['gpu_seconds']:.0f} GPU s", flush=True)
        _atomic_json(done, done_path)
        return done
    finally:
        del model, opt
        gc.collect()
        if is_cuda:
            torch.cuda.empty_cache()
        if lock is not None:
            lock.__exit__(None, None, None)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Resumable training run (SPEC section 7)")
    ap.add_argument("--config", required=True, choices=common.TRAINED_IDS)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--tokens", type=int, required=True, help="input tokens to process")
    ap.add_argument("--out", required=True)
    ap.add_argument("--grad-ckpt", action="store_true")
    ap.add_argument("--micro-batch", type=int, default=None)
    ap.add_argument("--lr-scale", type=float, default=None)
    ap.add_argument("--seq-len", type=int, default=None, help="dev only; the spec value is 1024")
    ap.add_argument("--eff-batch", type=int, default=None, help="dev only; the spec value is 16")
    ap.add_argument("--warmup", type=int, default=None, help="dev only; the spec value is 200")
    ap.add_argument("--ckpt-minutes", type=float, default=None)
    ap.add_argument("--ckpt-every-steps", type=int, default=None)
    ap.add_argument("--log-every", type=int, default=None)
    ap.add_argument("--stop-after-steps", type=int, default=None, help="testing: simulated crash")
    ap.add_argument("--model-id", default=None)
    ap.add_argument("--data-dir", default=None)
    a = ap.parse_args(argv)
    ov = {"grad_ckpt": a.grad_ckpt}
    for key, val in (("micro_batch", a.micro_batch), ("lr_scale", a.lr_scale),
                     ("seq_len", a.seq_len), ("eff_batch", a.eff_batch),
                     ("warmup_steps", a.warmup), ("ckpt_minutes", a.ckpt_minutes),
                     ("ckpt_every_steps", a.ckpt_every_steps), ("log_every", a.log_every),
                     ("stop_after_steps", a.stop_after_steps), ("model_id", a.model_id),
                     ("data_dir", a.data_dir)):
        if val is not None:
            ov[key] = val
    out = Path(a.out)
    if not out.is_absolute():
        out = common.ROOT / out
    done = train(a.config, a.seed, a.tokens, out, **ov)
    return EXIT_DIVERGED if done.get("diverged") else 0


if __name__ == "__main__":
    sys.exit(main())

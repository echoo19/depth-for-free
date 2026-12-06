"""Training throughput / VRAM probe over grad-ckpt x micro-batch; writes results/probe_<config>.json.

    python -m lab.train.probe --config E [--steps 40] [--micro-batches 1,2,4] [--vram-gb 10]

Memory is hard-capped at --vram-gb so a setting that doesn't fit raises OOM instead of silently
spilling into Windows shared memory (no error, just much slower).
"""
from __future__ import annotations

import lab.common as common

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import torch


def _measure(model, config_id: str, micro: int, grad_ckpt: bool, steps: int, warmup: int,
             seq_len: int, eff_batch: int, seed: int) -> dict:
    from lab.data.loader import train_batches
    from lab.train.train import DEFAULTS, build_optimizer, loss_kwargs

    res = {"config": config_id, "micro_batch": micro, "grad_ckpt": grad_ckpt,
           "accum_steps": eff_batch // micro, "steps": 0, "fits": False}
    opt = None
    try:
        model.set_gradient_checkpointing(grad_ckpt)
        model.train()
        opt = build_optimizer(model, dict(DEFAULTS))
        params = [p for g in opt.param_groups for p in g["params"]]
        batches = train_batches(seed, seq_len=seq_len, micro_batch=micro)
        accum = eff_batch // micro
        fwd_kw = loss_kwargs(model)
        res["forward_kwargs"] = fwd_kw
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        losses, t0 = [], None
        for step in range(warmup + steps):
            if step == warmup:
                torch.cuda.synchronize()
                t0 = time.time()
            opt.zero_grad(set_to_none=True)
            step_loss = 0.0
            for _ in range(accum):
                x = next(batches).to("cuda")
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    out = model(x, labels=x, **fwd_kw)
                loss = out.loss.float()
                (loss / accum).backward()
                step_loss += loss.item() / accum
                del out, loss
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            for g in opt.param_groups:      # tiny LR, barely move the model
                g["lr"] = g["peak_lr"] * 0.01
            opt.step()
            losses.append(step_loss)
            if step >= warmup:
                res["steps"] += 1
        torch.cuda.synchronize()
        dt = time.time() - t0
        res.update(fits=True, seconds=round(dt, 2), sec_per_step=round(dt / steps, 3),
                   tokens_per_sec=round(steps * eff_batch * seq_len / dt, 1),
                   mean_loss=round(sum(losses) / len(losses), 4))
    except torch.OutOfMemoryError as e:
        res["error"] = "out of memory under the VRAM cap: " + str(e).split("\n")[0][:160]
    finally:
        res["peak_allocated_mb"] = round(torch.cuda.max_memory_allocated() / 2**20)
        res["peak_reserved_mb"] = round(torch.cuda.max_memory_reserved() / 2**20)
        if opt is not None:
            opt.zero_grad(set_to_none=True)
        del opt
        gc.collect()
        torch.cuda.empty_cache()
    return res


def probe(config_id: str, steps: int = 40, micro_batches=(1, 2, 4), grad_ckpt_modes=(False, True),
          vram_gb: float = 10.0, seq_len: int = 1024, eff_batch: int = 16, warmup: int = 1,
          seed: int = 0, out_path: Path | None = None, target_hours: float = 3.5) -> dict:
    with common.gpu_lock():
        from lab.model import build_model

        total = torch.cuda.get_device_properties(0).total_memory
        free0, _ = torch.cuda.mem_get_info()
        torch.cuda.set_per_process_memory_fraction(min(1.0, vram_gb * 2**30 / total))
        model = build_model(config_id, seed)
        results = []
        try:
            for gc_mode in grad_ckpt_modes:
                for mb in sorted(micro_batches):
                    if eff_batch % mb:
                        continue
                    r = _measure(model, config_id, mb, gc_mode, steps, warmup, seq_len, eff_batch,
                                 seed)
                    results.append(r)
                    print(f"[probe] {config_id} grad_ckpt={gc_mode!s:<5} micro_batch={mb}: "
                          + (f"{r['tokens_per_sec']:.0f} tok/s, {r['sec_per_step']:.2f} s/step, "
                             if r["fits"] else "DOES NOT FIT, ")
                          + f"peak {r['peak_allocated_mb']} MB allocated / "
                            f"{r['peak_reserved_mb']} MB reserved", flush=True)
                    if not r["fits"]:
                        break  # larger micro-batches will not fit either
        finally:
            del model
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.set_per_process_memory_fraction(1.0)

    # Safe = peak reserved <= 85% of the cap (fragmentation headroom). Pick the fastest safe one.
    for r in results:
        r["safe"] = bool(r["fits"] and r["peak_reserved_mb"] <= 0.85 * vram_gb * 1024)
    fitting = [r for r in results if r["safe"]] or [r for r in results if r["fits"]]
    best = max(fitting, key=lambda r: r["tokens_per_sec"]) if fitting else None
    summary = {
        "config": config_id, "model_id": common.MODEL_ID, "seq_len": seq_len,
        "eff_batch": eff_batch, "steps_per_setting": steps, "vram_cap_gb": vram_gb,
        "gpu": torch.cuda.get_device_name(0), "gpu_total_mb": round(total / 2**20),
        "gpu_free_at_start_mb": round(free0 / 2**20),
        "results": results, "best": best,
    }
    if best:
        tps = best["tokens_per_sec"]
        step_tokens = eff_batch * seq_len
        summary["tokens_in_target_hours"] = {
            "hours": target_hours,
            "tokens": int(tps * target_hours * 3600) // step_tokens * step_tokens,
            "note": "throughput of the best fitting setting x target hours, rounded down to "
                    "whole optimizer steps; excludes model load and checkpoint time",
        }
    out_path = Path(out_path) if out_path else common.RESULTS_DIR / f"probe_{config_id}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(f"[probe] wrote {out_path}", flush=True)
    return summary


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="training throughput / VRAM probe")
    ap.add_argument("--config", default="E", choices=common.TRAINED_IDS)
    ap.add_argument("--steps", type=int, default=40, help="optimizer steps per setting")
    ap.add_argument("--micro-batches", default="1,2,4")
    ap.add_argument("--grad-ckpt", default="both", choices=["both", "off", "on"])
    ap.add_argument("--vram-gb", type=float, default=10.0)
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    modes = {"both": (False, True), "off": (False,), "on": (True,)}[a.grad_ckpt]
    s = probe(a.config, steps=a.steps, micro_batches=[int(x) for x in a.micro_batches.split(",")],
              grad_ckpt_modes=modes, vram_gb=a.vram_gb, seq_len=a.seq_len,
              out_path=Path(a.out) if a.out else None)
    return 0 if s["best"] else 1


if __name__ == "__main__":
    sys.exit(main())

"""Queue entry point for one training run.

    python scripts/run_train.py --config C --seed 0

On divergence: halve both learning rates for that model (remembered in
results/lr_scale_<config>.json for later seeds), rerun once, keep the diverged run.
Seeds >= 1 are skipped when the remaining GPU-hour budget cannot cover them.
"""
import argparse
import json
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import lab.common as common  # noqa: E402

CAP_HOURS = 45.0
RESERVE_HOURS = 4.5   # one more run of the slowest model plus its evaluation


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, choices=common.TRAINED_IDS)
    ap.add_argument("--seed", type=int, required=True)
    a = ap.parse_args()

    lock = json.loads((common.ROOT / "PLAN_LOCK.json").read_text(encoding="utf-8"))
    tokens = int(lock["tokens_per_run"])
    out = common.run_dir(a.config, a.seed)

    if a.seed >= 1 and not (out / "checkpoint.pt").exists() and not (out / "train_done.json").exists():
        bpath = common.RESULTS_DIR / "gpu_budget.json"
        used = 0.0
        if bpath.exists():
            b = json.loads(bpath.read_text(encoding="utf-8"))
            used = float(b.get("total_gpu_seconds", 0.0)) / 3600.0
        used += float(lock.get("dev_gpu_hours_estimate", 0.0))
        if used + RESERVE_HOURS > CAP_HOURS:
            msg = {"config": a.config, "seed": a.seed, "reason": "GPU-hour cap",
                   "gpu_hours_used": used, "cap": CAP_HOURS, "time": time.strftime("%Y-%m-%d %H:%M")}
            (common.RESULTS_DIR / f"skipped_{a.config}_seed{a.seed}.json").write_text(json.dumps(msg, indent=1))
            print(f"[run_train] SKIPPED {a.config} seed {a.seed}: {used:.1f} GPU-h used, cap {CAP_HOURS}", flush=True)
            return 0

    from lab.train.train import EXIT_DIVERGED, train

    marker = common.RESULTS_DIR / f"lr_scale_{a.config}.json"
    lr_scale = float(json.loads(marker.read_text())["lr_scale"]) if marker.exists() else 1.0
    done = train(a.config, a.seed, tokens, out, lr_scale=lr_scale)
    if not done.get("diverged"):
        return 0
    if lr_scale != 1.0:
        print("[run_train] diverged again at halved learning rates; giving up on this run", flush=True)
        return EXIT_DIVERGED

    # first divergence: keep the run, halve, rerun once
    keep = common.RESULTS_DIR / "diverged" / f"{a.config}_seed{a.seed}_lr1.0"
    keep.parent.mkdir(parents=True, exist_ok=True)
    if keep.exists():
        shutil.rmtree(keep)
    shutil.move(str(out), str(keep))
    reason = done.get("divergence_reason", "unknown")
    marker.write_text(json.dumps({"lr_scale": 0.5, "first_diverged": f"{a.config}_seed{a.seed}",
                                  "reason": reason, "steps": done.get("steps")}, indent=1))
    with open(common.ROOT / "DEVIATIONS.md", "a", encoding="utf-8") as f:
        f.write(f"\n- **[auto, {time.strftime('%Y-%m-%d %H:%M')}] Model {a.config} diverged at the spec learning "
                f"rates (seed {a.seed}, step {done.get('steps')}: {reason}).** Per spec section 7 both learning "
                f"rates were halved for model {a.config} (LoRA 5e-5, new modules 5e-4) and the run was repeated "
                f"once; all seeds of {a.config} use the halved rates. The diverged run is kept in "
                f"`results/diverged/{keep.name}/`. The other models keep the spec learning rates.\n")
    print(f"[run_train] {a.config} seed {a.seed} diverged ({reason}); rerunning with lr_scale 0.5", flush=True)
    done = train(a.config, a.seed, tokens, out, lr_scale=0.5)
    return EXIT_DIVERGED if done.get("diverged") else 0


if __name__ == "__main__":
    sys.exit(main())

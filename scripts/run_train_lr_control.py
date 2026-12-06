"""Queue job: control B trained at halved learning rates (PLAN_LOCK addendum, divergence control).

    python scripts/run_train_lr_control.py --seed 0

Runs only if some model was halved (results/lr_scale_<config>.json exists). Same code path,
token budget and data order as the main runs; output in results/runs/B_lr0.5_seed<k>/.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import lab.common as common  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    a = ap.parse_args()
    if not list(common.RESULTS_DIR.glob("lr_scale_*.json")):
        print("[lr_control] no model was halved; nothing to do", flush=True)
        return 0
    tokens = int(json.loads((common.ROOT / "PLAN_LOCK.json").read_text())["tokens_per_run"])
    from lab.train.train import EXIT_DIVERGED, train
    done = train("B", a.seed, tokens, common.RUNS_DIR / f"B_lr0.5_seed{a.seed}", lr_scale=0.5)
    return EXIT_DIVERGED if done.get("diverged") else 0


if __name__ == "__main__":
    sys.exit(main())

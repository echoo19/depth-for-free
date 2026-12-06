"""Shared constants and helpers. Import before transformers/datasets: pins the HF cache to .hf/."""
from __future__ import annotations

import contextlib
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HF_HOME = ROOT / ".hf"
os.environ["HF_HOME"] = str(HF_HOME)
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

PRIMARY_MODEL = "Qwen/Qwen2.5-Coder-1.5B"
FALLBACK_MODEL = "Qwen/Qwen2.5-Coder-0.5B"
# override by writing a model id into MODEL_CHOICE
_choice = ROOT / "MODEL_CHOICE"
MODEL_ID = _choice.read_text().strip() if _choice.exists() else PRIMARY_MODEL

DATA_DIR = ROOT / "data_cache"          # tokenized corpus, suite caches
RESULTS_DIR = ROOT / "results"
RUNS_DIR = RESULTS_DIR / "runs"
TRACES_DIR = RESULTS_DIR / "traces"
PLOTS_DIR = RESULTS_DIR / "plots"
QUANT_DIR = RESULTS_DIR / "quant"
LOGS_DIR = ROOT / "logs"
PYTHON = sys.executable

CONFIG_IDS = ["A", "B", "C", "D", "E", "A_naive_loop"]
TRAINED_IDS = ["B", "C", "D", "E"]

# inclusive layer ranges, keyed by layer count
BLOCK_SPLIT = {
    28: {"prelude": (0, 8), "middle": (9, 18), "coda": (19, 27)},
    24: {"prelude": (0, 7), "middle": (8, 15), "coda": (16, 23)},
}


def run_dir(config_id: str, seed: int) -> Path:
    return RUNS_DIR / f"{config_id}_seed{seed}"


@contextlib.contextmanager
def gpu_lock(timeout: float = -1):
    """Machine-wide GPU mutex; every CUDA process holds it. Children of a holder see
    LAB_GPU_LOCK_HELD=1 and skip it."""
    if os.environ.get("LAB_GPU_LOCK_HELD") == "1":
        yield
        return
    from filelock import FileLock

    lock = FileLock(str(ROOT / ".gpu.lock"))
    lock.acquire(timeout=timeout)
    os.environ["LAB_GPU_LOCK_HELD"] = "1"
    try:
        yield
    finally:
        os.environ.pop("LAB_GPU_LOCK_HELD", None)
        lock.release()

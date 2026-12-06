"""Paired bootstrap over tasks for the report.

Outcomes are task id -> bool (one seed) or float in [0, 1] (mean over seeds). The same
resampled tasks are used for both models. Tasks are sorted by id, so the result depends
only on `seed`, not on dict order.
"""
from __future__ import annotations

from typing import Iterable, Mapping

import numpy as np

N_RESAMPLES = 10_000
CI_LEVEL = 0.95


def per_task_mean(per_seed: Iterable[Mapping[str, bool]]) -> dict[str, float]:
    """Mean of pass (0/1) over seeds for every task present in ALL the given seeds."""
    per_seed = list(per_seed)
    if not per_seed:
        return {}
    common = set(per_seed[0])
    for d in per_seed[1:]:
        common &= set(d)
    return {t: float(np.mean([float(bool(d[t])) for d in per_seed])) for t in sorted(common)}


def paired_bootstrap(
    a: Mapping[str, bool | float],
    b: Mapping[str, bool | float],
    n: int = N_RESAMPLES,
    seed: int = 0,
    level: float = CI_LEVEL,
) -> dict:
    """mean(a) - mean(b) over shared tasks, with a percentile interval at `level`.
    `significant` means the interval excludes zero; tasks in only one dict are dropped."""
    tasks = sorted(set(a) & set(b))
    n_dropped = len(set(a) ^ set(b))
    if not tasks:
        raise ValueError("paired_bootstrap: the two result sets share no tasks")
    if n < 1:
        raise ValueError("n must be >= 1")
    va = np.array([float(a[t]) for t in tasks], dtype=np.float64)
    vb = np.array([float(b[t]) for t in tasks], dtype=np.float64)
    d = va - vb                                   # paired per-task differences
    k = d.shape[0]
    rng = np.random.default_rng(seed)
    boots = np.empty(n, dtype=np.float64)
    chunk = max(1, min(n, 2_000_000 // k))        # bound memory: at most ~2M indices at once
    done = 0
    while done < n:
        m = min(chunk, n - done)
        idx = rng.integers(0, k, size=(m, k))
        boots[done:done + m] = d[idx].mean(axis=1)
        done += m
    tail = (1.0 - level) / 2.0
    lo, hi = np.quantile(boots, [tail, 1.0 - tail])
    lo, hi = float(lo), float(hi)
    return {
        "diff": float(d.mean()),
        "lo": lo,
        "hi": hi,
        "significant": bool(lo > 0.0 or hi < 0.0),
        "n_tasks": int(k),
        "n_resamples": int(n),
        "level": float(level),
        "mean_a": float(va.mean()),
        "mean_b": float(vb.mean()),
        "n_dropped": int(n_dropped),
    }

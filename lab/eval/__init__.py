"""Evaluation package: suites, sandbox, Mode 1 / Mode 2, metrics."""
from __future__ import annotations

import time

import lab.common  # noqa: F401  (first: pins the HF cache)

__all__ = ["evaluate"]


def evaluate(model, mode: str, suite, limit: int | None = None, batch_size: int | None = None,
             log=None) -> dict:
    """mode: "single" (pass@1) or "agent" (test-and-repair). suite: a name or a list of task dicts.

    Caller holds the GPU lock.
    """
    from lab.eval import prompts as P
    from lab.eval.agent_loop import run_tasks
    from lab.eval.suites import load_suite

    if isinstance(suite, str):
        suite_name, tasks = suite, load_suite(suite)
    else:
        tasks = list(suite)
        suite_name = (tasks[0].get("meta", {}).get("suite", "custom") if tasks else "custom")
    if limit is not None:
        tasks = tasks[:limit]
    if batch_size is None:
        batch_size = P.EVAL_BATCH_SIZE
    t0 = time.time()
    per_task, timing = run_tasks(model, tasks, mode, batch_size=batch_size, log=log)
    n = len(tasks)
    return {
        "suite": suite_name,
        "mode": mode,
        "config_id": getattr(model, "config_id", None),
        "seed": getattr(model, "seed", None),
        "n_tasks": n,
        "score": (sum(r["passed"] for r in per_task.values()) / n) if n else 0.0,
        "mean_attempts": (sum(r["attempts"] for r in per_task.values()) / n) if n else 0.0,
        "prompts_hash": P.prompts_hash(),
        "per_task": per_task,
        # extras
        "n_no_visible_test": sum(1 for t in tasks if not t["visible_tests"]),
        "batch_size": batch_size,
        "wall_seconds": time.time() - t0,
        "timing": timing,
    }

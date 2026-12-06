"""Mode 1 (single shot) and Mode 2 (test-and-repair agent loop).

Mode 2: generate, run the visible tests, on failure repair with the error output; at most 3
repair rounds. The final attempt is scored on the hidden tests, which never reach a prompt.
Tasks without a visible test get one attempt. Work is batched by round.
"""
from __future__ import annotations

import time

from lab.eval import prompts as P
from lab.eval.generate import generate_completions
from lab.eval.sandbox import run_many
from lab.eval.suites import hidden_test_program, visible_test_program


def _error_text(result: dict) -> str:
    """Error output of a failed sandbox run."""
    if result["ok"]:
        return ""
    err = result["stderr"].strip()
    if not err:
        err = f"exit code {result['returncode']}" + (" (timeout)" if result["timeout"] else "")
    return err


def run_tasks(model, tasks: list[dict], mode: str, batch_size: int = 8, workers: int | None = None,
              log=None) -> tuple[dict, dict]:
    """Run `tasks` in `mode` ("single" or "agent"). Returns (per_task, timing)."""
    if mode not in ("single", "agent"):
        raise ValueError(f"mode must be 'single' or 'agent', got {mode!r}")
    log = log or (lambda *_: None)
    timing = {"generate_s": 0.0, "sandbox_s": 0.0, "n_generations": 0, "n_sandbox_runs": 0}

    def gen(prompts, extra_stop=()):
        t0 = time.time()
        out = generate_completions(model, prompts, batch_size=batch_size, extra_stop=extra_stop)
        timing["generate_s"] += time.time() - t0
        timing["n_generations"] += len(prompts)
        return out

    def sbx(programs):
        t0 = time.time()
        out = run_many(programs, workers)
        timing["sandbox_s"] += time.time() - t0
        timing["n_sandbox_runs"] += len(programs)
        return out

    n = len(tasks)
    completions: list[list[str]] = [[] for _ in range(n)]
    visible_passed: list[bool | None] = [None] * n

    first = gen([t["prompt"] for t in tasks])
    for i, c in enumerate(first):
        completions[i].append(c)
    log(f"attempt 1: generated {n}")

    if mode == "agent":
        active = [i for i in range(n) if tasks[i]["visible_tests"]]
        for round_index in range(1, P.MAX_REPAIR_ROUNDS + 2):
            results = sbx([visible_test_program(tasks[i], completions[i][-1]) for i in active])
            failed = []
            for i, r in zip(active, results):
                visible_passed[i] = bool(r["ok"])
                if not r["ok"]:
                    failed.append((i, _error_text(r)))
            log(f"attempt {round_index}: visible tests passed {len(active) - len(failed)}/{len(active)}")
            if not failed or round_index > P.MAX_REPAIR_ROUNDS:
                break
            repair_prompts = [
                P.repair_prompt(tasks[i]["prompt"], completions[i][-1],
                                "\n".join(tasks[i]["visible_tests"]), err, round_index)
                for i, err in failed
            ]
            new = gen(repair_prompts, extra_stop=(P.REPAIR_STOP,))
            for (i, _), c in zip(failed, new):
                completions[i].append(c)
            active = [i for i, _ in failed]

    final = sbx([hidden_test_program(tasks[i], completions[i][-1]) for i in range(n)])
    per_task = {}
    for i, (t, r) in enumerate(zip(tasks, final)):
        per_task[t["task_id"]] = {
            "passed": bool(r["ok"]),
            "attempts": len(completions[i]),
            "visible_passed": visible_passed[i],
            "completions": completions[i],
            "error": P.truncate_error(_error_text(r)),
        }
    return per_task, timing

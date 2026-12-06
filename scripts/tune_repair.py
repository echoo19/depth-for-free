"""Phase 3: compare repair-prompt templates on the DEV set only (mbpp_dev, baseline A).

Usage: python scripts/tune_repair.py v0 v1 ...   -> results/dev_eval/repair_tuning/<name>.json
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import lab.common as common  # noqa: E402

from lab.eval import evaluate  # noqa: E402
from lab.eval import prompts as P  # noqa: E402

V0 = P.REPAIR_TEMPLATE

V1 = """# ===== Attempt {n} (INCORRECT: it fails the test) =====
#
{attempt_commented}
#
# ===== Test =====
{tests}
# ===== Output =====
{error}
#
# ===== Attempt {m}: correct solution, with the bug fixed =====

{prompt}    # Fixed version. Attempt {n} failed with: {error_last}
"""

V2 = '''"""
Attempt {n} below is WRONG. It fails this test:

{tests_plain}

Error:

{error_plain}
"""
{attempt_commented}


# Attempt {m}: rewritten from scratch with a different approach, and it passes the test.
{prompt}'''

V3 = """{attempt_commented}
#
# The code above is wrong. Running
{tests}
# fails with
{error}
#
# Corrected code:

{prompt}"""

VARIANTS = {"v0": V0, "v1": V1, "v2": V2, "v3": V3}


def make_builder(template):
    def repair_prompt(task_prompt, completion, tests, error, round_index):
        err = P.truncate_error(error) or "the test failed"
        last = err.strip().splitlines()[-1].strip()[:160]
        return template.format(
            n=round_index, m=round_index + 1,
            attempt=(task_prompt + completion).rstrip(),
            attempt_commented=P._comment((task_prompt + completion).rstrip()),
            tests=P._comment(tests), error=P._comment(err),
            tests_plain=tests.replace('"""', "'''"), error_plain=err.replace('"""', "'''"),
            error_last=last, prompt=task_prompt,
        )
    return repair_prompt


def main():
    names = sys.argv[1:]
    out_dir = common.RESULTS_DIR / "dev_eval" / "repair_tuning"
    out_dir.mkdir(parents=True, exist_ok=True)
    with common.gpu_lock():
        from lab.model import build_model
        model = build_model("A", 0)
        for name in names:
            P.repair_prompt = make_builder(VARIANTS[name])
            res = evaluate(model, "agent", "mbpp_dev")
            pt = res["per_task"]
            by_attempts = {}
            for r in pt.values():
                k = r["attempts"]
                by_attempts.setdefault(k, [0, 0])
                by_attempts[k][0] += r["passed"]
                by_attempts[k][1] += 1
            first_fail = sum(1 for r in pt.values() if r["attempts"] > 1)
            repaired = sum(1 for r in pt.values() if r["attempts"] > 1 and r["passed"])
            vis_ok_hidden_fail = sum(1 for r in pt.values() if r["attempts"] > 1 and r["visible_passed"] and not r["passed"])
            print(f"{name}: solve {res['score']:.4f} ({sum(r['passed'] for r in pt.values())}/{res['n_tasks']}) "
                  f"mean_attempts {res['mean_attempts']:.2f} repaired {repaired}/{first_fail} "
                  f"visible-pass-but-hidden-fail {vis_ok_hidden_fail} by_attempts {by_attempts} "
                  f"wall {res['wall_seconds']:.0f}s", flush=True)
            (out_dir / f"{name}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()

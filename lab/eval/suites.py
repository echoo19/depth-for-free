"""Benchmark suites: HumanEval, MBPP-sanitized test, and the MBPP-sanitized dev set.

Tasks: {task_id, prompt (ends inside the function), entry_point, visible_tests (assert snippets,
may be empty), hidden_test, meta}. A candidate program is `prompt + completion` plus tests.
`meta["reference_program"]` is for the self-check only, never prompts. Dataset code is only
parsed here, never executed.
"""
from __future__ import annotations

import ast
import doctest
import hashlib
import json
import os
from pathlib import Path

import lab.common as common
from lab.eval import prompts as P

SUITE_NAMES = ("humaneval", "mbpp_test", "mbpp_dev")
HUMANEVAL_ID = "openai/openai_humaneval"
MBPP_ID = "google-research-datasets/mbpp"
EXPECTED_COUNTS = {"humaneval": 164, "mbpp_test": 257, "mbpp_dev": 163}   # dev = 120 train + 43 validation

# 95 of 164 HumanEval docstrings give examples without `>>>`; parse those too.
HUMANEVAL_INLINE_EXAMPLES = True
# Drop docstring examples the canonical solution itself fails (e.g. HumanEval/47).
DROP_VISIBLE_TESTS_THE_REFERENCE_FAILS = True

_CACHE_DIR = common.DATA_DIR / "suites"
_memo: dict[str, list[dict]] = {}


# --------------------------------------------------------------------------------------------
# helpers (pure parsing)
# --------------------------------------------------------------------------------------------
def _parses(src: str, mode: str = "exec") -> bool:
    try:
        ast.parse(src, mode=mode)
        return True
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return False


def humaneval_visible_tests(prompt: str, entry_point: str) -> list[str]:
    """`>>> expr` / `want` doctest examples become `assert expr == want`.

    Examples without output are kept as setup for later ones; tracebacks and prose are skipped.
    """
    try:
        tree = ast.parse(prompt + "\n    pass\n")
    except SyntaxError:
        return []
    doc = None
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == entry_point:
            doc = ast.get_docstring(node, clean=True)
    if not doc or ">>>" not in doc:
        return []
    try:
        examples = doctest.DocTestParser().get_examples(doc)
    except ValueError:
        return []
    tests, setup = [], []
    for ex in examples:
        src = ex.source.strip()
        want = ex.want.strip()
        if not src:
            continue
        if not want:
            if _parses(src):
                setup.append(src)
            continue
        if ex.exc_msg is not None or want.startswith("Traceback"):
            continue
        if not (_parses(src, "eval") and _parses(want, "eval")):
            continue
        src = ast.unparse(ast.parse(src, mode="eval"))        # drops trailing comments
        tests.append("\n".join(setup + [f"assert ({src}) == ({want})"]))
    return tests


# Notations used by HumanEval docstrings that do not use `>>>`, tried in this order.
_INLINE_SEPARATORS = ("➞", "==>", "=>", "==", "->", "# returns", "should return", "returns", "=")
_LITERAL_WORDS = {"true": "True", "false": "False", "none": "None"}


def humaneval_inline_examples(prompt: str, entry_point: str) -> list[str]:
    """Inline examples like `f([1, 2]) == 3` or `f(x) ➞ y`: left side must be a call of the
    entry point, right side a literal. Only for docstrings without `>>>` examples."""
    try:
        tree = ast.parse(prompt + "\n    pass\n")
    except SyntaxError:
        return []
    doc = None
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == entry_point:
            doc = ast.get_docstring(node, clean=True)
    tests = []
    for line in (doc or "").split("\n"):
        line = line.strip().lstrip("*-• ").strip()
        start = line.find(entry_point + "(")
        if start < 0:
            continue
        line = line[start:]
        for sep in _INLINE_SEPARATORS:
            if sep not in line:
                continue
            lhs, rhs = line.split(sep, 1)
            lhs, rhs = lhs.strip(), rhs.strip()
            try:
                call = ast.parse(lhs, mode="eval").body
            except (SyntaxError, ValueError):
                continue
            if not (isinstance(call, ast.Call) and isinstance(call.func, ast.Name)
                    and call.func.id == entry_point):
                continue
            value = None
            for cand in (rhs, rhs.rstrip(".,;"), _LITERAL_WORDS.get(rhs.rstrip(".,;").lower(), "")):
                if not cand:
                    continue
                try:
                    ast.literal_eval(cand)
                except (SyntaxError, ValueError, TypeError, MemoryError, RecursionError):
                    continue
                value = cand
                break
            if value is None:
                continue
            tests.append(f"assert ({ast.unparse(call)}) == ({value})")
            break
    return tests


def mbpp_entry_point(code: str, test_list: list[str]) -> tuple[str, str]:
    """(name, `def name(args):`) of the reference's top-level function the first assert calls."""
    tree = ast.parse(code)
    funcs = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    if not funcs:
        raise ValueError("reference solution defines no top-level function")
    name = None
    for test in test_list:
        try:
            ttree = ast.parse(test)
        except SyntaxError:
            continue
        for node in ast.walk(ttree):          # breadth-first: outermost call first
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in funcs:
                name = node.func.id
                break
        if name:
            break
    if name is None:
        raise ValueError("no assert calls a function defined by the reference solution")
    fn = funcs[name]
    return name, f"def {name}({ast.unparse(fn.args)}):"


def build_program(task: dict, completion: str, tests: str | None = None) -> str:
    """prompt + completion (+ tests), as text."""
    program = task["prompt"] + completion
    if not program.endswith("\n"):
        program += "\n"
    if tests:
        program += "\n\n" + tests + "\n"
    return program


def visible_test_program(task: dict, completion: str) -> str:
    return build_program(task, completion, "\n".join(task["visible_tests"]))


def hidden_test_program(task: dict, completion: str) -> str:
    return build_program(task, completion, task["hidden_test"])


# --------------------------------------------------------------------------------------------
# builders
# --------------------------------------------------------------------------------------------
def _build_humaneval() -> list[dict]:
    from datasets import load_dataset

    ds = load_dataset(HUMANEVAL_ID, split="test")
    tasks = []
    for row in ds:
        prompt = P.humaneval_prompt(row["prompt"])
        hidden = row["test"].rstrip() + f"\n\ncheck({row['entry_point']})\n"
        visible = humaneval_visible_tests(row["prompt"], row["entry_point"])
        source = "doctest" if visible else "none"
        if not visible and HUMANEVAL_INLINE_EXAMPLES:
            visible = humaneval_inline_examples(row["prompt"], row["entry_point"])
            source = "inline" if visible else "none"
        tasks.append({
            "task_id": row["task_id"],
            "prompt": prompt,
            "entry_point": row["entry_point"],
            "visible_tests": visible,
            "hidden_test": hidden,
            "meta": {
                "suite": "humaneval",
                "visible_source": source,
                "dropped_visible_tests": [],
                "reference_program": row["prompt"] + row["canonical_solution"],
            },
        })
    if DROP_VISIBLE_TESTS_THE_REFERENCE_FAILS:
        _drop_bad_visible_tests(tasks)
    return tasks


def _drop_bad_visible_tests(tasks: list[dict]) -> None:
    """Drop visible asserts the canonical solution fails; they would send every model on a wrong
    repair. Listed in meta["dropped_visible_tests"]."""
    from lab.eval.sandbox import run_many

    jobs = [(t, v) for t in tasks for v in t["visible_tests"]]
    results = run_many([t["meta"]["reference_program"] + "\n\n" + v + "\n" for t, v in jobs])
    harness = [r for r in results if r["stderr"].startswith("SandboxError")]
    if harness:
        raise RuntimeError("sandbox failed while validating visible tests: " + harness[0]["stderr"])
    for (t, v), r in zip(jobs, results):
        if not r["ok"]:
            t["visible_tests"] = [x for x in t["visible_tests"] if x != v]
            t["meta"]["dropped_visible_tests"].append(v)
    for t in tasks:
        if not t["visible_tests"]:
            t["meta"]["visible_source"] = "none"


def _build_mbpp(splits: tuple[str, ...], suite: str) -> list[dict]:
    from datasets import load_dataset

    tasks = []
    for split in splits:
        ds = load_dataset(MBPP_ID, "sanitized", split=split)
        for row in ds:
            tests = [t.strip() for t in row["test_list"]]
            imports = [i.strip() for i in row["test_imports"]]
            name, signature = mbpp_entry_point(row["code"], tests)
            prompt = P.mbpp_prompt(signature, row["prompt"], tests[0])
            if not _parses(prompt + "    pass\n"):
                raise ValueError(f"MBPP/{row['task_id']}: prompt is not valid Python")
            pre = "\n".join(imports)
            visible = (pre + "\n" if pre else "") + tests[0]
            hidden = (pre + "\n" if pre else "") + "\n".join(tests)
            tasks.append({
                "task_id": f"MBPP/{row['task_id']}",
                "prompt": prompt,
                "entry_point": name,
                "visible_tests": [visible],
                "hidden_test": hidden + "\n",
                "meta": {
                    "suite": suite,
                    "split": split,
                    "text": row["prompt"],
                    "n_tests": len(tests),
                    "reference_program": row["code"],
                },
            })
    return tasks


def _source_hash() -> str:
    h = hashlib.sha256()
    h.update(Path(__file__).read_bytes())
    h.update(Path(P.__file__).read_bytes())
    return h.hexdigest()[:16]


def load_suite(name: str, use_cache: bool = True) -> list[dict]:
    """Cached as JSON keyed by the hash of this file and prompts.py."""
    if name not in SUITE_NAMES:
        raise ValueError(f"unknown suite {name!r}; expected one of {SUITE_NAMES}")
    if name in _memo:
        return [dict(t) for t in _memo[name]]
    cache = _CACHE_DIR / f"{name}_{_source_hash()}.json"
    tasks = None
    if use_cache and cache.exists():
        try:
            tasks = json.loads(cache.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            tasks = None
    if tasks is None:
        if name == "humaneval":
            tasks = _build_humaneval()
        elif name == "mbpp_test":
            tasks = _build_mbpp(("test",), name)
        else:
            tasks = _build_mbpp(("train", "validation"), name)
        try:
            _CACHE_DIR.mkdir(parents=True, exist_ok=True)
            tmp = cache.with_suffix(f".tmp{os.getpid()}")
            tmp.write_text(json.dumps(tasks), encoding="utf-8")
            os.replace(tmp, cache)
        except OSError:
            pass
    if len(tasks) != EXPECTED_COUNTS[name]:
        raise AssertionError(f"{name}: expected {EXPECTED_COUNTS[name]} tasks, loaded {len(tasks)}")
    ids = [t["task_id"] for t in tasks]
    if len(set(ids)) != len(ids):
        raise AssertionError(f"{name}: duplicate task ids")
    _memo[name] = tasks
    return [dict(t) for t in tasks]


def suite_stats(name: str) -> dict:
    tasks = load_suite(name)
    return {
        "suite": name,
        "n_tasks": len(tasks),
        "n_no_visible_test": sum(1 for t in tasks if not t["visible_tests"]),
        "n_visible_asserts": sum(len(t["visible_tests"]) for t in tasks),
    }


def check_references(name: str, workers: int | None = None) -> dict:
    """Self-check: every reference solution must pass its hidden and visible tests."""
    from lab.eval.sandbox import run_many

    tasks = load_suite(name)
    hidden = run_many([t["meta"]["reference_program"] + "\n\n" + t["hidden_test"] for t in tasks], workers)
    vis_idx = [i for i, t in enumerate(tasks) if t["visible_tests"]]
    visible = run_many(
        [tasks[i]["meta"]["reference_program"] + "\n\n" + "\n".join(tasks[i]["visible_tests"]) for i in vis_idx],
        workers)
    out = {"suite": name, "n_tasks": len(tasks), "hidden_failures": {}, "visible_failures": {}}
    for t, r in zip(tasks, hidden):
        if not r["ok"]:
            out["hidden_failures"][t["task_id"]] = r["stderr"][-600:]
    for i, r in zip(vis_idx, visible):
        if not r["ok"]:
            out["visible_failures"][tasks[i]["task_id"]] = r["stderr"][-600:]
    return out


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Suite statistics and reference-solution self-check")
    ap.add_argument("--check", action="store_true", help="run every reference solution in the sandbox")
    ap.add_argument("--suites", default=",".join(SUITE_NAMES))
    args = ap.parse_args()
    for s in args.suites.split(","):
        print(json.dumps(suite_stats(s)))
        if args.check:
            print(json.dumps(check_references(s), indent=1))

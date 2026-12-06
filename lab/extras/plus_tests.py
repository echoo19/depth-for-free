"""Rescore saved completions on HumanEval+ / MBPP+ (EvalPlus). No GPU: reads the final
completion from each eval_<suite>_<mode>.json and runs it against the plus tests in the sandbox.

MBPP+ covers a different task set, so only the intersection is scored, and only where the entry
point and positional arity match. The sandbox is stdlib-only, so the tests' `import numpy as np`
is replaced by NP_SHIM (ndarray and allclose only). Tasks whose canonical solution fails its own
plus test here are excluded (validation_<suite>.json).
"""
from __future__ import annotations

import lab.common as common  # first: pins HF caches

import ast
import hashlib
import json
import re
import time
from pathlib import Path

from lab.eval.run_eval import atomic_write_json
from lab.eval.sandbox import run_many
from lab.eval.suites import build_program, load_suite

EXPERIMENT = "plus_tests"
OUT_DIR = common.RESULTS_DIR / "extras" / EXPERIMENT
PLUS_DATASETS = {"humaneval": "evalplus/humanevalplus", "mbpp_test": "evalplus/mbppplus"}
PLUS_TIMEOUT = 60.0
MAX_WORKERS = 8
ERROR_CHARS = 400
NUMPY_IMPORT = "import numpy as np\n"

NP_SHIM = r'''
class _PlusNP:
    """stdlib stand-in for the two numpy features the EvalPlus test code uses (see lab/extras/plus_tests.py)."""

    class ndarray:
        pass

    float64 = float32 = None

    @staticmethod
    def _shape(x):
        if isinstance(x, (list, tuple)):
            shapes = [_PlusNP._shape(e) for e in x]
            if any(s != shapes[0] for s in shapes):
                raise ValueError("inhomogeneous shape")
            return (len(x),) + (shapes[0] if shapes else ())
        if isinstance(x, (bool, int, float, complex)):
            if isinstance(x, int) and abs(x) >= 2 ** 63:
                raise TypeError("plus-shim: integer outside int64")
            return ()
        raise TypeError("allclose: unsupported type " + type(x).__name__)

    @staticmethod
    def _close(a, b, rtol, atol):
        if isinstance(a, (list, tuple)):
            if isinstance(b, (list, tuple)):
                return all(_PlusNP._close(x, y, rtol, atol) for x, y in zip(a, b))
            return all(_PlusNP._close(x, b, rtol, atol) for x in a)
        if isinstance(b, (list, tuple)):
            return all(_PlusNP._close(a, y, rtol, atol) for y in b)
        if a != a or b != b:
            return False
        inf = float("inf")
        if abs(a) == inf or abs(b) == inf:
            return a == b
        return abs(a - b) <= atol + rtol * abs(b)

    @staticmethod
    def allclose(a, b, rtol=1e-05, atol=1e-08):
        sa, sb = _PlusNP._shape(a), _PlusNP._shape(b)
        if sa != sb and sa != () and sb != ():
            raise ValueError("plus-shim: broadcasting %r against %r is not supported" % (sa, sb))
        return bool(_PlusNP._close(a, b, rtol, atol))


np = _PlusNP
'''


# --------------------------------------------------------------------------- datasets

def load_plus(suite: str) -> dict[str, dict]:
    """{our task id: row} for the EvalPlus dataset of `suite` (all rows, not yet mapped)."""
    from datasets import load_dataset

    ds = load_dataset(PLUS_DATASETS[suite])["test"]
    out = {}
    for row in ds:
        tid = row["task_id"] if suite == "humaneval" else f"MBPP/{row['task_id']}"
        out[str(tid)] = dict(row)
    return out


def shim_test(test: str) -> tuple[str | None, str | None]:
    """(test code with the numpy import replaced by the shim, None) or (None, reason)."""
    n = test.count(NUMPY_IMPORT)
    body = test.replace(NUMPY_IMPORT, NP_SHIM + "\n", 1) if n == 1 else test
    if n > 1:
        return None, "test code imports numpy more than once"
    rest = body.replace(NP_SHIM, "")
    # bare "numpy" can appear in input strings (HumanEval/7)
    if re.search(r"^\s*(?:import|from)\s+numpy\b|\bnumpy\s*\.", rest, re.MULTILINE):
        return None, "test code uses numpy beyond the single `import numpy as np` line"
    uses = set(re.findall(r"\bnp\.(\w+)", rest))
    if uses - {"ndarray", "allclose", "float64", "float32"}:
        return None, f"test code uses unsupported numpy features: {sorted(uses)}"
    return body, None


def _def_arity(src: str, name: str) -> tuple[int, int] | None:
    """(required positional, total positional) of the LAST top-level def `name` in src; None if absent."""
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return None
    found = None
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            a = node.args
            total = len(a.posonlyargs) + len(a.args)
            found = (total - len(a.defaults), total)
    return found


def plus_tests_code(suite: str, task: dict, row: dict) -> tuple[str | None, str | None]:
    """The test text appended to `prompt + completion`, or (None, reason it cannot be mapped)."""
    test, why = shim_test(row["test"])
    if test is None:
        return None, why
    ep = task["entry_point"]
    if suite == "humaneval":
        if row["entry_point"] != ep:
            return None, f"entry point differs: ours {ep!r}, plus {row['entry_point']!r}"
        if "def check(candidate)" not in test:
            return None, "plus test defines no check(candidate)"
        return test + f"\n\ncheck({ep})\n", None
    # MBPP+: top-level test code that calls the function by name
    if not re.search(rf"\b{re.escape(ep)}\(", test.replace(NP_SHIM, "")):
        return None, f"plus test never calls our entry point {ep!r}"
    ours = _def_arity(task["prompt"] + "    pass\n", ep)
    theirs = _def_arity(row["code"], ep)
    if theirs is None:
        return None, f"plus reference code defines no top-level function {ep!r}"
    if ours is None or ours[1] != theirs[1]:
        return None, f"signature differs: ours {ours}, plus {theirs} (required, total positional)"
    imports = "\n".join(row.get("test_imports") or [])
    return (imports + "\n" if imports else "") + test, None


def canonical_program(suite: str, row: dict, tests: str) -> str:
    if suite == "humaneval":
        src = row["prompt"] + row["canonical_solution"]
    else:
        src = row["code"]
    return src.rstrip("\n") + "\n\n\n" + tests + "\n"


def _err(r: dict) -> str:
    if r["ok"]:
        return ""
    e = r["stderr"].strip() or f"exit code {r['returncode']}"
    if r["timeout"]:
        e = "timeout" + (": " + e if r["stderr"].strip() else "")
    return e[-ERROR_CHARS:]


def _run(programs: list[str], workers: int, timeout: float, retry_workers: int = 2) -> list[dict]:
    """run_many, retrying timeouts once at low parallelism (spurious timeouts)."""
    workers = max(1, min(int(workers), MAX_WORKERS))
    res = run_many(programs, workers, timeout=timeout)
    again = [i for i, r in enumerate(res) if r["timeout"]]
    if again:
        redo = run_many([programs[i] for i in again], retry_workers, timeout=timeout)
        for i, r in zip(again, redo):
            r["retried"] = True
            res[i] = r
    return res


def _fingerprint(suite: str, tasks: list[dict], rows: dict[str, dict], timeout: float) -> str:
    h = hashlib.sha256()
    h.update(NP_SHIM.encode() + b"v2")      # bump when the mapping rules change
    h.update(repr(timeout).encode())
    for t in tasks:
        h.update(t["task_id"].encode() + t["prompt"].encode() + t["entry_point"].encode())
        r = rows.get(t["task_id"])
        if r is not None:
            h.update(r["test"].encode())
    return h.hexdigest()[:16]


def prepare_suite(suite: str, workers: int = MAX_WORKERS, timeout: float = PLUS_TIMEOUT,
                  out_dir: Path = OUT_DIR, force: bool = False, log=print) -> dict:
    """Map, build and validate (cached in validation_<suite>.json).
    Returns {"tests": {id: test}, "excluded": {id: reason}, "validation": dict}."""
    tasks = load_suite(suite)
    rows = load_plus(suite)
    ours = {t["task_id"] for t in tasks}
    tests: dict[str, str] = {}
    excluded: dict[str, str] = {}
    for t in tasks:
        row = rows.get(t["task_id"])
        if row is None:
            excluded[t["task_id"]] = f"not in {PLUS_DATASETS[suite]}"
            continue
        code, why = plus_tests_code(suite, t, row)
        if code is None:
            excluded[t["task_id"]] = "cannot map: " + why
        else:
            tests[t["task_id"]] = code
    fp = _fingerprint(suite, tasks, rows, timeout)
    vpath = out_dir / f"validation_{suite}.json"
    val = None
    if vpath.exists() and not force:
        try:
            val = json.loads(vpath.read_text(encoding="utf-8"))
            if val.get("fingerprint") != fp:
                val = None
        except (OSError, ValueError):
            val = None
    if val is None:
        ids = sorted(tests)
        t0 = time.time()
        res = _run([canonical_program(suite, rows[i], tests[i]) for i in ids], workers, timeout)
        failed = {i: ("canonical solution fails its own plus test in this harness: " + _err(r))
                  for i, r in zip(ids, res) if not r["ok"]}
        val = {
            "experiment": EXPERIMENT, "suite": suite, "plus_dataset": PLUS_DATASETS[suite],
            "fingerprint": fp, "timeout_s": timeout, "columns": sorted(next(iter(rows.values())).keys()),
            "n_ours": len(tasks), "n_plus": len(rows), "n_id_overlap": len(ours & set(rows)),
            "n_ours_not_in_plus": len(ours - set(rows)), "n_plus_not_in_ours": len(set(rows) - ours),
            "n_unmappable": sum(1 for r in excluded.values() if r.startswith("cannot map")),
            "n_validated": len(ids), "n_canonical_pass": len(ids) - len(failed),
            "n_canonical_fail": len(failed), "canonical_failures": failed,
            "n_retried_after_timeout": sum(1 for r in res if r.get("retried")),
            "seconds": round(time.time() - t0, 1),
            "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        log(f"[plus_tests] {suite}: validated {len(ids)} canonical solutions in {val['seconds']}s, "
            f"{len(failed)} failed")
    for i, why in val["canonical_failures"].items():
        tests.pop(i, None)
        excluded[i] = why
    val["excluded"] = dict(sorted(excluded.items()))
    val["n_usable"] = len(tests)
    atomic_write_json(vpath, val)
    return {"tests": tests, "excluded": excluded, "validation": val}


# --------------------------------------------------------------------------- scoring

_EVAL_RE = re.compile(r"^eval_(humaneval|mbpp_test)_(single|agent)\.json$")


def score_file(src: Path, run: str, prep: dict, workers: int = MAX_WORKERS,
               timeout: float = PLUS_TIMEOUT) -> dict:
    d = json.loads(src.read_text(encoding="utf-8"))
    suite, mode = d["suite"], d["mode"]
    tasks = {t["task_id"]: t for t in load_suite(suite)}
    per = d["per_task"]
    excluded = dict(prep["excluded"])
    ids = []
    for tid in tasks:
        if tid not in per:
            excluded.setdefault(tid, "task missing from the source eval file")
        elif tid in prep["tests"]:
            if not per[tid].get("completions"):
                excluded[tid] = "no completion saved"
            else:
                ids.append(tid)
    programs = [build_program(tasks[i], per[i]["completions"][-1], prep["tests"][i]) for i in ids]
    t0 = time.time()
    res = _run(programs, workers, timeout)
    per_task = {i: {"base_passed": bool(per[i]["passed"]), "plus_passed": bool(r["ok"]),
                    "timeout": bool(r["timeout"]), "error": _err(r)} for i, r in zip(ids, res)}
    n = len(ids)
    try:
        rel = src.resolve().relative_to(common.ROOT).as_posix()
    except ValueError:
        rel = src.as_posix()
    return {
        "experiment": EXPERIMENT, "run": run, "source_file": rel,
        "config_id": d.get("config_id"), "seed": d.get("seed"), "suite": suite, "mode": mode,
        "plus_dataset": PLUS_DATASETS[suite], "prompts_hash": d.get("prompts_hash"),
        "n_tasks_base": d.get("n_tasks", len(per)), "n_tasks_plus": n,
        "base_score_all": d.get("score"),
        "base_score_common": (sum(v["base_passed"] for v in per_task.values()) / n) if n else None,
        "plus_score": (sum(v["plus_passed"] for v in per_task.values()) / n) if n else None,
        "n_plus_pass_base_fail": sum(v["plus_passed"] and not v["base_passed"] for v in per_task.values()),
        "n_timeouts": sum(v["timeout"] for v in per_task.values()),
        "timeout_s": timeout, "numpy": "stdlib shim for np.allclose / np.ndarray (lab/extras/plus_tests.py)",
        "validation_fingerprint": prep["validation"]["fingerprint"],
        "wall_seconds": round(time.time() - t0, 1),
        "per_task": per_task, "excluded": dict(sorted(excluded.items())),
    }


def _valid(path: Path, fingerprint: str) -> bool:
    try:
        d = json.loads(path.read_text(encoding="utf-8"))
        return d.get("validation_fingerprint") == fingerprint and "plus_score" in d
    except (OSError, ValueError):
        return False


def find_sources(runs_dir: Path, extra_dirs: list[Path], scan_extras: bool,
                 only: set[str] | None) -> list[tuple[str, Path]]:
    """[(run name, eval dir)] holding eval_<suite>_<mode>.json files."""
    found: list[tuple[str, Path]] = []
    if runs_dir.is_dir():
        found += [(d.name, d) for d in sorted(runs_dir.iterdir()) if d.is_dir()]
    found += [(d.name, d) for d in extra_dirs]
    if scan_extras:
        root = common.RESULTS_DIR / "extras"
        if root.is_dir():
            for d in sorted(p for p in root.rglob("*") if p.is_dir()):
                rel = d.relative_to(root).as_posix()
                if rel == EXPERIMENT or rel.startswith(EXPERIMENT + "/"):
                    continue
                found.append((rel.replace("/", "__"), d))
    out = []
    for name, d in found:
        if only and name not in only:
            continue
        if any(_EVAL_RE.match(p.name) for p in d.iterdir() if p.is_file()):
            out.append((name, d))
    return out


def run(runs_dir: Path | None = None, extra_dirs: list[Path] | None = None, scan_extras: bool = False,
        only: set[str] | None = None, workers: int = MAX_WORKERS, timeout: float = PLUS_TIMEOUT,
        force: bool = False, force_validate: bool = False, out_dir: Path = OUT_DIR, log=print) -> list[dict]:
    runs_dir = Path(runs_dir) if runs_dir else common.RUNS_DIR
    sources = find_sources(runs_dir, [Path(p) for p in (extra_dirs or [])], scan_extras, only)
    preps: dict[str, dict | None] = {}
    done = []
    for name, d in sources:
        for src in sorted(p for p in d.iterdir() if p.is_file() and _EVAL_RE.match(p.name)):
            suite, mode = _EVAL_RE.match(src.name).groups()
            if suite not in preps:
                try:
                    preps[suite] = prepare_suite(suite, workers, timeout, out_dir, force_validate, log)
                except Exception as e:  # dataset does not load: skip the suite, loudly
                    log(f"[plus_tests] SKIPPING suite {suite}: {type(e).__name__}: {e}")
                    preps[suite] = None
            prep = preps[suite]
            if prep is None:
                continue
            dst = out_dir / name / f"plus_{suite}_{mode}.json"
            if not force and _valid(dst, prep["validation"]["fingerprint"]):
                log(f"[plus_tests] skip {name}/{dst.name} (exists)")
                continue
            res = score_file(src, name, prep, workers, timeout)
            atomic_write_json(dst, res)
            done.append(res)
            log(f"[plus_tests] {name} {suite}/{mode}: base {100 * res['base_score_all']:.1f}% (all "
                f"{res['n_tasks_base']}), common {res['n_tasks_plus']} tasks: base "
                f"{100 * res['base_score_common']:.1f}% -> plus {100 * res['plus_score']:.1f}%, "
                f"{res['n_timeouts']} timeouts, {res['wall_seconds']}s")
    return done


def main(argv=None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs-dir", default=str(common.RUNS_DIR))
    ap.add_argument("--extra-dirs", nargs="*", default=[], help="more directories holding eval_*.json")
    ap.add_argument("--scan-extras", action="store_true", help="also every eval dir under results/extras")
    ap.add_argument("--only", default=None, help="comma-separated run names, e.g. A_seed0")
    ap.add_argument("--workers", type=int, default=MAX_WORKERS)
    ap.add_argument("--timeout", type=float, default=PLUS_TIMEOUT)
    ap.add_argument("--force", action="store_true", help="redo existing plus files")
    ap.add_argument("--force-validate", action="store_true", help="redo the canonical-solution validation")
    a = ap.parse_args(argv)
    only = {x for x in a.only.split(",") if x} if a.only else None
    t0 = time.time()
    run(Path(a.runs_dir), [Path(p) for p in a.extra_dirs], a.scan_extras, only, min(a.workers, MAX_WORKERS),
        a.timeout, a.force, a.force_validate)
    print(f"[plus_tests] done in {time.time() - t0:.0f}s")
    return 0

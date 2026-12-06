"""CPU logic tests for lab/extras/plus_tests.py (no model, no network, no GPU)."""
import json
import math

import pytest

from lab.extras import plus_tests as pt

HEAD = "import numpy as np\n\ndef assertion(out, exp, atol):\n" \
       "    if out != exp and atol != 0:\n        assert np.allclose(out, exp, rtol=1e-07, atol=atol)\n" \
       "    else:\n        assert out == exp\n\n"


def _shim():
    ns: dict = {}
    exec(pt.NP_SHIM, ns)          # our own constant, not model output
    return ns["np"]


def test_shim_matches_numpy_allclose():
    np = pytest.importorskip("numpy")
    shim = _shim()
    inf, nan = math.inf, math.nan
    cases = [
        (1.0, 1.0 + 5e-7), (1.0, 1.0 + 5e-6), (0.0, 1e-7), (1e9, 1e9 + 50), (1e9, 1e9 + 500),
        (inf, inf), (inf, -inf), (inf, 1e308), (nan, nan), (nan, 1.0), (1, 1.0000001), (True, 1.0),
        ([1.0, 2.0], [1.0, 2.0000001]), ([1.0, 2.0], [1.0, 2.1]), ((1.0, 2.0), [1.0, 2.0]),
        ([[1.0, 2.0], [3.0, 4.0]], [[1.0, 2.0], [3.0, 4.0000001]]), ([[1.0], [2.0]], [[1.0], [2.5]]),
        ([1.0, 1.0, 1.0], 1.0000001), (2.0, [2.0, 2.0000001]), ([1.0, 2.0], 1.0), ([], []),
        (1 + 2j, 1 + 2.0000001j), ([1.0, inf], [1.0, inf]), ([1.0, nan], [1.0, nan]),
        (3, 3), (3, 4), (-0.0, 0.0), (1e-7, 0.0), (0.0, 1e-5),
    ]
    for atol in (1e-6, 1e-4):
        for a, b in cases:
            want = bool(np.allclose(a, b, rtol=1e-07, atol=atol))
            assert shim.allclose(a, b, rtol=1e-07, atol=atol) is want, (a, b, atol)


def test_shim_raises_where_numpy_raises():
    np = pytest.importorskip("numpy")
    shim = _shim()
    bad = [("a", "b"), (None, 1.0), ({1.0}, {1.0}), ({"a": 1.0}, {"a": 1.0}), ([1.0, "x"], [1.0, "x"]),
           ([1.0, None], [1.0, None]), ([[1.0], [1.0, 2.0]], [[1.0], [1.0, 2.0]]), ([1.0, 2.0], [1.0, 2.0, 3.0])]
    for a, b in bad:
        with pytest.raises(Exception):
            np.allclose(a, b, rtol=1e-07, atol=1e-6)
        with pytest.raises(Exception):
            shim.allclose(a, b, rtol=1e-07, atol=1e-6)
    assert not isinstance([1.0], shim.ndarray)


def test_shim_test_replaces_exactly_one_import():
    out, why = pt.shim_test(HEAD + "x = 1\n")
    assert why is None and "import numpy" not in out and "class _PlusNP" in out and out.endswith("x = 1\n")
    assert pt.shim_test("x = 1\n") == ("x = 1\n", None)                       # no numpy at all: unchanged
    assert pt.shim_test(HEAD + "import numpy as np\n")[0] is None             # twice
    assert pt.shim_test(HEAD + "y = np.array([1])\n")[0] is None              # unsupported feature
    assert pt.shim_test(HEAD + "import numpy.linalg\n")[0] is None
    assert pt.shim_test(HEAD + "inputs = [['numpy', 'pandas']]\n")[1] is None   # the word in a literal is fine


def test_plus_tests_code_humaneval_and_mbpp():
    he_task = {"task_id": "HumanEval/0", "prompt": "def f(x):\n    \"\"\"doc\"\"\"\n", "entry_point": "f"}
    he_row = {"entry_point": "f", "test": HEAD + "def check(candidate):\n    assertion(candidate(1), 2, 0)\n"}
    code, why = pt.plus_tests_code("humaneval", he_task, he_row)
    assert why is None and code.rstrip().endswith("check(f)")
    assert pt.plus_tests_code("humaneval", he_task, {**he_row, "entry_point": "g"})[0] is None
    assert pt.plus_tests_code("humaneval", he_task, {**he_row, "test": HEAD})[0] is None

    mb_task = {"task_id": "MBPP/2", "prompt": "def g(a, b):\n    \"\"\"\n    doc\n    \"\"\"\n", "entry_point": "g"}
    mb_row = {"code": "import math\ndef g(a, b):\n  return a + b\n", "test_imports": ["import math"],
              "test": HEAD + "inputs = [[1, 2]]\nresults = [3]\nfor inp, exp in zip(inputs, results):\n"
                             "    assertion(g(*inp), exp, 0)\n"}
    code, why = pt.plus_tests_code("mbpp_test", mb_task, mb_row)
    assert why is None and code.startswith("import math\n")
    # different name in the plus test, different arity, missing reference function
    assert "never calls" in pt.plus_tests_code("mbpp_test", {**mb_task, "entry_point": "h"}, mb_row)[1]
    assert "signature differs" in pt.plus_tests_code(
        "mbpp_test", mb_task, {**mb_row, "code": "def g(a, b, c):\n  return a\n"})[1]
    assert "defines no" in pt.plus_tests_code("mbpp_test", mb_task, {**mb_row, "code": "x = 1\n"})[1]


def test_def_arity():
    assert pt._def_arity("def f(a, b=1, *c, d=2):\n    pass\n", "f") == (1, 2)
    assert pt._def_arity("def g():\n    pass\n", "f") is None
    assert pt._def_arity("def f(:\n", "f") is None


def test_programs_run_in_sandbox_end_to_end(tmp_path, monkeypatch):
    """score_file on a fake eval JSON: pass, plus-only failure, float tolerance, excluded task."""
    tasks = [
        {"task_id": "T/0", "prompt": "def f(x):\n    \"\"\"d\"\"\"\n", "entry_point": "f"},
        {"task_id": "T/1", "prompt": "def g(x):\n    \"\"\"d\"\"\"\n", "entry_point": "g"},
        {"task_id": "T/2", "prompt": "def h(x):\n    \"\"\"d\"\"\"\n", "entry_point": "h"},
        {"task_id": "T/3", "prompt": "def k(x):\n    \"\"\"d\"\"\"\n", "entry_point": "k"},
    ]
    monkeypatch.setattr(pt, "load_suite", lambda name: [dict(t) for t in tasks])

    def test_for(name, inputs, results):
        return pt.shim_test(HEAD + f"inputs = {inputs!r}\nresults = {results!r}\n"
                            "for inp, exp in zip(inputs, results):\n"
                            f"    assertion({name}(*inp), exp, 1e-6)\n")[0]

    prep = {"tests": {"T/0": test_for("f", [[1], [2]], [2, 4]),
                      "T/1": test_for("g", [[1], [-1]], [1, 1]),
                      "T/2": test_for("h", [[1.0]], [0.3333333])},
            "excluded": {"T/3": "cannot map: test"}, "validation": {"fingerprint": "fp"}}
    src = tmp_path / "eval_humaneval_agent.json"
    src.write_text(json.dumps({
        "suite": "humaneval", "mode": "agent", "config_id": "A", "seed": 0, "score": 0.75, "n_tasks": 4,
        "prompts_hash": "ph",
        "per_task": {
            "T/0": {"passed": True, "completions": ["    return 0\n", "    return 2 * x\n"]},   # last attempt counts
            "T/1": {"passed": True, "completions": ["    return x\n"]},                       # fails the plus input
            "T/2": {"passed": False, "completions": ["    return x / 3\n"]},                  # within tolerance
            "T/3": {"passed": True, "completions": ["    return x\n"]},
        }}), encoding="utf-8")
    res = pt.score_file(src, "fake", prep, workers=2, timeout=20.0)
    assert res["n_tasks_plus"] == 3 and res["n_tasks_base"] == 4 and res["prompts_hash"] == "ph"
    assert [res["per_task"][f"T/{i}"]["plus_passed"] for i in range(3)] == [True, False, True]
    assert res["base_score_common"] == pytest.approx(2 / 3) and res["plus_score"] == pytest.approx(2 / 3)
    assert res["base_score_all"] == 0.75 and res["excluded"] == {"T/3": "cannot map: test"}
    assert "AssertionError" in res["per_task"]["T/1"]["error"] and res["n_timeouts"] == 0
    for key in ("experiment", "run", "source_file", "config_id", "seed", "suite", "mode", "plus_dataset",
                "timeout_s"):
        assert key in res


def test_find_sources_and_resume(tmp_path):
    runs = tmp_path / "runs"
    (runs / "A_seed0").mkdir(parents=True)
    (runs / "A_seed0" / "eval_humaneval_single.json").write_text("{}")
    (runs / "B_seed0").mkdir()
    (runs / "B_seed0" / "eval_humaneval_single_limit10.json").write_text("{}")     # ignored
    (runs / "C_seed0").mkdir()
    (runs / "C_seed0" / "eval_mbpp_dev_single.json").write_text("{}")              # not a test suite
    assert [n for n, _ in pt.find_sources(runs, [], False, None)] == ["A_seed0"]
    assert pt.find_sources(runs, [], False, {"B_seed0"}) == []
    p = tmp_path / "plus.json"
    p.write_text(json.dumps({"validation_fingerprint": "x", "plus_score": 0.5}))
    assert pt._valid(p, "x") and not pt._valid(p, "y") and not pt._valid(tmp_path / "none.json", "x")

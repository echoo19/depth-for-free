"""Suite loading, prompt construction and the reference-solution self-check (no GPU, no model)."""
import ast

import pytest

from lab.eval import prompts as P
from lab.eval import suites
from lab.eval.suites import (check_references, humaneval_inline_examples, humaneval_visible_tests,
                             load_suite, mbpp_entry_point)

KEYS = {"task_id", "prompt", "entry_point", "visible_tests", "hidden_test", "meta"}


@pytest.mark.parametrize("name,count", [("humaneval", 164), ("mbpp_test", 257), ("mbpp_dev", 163)])
def test_task_counts_and_shape(name, count):
    tasks = load_suite(name)
    assert len(tasks) == count
    assert len({t["task_id"] for t in tasks}) == count
    for t in tasks:
        assert set(t) == KEYS
        assert isinstance(t["visible_tests"], list) and all(isinstance(v, str) for v in t["visible_tests"])
        # the prompt is valid Python once a body is added, and it ends inside the entry point
        tree = ast.parse(t["prompt"] + "    pass\n")
        last = [n for n in tree.body if isinstance(n, ast.FunctionDef)][-1]
        assert last.name == t["entry_point"], t["task_id"]
        assert t["prompt"].endswith("\n")
        for v in t["visible_tests"]:
            ast.parse(v)
        ast.parse(t["hidden_test"])


def test_dev_and_test_sets_are_disjoint():
    dev = {t["task_id"] for t in load_suite("mbpp_dev")}
    test = {t["task_id"] for t in load_suite("mbpp_test")}
    assert not dev & test


def test_mbpp_prompt_shows_only_the_first_assert_and_never_the_reference():
    for name in ("mbpp_dev", "mbpp_test"):
        for t in load_suite(name):
            asserts = [ln for ln in t["hidden_test"].split("\n") if ln.startswith("assert")]
            assert len(asserts) == t["meta"]["n_tests"] >= 1
            assert asserts[0] in t["prompt"]
            assert t["visible_tests"] == [v for v in t["visible_tests"] if asserts[0] in v]
            assert len(t["visible_tests"]) == 1
            for hidden_only in asserts[1:]:
                if hidden_only != asserts[0]:
                    assert hidden_only not in t["prompt"], t["task_id"]
            # reference body is not in the prompt: the prompt is exactly signature + docstring
            fn = ast.parse(t["prompt"] + "    pass\n").body[-1]
            assert len(fn.body) == 2 and isinstance(fn.body[0], ast.Expr) and isinstance(fn.body[1], ast.Pass)


def test_mbpp_prompt_format_exact():
    t = load_suite("mbpp_dev")[0]
    assert t["task_id"] == "MBPP/602"
    assert t["prompt"] == (
        'def first_repeated_char(str1):\n'
        '    """\n'
        '    Write a python function to find the first repeated character in a given string.\n'
        '    Example:\n'
        '    assert first_repeated_char("abcabc") == "a"\n'
        '    """\n'
    )
    assert t["visible_tests"] == ['assert first_repeated_char("abcabc") == "a"']


def test_mbpp_prompt_quoting_edge_cases():
    p = P.mbpp_prompt("def f(s):", "Match a \\d digit.", "assert f('a\\n') == 1")
    assert '    r"""\n' in p
    ast.parse(p + "    pass\n")
    doc = ast.get_docstring(ast.parse(p + "    pass\n").body[0])
    assert "\\d" in doc and "'a\\n'" in doc           # raw: the backslashes survive verbatim
    p = P.mbpp_prompt("def f(s):", 'Has """ inside.', "assert f(1) == 1")
    assert "    '''\n" in p
    ast.parse(p + "    pass\n")


def test_mbpp_entry_point_recovery():
    code = "import re\ndef helper(x):\n    return x\ndef solve(a, b=2, *rest, key=None):\n    return helper(a)\n"
    assert mbpp_entry_point(code, ["assert solve(1) == 1"]) == ("solve", "def solve(a, b=2, *rest, key=None):")
    assert mbpp_entry_point(code, ["assert helper(solve(1)) == 1"])[0] == "helper"   # outermost call
    with pytest.raises(ValueError):
        mbpp_entry_point(code, ["assert other(1) == 1"])


def test_humaneval_prompt_is_native_and_hidden_test_calls_check():
    from datasets import load_dataset

    ds = load_dataset("openai/openai_humaneval", split="test")
    tasks = load_suite("humaneval")
    for row, t in zip(ds, tasks):
        assert t["task_id"] == row["task_id"] and t["prompt"] == row["prompt"]
        assert t["hidden_test"].rstrip().endswith(f"check({row['entry_point']})")
        assert row["canonical_solution"].strip()[:40] not in t["prompt"]


def test_humaneval_doctest_parsing():
    prompt = (
        'def add(a, b):\n    """Add.\n    >>> add(1, 2)\n    3\n    >>> x = 4\n    >>> add(x, 1)  # note\n    5\n'
        '    >>> add("a", 1)\n    Traceback (most recent call last):\n    TypeError\n    """\n'
    )
    assert humaneval_visible_tests(prompt, "add") == [
        "assert (add(1, 2)) == (3)",
        "x = 4\nassert (add(x, 1)) == (5)",
    ]
    assert humaneval_visible_tests('def f(x):\n    """No examples."""\n', "f") == []


def test_humaneval_inline_example_parsing():
    prompt = (
        'def f(x, y=0):\n    """Prose mentioning f(x) = something unparseable.\n'
        '    f([1, 2]) == 3\n    * f("a") => true\n    f(2) ➞ [1, 2]\n    f(3)   # returns "x"\n'
        '    f(4) -> 19 - 5 = 14\n    g(1) == 2\n    """\n'
    )
    assert humaneval_inline_examples(prompt, "f") == [
        "assert (f([1, 2])) == (3)",
        "assert (f('a')) == (True)",
        "assert (f(2)) == ([1, 2])",
        "assert (f(3)) == (\"x\")",
    ]


def test_humaneval_visible_test_coverage():
    tasks = load_suite("humaneval")
    none = [t["task_id"] for t in tasks if not t["visible_tests"]]
    sources = [t["meta"]["visible_source"] for t in tasks]
    assert sources.count("doctest") == 69 - 0 or sources.count("doctest") in (68, 69)
    assert len(none) == 27, none                       # recorded count
    # HumanEval/47's docstring example is wrong in the dataset and must have been dropped
    t47 = tasks[47]
    assert any("1000" in d for d in t47["meta"]["dropped_visible_tests"])
    assert all("1000" not in v for v in t47["visible_tests"])


@pytest.mark.parametrize("name", ["mbpp_dev", "humaneval", "mbpp_test"])
def test_reference_solutions_pass_hidden_and_visible_tests_in_sandbox(name):
    """Harness self-check: no model output involved. Every task must be solvable as set up."""
    report = check_references(name)
    assert report["hidden_failures"] == {}, report["hidden_failures"]
    assert report["visible_failures"] == {}, report["visible_failures"]


def test_reference_in_completion_form_passes_for_humaneval():
    """Same check through the exact code path used for model output (prompt + completion)."""
    from datasets import load_dataset

    from lab.eval.sandbox import run_many

    ds = load_dataset("openai/openai_humaneval", split="test")
    tasks = load_suite("humaneval")
    programs = [suites.hidden_test_program(t, row["canonical_solution"]) for row, t in zip(ds, tasks)]
    results = run_many(programs)
    assert [t["task_id"] for t, r in zip(tasks, results) if not r["ok"]] == []
    # and a wrong body fails
    bad = run_many([suites.hidden_test_program(t, "    return None\n") for t in tasks[:20]])
    assert not any(r["ok"] for r in bad)


def test_unknown_suite():
    with pytest.raises(ValueError):
        load_suite("nope")

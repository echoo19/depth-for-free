"""Paired bootstrap (SPEC 8.6): determinism, degenerate and known-difference cases."""
import numpy as np
import pytest

from lab.report.stats import paired_bootstrap, per_task_mean


def _tasks(vals):
    return {f"t{i}": v for i, v in enumerate(vals)}


def test_identical_results_are_exactly_zero_and_not_significant():
    a = _tasks([True, False, True, True, False] * 20)
    r = paired_bootstrap(a, dict(a), n=2000, seed=0)
    assert r["diff"] == 0.0 and r["lo"] == 0.0 and r["hi"] == 0.0
    assert r["significant"] is False
    assert r["n_tasks"] == 100


def test_known_large_difference_is_significant_and_interval_covers_truth():
    rng = np.random.default_rng(1)
    n = 400
    b = rng.random(n) < 0.40
    a = b | (rng.random(n) < 0.25)          # a solves everything b solves, plus 25% of the rest
    r = paired_bootstrap(_tasks(a.tolist()), _tasks(b.tolist()), n=10000, seed=0)
    truth = 0.6 * 0.25
    assert r["diff"] == pytest.approx(a.mean() - b.mean())
    assert r["lo"] < truth < r["hi"]
    assert r["lo"] > 0 and r["significant"] is True
    # analytic check of the interval width: sd of paired differences / sqrt(n)
    d = a.astype(float) - b.astype(float)
    se = d.std(ddof=1) / np.sqrt(n)
    assert (r["hi"] - r["lo"]) == pytest.approx(2 * 1.96 * se, rel=0.08)


def test_sign_and_negative_difference():
    a = _tasks([False] * 60 + [True] * 40)
    b = _tasks([True] * 100)
    r = paired_bootstrap(a, b, n=2000)
    assert r["diff"] == pytest.approx(-0.6)
    assert r["hi"] < 0 and r["significant"] is True


def test_no_real_difference_is_usually_not_significant():
    rng = np.random.default_rng(3)
    flagged = 0
    for k in range(40):
        base = rng.random(200) < 0.5
        a = base ^ (rng.random(200) < 0.1)
        b = base ^ (rng.random(200) < 0.1)
        flagged += paired_bootstrap(_tasks(a.tolist()), _tasks(b.tolist()), n=1000, seed=k)["significant"]
    assert flagged <= 6                       # nominal 5% -> 2 expected out of 40


def test_deterministic_given_seed_and_independent_of_dict_order():
    rng = np.random.default_rng(5)
    a = _tasks((rng.random(150) < 0.6).tolist())
    b = _tasks((rng.random(150) < 0.5).tolist())
    r1 = paired_bootstrap(a, b, n=3000, seed=7)
    r2 = paired_bootstrap(dict(reversed(list(a.items()))), dict(reversed(list(b.items()))), n=3000, seed=7)
    r3 = paired_bootstrap(a, b, n=3000, seed=8)
    assert r1 == r2
    assert (r1["lo"], r1["hi"]) != (r3["lo"], r3["hi"])
    assert r1["diff"] == r3["diff"]


def test_pairing_matters():
    # b = a except on 5 tasks: the paired interval must be far tighter than an unpaired one
    rng = np.random.default_rng(9)
    a = rng.random(300) < 0.5
    b = a.copy()
    b[:5] = ~b[:5]
    r = paired_bootstrap(_tasks(a.tolist()), _tasks(b.tolist()), n=4000)
    assert (r["hi"] - r["lo"]) < 0.06


def test_float_values_and_task_intersection():
    a = {"x": 1.0, "y": 0.5, "z": 0.0, "only_a": 1.0}
    b = {"x": 0.5, "y": 0.5, "z": 0.0, "only_b": 0.0}
    r = paired_bootstrap(a, b, n=500)
    assert r["n_tasks"] == 3 and r["n_dropped"] == 2
    assert r["diff"] == pytest.approx(0.5 / 3)
    with pytest.raises(ValueError):
        paired_bootstrap({"p": True}, {"q": True})


def test_per_task_mean_over_seeds():
    m = per_task_mean([{"a": True, "b": False, "c": True}, {"a": False, "b": False, "d": True}])
    assert m == {"a": 0.5, "b": 0.0}
    assert per_task_mean([]) == {}

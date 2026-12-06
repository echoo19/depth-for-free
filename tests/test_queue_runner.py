"""Job queue tests with dummy CPU jobs (no GPU lock, temp jobs file / logs / budget)."""
import json
import subprocess
import sys
import time

import psutil
import pytest
import yaml

from lab.common import ROOT
from lab.queue.queue import JobStore, Runner, main

PY = sys.executable

JOB_SCRIPT = r'''
import pathlib, sys, time, os
mode, work = sys.argv[1], pathlib.Path(sys.argv[2])
if mode == "ok":
    print("hello from ok job"); (work / "ok.txt").write_text("1")
elif mode == "fail":
    n = work / "fail_count.txt"
    n.write_text(str(int(n.read_text()) + 1 if n.exists() else 1))
    print("failing on purpose"); sys.exit(7)
elif mode == "flaky":       # fails once, then succeeds
    n = work / "flaky_count.txt"
    c = int(n.read_text()) + 1 if n.exists() else 1
    n.write_text(str(c)); sys.exit(0 if c >= 2 else 1)
elif mode == "resumable":   # first invocation hangs (to be killed), second finishes
    marker = work / "resumable_started.txt"
    if marker.exists():
        (work / "resumable_done.txt").write_text("1"); sys.exit(0)
    marker.write_text(str(os.getpid())); time.sleep(120)
elif mode == "slow":
    (work / "slow_started.txt").write_text(str(os.getpid())); time.sleep(float(sys.argv[3]))
elif mode == "env":
    (work / "env.txt").write_text(os.environ.get("LAB_GPU_LOCK_HELD", "unset"))
'''


@pytest.fixture
def q(tmp_path):
    script = tmp_path / "job.py"
    script.write_text(JOB_SCRIPT)
    store = JobStore(tmp_path / "jobs.yaml", tmp_path / "gpu_budget.json")
    runner = Runner(store, tmp_path / "logs", tick=0.2, use_gpu_lock=False)

    def cmd(mode, *extra):
        return [str(script), mode, str(tmp_path), *map(str, extra)]

    def cli(*args):
        return [PY, "-m", "lab.queue", *args, "--jobs", str(store.path), "--budget",
                str(store.budget_path), "--logs", str(tmp_path / "logs"), "--no-gpu-lock",
                "--tick", "0.2"]

    return type("Q", (), dict(store=store, runner=runner, cmd=staticmethod(cmd),
                              cli=staticmethod(cli), dir=tmp_path))


def _wait_for(pred, timeout=20.0):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if pred():
            return True
        time.sleep(0.1)
    return False


def test_runs_jobs_in_order_and_continues_after_failure(q):
    q.store.add("a_ok", q.cmd("ok"))
    q.store.add("b_fail", q.cmd("fail"))
    q.store.add("c_flaky", q.cmd("flaky"))
    q.store.add("d_ok", q.cmd("ok"))
    assert q.runner.run() == 0
    jobs = {j["id"]: j for j in q.store.jobs()}
    assert jobs["a_ok"]["status"] == "done" and jobs["a_ok"]["attempts"] == 0
    assert jobs["b_fail"]["status"] == "failed" and jobs["b_fail"]["attempts"] == 3
    assert (q.dir / "fail_count.txt").read_text() == "3"
    assert jobs["c_flaky"]["status"] == "done" and jobs["c_flaky"]["attempts"] == 1
    assert jobs["d_ok"]["status"] == "done"          # queue continued after the failed job
    log = (q.dir / "logs" / "a_ok.log").read_text()
    assert "hello from ok job" in log and "exit code 0" in log
    assert (q.dir / "logs" / "b_fail.log").read_text().count("failing on purpose") == 3
    budget = json.loads(q.store.budget_path.read_text())
    assert set(budget["jobs"]) == {"a_ok", "b_fail", "c_flaky", "d_ok"}
    assert budget["total_gpu_seconds"] == pytest.approx(sum(budget["jobs"].values()), abs=0.5)
    assert budget["total_gpu_seconds"] > 0
    assert all(j["gpu_seconds"] > 0 for j in jobs.values())


def test_jobs_yaml_format_matches_interface(q):
    q.store.path.write_text(yaml.safe_dump({"jobs": [
        {"id": "x", "cmd": q.cmd("ok"), "status": "pending", "attempts": 0, "gpu_seconds": 0},
        {"id": "y", "cmd": q.cmd("ok"), "status": "skipped", "attempts": 0, "gpu_seconds": 0},
        {"id": "z", "cmd": q.cmd("ok"), "status": "done", "attempts": 0, "gpu_seconds": 5}]}))
    assert q.runner.run() == 0
    st = {j["id"]: j["status"] for j in q.store.jobs()}
    assert st == {"x": "done", "y": "skipped", "z": "done"}
    assert not (q.dir / "logs" / "y.log").exists() and not (q.dir / "logs" / "z.log").exists()


def test_running_leftover_is_recovered_without_using_an_attempt(q):
    q.store.add("left", q.cmd("ok"))
    q.store.update("left", status="running")
    assert q.runner.run() == 0
    j = q.store.jobs()[0]
    assert j["status"] == "done" and j["attempts"] == 0


def test_cli_add_status_and_duplicate(q):
    r = subprocess.run(q.cli("add", "j1") + ["--", *q.cmd("ok")], cwd=ROOT, capture_output=True,
                       text=True)
    assert r.returncode == 0, r.stderr
    r = subprocess.run(q.cli("status"), cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0 and "j1" in r.stdout and "pending" in r.stdout
    with pytest.raises(ValueError):
        q.store.add("j1", q.cmd("ok"))
    r = subprocess.run(q.cli("run"), cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    assert q.store.jobs()[0]["status"] == "done"


def test_second_runner_exits_immediately_and_appended_job_is_picked_up(q):
    q.store.add("slow", q.cmd("slow", 3))
    p = subprocess.Popen(q.cli("run"), cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         text=True)
    try:
        assert _wait_for(lambda: (q.dir / "slow_started.txt").exists())
        t0 = time.time()
        r = subprocess.run(q.cli("run"), cwd=ROOT, capture_output=True, text=True)
        assert r.returncode == 2 and "another runner is alive" in r.stdout
        assert time.time() - t0 < 10
        q.store.add("late", q.cmd("ok"))          # appended while the queue is running
        assert p.wait(timeout=60) == 0
    finally:
        if p.poll() is None:
            p.kill()
    st = {j["id"]: j["status"] for j in q.store.jobs()}
    assert st == {"slow": "done", "late": "done"}


def test_killed_runner_kills_child_and_restart_continues(q):
    q.store.add("res", q.cmd("resumable"))
    q.store.add("after", q.cmd("ok"))
    p = subprocess.Popen(q.cli("run"), cwd=ROOT, stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL)
    marker = q.dir / "resumable_started.txt"
    try:
        assert _wait_for(lambda: marker.exists() and marker.read_text().strip())
        child_pid = int(marker.read_text())
        assert psutil.pid_exists(child_pid)
        time.sleep(0.5)
    finally:
        p.kill()                                   # simulated crash of the runner
        p.wait()
    # the job object closes with the runner -> the child must die too (frees the GPU)
    assert _wait_for(lambda: not psutil.pid_exists(child_pid), 15), "child outlived the runner"
    jobs = {j["id"]: j for j in q.store.jobs()}
    assert jobs["res"]["status"] == "running" and jobs["after"]["status"] == "pending"
    # restart: the leftover is retried (the job itself resumes) and the queue finishes
    assert main(["run", "--jobs", str(q.store.path), "--budget", str(q.store.budget_path),
                 "--logs", str(q.dir / "logs"), "--no-gpu-lock", "--tick", "0.2"]) == 0
    jobs = {j["id"]: j for j in q.store.jobs()}
    assert jobs["res"]["status"] == "done" and jobs["res"]["attempts"] == 0
    assert jobs["after"]["status"] == "done"
    assert (q.dir / "resumable_done.txt").exists()


def test_detached_start_runs_queue(q):
    q.store.add("bg", q.cmd("ok"))
    r = subprocess.run(q.cli("start"), cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0 and "detached runner started" in r.stdout, r.stdout + r.stderr
    assert _wait_for(lambda: q.store.jobs()[0]["status"] == "done", 60)
    assert "runner exiting" in (q.dir / "logs" / "queue.log").read_text() or _wait_for(
        lambda: "runner exiting" in (q.dir / "logs" / "queue.log").read_text(), 10)

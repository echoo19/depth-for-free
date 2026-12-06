"""File-locked, crash-safe GPU job queue backed by jobs.yaml.

    python -m lab.queue run      # run pending jobs one at a time, then exit
    python -m lab.queue start    # same, detached
    python -m lab.queue status
    python -m lab.queue add <id> -- <cmd...>

The runner holds the GPU lock for its whole life. Jobs left `running` by a crash go back to
`pending`; only a non-zero exit counts as an attempt, so jobs must be resumable. Children sit
in a kill-on-close Windows Job Object so they die with the runner.
"""
from __future__ import annotations

import lab.common as common

import argparse
import datetime as _dt
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import yaml
from filelock import FileLock, Timeout

DEFAULT_JOBS = Path(__file__).resolve().parent / "jobs.yaml"
DEFAULT_BUDGET = common.RESULTS_DIR / "gpu_budget.json"
MAX_ATTEMPTS = 3
TICK = 20.0
GPU_HOURS_CAP = 45.0
STATUSES = ("pending", "running", "done", "failed", "skipped")


def _now() -> str:
    return _dt.datetime.now().isoformat(timespec="seconds")


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    for i in range(20):  # Windows: replace fails briefly while a reader has the file open
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            time.sleep(0.05 * (i + 1))
    os.replace(tmp, path)


class JobStore:
    """jobs.yaml + budget file, every access under one file lock."""

    def __init__(self, jobs_path: Path | str = DEFAULT_JOBS,
                 budget_path: Path | str = DEFAULT_BUDGET):
        self.path = Path(jobs_path)
        self.budget_path = Path(budget_path)
        self.lock = FileLock(str(self.path) + ".lock")

    # -- raw io (call with the lock held)
    def _read(self) -> list[dict]:
        if not self.path.exists():
            return []
        data = yaml.safe_load(self.path.read_text(encoding="utf-8")) or {}
        jobs = data.get("jobs") or []
        for j in jobs:
            j["id"] = str(j["id"])
            j["cmd"] = [str(c) for c in j["cmd"]]
            j.setdefault("status", "pending")
            j.setdefault("attempts", 0)
            j.setdefault("gpu_seconds", 0)
        ids = [j["id"] for j in jobs]
        if len(set(ids)) != len(ids):
            raise ValueError(f"duplicate job ids in {self.path}")
        return jobs

    def _write(self, jobs: list[dict]) -> None:
        text = yaml.safe_dump({"jobs": jobs}, sort_keys=False, default_flow_style=None, width=1000)
        _atomic_write(self.path, text)

    # -- public
    def jobs(self) -> list[dict]:
        with self.lock:
            return self._read()

    def update(self, job_id: str, **fields) -> dict:
        with self.lock:
            jobs = self._read()
            for j in jobs:
                if j["id"] == job_id:
                    j.update(fields)
                    self._write(jobs)
                    return j
        raise KeyError(job_id)

    def add(self, job_id: str, cmd: list[str]) -> None:
        with self.lock:
            jobs = self._read()
            if any(j["id"] == job_id for j in jobs):
                raise ValueError(f"job id {job_id!r} already exists")
            jobs.append({"id": job_id, "cmd": list(cmd), "status": "pending", "attempts": 0,
                         "gpu_seconds": 0})
            self._write(jobs)

    def recover(self) -> list[str]:
        """running -> pending (crash leftovers). Returns the recovered ids."""
        with self.lock:
            jobs = self._read()
            rec = [j["id"] for j in jobs if j["status"] == "running"]
            if rec:
                for j in jobs:
                    if j["status"] == "running":
                        j["status"] = "pending"
                        j["note"] = f"recovered from interrupted run at {_now()}"
                self._write(jobs)
            return rec

    def claim_next(self) -> dict | None:
        with self.lock:
            jobs = self._read()
            for j in jobs:
                if j["status"] == "pending":
                    j["status"] = "running"
                    j["started_at"] = _now()
                    j["runner_pid"] = os.getpid()
                    self._write(jobs)
                    return dict(j)
        return None

    def add_seconds(self, job_id: str, seconds: float) -> None:
        if seconds <= 0:
            return
        with self.lock:
            jobs = self._read()
            for j in jobs:
                if j["id"] == job_id:
                    j["gpu_seconds"] = round(float(j.get("gpu_seconds", 0)) + seconds, 1)
            self._write(jobs)
            b = self._read_budget()
            b["total_gpu_seconds"] = round(b.get("total_gpu_seconds", 0.0) + seconds, 1)
            b["total_gpu_hours"] = round(b["total_gpu_seconds"] / 3600, 3)
            b.setdefault("jobs", {})
            b["jobs"][job_id] = round(b["jobs"].get(job_id, 0.0) + seconds, 1)
            b["cap_gpu_hours"] = GPU_HOURS_CAP
            b["updated"] = _now()
            _atomic_write(self.budget_path, json.dumps(b, indent=1))

    def _read_budget(self) -> dict:
        if self.budget_path.exists():
            try:
                return json.loads(self.budget_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                pass
        return {"total_gpu_seconds": 0.0, "jobs": {}}

    def budget(self) -> dict:
        with self.lock:
            return self._read_budget()


# --------------------------------------------------------------------------- child processes

def _make_kill_on_close_job():
    """Kill-on-close Windows Job Object; None elsewhere."""
    if os.name != "nt":
        return None
    try:
        import win32job

        job = win32job.CreateJobObject(None, "")
        info = win32job.QueryInformationJobObject(job, win32job.JobObjectExtendedLimitInformation)
        info["BasicLimitInformation"]["LimitFlags"] |= win32job.JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        win32job.SetInformationJobObject(job, win32job.JobObjectExtendedLimitInformation, info)
        return job
    except Exception as e:  # pragma: no cover
        print(f"[queue] warning: no job object ({e!r}); children may outlive a killed runner")
        return None


def _assign_to_job(job, proc) -> None:
    if job is None:
        return
    try:
        import win32api
        import win32con
        import win32job

        h = win32api.OpenProcess(win32con.PROCESS_ALL_ACCESS, False, proc.pid)
        win32job.AssignProcessToJobObject(job, h)
    except Exception as e:  # pragma: no cover
        print(f"[queue] warning: could not assign pid {proc.pid} to job object ({e!r})")


class Runner:
    def __init__(self, store: JobStore, logs_dir: Path | str | None = None, tick: float = TICK,
                 use_gpu_lock: bool = True, python: str | None = None):
        self.store = store
        self.logs_dir = Path(logs_dir) if logs_dir else common.LOGS_DIR
        self.tick = tick
        self.use_gpu_lock = use_gpu_lock
        self.python = python or common.PYTHON
        self.runner_lock = FileLock(str(store.path) + ".runner.lock")
        self._job_object = None

    def log(self, msg: str) -> None:
        line = f"[queue {_now()}] {msg}"
        print(line, flush=True)
        try:
            self.logs_dir.mkdir(parents=True, exist_ok=True)
            with open(self.logs_dir / "queue.log", "a", encoding="utf-8") as f:
                f.write(line + "\n")
        except OSError:
            pass

    def run(self) -> int:
        """Run all pending jobs. Returns 0, or 2 if another runner is alive."""
        try:
            self.runner_lock.acquire(timeout=0)
        except Timeout:
            print("[queue] another runner is alive; exiting", flush=True)
            return 2
        try:
            rec = self.store.recover()
            self.log(f"runner started (pid {os.getpid()}), jobs file {self.store.path}"
                     + (f"; recovered interrupted jobs: {rec}" if rec else ""))
            self._job_object = _make_kill_on_close_job()
            if self.use_gpu_lock:
                self.log("waiting for the GPU lock ...")
                with common.gpu_lock():
                    self.log("GPU lock acquired")
                    self._loop()
            else:
                self._loop()
            self.log("no pending jobs left; runner exiting")
            return 0
        finally:
            self.runner_lock.release()

    def _loop(self) -> None:
        while True:
            job = self.store.claim_next()  # re-reads jobs.yaml every time
            if job is None:
                return
            self._run_job(job)

    def _run_job(self, job: dict) -> None:
        jid = job["id"]
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        log_path = self.logs_dir / f"{jid}.log"
        cmd = [self.python, *job["cmd"]]
        env = dict(os.environ)
        env["PYTHONUNBUFFERED"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"
        self.log(f"start {jid} (failed attempts so far: {job['attempts']}): {' '.join(job['cmd'])}")
        t_last = time.time()
        with open(log_path, "ab") as lf:
            lf.write(f"\n===== [{_now()}] {jid} start: {' '.join(cmd)}\n".encode("utf-8"))
            lf.flush()
            try:
                proc = subprocess.Popen(cmd, cwd=str(common.ROOT), stdout=lf,
                                        stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=env)
            except OSError as e:
                lf.write(f"could not start: {e!r}\n".encode("utf-8"))
                rc = -1
            else:
                _assign_to_job(self._job_object, proc)
                while True:
                    try:
                        rc = proc.wait(timeout=self.tick)
                    except subprocess.TimeoutExpired:
                        rc = None
                    except BaseException:
                        proc.kill()
                        raise
                    now = time.time()
                    self.store.add_seconds(jid, now - t_last)
                    t_last = now
                    if rc is not None:
                        break
            lf.write(f"===== [{_now()}] {jid} exit code {rc}\n".encode("utf-8"))
        if rc == 0:
            self.store.update(jid, status="done", finished_at=_now(), exit_code=0)
            self.log(f"done {jid}")
        else:
            attempts = int(job["attempts"]) + 1
            status = "failed" if attempts >= MAX_ATTEMPTS else "pending"
            self.store.update(jid, status=status, attempts=attempts, exit_code=rc,
                              finished_at=_now())
            self.log(f"{jid} exited with code {rc} (attempt {attempts}/{MAX_ATTEMPTS}) -> {status}")
        b = self.store.budget()
        hours = b.get("total_gpu_seconds", 0) / 3600
        if hours > GPU_HOURS_CAP:
            self.log(f"WARNING: GPU budget exceeded: {hours:.2f} h > {GPU_HOURS_CAP} h cap")


# --------------------------------------------------------------------------- CLI

def runner_alive(store: JobStore) -> bool:
    lock = FileLock(str(store.path) + ".runner.lock")
    try:
        lock.acquire(timeout=0)
    except Timeout:
        return True
    lock.release()
    return False


def format_status(store: JobStore) -> str:
    jobs = store.jobs()
    b = store.budget()
    lines = [f"jobs file: {store.path}",
             f"runner alive: {runner_alive(store)}",
             f"{'id':<34} {'status':<8} {'att':>3} {'gpu_s':>9}  cmd"]
    for j in jobs:
        lines.append(f"{j['id']:<34} {j['status']:<8} {j['attempts']:>3} "
                     f"{float(j['gpu_seconds']):>9.0f}  {' '.join(j['cmd'])}")
    counts = {s: sum(1 for j in jobs if j["status"] == s) for s in STATUSES}
    lines.append("  ".join(f"{s}={n}" for s, n in counts.items()))
    tot = b.get("total_gpu_seconds", 0.0)
    lines.append(f"GPU budget used: {tot / 3600:.2f} h of {GPU_HOURS_CAP} h ({store.budget_path})")
    return "\n".join(lines)


def start_detached(argv_tail: list[str], logs_dir: Path) -> int:
    """Launch `lab.queue run` detached; returns its pid."""
    logs_dir.mkdir(parents=True, exist_ok=True)
    out = open(logs_dir / "queue_runner.out", "ab")
    flags = 0
    if os.name == "nt":
        flags = (subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW
                 | getattr(subprocess, "CREATE_BREAKAWAY_FROM_JOB", 0x01000000))
    cmd = [common.PYTHON, "-m", "lab.queue", "run", *argv_tail]
    kw = dict(cwd=str(common.ROOT), stdout=out, stderr=subprocess.STDOUT,
              stdin=subprocess.DEVNULL, close_fds=True)
    try:
        proc = subprocess.Popen(cmd, creationflags=flags, **kw)
    except OSError:  # breakaway not permitted inside this job: start without it
        flags &= ~0x01000000
        proc = subprocess.Popen(cmd, creationflags=flags, **kw)
    return proc.pid


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    extra: list[str] = []
    if "--" in argv:
        i = argv.index("--")
        argv, extra = argv[:i], argv[i + 1:]
    ap = argparse.ArgumentParser(prog="python -m lab.queue", description="GPU job queue")
    ap.add_argument("command", choices=["run", "start", "status", "add"])
    ap.add_argument("job_id", nargs="?")
    ap.add_argument("--jobs", default=os.environ.get("LAB_QUEUE_JOBS", str(DEFAULT_JOBS)))
    ap.add_argument("--budget", default=os.environ.get("LAB_QUEUE_BUDGET", str(DEFAULT_BUDGET)))
    ap.add_argument("--logs", default=os.environ.get("LAB_QUEUE_LOGS", str(common.LOGS_DIR)))
    ap.add_argument("--no-gpu-lock", action="store_true",
                    help="testing only: do not take the GPU lock (CPU dummy jobs)")
    ap.add_argument("--tick", type=float, default=TICK)
    a = ap.parse_args(argv)
    store = JobStore(a.jobs, a.budget)

    if a.command == "status":
        print(format_status(store))
        return 0
    if a.command == "add":
        if not a.job_id or not extra:
            ap.error("usage: python -m lab.queue add <id> -- <cmd...>")
        store.add(a.job_id, extra)
        print(f"added {a.job_id}: {' '.join(extra)}")
        return 0
    if a.command == "start":
        if runner_alive(store):
            print("[queue] a runner is already alive; not starting another")
            return 2
        tail = ["--jobs", a.jobs, "--budget", a.budget, "--logs", a.logs, "--tick", str(a.tick)]
        if a.no_gpu_lock:
            tail.append("--no-gpu-lock")
        pid = start_detached(tail, Path(a.logs))
        print(f"[queue] detached runner started, pid {pid}; log: {Path(a.logs) / 'queue.log'}")
        return 0
    runner = Runner(store, a.logs, tick=a.tick, use_gpu_lock=not a.no_gpu_lock)
    return runner.run()

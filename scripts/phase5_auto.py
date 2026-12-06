"""Queue job: run the jobs phase5_jobs.py prints (winner resolved automatically), then rebuild the report.

Children run in sequence under this job's GPU lock; all are resumable, and a failure does not stop the rest.
"""
import json
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import lab.common as common  # noqa: E402


def run(args, check=False):
    print(f"[phase5_auto] {time.strftime('%H:%M:%S')} run: {' '.join(args)}", flush=True)
    r = subprocess.run([common.PYTHON, *args], cwd=ROOT)
    print(f"[phase5_auto] exit {r.returncode}", flush=True)
    return r.returncode


def main() -> int:
    out = subprocess.run([common.PYTHON, "scripts/phase5_jobs.py"], cwd=ROOT, capture_output=True, text=True)
    print(out.stdout, flush=True)
    print(out.stderr[-2000:], flush=True)
    jobs = []
    for line in out.stdout.splitlines():
        m = re.match(r".*-m lab\.queue add (\S+) -- (.+)$", line.strip())
        if m and not line.lstrip().startswith("#"):
            jobs.append((m.group(1), shlex.split(m.group(2))))
    if not any(j[0].startswith("quant_") and not j[0].startswith("quant_A_") for j in jobs):
        print("[phase5_auto] WARNING: no winner resolved; running only the A, trace and metrics jobs", flush=True)
    failures = {}
    with common.gpu_lock():
        # metrics last: it measures every model with weights on disk
        jobs.sort(key=lambda j: j[0] == "phase5_metrics")
        for job_id, cmd in jobs:
            rc = run(cmd)
            if rc != 0:
                rc = run(cmd)  # one retry; every job is resumable
            if rc != 0:
                failures[job_id] = rc
    run(["-m", "lab.report.plots"])
    run(["-m", "lab.report.aggregate"])
    (common.RESULTS_DIR / "phase5_auto.json").write_text(json.dumps(
        {"jobs": [j[0] for j in jobs], "failures": failures, "time": time.strftime("%Y-%m-%d %H:%M")}, indent=1))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())

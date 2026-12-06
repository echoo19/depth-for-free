"""Pause the queue at the next training checkpoint, resume at a wall-clock time.

    python scripts/pause_until.py --resume-at 04:00 [--max-wait-min 35]

Waits for the next checkpoint.pt (at most --max-wait-min), stops the queue runner (the job is
recovered on restart), then sleeps until the resume time and restarts the queue.
Logs to logs/pause.log.
"""
import argparse
import datetime as dt
import subprocess
import sys
import time
from pathlib import Path

import psutil

ROOT = Path(__file__).resolve().parents[1]
LOG = ROOT / "logs" / "pause.log"


def log(msg):
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(f"{dt.datetime.now():%Y-%m-%d %H:%M:%S} {msg}\n")


def find(marker):
    out = []
    for p in psutil.process_iter(["pid", "cmdline"]):
        try:
            cmd = " ".join(p.info["cmdline"] or [])
            if marker in cmd and "pause_until" not in cmd:
                out.append(p)
        except psutil.Error:
            pass
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--resume-at", required=True)
    ap.add_argument("--max-wait-min", type=float, default=35)
    a = ap.parse_args()
    now = dt.datetime.now()
    never = a.resume_at.lower() == "never"
    if never:
        resume = now + dt.timedelta(days=3650)
    else:
        hh, mm = map(int, a.resume_at.split(":"))
        resume = now.replace(hour=hh, minute=mm, second=0, microsecond=0)
        if resume <= now:
            resume += dt.timedelta(days=1)

    ckpts = {p: p.stat().st_mtime for p in (ROOT / "results").rglob("checkpoint.pt")}
    training = bool(find("run_train") or find("lab.train.train") or find("extras"))
    log(f"pause requested; resume at {resume:%Y-%m-%d %H:%M}; training job running: {training}")
    deadline = time.time() + a.max_wait_min * 60
    while training and time.time() < deadline and dt.datetime.now() < resume - dt.timedelta(minutes=5):
        cur = {p: p.stat().st_mtime for p in (ROOT / "results").rglob("checkpoint.pt")}
        if any(cur.get(p) != ckpts.get(p) for p in cur):
            log("new checkpoint written")
            time.sleep(3)
            break
        if not (find("run_train") or find("lab.train.train") or find("extras")):
            log("training job ended by itself")
            break
        time.sleep(5)
    else:
        log("no checkpoint wait (no training job, or wait limit reached)")

    runners = [p for p in find("lab.queue") if " run" in " ".join(p.cmdline())]
    for p in runners:
        try:
            p.kill()
        except psutil.Error as e:
            log(f"could not stop runner {p.pid}: {e}")
    time.sleep(8)
    left = find("run_train") + find("lab.train.train") + find("lab.eval.run_eval")
    for p in left:  # the Job Object should have taken these down already
        try:
            p.kill()
        except psutil.Error:
            pass
    log(f"queue stopped (runners {len(runners)}, leftover jobs killed {len(left)}); GPU is free")

    if never:
        log("PAUSED INDEFINITELY: waiting for the user to say resume (python -m lab.queue start)")
        return
    while dt.datetime.now() < resume:
        time.sleep(20)
    r = subprocess.run([sys.executable, "-m", "lab.queue", "start"], cwd=ROOT, capture_output=True, text=True)
    log(f"queue restarted: {r.stdout.strip()} {r.stderr.strip()[-200:]}")


if __name__ == "__main__":
    main()

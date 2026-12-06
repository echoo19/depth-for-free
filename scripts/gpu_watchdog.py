"""GPU temperature watchdog, runs detached next to the job queue.

Logs to logs/gpu_temp.csv every 30 s. After 3 readings at or above HOT it suspends the queue's
job processes until the GPU cools to COOL, then resumes them. Never kills anything.

    python scripts/gpu_watchdog.py            # run
    python scripts/gpu_watchdog.py --status   # last readings and pause count
"""
import csv
import subprocess
import sys
import time
from pathlib import Path

import psutil

ROOT = Path(__file__).resolve().parents[1]
LOG = ROOT / "logs" / "gpu_temp.csv"
PIDFILE = ROOT / "logs" / "gpu_watchdog.pid"
HOT, COOL, INTERVAL, STRIKES = 83, 70, 30, 3
QUERY = "temperature.gpu,fan.speed,power.draw,utilization.gpu,memory.used"


def read():
    out = subprocess.run(["nvidia-smi", f"--query-gpu={QUERY}", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, timeout=20).stdout.strip().split(",")
    return [x.strip() for x in out]


def job_processes():
    """This repo's queue job processes (not the runner, not this watchdog)."""
    procs = []
    me = psutil.Process().pid
    for p in psutil.process_iter(["pid", "name", "cmdline"]):
        try:
            cmd = " ".join(p.info["cmdline"] or [])
            if p.info["pid"] == me or "python" not in (p.info["name"] or "").lower():
                continue
            if str(ROOT).lower() not in cmd.lower() and "depth-for-free" not in cmd.lower():
                # children started with relative args: check cwd instead
                try:
                    if Path(p.cwd()).resolve() != ROOT:
                        continue
                except (psutil.Error, OSError):
                    continue
            if "gpu_watchdog" in cmd or "lab.queue" in cmd or "pytest" in cmd:
                continue
            if any(k in cmd for k in ("run_train", "lab.train", "lab.eval", "lab.report", "phase5", "extras")):
                procs.append(p)
        except (psutil.Error, OSError):
            continue
    return procs


def main():
    if "--status" in sys.argv:
        rows = LOG.read_text().strip().splitlines() if LOG.exists() else []
        print("\n".join(rows[:1] + rows[-5:]))
        temps = [int(r.split(",")[1]) for r in rows[1:] if r.split(",")[1].isdigit()]
        if temps:
            print(f"readings {len(temps)}  max {max(temps)} C  mean {sum(temps) / len(temps):.1f} C  "
                  f"pauses {sum(1 for r in rows if r.endswith('SUSPEND'))}")
        return
    LOG.parent.mkdir(exist_ok=True)
    PIDFILE.write_text(str(psutil.Process().pid))
    new = not LOG.exists()
    hot_count, suspended = 0, []
    with open(LOG, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["time", "temp_c", "fan_pct", "power_w", "util_pct", "mem_mib", "event"])
        while True:
            try:
                t, fan, power, util, mem = read()
                temp = int(t)
            except Exception as e:  # nvidia-smi hiccup: log and keep going
                w.writerow([time.strftime("%Y-%m-%d %H:%M:%S"), "", "", "", "", "", f"read error {e}"])
                f.flush()
                time.sleep(INTERVAL)
                continue
            event = ""
            if not suspended:
                hot_count = hot_count + 1 if temp >= HOT else 0
                if hot_count >= STRIKES:
                    for p in job_processes():
                        try:
                            p.suspend()
                            suspended.append(p)
                        except psutil.Error:
                            pass
                    event = "SUSPEND" if suspended else "HOT_NO_JOB"
                    hot_count = 0
            elif temp <= COOL:
                for p in suspended:
                    try:
                        p.resume()
                    except psutil.Error:
                        pass
                suspended = []
                event = "RESUME"
            w.writerow([time.strftime("%Y-%m-%d %H:%M:%S"), temp, fan, power, util, mem, event])
            f.flush()
            time.sleep(INTERVAL)


if __name__ == "__main__":
    main()

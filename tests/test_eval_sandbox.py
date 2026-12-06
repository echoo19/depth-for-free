"""Sandbox tests, CPU only.

The candidate programs are fixed strings, only ever run through lab.eval.sandbox, never in pytest.
"""
import os
import sys
import time

import pytest

from lab.eval import sandbox
from lab.eval.sandbox import run_code, run_many

windows_only = pytest.mark.skipif(os.name != "nt", reason="Windows Job Object / integrity levels")


def _os_only(code, **kw):
    """Run with the audit hook switched OFF, so only the OS layers can stop the program."""
    return sandbox._run_windows(code, kw.pop("timeout", 10.0), kw.pop("memory_mb", 1024),
                                audit_hook=False, **kw)


def _hook_only(code):
    """Run with the low-integrity token switched OFF, so only the audit hook guards writes."""
    return sandbox._run_windows(code, 10.0, 1024, audit_hook=True, low_integrity=False)


# ---------------------------------------------------------------- basics
def test_ok_program():
    r = run_code("print('hello')")
    assert r == {"ok": True, "timeout": False, "stdout": "hello\n", "stderr": "", "returncode": 0}


def test_failed_assert_reports_error():
    r = run_code("def f(x):\n    return x + 1\nassert f(1) == 3\n")
    assert not r["ok"] and not r["timeout"] and r["returncode"] != 0
    assert "AssertionError" in r["stderr"]
    assert "prog.py" in r["stderr"] and "assert f(1) == 3" in r["stderr"]


def test_syntax_error_is_a_failure_not_a_crash():
    r = run_code("def f(:\n  pass\n")
    assert not r["ok"] and "SyntaxError" in r["stderr"]


def test_sys_exit_codes():
    assert run_code("import sys; sys.exit(0)")["ok"]
    r = run_code("import sys; sys.exit(3)")
    assert not r["ok"] and r["returncode"] == 3


def test_stdin_is_closed():
    r = run_code("x = input()\nprint('got', x)")
    assert not r["ok"] and "EOFError" in r["stderr"]


def test_isolated_interpreter_and_environment():
    r = run_code(
        "import os, sys\n"
        "assert 'site-packages' not in ''.join(p for p in sys.path if '.venv' in p)\n"
        "assert not any('.venv' in p for p in sys.path), sys.path\n"
        "assert os.getcwd() not in sys.path and '' not in sys.path\n"
        "assert sys.flags.no_user_site and sys.flags.safe_path and sys.flags.dont_write_bytecode\n"
        "assert set(os.environ) <= {'SYSTEMROOT','SYSTEMDRIVE','PATH','TEMP','TMP','USERPROFILE','HOME',"
        "'APPDATA','LOCALAPPDATA','PYTHONHASHSEED','PYTHONDONTWRITEBYTECODE','PYTHONIOENCODING',"
        "'PYTHONNOUSERSITE'}, sorted(os.environ)\n"
        "try:\n    import torch\n    raise SystemExit('torch importable')\nexcept ImportError:\n    pass\n"
        "print(os.path.basename(os.getcwd()))\n"
    )
    assert r["ok"], r["stderr"]
    assert r["stdout"].startswith("dff_sbx_")


def test_hash_seed_is_fixed():
    code = "print(hash('abc'), list({'pear', 'apple', 'fig', 'kiwi'}))"
    assert run_code(code)["stdout"] == run_code(code)["stdout"]


def test_temp_dir_is_removed_afterwards():
    r = run_code("import os\nopen('note.txt', 'w').write('x')\nprint(os.getcwd())")
    assert r["ok"], r["stderr"]
    assert not os.path.exists(r["stdout"].strip())


# ---------------------------------------------------------------- infinite loop
def test_infinite_loop_is_killed():
    t0 = time.time()
    r = run_code("while True:\n    pass\n", timeout=2.0)
    dt = time.time() - t0
    assert r["timeout"] and not r["ok"]
    assert "TimeoutError" in r["stderr"]
    assert dt < 6.0, f"took {dt:.1f}s to kill a 2s-timeout loop"


def test_default_timeout_is_ten_seconds():
    import inspect

    assert inspect.signature(run_code).parameters["timeout"].default == 10.0
    t0 = time.time()
    r = run_code("import time\ntime.sleep(60)\n")
    dt = time.time() - t0
    assert r["timeout"] and 9.5 <= dt < 14.0, dt


def test_timeout_keeps_partial_output():
    r = run_code("print('before', flush=True)\nwhile True:\n    pass\n", timeout=2.0)
    assert r["timeout"] and "before" in r["stdout"]


# ---------------------------------------------------------------- writes outside
def test_write_outside_temp_dir_is_blocked(tmp_path):
    target = tmp_path / "escape.txt"
    r = run_code(f"open({str(target)!r}, 'w').write('pwned')\n")
    assert not r["ok"]
    assert "PermissionError" in r["stderr"]
    assert not target.exists()


def test_write_inside_temp_dir_is_allowed():
    r = run_code(
        "import os, tempfile\n"
        "open('a.txt', 'w').write('data')\n"
        "os.mkdir('sub'); open('sub/b.txt', 'w').write('more')\n"
        "with tempfile.TemporaryDirectory() as d:\n"
        "    open(os.path.join(d, 'c.txt'), 'w').write('x')\n"
        "print(open('a.txt').read(), open('sub/b.txt').read())\n"
    )
    assert r["ok"], r["stderr"]
    assert r["stdout"] == "data more\n"


def test_reading_outside_is_allowed_but_modifying_is_not(tmp_path):
    victim = tmp_path / "victim.txt"
    victim.write_text("keep me")
    v = repr(str(victim))
    d = repr(str(tmp_path))
    programs = {
        "append": f"open({v}, 'a').write('x')",
        "rplus": f"open({v}, 'r+').write('x')",
        "os.open": f"import os\nos.open({v}, os.O_WRONLY | os.O_TRUNC)",
        "remove": f"import os\nos.remove({v})",
        "rename": f"import os\nos.rename({v}, {v} + '.bak')",
        "replace_in": f"import os\nopen('mine.txt','w').write('evil')\nos.replace('mine.txt', {v})",
        "rmtree": f"import shutil\nshutil.rmtree({d})",
        "mkdir": f"import os\nos.mkdir(os.path.join({d}, 'newdir'))",
        "pathlib": f"import pathlib\npathlib.Path({v}).write_text('evil')",
        "copy": f"import shutil\nopen('mine.txt','w').write('evil')\nshutil.copy('mine.txt', {v})",
        "relative": f"import os\nopen(os.path.relpath({v}), 'w').write('evil')",
        "truncate": f"import os\nos.truncate({v}, 0)",
        "sqlite": f"import sqlite3, os\nsqlite3.connect(os.path.join({d}, 'db.sqlite')).execute('create table t(x)')",
    }
    results = run_many(list(programs.values()), workers=8)
    for name, r in zip(programs, results):
        assert not r["ok"], f"{name} was not blocked"
        assert "Error" in r["stderr"], (name, r)
    assert victim.read_text() == "keep me"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["victim.txt"]
    assert run_code(f"print(open({v}).read())")["stdout"] == "keep me\n"


@windows_only
def test_os_level_low_integrity_blocks_writes_without_the_audit_hook(tmp_path):
    """Layer check: audit hook OFF. The kernel (mandatory integrity control) must refuse."""
    assert sandbox.protection_report()["low_integrity_token"], sandbox.protection_report()
    victim = tmp_path / "victim.txt"
    victim.write_text("keep me")
    target = tmp_path / "escape.txt"
    r = _os_only(
        "import os\n"
        "errors = 0\n"
        f"for action in (lambda: open({str(target)!r}, 'w'), lambda: open({str(victim)!r}, 'a'),\n"
        f"               lambda: os.remove({str(victim)!r}), lambda: os.mkdir({str(tmp_path / 'd')!r})):\n"
        "    try:\n        action()\n    except PermissionError:\n        errors += 1\n"
        "open('inside.txt', 'w').write('fine')\n"
        "print(errors)\n"
    )
    assert r["ok"], r["stderr"]
    assert r["stdout"].strip() == "4"
    assert victim.read_text() == "keep me" and not target.exists()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["victim.txt"]


@windows_only
def test_audit_hook_blocks_writes_without_the_low_integrity_token(tmp_path):
    """Layer check: low-integrity token OFF. The audit hook alone must refuse."""
    target = tmp_path / "escape.txt"
    r = _hook_only(f"open({str(target)!r}, 'w').write('pwned')\n")
    assert not r["ok"] and "PermissionError: sandbox:" in r["stderr"]
    assert not target.exists()


def test_repo_is_not_writable_from_the_sandbox():
    marker = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "sbx_escape_marker.txt")
    r = run_code(f"open({marker!r}, 'w').write('x')")
    assert not r["ok"] and not os.path.exists(marker)


# ---------------------------------------------------------------- memory
def test_memory_limit_blocks_big_allocation():
    r = run_code("x = bytearray(2 * 1024 ** 3)\nprint(len(x))\n", memory_mb=512)
    assert not r["ok"] and not r["timeout"]
    assert "MemoryError" in r["stderr"]


def test_memory_limit_stops_gradual_growth():
    t0 = time.time()
    r = run_code("xs = []\nwhile True:\n    xs.append(bytearray(16 * 1024 * 1024))\n", memory_mb=256)
    assert not r["ok"] and not r["timeout"], r
    assert "MemoryError" in r["stderr"]
    assert time.time() - t0 < 9.0


def test_allocation_under_the_limit_works():
    r = run_code("x = bytearray(200 * 1024 * 1024)\nprint(len(x))\n", memory_mb=1024)
    assert r["ok"], r["stderr"]


# ---------------------------------------------------------------- processes
@pytest.mark.parametrize("code", [
    "import subprocess\nsubprocess.run(['cmd', '/c', 'echo hi'])",
    "import os\nos.system('echo hi')",
    "import os, sys\nos.execv(sys.executable, [sys.executable, '-c', 'print(1)'])",
    "import os, sys\nos.spawnv(os.P_WAIT, sys.executable, [sys.executable, '-c', 'print(1)'])",
    "import os\nos.startfile('notepad.exe')" if os.name == "nt" else "import os\nos.fork()",
    "import os\nos.popen('echo hi').read()",
    "import multiprocessing as mp\nif __name__ == '__main__':\n    p = mp.Process(target=print, args=(1,)); p.start(); p.join(); assert p.exitcode == 0",
    "import ctypes\nctypes.windll.kernel32.GetCurrentProcessId()",
    "import os\nos.kill(4, 9)",
])
def test_process_creation_and_escape_hatches_are_denied(code):
    r = run_code(code)
    assert not r["ok"], r
    assert "sandbox:" in r["stderr"], r["stderr"]


@windows_only
def test_os_level_job_object_blocks_child_processes_without_the_audit_hook():
    """Layer check: audit hook OFF. ActiveProcessLimit=1 must make CreateProcess fail."""
    r = _os_only(
        "import subprocess, sys\n"
        "try:\n"
        "    subprocess.run([sys.executable, '-c', 'print(123)'], capture_output=True)\n"
        "except OSError as e:\n"
        "    print('blocked', type(e).__name__)\n"
        "else:\n"
        "    print('spawned')\n"
    )
    assert r["stdout"].startswith("blocked"), r


@windows_only
def test_timeout_kills_the_whole_job(tmp_path):
    """Even with the process limit lifted, a grandchild must die with the job on timeout."""
    import win32job

    real = sandbox._make_job

    def roomy(memory_mb):
        job = real(memory_mb)
        info = win32job.QueryInformationJobObject(job, win32job.JobObjectExtendedLimitInformation)
        info["BasicLimitInformation"]["ActiveProcessLimit"] = 4
        win32job.SetInformationJobObject(job, win32job.JobObjectExtendedLimitInformation, info)
        return job

    sandbox._make_job = roomy
    try:
        r = _os_only(
            "import subprocess, sys, time\n"
            "p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)'])\n"
            "print(p.pid, flush=True)\n"
            "time.sleep(120)\n",
            timeout=3.0,
        )
    finally:
        sandbox._make_job = real
    assert r["timeout"]
    pid = int(r["stdout"].split()[0])
    import psutil

    deadline = time.time() + 5
    while time.time() < deadline and psutil.pid_exists(pid):
        time.sleep(0.1)
    assert not psutil.pid_exists(pid), "grandchild survived the timeout"


# ---------------------------------------------------------------- network
@pytest.mark.parametrize("code", [
    "import socket\ns = socket.socket()\ns.connect(('127.0.0.1', 9))",
    "import socket\nsocket.create_connection(('example.com', 80), timeout=3)",
    "import socket\nprint(socket.gethostbyname('example.com'))",
    "import socket\nprint(socket.getaddrinfo('example.com', 80))",
    "import urllib.request\nurllib.request.urlopen('http://example.com', timeout=3)",
    "import http.client\nc = http.client.HTTPSConnection('example.com', timeout=3)\nc.request('GET', '/')",
    "import socket\ns = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)\ns.sendto(b'x', ('127.0.0.1', 9))",
    "import socket\ns = socket.socket()\ns.bind(('127.0.0.1', 0))\ns.listen()",
])
def test_network_is_denied(code):
    r = run_code(code)
    assert not r["ok"] and not r["timeout"], r
    assert "sandbox:" in r["stderr"], r["stderr"]


# ---------------------------------------------------------------- robustness
def test_output_flood_is_capped():
    t0 = time.time()
    r = run_code("while True:\n    print('x' * 1000)\n")
    assert not r["ok"]
    assert len(r["stdout"]) <= 1_100_000
    assert time.time() - t0 < 9.0


def test_deep_recursion_fails_cleanly():
    r = run_code("def f(n):\n    return f(n + 1)\nf(0)\n")
    assert not r["ok"] and "RecursionError" in r["stderr"]


def test_hard_crash_does_not_hang():
    t0 = time.time()
    r = run_code("import sys\nsys.setrecursionlimit(10 ** 9)\ndef f(n):\n    return f(n + 1)\nf(0)\n")
    assert not r["ok"]
    assert time.time() - t0 < 12.0


def test_candidate_cannot_stack_audit_hooks_or_disarm_the_policy(tmp_path):
    target = tmp_path / "escape.txt"
    r = run_code(
        "import sys\n"
        "seen = []\n"
        "sys.addaudithook(lambda event, args: seen.append(event))\n"   # silently refused
        "import os\nos.listdir('.')\n"
        "assert seen == [], seen\n"
        f"open({str(target)!r}, 'w').write('x')\n"
    )
    assert not r["ok"] and "PermissionError: sandbox:" in r["stderr"], r
    assert not target.exists()


def test_unicode_round_trip():
    r = run_code("print('héllo ✓ 한글')")
    assert r["ok"] and r["stdout"] == "héllo ✓ 한글\n"


def test_run_many_is_parallel_and_ordered():
    codes = [f"import time\ntime.sleep(1.0)\nprint({i})" for i in range(12)]
    t0 = time.time()
    rs = run_many(codes, workers=12)
    dt = time.time() - t0
    assert [r["stdout"].strip() for r in rs] == [str(i) for i in range(12)]
    assert dt < 6.0, f"12 one-second programs took {dt:.1f}s"


def test_run_many_mixed_outcomes():
    rs = run_many(["print(1)", "while True: pass", "raise ValueError('boom')", "assert 1 == 1"],
                  workers=4, timeout=2.0)
    assert [r["ok"] for r in rs] == [True, False, False, True]
    assert rs[1]["timeout"] and "ValueError: boom" in rs[2]["stderr"]


def test_main_process_never_runs_candidate_code():
    """The parent only writes the code to a file; a marker set by the code must not appear here."""
    r = run_code("import builtins\nbuiltins.SBX_MARKER = 1\nprint('ran')")
    import builtins

    assert r["ok"] and not hasattr(builtins, "SBX_MARKER")
    assert "exec(" not in open(sandbox.__file__, encoding="utf-8").read().replace("exec(code, glb)", "")

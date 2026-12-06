"""Restricted-subprocess sandbox for model-generated code (no Docker on this machine).

`code` is never compiled or executed in this process; it goes to a file only the child reads.

Windows layers, set up while the child is still suspended:
  * Job Object: memory limit, active-process limit 1 (no child processes), kill-on-close, no
    crash dialogs, UI restrictions. Timeout terminates the whole job.
  * Low-integrity token, privileges stripped: writes to the user's files, the repo and the
    registry are refused by the kernel. Only the per-run temp dir is writable.
  * No console, stdin = NUL, minimal env, cwd = temp dir, base interpreter (no venv packages).
  * Audit hook (_sandbox_bootstrap.py): no writes outside the temp dir, no sockets, no
    processes, no ctypes, no registry.

No OS-level network block without admin or Docker: network is denied by the audit hook only.
If the low-integrity token fails the run continues without it; `protection_report()` says
which layers are active.
"""
from __future__ import annotations

import os
import shutil
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Iterable

_BOOTSTRAP = str(Path(__file__).with_name("_sandbox_bootstrap.py"))
_PYTHON = getattr(sys, "_base_executable", None) or sys.executable
_OUTPUT_CAP = 200_000          # bytes kept per stream in the parent
DEFAULT_TIMEOUT = 10.0
DEFAULT_MEMORY_MB = 1024
DEFAULT_WORKERS = max(1, min(16, (os.cpu_count() or 4) - 4))

_spawn_lock = threading.Lock()     # serialises creation of inheritable handles + CreateProcess
_IS_WINDOWS = os.name == "nt"

if _IS_WINDOWS:
    import msvcrt

    import pywintypes
    import win32api
    import win32con
    import win32event
    import win32file
    import win32job
    import win32process
    import win32security

    _LOW_INTEGRITY_SID = "S-1-16-4096"
    _LABEL_SECURITY_INFORMATION = 0x10
    _SE_GROUP_INTEGRITY = 0x20
    _SYSTEM_MANDATORY_LABEL_NO_WRITE_UP = 0x1
    _OBJECT_INHERIT_ACE, _CONTAINER_INHERIT_ACE = 0x1, 0x2

_state = {"low_integrity": None, "low_integrity_error": ""}   # None = not probed yet


# --------------------------------------------------------------------------------------------
# OS-level pieces
# --------------------------------------------------------------------------------------------
def _make_low_integrity_token():
    """Primary token for the child: the current user at low integrity, privileges removed."""
    access = (win32con.TOKEN_DUPLICATE | win32con.TOKEN_QUERY | win32con.TOKEN_ADJUST_DEFAULT
              | win32con.TOKEN_ASSIGN_PRIMARY)
    cur = win32security.OpenProcessToken(win32api.GetCurrentProcess(), access)
    try:
        try:
            # Drop every privilege except SeChangeNotify (DISABLE_MAX_PRIVILEGE = 1).
            base = win32security.CreateRestrictedToken(cur, 1, None, None, None)
        except Exception:
            base = cur
        tok = win32security.DuplicateTokenEx(
            base,
            win32security.SecurityImpersonation,
            win32con.MAXIMUM_ALLOWED,
            win32security.TokenPrimary,
            None,
        )
    finally:
        cur.Close()
    sid = win32security.ConvertStringSidToSid(_LOW_INTEGRITY_SID)
    win32security.SetTokenInformation(
        tok, win32security.TokenIntegrityLevel, (sid, _SE_GROUP_INTEGRITY))
    return tok


def _label_low_integrity(path: str) -> None:
    """Give `path` (and everything created inside it) a low-integrity mandatory label."""
    sid = win32security.ConvertStringSidToSid(_LOW_INTEGRITY_SID)
    sacl = win32security.ACL()
    sacl.AddMandatoryAce(
        win32security.ACL_REVISION,
        _OBJECT_INHERIT_ACE | _CONTAINER_INHERIT_ACE,
        _SYSTEM_MANDATORY_LABEL_NO_WRITE_UP,
        sid,
    )
    win32security.SetNamedSecurityInfo(
        path, win32security.SE_FILE_OBJECT, _LABEL_SECURITY_INFORMATION, None, None, None, sacl)


def _make_job(memory_mb: int):
    job = win32job.CreateJobObject(None, "")
    info = win32job.QueryInformationJobObject(job, win32job.JobObjectExtendedLimitInformation)
    limit = int(memory_mb) * 1024 * 1024
    info["ProcessMemoryLimit"] = limit
    info["JobMemoryLimit"] = limit
    info["BasicLimitInformation"]["ActiveProcessLimit"] = 1
    info["BasicLimitInformation"]["LimitFlags"] = (
        win32job.JOB_OBJECT_LIMIT_PROCESS_MEMORY
        | win32job.JOB_OBJECT_LIMIT_JOB_MEMORY
        | win32job.JOB_OBJECT_LIMIT_ACTIVE_PROCESS
        | win32job.JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        | win32job.JOB_OBJECT_LIMIT_DIE_ON_UNHANDLED_EXCEPTION
    )
    win32job.SetInformationJobObject(job, win32job.JobObjectExtendedLimitInformation, info)
    try:
        ui = win32job.QueryInformationJobObject(job, win32job.JobObjectBasicUIRestrictions)
        ui["UIRestrictionsClass"] = (
            win32job.JOB_OBJECT_UILIMIT_DESKTOP
            | win32job.JOB_OBJECT_UILIMIT_DISPLAYSETTINGS
            | win32job.JOB_OBJECT_UILIMIT_EXITWINDOWS
            | win32job.JOB_OBJECT_UILIMIT_GLOBALATOMS
            | win32job.JOB_OBJECT_UILIMIT_HANDLES
            | win32job.JOB_OBJECT_UILIMIT_READCLIPBOARD
            | win32job.JOB_OBJECT_UILIMIT_WRITECLIPBOARD
            | win32job.JOB_OBJECT_UILIMIT_SYSTEMPARAMETERS
        )
        win32job.SetInformationJobObject(job, win32job.JobObjectBasicUIRestrictions, ui)
    except Exception:
        pass
    return job


def _child_env(tmpdir: str) -> dict:
    sysroot = os.environ.get("SystemRoot", r"C:\Windows")
    return {
        "SystemRoot": sysroot,
        "SystemDrive": os.environ.get("SystemDrive", "C:"),
        "PATH": os.path.join(sysroot, "System32"),
        "TEMP": tmpdir,
        "TMP": tmpdir,
        "USERPROFILE": tmpdir,
        "HOME": tmpdir,
        "APPDATA": tmpdir,
        "LOCALAPPDATA": tmpdir,
        "PYTHONHASHSEED": "0",            # deterministic set/dict-of-str ordering across runs
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONIOENCODING": "utf-8:backslashreplace",
        "PYTHONNOUSERSITE": "1",
    }


def _command_line(tmpdir: str, audit_hook: bool = True) -> str:
    import subprocess

    # -s no user site, -P no script dir on sys.path. Not -I: it would ignore PYTHONHASHSEED.
    args = [_PYTHON, "-s", "-P", "-B", "-X", "utf8", _BOOTSTRAP, tmpdir]
    if not audit_hook:
        args.append("nohook")
    return subprocess.list2cmdline(args)


class _Reader(threading.Thread):
    """Drains a pipe to EOF, keeping the first and last part of the stream."""

    def __init__(self, fd: int):
        super().__init__(daemon=True)
        self.fd = fd
        self.head = bytearray()
        self.tail = bytearray()
        self.half = _OUTPUT_CAP // 2
        self.start()

    def run(self):
        try:
            while True:
                chunk = os.read(self.fd, 65536)
                if not chunk:
                    break
                room = self.half - len(self.head)
                if room > 0:
                    self.head += chunk[:room]
                    chunk = chunk[room:]
                if chunk:
                    self.tail += chunk
                    if len(self.tail) > self.half:
                        del self.tail[: len(self.tail) - self.half]
        except OSError:
            pass
        finally:
            try:
                os.close(self.fd)
            except OSError:
                pass

    def text(self) -> str:
        data = bytes(self.head)
        if self.tail:
            data += (b"\n...[output truncated]...\n" if len(self.tail) >= self.half else b"") + bytes(self.tail)
        return data.decode("utf-8", errors="backslashreplace").replace("\r\n", "\n")


def _rmtree(path: str) -> None:
    for _ in range(20):
        try:
            shutil.rmtree(path)
            return
        except FileNotFoundError:
            return
        except OSError:
            time.sleep(0.05)
    shutil.rmtree(path, ignore_errors=True)


def _run_windows(code: str, timeout: float, memory_mb: int, audit_hook: bool = True,
                 low_integrity: bool = True) -> dict:
    tmpdir = os.path.realpath(tempfile.mkdtemp(prefix="dff_sbx_"))
    job = hproc = hthread = token = None
    readers = []
    low = False
    try:
        with open(os.path.join(tmpdir, "prog.py"), "w", encoding="utf-8", newline="\n") as f:
            f.write(code)

        if low_integrity and _state["low_integrity"] is not False:
            try:
                token = _make_low_integrity_token()
                _label_low_integrity(tmpdir)
                low = True
            except Exception as e:                      # degrade to job + audit hook
                _state["low_integrity"] = False
                _state["low_integrity_error"] = repr(e)
                token = None

        job = _make_job(memory_mb)
        si = win32process.STARTUPINFO()
        si.dwFlags = win32con.STARTF_USESTDHANDLES
        flags = (win32con.CREATE_SUSPENDED | win32con.DETACHED_PROCESS
                 | win32con.CREATE_UNICODE_ENVIRONMENT | win32process.CREATE_BREAKAWAY_FROM_JOB)
        sa = pywintypes.SECURITY_ATTRIBUTES()
        sa.bInheritHandle = True

        def create(creation_flags):
            if token is not None:
                return win32process.CreateProcessAsUser(
                    token, _PYTHON, _command_line(tmpdir, audit_hook), None, None, True, creation_flags,
                    _child_env(tmpdir), tmpdir, si)
            return win32process.CreateProcess(
                _PYTHON, _command_line(tmpdir, audit_hook), None, None, True, creation_flags,
                _child_env(tmpdir), tmpdir, si)

        with _spawn_lock:
            out_r, out_w = os.pipe()
            err_r, err_w = os.pipe()
            nul = win32file.CreateFile(
                "NUL", win32con.GENERIC_READ, win32con.FILE_SHARE_READ | win32con.FILE_SHARE_WRITE,
                sa, win32con.OPEN_EXISTING, 0, None)
            try:
                os.set_inheritable(out_w, True)
                os.set_inheritable(err_w, True)
                si.hStdInput = nul
                si.hStdOutput = msvcrt.get_osfhandle(out_w)
                si.hStdError = msvcrt.get_osfhandle(err_w)
                try:
                    hproc, hthread, _pid, _tid = create(flags)
                except pywintypes.error:
                    # Parent job may forbid breakaway; nested jobs still work on Windows 8+.
                    hproc, hthread, _pid, _tid = create(
                        flags & ~win32process.CREATE_BREAKAWAY_FROM_JOB)
            except BaseException:
                os.close(out_r)
                os.close(err_r)
                raise
            finally:
                os.close(out_w)
                os.close(err_w)
                nul.Close()
        readers = [_Reader(out_r), _Reader(err_r)]

        try:
            win32job.AssignProcessToJobObject(job, hproc)
        except Exception:
            win32process.TerminateProcess(hproc, 1)
            raise
        win32process.ResumeThread(hthread)
        if low and _state["low_integrity"] is None:
            _state["low_integrity"] = True

        rc = win32event.WaitForSingleObject(hproc, int(timeout * 1000))
        timed_out = rc == win32event.WAIT_TIMEOUT
        if timed_out:
            try:
                win32job.TerminateJobObject(job, 1)       # kills every process in the job
            except Exception:
                pass
            try:
                win32process.TerminateProcess(hproc, 1)
            except Exception:
                pass
            win32event.WaitForSingleObject(hproc, 5000)
        returncode = win32process.GetExitCodeProcess(hproc)
        if returncode >= 2 ** 31:
            returncode -= 2 ** 32
        for r in readers:
            r.join(5.0)
        stdout, stderr = readers[0].text(), readers[1].text()
        if timed_out:
            stderr = (stderr + "\n" if stderr else "") + f"TimeoutError: execution exceeded {timeout:g} seconds"
            returncode = -9
        return {
            "ok": (not timed_out) and returncode == 0,
            "timeout": timed_out,
            "stdout": stdout,
            "stderr": stderr,
            "returncode": int(returncode),
        }
    finally:
        for h in (hthread, hproc):
            if h is not None:
                try:
                    h.Close()
                except Exception:
                    pass
        if job is not None:
            try:
                win32job.TerminateJobObject(job, 1)
            except Exception:
                pass
            try:
                job.Close()
            except Exception:
                pass
        if token is not None:
            try:
                token.Close()
            except Exception:
                pass
        _rmtree(tmpdir)


def _run_posix(code: str, timeout: float, memory_mb: int) -> dict:  # pragma: no cover
    """Non-Windows fallback: rlimits + audit hook."""
    import subprocess

    tmpdir = os.path.realpath(tempfile.mkdtemp(prefix="dff_sbx_"))
    try:
        with open(os.path.join(tmpdir, "prog.py"), "w", encoding="utf-8") as f:
            f.write(code)

        def limits():
            import resource

            os.setsid()
            lim = memory_mb * 1024 * 1024
            resource.setrlimit(resource.RLIMIT_AS, (lim, lim))
            resource.setrlimit(resource.RLIMIT_NPROC, (0, 0))

        env = {"PATH": "/usr/bin:/bin", "TMPDIR": tmpdir, "HOME": tmpdir, "PYTHONHASHSEED": "0"}
        p = subprocess.Popen([_PYTHON, "-s", "-P", "-B", "-X", "utf8", _BOOTSTRAP, tmpdir],
                             stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                             cwd=tmpdir, env=env, preexec_fn=limits)
        try:
            out, err = p.communicate(timeout=timeout)
            timed_out = False
        except subprocess.TimeoutExpired:
            import signal

            os.killpg(p.pid, signal.SIGKILL)
            out, err = p.communicate()
            timed_out = True
        out, err = out[:_OUTPUT_CAP].decode("utf-8", "backslashreplace"), err[-_OUTPUT_CAP:].decode("utf-8", "backslashreplace")
        if timed_out:
            err += f"\nTimeoutError: execution exceeded {timeout:g} seconds"
        rc = -9 if timed_out else p.returncode
        return {"ok": rc == 0, "timeout": timed_out, "stdout": out, "stderr": err, "returncode": rc}
    finally:
        _rmtree(tmpdir)


# --------------------------------------------------------------------------------------------
# Public API
# --------------------------------------------------------------------------------------------
def run_code(code: str, timeout: float = DEFAULT_TIMEOUT, memory_mb: int = DEFAULT_MEMORY_MB) -> dict:
    """Returns {"ok", "timeout", "stdout", "stderr", "returncode"}; ok = exit 0 within the limit.

    Harness failures come back as ok=False with stderr "SandboxError: ...", never raised.
    """
    if not isinstance(code, str):
        raise TypeError("code must be a str")
    try:
        if _IS_WINDOWS:
            return _run_windows(code, float(timeout), int(memory_mb))
        return _run_posix(code, float(timeout), int(memory_mb))
    except Exception as e:  # harness failure, not a candidate failure
        return {"ok": False, "timeout": False, "stdout": "",
                "stderr": f"SandboxError: {type(e).__name__}: {e}", "returncode": -1}


def run_many(codes: Iterable[str], workers: int | None = None, timeout: float = DEFAULT_TIMEOUT,
             memory_mb: int = DEFAULT_MEMORY_MB) -> list[dict]:
    """Threads in the parent, one process per program."""
    codes = list(codes)
    if not codes:
        return []
    workers = max(1, min(workers or DEFAULT_WORKERS, len(codes)))
    with ThreadPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(lambda c: run_code(c, timeout=timeout, memory_mb=memory_mb), codes))


def protection_report() -> dict:
    """Which protection layers are active (probes with a trivial run)."""
    if _state["low_integrity"] is None:
        run_code("pass")
    return {
        "platform": sys.platform,
        "interpreter": _PYTHON,
        "separate_process": True,
        "job_object": _IS_WINDOWS,
        "low_integrity_token": bool(_state["low_integrity"]),
        "low_integrity_error": _state["low_integrity_error"],
        "audit_hook": True,
        "os_level_network_block": False,
    }

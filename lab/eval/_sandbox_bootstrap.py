"""Runs INSIDE the sandbox child process. Never import this from the main process.

Usage (built by lab.eval.sandbox): python -s -P -B -X utf8 _sandbox_bootstrap.py <tmpdir>

Order of operations:
  1. read <tmpdir>/prog.py (the untrusted program) as text,
  2. chdir into <tmpdir>, cap stdout/stderr volume,
  3. install a sys.addaudithook policy (cannot be removed once installed),
  4. only then compile and exec the program as __main__.

The audit hook is the in-process layer. The OS layer (Job Object, low-integrity token) is set
up by the parent before this process starts running; see lab/eval/sandbox.py.

Policy:
  * file opens for writing, and every mutating filesystem call, are allowed only inside <tmpdir>
  * no sockets, no HTTP/FTP/SMTP helpers
  * no new processes (subprocess, os.system, os.exec*, os.spawn*, os.startfile, CreateProcess)
  * no ctypes (it could bypass every other rule), no registry writes, no killing other processes
"""
import sys


def _main():
    import io
    import os

    tmpdir = os.path.realpath(sys.argv[1])
    # "nohook" exists only so tests can prove the OS-level layers work on their own.
    no_hook = len(sys.argv) > 2 and sys.argv[2] == "nohook"
    root = os.path.normcase(tmpdir)
    root_prefix = root + os.sep
    with io.open(os.path.join(tmpdir, "prog.py"), "r", encoding="utf-8") as f:
        source = f.read()
    os.chdir(tmpdir)
    sys.argv = ["prog.py"]

    # ---- cap output volume so a print loop cannot produce gigabytes in 10 seconds ----
    limit = 1_000_000

    class _Capped(io.TextIOWrapper):
        _n = 0

        def write(self, s):
            self._n += len(s)
            if self._n > limit:
                raise OSError("sandbox: output limit exceeded")
            return super().write(s)

    for name in ("stdout", "stderr"):
        stream = getattr(sys, name)
        try:
            stream.flush()
            buf = stream.detach()     # detach, or the old wrapper closes the buffer when freed
            setattr(sys, name, _Capped(buf, encoding="utf-8", errors="backslashreplace",
                                       line_buffering=False, write_through=(name == "stderr")))
        except Exception:
            pass
    sys.__stdout__, sys.__stderr__ = sys.stdout, sys.stderr

    realpath = os.path.realpath
    normcase = os.path.normcase
    fsdecode = os.fsdecode
    write_flags = (os.O_WRONLY | os.O_RDWR | os.O_APPEND | os.O_CREAT | os.O_TRUNC
                   | getattr(os, "O_TEMPORARY", 0))
    null_names = ("nul", "\\\\.\\nul", "/dev/null")
    PermErr = PermissionError
    isinstance_ = isinstance
    str_, bytes_, int_ = str, bytes, int
    any_ = any

    def inside(path):
        if isinstance_(path, int_):          # already-open file descriptor
            return True
        if path is None:
            return True
        try:
            p = fsdecode(path)
        except Exception:
            return False
        if normcase(p) in null_names:        # os.devnull is harmless
            return True
        if p.startswith("\\\\") or p.startswith("//"):
            # UNC and device paths (\\server\share, \\.\pipe\x, \\?\C:\...) are never inside
            return False
        try:
            p = normcase(realpath(p))
        except Exception:
            return False
        return p == root or p.startswith(root_prefix)

    def deny(event, detail=""):
        raise PermErr("sandbox: %s is not allowed%s" % (event, (" (" + detail + ")") if detail else ""))

    deny_prefixes = (
        "socket.", "subprocess.", "ctypes.", "ftplib.", "smtplib.", "imaplib.", "poplib.",
        "nntplib.", "telnetlib.", "http.client.", "urllib.", "webbrowser.", "winreg.",
        "os.exec", "os.spawn", "os.posix_spawn", "os.fork", "pty.", "msvcrt.", "syslog.",
        "_winapi.", "signal.pthread_kill", "ensurepip.", "pdb.", "resource.", "fcntl.",
    )
    deny_exact = frozenset((
        "os.system", "os.startfile", "os.startfile/2", "os.kill", "os.killpg",
        "os.add_dll_directory", "os.chroot", "os.setxattr",
        "os.removexattr", "os.lockf", "os.chflags", "os.lchflags", "os.chown",
        "os.symlink", "os.link", "os.mkfifo", "os.mknod",
    ))
    # events whose first argument (and for path2 also the second) is a path that gets modified
    path1 = frozenset((
        "os.remove", "os.rmdir", "os.mkdir", "os.chmod", "os.truncate", "os.utime", "os.chdir",
        "shutil.rmtree", "shutil.chown", "shutil.make_archive", "tempfile.mkstemp",
        "tempfile.mkdtemp", "sqlite3.connect", "sqlite3.connect/handle",
    ))
    path2 = frozenset((
        "os.rename", "shutil.move", "shutil.copyfile", "shutil.copymode", "shutil.copystat",
        "shutil.copytree", "shutil.unpack_archive",
    ))
    blocked_imports = frozenset(("ctypes", "_ctypes", "pip", "ensurepip", "venv"))
    state = {"armed": False}

    def hook(event, args):
        if not state["armed"]:
            return
        if event == "open":
            path, mode, flags = (args + (None, None, None))[:3]
            writing = False
            if isinstance_(mode, str_) and any_(c in mode for c in "wax+"):
                writing = True
            elif isinstance_(flags, int_) and (flags & write_flags):
                writing = True
            if writing and not inside(path):
                deny("open for writing outside the sandbox directory", str_(path)[:200])
            return
        if event == "import":
            name = args[0]
            if name in blocked_imports:
                raise ImportError("sandbox: import of %r is not allowed" % (name,))
            return
        if event == "sys.addaudithook":
            # CPython: a RuntimeError from an existing hook makes addaudithook a silent no-op.
            raise RuntimeError("sandbox: sys.addaudithook is not allowed")
        if event in deny_exact:
            deny(event)
        if event in path1:
            p = args[0] if args else None
            if event.startswith("sqlite3") and not isinstance_(p, (str_, bytes_)):
                return
            if event.startswith("sqlite3") and fsdecode(p) in (":memory:", ""):
                return
            if not inside(p):
                deny(event + " outside the sandbox directory", str_(p)[:200])
            return
        if event in path2:
            src = args[0] if args else None
            dst = args[1] if len(args) > 1 else None
            mutates_src = event in ("os.rename", "shutil.move")
            if (mutates_src and not inside(src)) or not inside(dst):
                deny(event + " outside the sandbox directory")
            return
        for pre in deny_prefixes:
            if event.startswith(pre):
                deny(event)

    # Pre-import what the traceback machinery needs, so a blocked import inside the hook era
    # cannot break error reporting.
    import traceback  # noqa: F401
    import linecache  # noqa: F401
    import encodings.idna  # noqa: F401

    code = compile(source, "prog.py", "exec")
    glb = {"__name__": "__main__", "__file__": "prog.py", "__builtins__": __builtins__}
    linecache.cache["prog.py"] = (len(source), None, source.splitlines(True), "prog.py")

    if not no_hook:
        sys.addaudithook(hook)
        state["armed"] = True
    try:
        exec(code, glb)
    except SystemExit:
        raise
    except BaseException:
        et, ev, tb = sys.exc_info()
        try:
            traceback.print_exception(et, ev, tb.tb_next)
        except BaseException:
            try:
                sys.stderr.write("%s: %s\n" % (getattr(et, "__name__", "Error"), ev))
            except BaseException:
                pass
        try:
            sys.stdout.flush()
            sys.stderr.flush()
        except BaseException:
            pass
        os._exit(1)
    try:
        sys.stdout.flush()
        sys.stderr.flush()
    except BaseException:
        os._exit(1)


_main()

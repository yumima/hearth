"""The code interpreter (5.4): Python the model writes, run where it can't
reach anything of the person's.

Each run is a fresh Python process in bubblewrap:
- no network (its own empty network namespace)
- the system read-only; /home, /root, /run, /media, /mnt and /tmp empty — none
  of the person's files are there — and only its working folder writable
- limits: CPU seconds, memory, file size, number of processes, wall time
- a small environment: no tokens, no keys, no desktop

Its working folder belongs to a session (the chat, as the client names it), so
the files one run writes are there for the next (variables are not: each run
is a new process). Files it writes are offered back (4.17): listed with an
address under /v1/files/<session>/<name>.

Without bubblewrap there is no interpreter: refused, not run unconfined.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

from . import paths

WALL_S = 60
CPU_S = 60
MEMORY_BYTES = 2 * 1024**3
FILE_BYTES = 50 * 1024**2
OUT_CHARS = 20_000
FILES_MAX = 20
FOLDER_BYTES = 1024**3        # a chat's working folder, all its files together
TMP_BYTES = 256 * 1024**2     # its /tmp (memory, so small)
KEEP_DAYS = 7
_SESSION = re.compile(r"^[A-Za-z0-9_-]{1,64}\Z")
_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 ._()-]{0,120}\Z")
_LIBS = ("numpy", "pandas", "matplotlib", "PIL", "openpyxl", "docx", "pptx", "reportlab", "scipy", "sympy")
_available: tuple[str, ...] | None = None

TOOL_NAME = "run_python"


def python() -> str:
    # (normalised, not resolved: a venv's python is a link, and its packages come with the venv's own path)
    return os.path.abspath(os.environ.get("HEARTH_INTERPRETER_PYTHON") or sys.executable)


def available() -> bool:
    return bool(shutil.which("bwrap")) and bool(shutil.which("prlimit")) and sys.platform.startswith("linux")


def root() -> Path:
    return paths.data_dir() / "interpreter"


def session_dir(session: str) -> Path:
    if not _SESSION.match(session or ""):
        raise ValueError("not a session name")
    return root() / session


def _hidden() -> list[str]:
    """What the run must not see: the person's folders, and hearth's own (its data
    and settings, wherever installed: other chats' folders are in there)."""
    out = [h for h in ("/home", "/root", "/run", "/var/run", "/media", "/mnt", "/srv")
           if os.path.isdir(h) and not os.path.islink(h)]
    for d in (paths.data_dir(), paths.home()):
        d = os.path.realpath(d)
        if os.path.isdir(d) and not any(d == h or d.startswith(h + "/") for h in out):
            out.append(d)
    return out


def argv_hides(d) -> bool:
    """Is folder d out of a run's sight? (for tests and `hearth doctor`)"""
    d = os.path.realpath(d)
    return any(d == h or d.startswith(h + "/") for h in _hidden()) or d.startswith("/tmp/")


def _limits_argv(nproc: int) -> list[str]:
    """The limits, set by prlimit before bwrap runs (no Python between fork and exec)."""
    return [shutil.which("prlimit") or "prlimit", f"--cpu={CPU_S}", f"--as={MEMORY_BYTES}", f"--fsize={FILE_BYTES}",
            f"--nproc={nproc}", "--core=0", "--"]


def _argv(work: Path, py: str) -> list[str]:
    a = [shutil.which("bwrap") or "bwrap", "--ro-bind", "/", "/", "--dev", "/dev", "--proc", "/proc",
         "--size", str(TMP_BYTES), "--tmpfs", "/tmp", "--unshare-all", "--die-with-parent", "--new-session",
         "--cap-drop", "ALL"]
    hidden = _hidden()
    for h in hidden:
        a += ["--size", str(TMP_BYTES), "--tmpfs", h]
    under = lambda p, dirs: any(p == d or p.startswith(d + "/") for d in dirs)  # noqa: E731
    screened = hidden + ["/tmp"]
    # (the interpreter, its standard library and packages, read-only, if hidden above; never a whole hidden folder)
    # (nor a folder holding the person's home or hearth's: a Python installed there is refused, not run)
    kept = [os.path.realpath(d) for d in (Path.home(), paths.data_dir(), paths.home())]
    bound = [p for p in _prefixes(py) if under(p, screened) and p not in screened
             and not any(under(k, [p]) for k in kept)]
    for p in bound:
        a += ["--ro-bind", p, p]
    for target, link in _links(py):  # (and the links on the way there: a venv's python, uv's version folders)
        if under(link, screened) and not under(link, bound):
            a += ["--symlink", target, link]
    a += ["--bind", str(work), "/tmp/work", "--chdir", "/tmp/work"]
    return a


_prefix_cache: dict[str, list[str]] = {}
_link_cache: dict[str, list[tuple[str, str]]] = {}


def _walk(p: str, out: list, depth: int = 0) -> None:
    """The symbolic links met on the way to p, each as (what it says, where it is)."""
    cur = "/"
    for part in os.path.abspath(p).strip("/").split("/"):
        nxt = os.path.join(cur, part)
        if depth < 40 and os.path.islink(nxt):
            target = os.readlink(nxt)
            if (target, nxt) not in out:
                out.append((target, nxt))
            _walk(os.path.normpath(os.path.join(cur, target)), out, depth + 1)
            nxt = os.path.realpath(nxt)
        cur = nxt


def _links(py: str) -> list[tuple[str, str]]:
    if py not in _link_cache:
        _prefixes(py)
    return _link_cache.get(py, [])


def _prefixes(py: str) -> list[str]:
    """Where that Python lives: its executable's folder, sys.prefix and sys.base_prefix."""
    if py not in _prefix_cache:
        got = {str(Path(py).resolve().parent)}
        links: list[tuple[str, str]] = []
        _walk(py, links)
        try:
            out = subprocess.run([py, "-I", "-c", "import sys; print(sys.prefix); print(sys.base_prefix)"],
                                 capture_output=True, text=True, timeout=10).stdout.split()
            got |= {str(Path(x).resolve()) for x in out}
            for x in out:
                _walk(x, links)
        except (OSError, subprocess.SubprocessError):
            pass
        _prefix_cache[py] = sorted(got)
        _link_cache[py] = links
    return _prefix_cache[py]


def _nproc() -> int:
    # (a per-user count of threads, all the person's in it: room for 256 more, not a fork bomb's worth)
    return sum(_tasks(d) for d in os.listdir("/proc") if d.isdigit() and _uid_of(d) == os.getuid()) + 256


def _folder_bytes(work: Path) -> int:
    n = 0
    for f in work.rglob("*"):
        try:
            st = f.lstat()
        except OSError:
            continue
        n += st.st_blocks * 512
    return n


def _uid_of(pid: str) -> int:
    try:
        return os.stat(f"/proc/{pid}").st_uid
    except OSError:
        return -1


def _tasks(pid: str) -> int:
    """Its threads: the limit counts each."""
    try:
        return len(os.listdir(f"/proc/{pid}/task"))
    except OSError:
        return 1


def _env() -> dict:
    return {"PATH": "/usr/local/bin:/usr/bin:/bin", "HOME": "/tmp/work", "LANG": "C.UTF-8", "MPLBACKEND": "Agg",
            "PYTHONDONTWRITEBYTECODE": "1", "PYTHONUNBUFFERED": "1", "TMPDIR": "/tmp", "OPENBLAS_NUM_THREADS": "4"}


def _snapshot(work: Path) -> dict[str, tuple[int, int]]:
    out = {}
    for f in work.rglob("*"):
        if f.is_file() and not f.is_symlink():
            st = f.stat()
            out[f.relative_to(work).as_posix()] = (st.st_size, st.st_mtime_ns)
    return out


_failed_at = 0.0
RETRY_S = 600


def works() -> bool:
    """Does a run work here (bwrap may be there and still refused namespaces)?
    Asked once inside the sandbox; a failure is asked again after ten minutes."""
    global _available, _failed_at
    if _available is not None:
        return True
    if not available() or time.monotonic() - _failed_at < RETRY_S and _failed_at:
        return False
    probe = ("import importlib.util, json; print(json.dumps([m for m in %r if importlib.util.find_spec(m)]))" % (_LIBS,))
    got = run_code(probe, None)
    try:
        found = tuple(json.loads(got.get("stdout", "").strip().splitlines()[-1]))
    except (ValueError, IndexError):
        found = None
    if got.get("exit") != 0 or found is None:
        _failed_at = time.monotonic()
        return False
    _available = found
    return True


def libraries() -> tuple[str, ...]:
    """The libraries the interpreter's Python has (asked once, inside the sandbox)."""
    return _available if works() and _available is not None else ()


def prune(now: float | None = None) -> None:
    now = now or time.time()
    d = root()
    if not d.is_dir():
        return
    for s in d.iterdir():
        try:
            if s.is_dir() and now - s.stat().st_mtime > KEEP_DAYS * 86400:
                shutil.rmtree(s, ignore_errors=True)
        except OSError:
            continue


def run_code(code: str, session: str | None, timeout: float = WALL_S) -> dict:
    """{"exit", "stdout", "stderr", "files": [{"name", "size", "url"}], "seconds"}."""
    if not available():
        return {"exit": 127, "stdout": "", "stderr": "the code interpreter needs bubblewrap (bwrap), not found here",
                "files": [], "seconds": 0}
    prune()  # (sessions not used in a week)
    if session:
        work = session_dir(session)
        work.mkdir(parents=True, exist_ok=True, mode=0o700)
        os.utime(work)
    else:
        import tempfile
        work = Path(tempfile.mkdtemp(prefix="hearth-interp-"))
    before = _snapshot(work)
    import secrets
    script = f".main-{secrets.token_hex(6)}.py"  # (its own: two runs at once in one chat don't swap code)
    (work / script).write_text(code, encoding="utf-8")
    py = python()
    t0 = time.monotonic()
    full = False
    try:
        p = subprocess.Popen([*_limits_argv(_nproc()), *_argv(work, py), py, "-I", f"/tmp/work/{script}"],
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE, stdin=subprocess.DEVNULL, env=_env(),
                             start_new_session=True)
        try:
            deadline = t0 + timeout
            while True:  # (watched: a folder that grows past its share is stopped, not left to fill the disk)
                try:
                    out, err = p.communicate(timeout=0.5)
                    rc = p.returncode
                    break
                except subprocess.TimeoutExpired:
                    if _folder_bytes(work) > FOLDER_BYTES:
                        full = True
                    elif time.monotonic() < deadline:
                        continue
                    p.kill()
                    out, err = p.communicate()
                    rc = 124
                    err += (f"\n(stopped: the working folder passed {FOLDER_BYTES // 1024**3} GB)" if full
                            else f"\n(stopped after {int(timeout)} s)").encode()
                    break
        finally:
            if p.poll() is None:
                p.kill()
                p.wait()
    finally:
        try:
            (work / script).unlink(missing_ok=True)
        except OSError:  # (a run may have put a folder there)
            shutil.rmtree(work / script, ignore_errors=True)
    seconds = round(time.monotonic() - t0, 2)
    files = []
    if session and (full or _folder_bytes(work) > FOLDER_BYTES):  # (what this run added goes: the folder's share)
        for name, meta in _snapshot(work).items():
            if before.get(name) != meta:
                (work / name).unlink(missing_ok=True)
        err += f"\n(the files this run wrote were removed: the chat's folder holds {FOLDER_BYTES // 1024**3} GB at most)".encode()
    if session:
        after = _snapshot(work)
        for name, meta in sorted(after.items()):
            if before.get(name) == meta or name.startswith(".") or "/" in name or not _NAME.match(name):
                continue
            files.append({"name": name, "size": meta[0], "url": f"/v1/files/{session}/{name}"})
        files = files[:FILES_MAX]
    else:
        shutil.rmtree(work, ignore_errors=True)
    dec = lambda b: b.decode("utf-8", "replace")  # noqa: E731
    o, e = dec(out), dec(err)
    if rc == -9 or "MemoryError" in e:
        e += f"\n(memory limit: {MEMORY_BYTES // 1024**3} GB)"
    return {"exit": rc, "stdout": o[-OUT_CHARS:], "stderr": e[-OUT_CHARS // 2:], "files": files, "seconds": seconds}


def as_result(r: dict) -> str:
    """What the model reads of a run."""
    parts = [f"exit {r['exit']} · {r['seconds']} s"]
    if r["stdout"].strip():
        parts.append("stdout:\n" + r["stdout"].rstrip())
    if r["stderr"].strip():
        parts.append("stderr:\n" + r["stderr"].rstrip())
    if r["files"]:
        parts.append("files written (the person sees them as downloads; mention them by name, don't paste their "
                     "address):\n" + "\n".join(f"- {f['name']} ({f['size']:,} bytes)" for f in r["files"]))
    return "\n\n".join(parts)


def tool_spec() -> dict:
    libs = ", ".join(libraries()) or "the standard library only"
    return {"type": "function", "function": {
        "name": TOOL_NAME,
        "description": (
            "Run Python 3 code and get its output: for calculations, data analysis, converting or making files. "
            f"Available beyond the standard library: {libs}. No network and no access to the person's files; "
            "a working folder (the current directory) keeps files between runs in this chat, variables don't. "
            "Write files there (e.g. report.csv, chart.png, notes.docx) to give them to the person. "
            f"Print what you need to see; {WALL_S} s and {MEMORY_BYTES // 1024**3} GB at most."),
        "parameters": {"type": "object", "properties": {"code": {"type": "string", "description": "the whole program"}},
                       "required": ["code"]}}}


def file_path(session: str, name: str) -> Path | None:
    """A file a run wrote, if it is one (no paths out of its folder)."""
    try:
        d = session_dir(session)
    except ValueError:
        return None
    if not _NAME.match(name or "") or "/" in name:
        return None
    p = d / name
    return p if p.is_file() and not p.is_symlink() else None


def open_file(session: str, name: str) -> tuple[int, int] | None:
    """(fd, size) of a file a run wrote, opened without following a link: a run
    may swap the file for a link between a look and the open (the fd is what is served)."""
    import stat
    p = file_path(session, name)
    if p is None:
        return None
    try:
        fd = os.open(p, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except OSError:
        return None
    st = os.fstat(fd)
    if not stat.S_ISREG(st.st_mode):
        os.close(fd)
        return None
    return fd, st.st_size


def listing(session: str) -> list[dict]:
    """The session's files, newest first (links and dot-files left out)."""
    import stat
    d = session_dir(session)
    out = []
    for f in d.iterdir() if d.is_dir() else ():
        try:
            st = f.lstat()
        except OSError:
            continue
        if stat.S_ISREG(st.st_mode) and not f.name.startswith(".") and _NAME.match(f.name):
            out.append({"name": f.name, "size": st.st_size, "modified": int(st.st_mtime),
                        "url": f"/v1/files/{session}/{f.name}"})
    return sorted(out, key=lambda x: -x["modified"])

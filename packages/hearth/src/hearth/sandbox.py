"""The coding agent's shell, confined (DESIGN.md 2.11).

A command the agent runs sees the machine read-only, may write only in the
project and a private /tmp, has no network, cannot read the places secrets are
kept (~/.ssh, cloud credentials, password stores, browser profiles, hearth's own
config and tokens), and gets no environment variable that looks like a secret.
Inside the project, the files that make things run later by themselves (git's
hooks and config, direnv, editor and CI settings) stay read-only, so a command
can't leave something behind that runs outside the sandbox.

Linux: bubblewrap. macOS: Seatbelt (sandbox-exec), tested only in CI, with these
differences: the temp folders (/tmp, /var/folders) are writable and shared, not
private; a background process can outlive its command (no process namespace);
git hooks, editor and CI settings can't be made at all, where Linux moves them
out afterwards. Windows: none; approvals are the only guard. A command that needs more
runs outside only when the user says so, each time; never retried unconfined
silently. The sandbox is one layer among several, not a guarantee.
"""

from __future__ import annotations

import functools
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

from . import paths

# Where secrets are kept, relative to home. Hidden (an empty folder, or nothing) inside.
_SECRET_DIRS = (".ssh", ".aws", ".gnupg", ".azure", ".kube", ".docker", ".password-store", ".config/gcloud",
                ".config/gh", ".config/hub", ".config/op", ".config/1Password", ".config/Bitwarden",
                ".mozilla", ".config/google-chrome", ".config/chromium", ".config/BraveSoftware",
                ".config/microsoft-edge", ".local/share/keyrings", ".thunderbird", ".hearth",
                "Library/Keychains", "Library/Application Support/Google/Chrome",
                "Library/Application Support/Firefox", ".config/hearth-client")
_SECRET_FILES = (".netrc", ".git-credentials", ".pypirc", ".npmrc", ".yarnrc", ".docker/config.json",
                 ".config/git/credentials", ".pgpass", ".my.cnf", ".boto", ".s3cfg")
# In the project: what runs later, outside the sandbox, if a command changes it.
# Read-only where they exist (.git whole: its hooks and config, and those of its
# submodules; a mount point can't be renamed away either); one a command creates
# is moved out of the project afterwards (see `moved`).
_PROJECT_KEEP = (".git", ".envrc", ".vscode", ".idea", ".devcontainer", ".github",
                 ".gitlab", ".gitlab-ci.yml", ".claude", ".cursor", ".windsurf", ".gemini", ".hearth", ".husky",
                 ".circleci", ".mcp.json", ".pre-commit-config.yaml", ".gitmodules")
_SECRET_ENV = re.compile(r"(KEY|TOKEN|SECRET|PASSW|PASSPHRASE|CREDENTIAL|COOKIE|SESSION|AUTH|PAT$|_PAT_|DSN|"
                         r"DATABASE_URL|^DBUS_|^XDG_RUNTIME_DIR$|_SOCK$|^DOCKER_HOST$|^WAYLAND_DISPLAY$|^DISPLAY$)",
                         re.I)
_USERINFO = re.compile(r"://[^/@\s:]+:[^/@\s]+@")  # a URL with a password in it
_KEEP_ENV = {"PATH", "HOME", "USER", "LOGNAME", "LANG", "LC_ALL", "LC_CTYPE", "TERM", "SHELL", "TZ", "TMPDIR",
             "PYTHONPATH", "VIRTUAL_ENV", "NODE_PATH", "GOPATH", "CARGO_HOME", "RUSTUP_HOME"}

NOTE = ("(ran in the sandbox: no network; writes only in the project and /tmp; .git (so git commits), editor, "
        "CI and agent settings read-only. If it needs more, call run_shell again with unsandboxed: true — the user is "
        "asked.)")


def _settings_file() -> Path:
    return paths.home() / "agent" / "settings.json"


def wanted() -> bool:
    """On unless the user turned it off (/sandbox off, or HEARTH_SANDBOX=0)."""
    if os.environ.get("HEARTH_SANDBOX", "").strip() in ("0", "off", "false"):
        return False
    try:
        return json.loads(_settings_file().read_text(encoding="utf-8")).get("sandbox", "on") != "off"
    except (OSError, ValueError, AttributeError):
        return True


def set_wanted(on: bool) -> None:
    p = _settings_file()
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
        d = d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        d = {}
    d["sandbox"] = "on" if on else "off"
    p.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    fd = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with open(fd, "w", encoding="utf-8") as f:
        json.dump(d, f, indent=1)


@functools.cache
def kind() -> str:
    """'bubblewrap', 'seatbelt', or '' where there is none that works here."""
    if sys.platform.startswith("linux"):
        bwrap = shutil.which("bwrap")
        if not bwrap:
            return ""
        try:  # user namespaces or a new /proc may be refused (a container, a hardened kernel): tried, as used
            ok = subprocess.run([bwrap, *_BWRAP_BASE, "--", "true"], capture_output=True, timeout=10).returncode == 0
        except (OSError, subprocess.SubprocessError):
            ok = False
        return "bubblewrap" if ok else ""
    if sys.platform == "darwin" and Path("/usr/bin/sandbox-exec").exists():
        return "seatbelt"
    return ""


def describe() -> str:
    k = kind()
    if not wanted():
        return "off (/sandbox on turns it on)"
    if not k:
        return ("none here (" + ("install bubblewrap" if sys.platform.startswith("linux") else
                                 "Windows: approvals only" if sys.platform == "win32" else "no sandbox-exec") + ")")
    return f"{k}: no network; writes only in the project and /tmp; secrets hidden"


def active() -> bool:
    return wanted() and bool(kind())


def env() -> dict:
    """The environment a sandboxed command gets: no secrets, no way to the desktop's
    sockets, and a temp folder it can write."""
    e = {k: v for k, v in os.environ.items()
         if (k in _KEEP_ENV or not _SECRET_ENV.search(k)) and not _USERINFO.search(v)}
    e["TMPDIR"] = "/tmp"
    return e


_BWRAP_BASE = ["--ro-bind", "/", "/", "--dev", "/dev", "--proc", "/proc", "--tmpfs", "/tmp",
               "--unshare-net", "--unshare-ipc", "--unshare-pid", "--unshare-uts", "--die-with-parent", "--new-session"]


def kept_now(root: Path) -> set[str]:
    """Which of the files that run later by themselves are in the project now."""
    return {k for k in _PROJECT_KEEP if os.path.lexists(root / k)}


def moved(root: Path, before: set[str]) -> list[str]:
    """Those a sandboxed command made, moved out of the project (to hearth's folder,
    nothing lost): they would run later, outside the sandbox."""
    out = []
    for k in sorted(kept_now(root) - before):
        dest = paths.home() / "agent" / "blocked" / f"{time.time_ns()}-{os.getpid()}"
        try:
            dest.mkdir(parents=True, exist_ok=True, mode=0o700)
            shutil.move(str(root / k), str(dest / k.replace("/", "_")))
            out.append(f"{k} (moved to {dest})")
        except OSError:
            out.append(f"{k} (could not be moved: check it)")
    return out


def wrap(cmd: str, root: Path) -> list[str]:
    """argv that runs `cmd` with sh in `root`, confined."""
    home = Path.home()
    root = root.resolve()
    if kind() == "bubblewrap":
        a = [shutil.which("bwrap") or "bwrap", *_BWRAP_BASE]
        for run in ("/run", "/var/run"):  # sockets (D-Bus, systemd, docker, agents): a way out of any sandbox
            if os.path.isdir(run) and not os.path.islink(run) and not (Path(run) == root or Path(run) in root.parents):
                a += ["--tmpfs", run]
        a += ["--bind", str(root), str(root)]  # first: a later mount over part of it is kept
        for d in _SECRET_DIRS:
            p = home / d
            if p.is_dir() and not (root == p or p in root.parents):  # (a project inside one stays reachable)
                a += ["--tmpfs", str(p)]
        for f in _SECRET_FILES:
            p = home / f
            if p.is_file():
                a += ["--ro-bind", "/dev/null", str(p)]
        for k in _PROJECT_KEEP:
            p = root / k
            if p.exists() and not p.is_symlink():
                a += ["--ro-bind", str(p), str(p)]
        hearth_home = paths.home().resolve()
        if hearth_home.is_dir() and not (hearth_home == root or hearth_home in root.parents):
            a += ["--tmpfs", str(hearth_home)]
        return a + ["--chdir", str(root), "--", "/bin/sh", "-c", cmd]
    if kind() == "seatbelt":
        return ["/usr/bin/sandbox-exec", "-p", _seatbelt(root, home), "/bin/sh", "-c", cmd]
    raise RuntimeError("no sandbox here")


def _q(p: Path | str) -> str:
    return json.dumps(str(p))  # a Seatbelt string: double-quoted, backslash-escaped


def _seatbelt(root: Path, home: Path) -> str:
    deny_read = [home / d for d in _SECRET_DIRS] + [home / f for f in _SECRET_FILES] + [paths.home()]
    keep = [root / k for k in _PROJECT_KEEP]
    return "\n".join([
        "(version 1)", "(allow default)",
        "(deny network*)",
        "(deny file-write*)",
        f"(allow file-write* (subpath {_q(root)}) (subpath \"/private/tmp\") (subpath \"/private/var/folders\")"
        " (literal \"/dev/null\") (literal \"/dev/tty\"))",
        *[f"(deny file-write* (subpath {_q(p)}))" for p in keep],
        *[f"(deny file-read* (subpath {_q(p)}))" for p in deny_read if not (p == root or p in root.parents)],
    ])

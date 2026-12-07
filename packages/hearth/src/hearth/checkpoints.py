"""Checkpoints of a project's files, for /undo (DESIGN.md 2.6).

Before each prompt the agent snapshots the project's work tree: every file git
would see (its .gitignore kept, the usual build folders left out), as a commit
in a private repository of hearth's own, ~/.hearth/agent/checkpoints/<id>,
with the project as its work tree. The project's own repository, index and
refs are never touched, and a folder that is not a repository works the same.
Because the snapshot is of the files, /undo also takes back what a shell
command changed in the project (Claude Code's checkpoints don't).

Restoring writes the snapshot's files back and removes the files made since
that the snapshot didn't have (ignored ones are left alone). The state before
the restore is snapshotted first, so an undo can itself be undone.

git runs with the project's programs off: no hooks, no fsmonitor, no filters
from the project's config (it is our repository's config that applies), and
no global or system config."""

from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from . import paths

MAX_FILES = 20000
MAX_BYTES = 300 * 1024 * 1024
_EXCLUDE = (".git/", "node_modules/", "__pycache__/", ".venv/", "venv/", "build/", "dist/", ".tox/",
            ".mypy_cache/", ".pytest_cache/", "target/", ".next/", ".hearth/checkpoints/")


class Unavailable(Exception):
    """No checkpoint: git missing, the project too big (lasting), or git failed (perhaps passing)."""

    def __init__(self, why: str, lasting: bool = False):
        super().__init__(why)
        self.lasting = lasting

KEEP = 300  # checkpoints kept per project; older ones are let go


def _dir(root: Path) -> Path:
    d = paths.home() / "agent" / "checkpoints" / hashlib.sha1(str(root).encode()).hexdigest()[:16]
    return d


def _git(root: Path, *args: str, env: dict | None = None, input: str | None = None, tree: bool = True) -> str:
    git = shutil.which("git")
    if git is None:
        raise Unavailable("git is not installed", lasting=True)
    gd = _dir(root)
    base = {"PATH": os.environ.get("PATH", ""), "HOME": str(gd), "GIT_DIR": str(gd), "GIT_WORK_TREE": str(root),
            "GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": os.devnull, "GIT_TERMINAL_PROMPT": "0",
            "GIT_AUTHOR_NAME": "hearth", "GIT_AUTHOR_EMAIL": "hearth@localhost",
            "GIT_COMMITTER_NAME": "hearth", "GIT_COMMITTER_EMAIL": "hearth@localhost", **(env or {})}
    if not tree:
        del base["GIT_WORK_TREE"], base["GIT_DIR"]
    try:
        r = subprocess.run([git, "-c", "core.hooksPath=/dev/null", "-c", "core.fsmonitor=false",
                            "-c", "core.autocrlf=false", "-c", "core.safecrlf=false", "-c", "gc.auto=0", *args],
                           cwd=root, env=base, capture_output=True, text=True, input=input, timeout=120)
    except (OSError, subprocess.TimeoutExpired) as e:
        raise Unavailable(f"git: {e}") from None
    if r.returncode != 0:
        raise Unavailable(f"git {args[0]}: {r.stderr.strip()[-300:]}")
    return r.stdout


def _init(root: Path) -> None:
    gd = _dir(root)
    if (gd / "HEAD").exists():
        return
    gd.mkdir(parents=True, exist_ok=True, mode=0o700)
    _git(root, "init", "-q", "--bare", str(gd), tree=False)
    (gd / "info").mkdir(exist_ok=True)
    (gd / "info" / "exclude").write_text("\n".join(_EXCLUDE) + "\n")
    (gd / "hearth-root").write_text(str(root) + "\n")


def _files(root: Path, env: dict) -> list[str]:
    """The files a snapshot would take, stopping as soon as there are too many (a home folder
    is not walked to its end)."""
    git = shutil.which("git")
    gd = _dir(root)
    full = {"PATH": os.environ.get("PATH", ""), "HOME": str(gd), "GIT_DIR": str(gd), "GIT_WORK_TREE": str(root),
            "GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": os.devnull, **env}
    p = subprocess.Popen([git, "-c", "core.fsmonitor=false", "ls-files", "-z", "--others", "--cached",
                          "--exclude-standard"], cwd=root, env=full, stdout=subprocess.PIPE,
                         stderr=subprocess.DEVNULL)
    out, buf = [], b""
    try:
        while chunk := p.stdout.read(65536):
            buf += chunk
            *names, buf = buf.split(b"\0")
            out += [n.decode("utf-8", "surrogateescape") for n in names if n]
            if len(out) > MAX_FILES:
                raise Unavailable(f"more than {MAX_FILES:,} files: too many to checkpoint", lasting=True)
    finally:
        p.kill()
        p.wait()
    return out


def snapshot(root: Path, label: str) -> str:
    """A checkpoint of root's files now; its commit id."""
    root = Path(root).resolve()
    _init(root)
    # an index of its own, kept: git add then rehashes only what changed since the last snapshot
    env = {"GIT_INDEX_FILE": str(_dir(root) / "snapshot-index")}
    size = 0
    for f in _files(root, env):
        try:
            size += (root / f).lstat().st_size
        except OSError:
            pass
        if size > MAX_BYTES:
            raise Unavailable("the project is too big to checkpoint", lasting=True)
    _git(root, "add", "-A", "--", ".", env=env)
    tree = _git(root, "write-tree", env=env).strip()
    commit = _git(root, "commit-tree", tree, "-m", label).strip()
    _git(root, "update-ref", f"refs/hearth/{commit}", commit)  # kept from gc
    _prune(root)
    return commit


def _prune(root: Path) -> None:
    """The newest KEEP checkpoints stay; older refs go (and their objects, at a gc)."""
    refs = _git(root, "for-each-ref", "--sort=-committerdate", "--format=%(refname)", "refs/hearth/").split()
    if len(refs) > KEEP:
        # NUL-separated: no newline for Windows' text mode to turn into \r\n
        _git(root, "update-ref", "--stdin", "-z", input="".join(f"delete {r}\0\0" for r in refs[KEEP:]))
        try:
            _git(root, "gc", "--auto", "--quiet")
        except Unavailable:
            pass


def changed(root: Path, commit: str) -> list[str]:
    """The files that differ between the checkpoint and the project now."""
    now = snapshot(root, "compare")
    out = _git(Path(root).resolve(), "diff", "--name-only", "-z", "--no-renames", commit, now).split("\0")
    return [f for f in out if f]


def restore(root: Path, commit: str) -> tuple[str, list[str]]:
    """Put root's files back as they were at `commit`. (A checkpoint of how they
    were just before, to undo the undo; the files changed.)"""
    root = Path(root).resolve()
    before = snapshot(root, "before restore")
    diff = _git(root, "diff", "--name-status", "-z", "--no-renames", commit, before).split("\0")
    pairs = [(diff[i], diff[i + 1]) for i in range(0, len(diff) - 1, 2) if diff[i]]
    # what was changed or removed is written back first; only when that worked are new files removed
    with tempfile.TemporaryDirectory() as tmp:
        env = {"GIT_INDEX_FILE": str(Path(tmp) / "index")}
        _git(root, "read-tree", commit, env=env)
        names = [f for s, f in pairs if s != "A"]
        if names:
            _git(root, "checkout-index", "-f", "-z", "--stdin", env=env, input="\0".join(names) + "\0")
    for status, f in pairs:
        if status == "A":  # made since the checkpoint: not there then
            p = root / f
            try:
                if p.is_symlink() or p.is_file():
                    p.unlink()
                d = p.parent
                while d != root and d.is_dir() and not any(d.iterdir()):
                    d.rmdir()
                    d = d.parent
            except OSError:
                pass
    return before, [f for _, f in pairs]


def forget(root: Path) -> None:
    shutil.rmtree(_dir(Path(root).resolve()), ignore_errors=True)

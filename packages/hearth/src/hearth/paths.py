"""Where hearth keeps things.

Two places. `home()` is the user's settings and hearth's small state (config,
logs, pid files): ~/.hearth, or HEARTH_HOME. `data_dir()` is what hearth
installs and downloads (its programs, models, voices), in the folder each system
has for that; the installer puts everything there and uninstalling removes it.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path


def home() -> Path:
    return Path(os.environ.get("HEARTH_HOME") or "~/.hearth").expanduser()


_HEARTHS_FILES = ("config.yaml", "trusted.json", "measured.json", "secrets.env")
_HEARTHS_SUFFIXES = (".log", ".pid", ".tmp")
_child_umask: int | None = None  # the umask the engine was started with, for what it starts


def make_private() -> None:
    """Keep what the engine writes to its owner. Its folder holds the config
    (with API keys or their names), the logs (with prompts in them) and the
    folders it trusts: other accounts on the computer shouldn't read them. New
    files from this process are private (umask 077, set by `hearth serve`);
    what it starts — Ollama, ComfyUI, SearXNG — gets the umask it had
    (child_umask), since they may write to stores others share. Of what is
    already there, hearth's own files are made private, and its folders when
    they are the usual ones."""
    global _child_umask
    if os.name != "posix":
        return
    if _child_umask is None:
        _child_umask = os.umask(0o077)
    from . import config as cfgmod  # its folder may be elsewhere (HEARTH_CONFIG)
    default_home = Path("~/.hearth").expanduser()
    state = Path(os.environ.get("XDG_STATE_HOME") or "~/.local/state").expanduser() / "hearth"
    for d in {home(), state, cfgmod.config_path().parent}:
        try:
            if not d.is_dir():
                continue
            if d in (default_home, state):
                d.chmod(0o700)
            for f in d.iterdir():
                if f.is_file() and not f.is_symlink() and (
                        f.name.startswith(_HEARTHS_FILES) or any(x in f.name for x in _HEARTHS_SUFFIXES)):
                    f.chmod(0o600)
        except OSError:
            pass


def child_umask() -> dict:
    """Popen arguments: the umask the engine was started with (see make_private)."""
    return {"umask": _child_umask} if _child_umask is not None and os.name == "posix" else {}


def write_private(p: Path, text: str) -> None:
    """Write a file only its owner can read, from its first byte: a temporary
    file made 0600 at creation, then moved into place."""
    tmp = p.with_suffix(p.suffix + ".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        if os.name == "posix":
            os.fchmod(fd, 0o600)  # an older .tmp kept its mode
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            fd = -1
            f.write(text)
    finally:
        if fd >= 0:
            os.close(fd)
    tmp.replace(p)


def data_dir() -> Path:
    """finterm's HearthService::install_dir() is this folder, too: it finds
    hearth's program in bin/ there. An installed hearth is in it, wherever it was
    put, and needs no variable to know."""
    prefix = Path(sys.prefix)
    if prefix.parent.parent.name == "versions" and (prefix.parents[2] / ".hearth-install").is_file():
        return prefix.parents[2]
    if env := os.environ.get("HEARTH_DATA"):
        return Path(env).expanduser()
    if sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
    elif sys.platform == "darwin":
        base = str(Path.home() / "Library" / "Application Support")
    else:
        xdg = os.environ.get("XDG_DATA_HOME") or ""
        base = xdg if os.path.isabs(xdg) else str(Path.home() / ".local" / "share")
    return Path(base) / "hearth"


def current() -> dict:
    """What the installer made current (install.py); {} without an installation."""
    try:
        d = json.loads((data_dir() / "current.json").read_text(encoding="utf-8"))
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def version_tuple(v: str) -> tuple[int, ...]:
    try:
        return tuple(int(x) for x in v.split("."))
    except ValueError:
        return ()


def chosen_ollama() -> Path:
    """Where the version `hearth update ollama` got is written down."""
    return data_dir() / "ollama" / "chosen"


def ollama_version() -> str:
    """Which of data_dir()/ollama to run: the one the person got, unless hearth has
    come with a newer one since. "" if there is none. (A source checkout's vendor/
    has no version written down: there, the one the person got is run until
    `hearth update ollama --rollback`.)"""
    came = str(current().get("ollama") or "")
    try:
        got = chosen_ollama().read_text(encoding="utf-8").strip()
    except OSError:
        return came
    return got if version_tuple(got) > version_tuple(came) else came


def voices_dir(engine: str) -> Path:
    """Where `engine`'s ("kokoro", "piper") voices are downloaded to."""
    return data_dir() / "voices" / engine


def voice_dirs(engine: str) -> list[Path]:
    """Where they may be: hearth's folder, then the one earlier versions shared
    with finterm, whose uninstaller could remove them."""
    xdg = os.environ.get("XDG_DATA_HOME") or str(Path.home() / ".local" / "share")
    return [voices_dir(engine), Path(xdg) / "finterm" / engine]


def find_in_checkout(*parts: str) -> Path | None:
    """`parts` under a folder above this file: a source checkout's vendor/."""
    for up in Path(__file__).resolve().parents:
        p = up.joinpath(*parts)
        if p.exists():
            return p
        if (up / ".git").exists():
            break
    return None

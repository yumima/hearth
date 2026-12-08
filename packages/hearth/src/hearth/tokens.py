"""Per-client API tokens (5.13).

Each program that uses the engine's API (finterm, a script, the window) can
have its own token, given by name and taken back by name:

    hearth token add finterm      → prints it once; also in ~/.hearth/tokens/finterm (0600)
    hearth token list
    hearth token remove finterm
    hearth token require on|off   → off by default: then the Host and Origin checks alone

Only a hash of each is kept in ~/.hearth/tokens/tokens.json. Hearth's own
terminal and window carry the token named "hearth", made when first needed and
readable only by this account (~/.hearth/tokens/hearth), so turning `require`
on breaks neither. A health or version probe needs none.
"""

from __future__ import annotations

import contextlib
import fcntl
import hashlib
import hmac
import json
import os
import re
import secrets
import time
from pathlib import Path

from . import paths

OWN = "hearth"
_NAME = re.compile(r"^[a-z0-9][a-z0-9_-]{0,31}$")
OPEN_PATHS = ("/admin/health", "/admin/version")  # (probes: whether hearth is there, not what it holds)
_cache: tuple[float, dict] | None = None


class Damaged(RuntimeError):
    """tokens.json can't be read: nothing is written over it (the person sees why)."""


def folder() -> Path:
    d = paths.home() / "tokens"
    d.mkdir(parents=True, exist_ok=True, mode=0o700)
    try:
        d.chmod(0o700)
    except OSError:
        pass
    return d


def _store() -> Path:
    return paths.home() / "tokens" / "tokens.json"  # (looked at on every request: no folder made by looking)


def _hash(t: str) -> str:
    return hashlib.sha256(t.encode()).hexdigest()


def load() -> dict:
    """{"require": bool, "clients": {name: {"sha256", "created"}}, "damaged": bool} (read again only when changed)."""
    global _cache
    p = _store()
    try:
        st = p.stat()
        m = (st.st_mtime_ns, st.st_ino, st.st_size)
    except FileNotFoundError:
        return {"require": False, "clients": {}, "damaged": False}
    except OSError:
        return {"require": True, "clients": {}, "damaged": True}
    if _cache and _cache[0] == m:
        return _cache[1]
    try:
        got = json.loads(p.read_text(encoding="utf-8"))
        data = {"require": got.get("require") is True,
                "clients": {n: c for n, c in (got.get("clients") or {}).items()
                            if isinstance(c, dict) and isinstance(c.get("sha256"), str)}, "damaged": False}
    except (OSError, ValueError, AttributeError):
        data = {"require": True, "clients": {}, "damaged": True}  # (a damaged file: closed, not open; never overwritten)
    _cache = (m, data)
    return data


def _save(data: dict) -> None:
    global _cache
    if data.get("damaged"):
        raise Damaged(f"{_store()} can't be read: fix it, or remove it to start again (every token then goes)")
    folder()
    paths.write_private(_store(), json.dumps({k: v for k, v in data.items() if k != "damaged"}, indent=2) + "\n")
    _cache = None


@contextlib.contextmanager
def _locked():
    """One writer at a time (the terminal, the engine's own agent, `hearth token`)."""
    with open(folder() / ".lock", "a") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lk, fcntl.LOCK_UN)


def valid_name(name: str) -> bool:
    return bool(_NAME.match(name or ""))


def add(name: str) -> str:
    """A new token for `name` (replacing one it had): returned once, and kept in its own private file."""
    if not valid_name(name):
        raise ValueError("a name: lower-case letters, digits, - and _, 32 at most")
    with _locked():
        return _add(name)


def _add(name: str) -> str:
    t = "hth_" + secrets.token_urlsafe(32)
    data = load()
    if data.get("damaged"):
        _save(data)  # (raises: says why)
    clients = dict(data["clients"])
    clients[name] = {"sha256": _hash(t), "created": int(time.time())}
    paths.write_private(folder() / name, t + "\n")
    _save({**data, "clients": clients})
    return t


def remove(name: str) -> bool:
    with _locked():
        data = load()
        if name not in data["clients"]:
            return False
        clients = {n: c for n, c in data["clients"].items() if n != name}
        _save({**data, "clients": clients})
    try:
        (folder() / name).unlink()
    except OSError:
        pass
    return True


def set_require(on: bool) -> None:
    if on:
        own()  # (hearth's own clients keep working)
    with _locked():
        _save({**load(), "require": bool(on)})


def required() -> bool:
    return load()["require"]


def own() -> str:
    """The token hearth's terminal and window send (made once)."""
    def mine() -> str | None:
        try:
            t = (paths.home() / "tokens" / OWN).read_text(encoding="utf-8").strip()
            return t if t and load()["clients"].get(OWN, {}).get("sha256") == _hash(t) else None
        except OSError:
            return None
    if t := mine():
        return t
    with _locked():  # (looked at again inside: another process may have just made it)
        return mine() or _add(OWN)


def own_header() -> dict[str, str]:
    """{"Authorization": …} when tokens are required, else {} (nothing is made unasked)."""
    try:
        return {"Authorization": f"Bearer {own()}"} if required() else {}
    except (OSError, Damaged):
        return {}


def who(token: str) -> str | None:
    """The client a token belongs to, or None."""
    if not token:
        return None
    h = _hash(token)
    for name, c in load()["clients"].items():
        if hmac.compare_digest(h, c["sha256"]):
            return name
    return None


def listing() -> list[dict]:
    return [{"name": n, "created": c.get("created", 0), "file": str(folder() / n),
             "has_file": os.path.exists(folder() / n)} for n, c in sorted(load()["clients"].items())]

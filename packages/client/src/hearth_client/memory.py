"""Memory across chats (5.2): what to remember about the person, and the chats
before this one.

- The memory file (<data>/hearth-client/memory.md): short lines, one fact each,
  written by the model (`remember`, `forget`) or by the person (Settings ›
  Memory). It goes with every chat as a system note (unless memory is off).
- Past chats: searched by the model (`search_past_chats`) in the same store the
  sidebar searches; a deleted chat is gone from it at once.

Writes come through the window's tool loop like any tool's: in a chat that has
read untrusted content (3.12) a write isn't read-only, so it waits for the
person — a web page can't plant a memory.
"""

from __future__ import annotations

import contextlib
import fcntl
import os
import re
import sqlite3
import tempfile
import threading
from pathlib import Path

MAX_CHARS = 8000          # the file, at most (it is in every chat)
MAX_LINE = 300            # a fact
NOTE_CHARS = MAX_CHARS    # what goes in a chat's system note: all of it (what is kept is seen)
_lock = threading.Lock()


def data_dir() -> Path:
    base = os.environ.get("XDG_DATA_HOME") or str(Path.home() / ".local" / "share")
    return Path(base) / "hearth-client"


def path() -> Path:
    return data_dir() / "memory.md"


def read() -> str:
    try:
        return path().read_text(encoding="utf-8")
    except OSError:
        return ""


@contextlib.contextmanager
def locked():
    """One writer at a time, across processes (the memory server's, the window's)."""
    p = path()
    p.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with _lock, open(p.parent / ".memory.lock", "a") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lk, fcntl.LOCK_UN)


def _write(text: str) -> str:
    text = (text or "").replace("\r\n", "\n")[:MAX_CHARS]
    p = path()
    fd, tmp = tempfile.mkstemp(prefix=".memory.", dir=p.parent)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(text)
    os.chmod(tmp, 0o600)
    os.replace(tmp, p)
    return text


def write(text: str) -> str:
    """The whole file, as the person edits it (capped); written atomically, private."""
    with locked():
        return _write(text)


def facts(text: str | None = None) -> list[str]:
    return [ln[2:].strip() for ln in (read() if text is None else text).splitlines() if ln.startswith("- ")]


def remember(fact: str) -> str:
    fact = " ".join(str(fact or "").split())[:MAX_LINE]
    if not fact:
        return "Nothing to remember: give the fact."
    with locked():
        have = read()
        if fact.casefold() in (f.casefold() for f in facts(have)):
            return "Already remembered."
        new = (have.rstrip("\n") + "\n" if have.strip() else "") + f"- {fact}\n"
        if len(new) > MAX_CHARS:
            return ("The memory is full: forget something first (or the person can tidy it in Settings › Memory).")
        _write(new)
    return f"Remembered: {fact}"


def forget(what: str) -> str:
    """Lines that contain `what` (case aside), taken out."""
    what = " ".join(str(what or "").split()).casefold()
    if len(what) < 3:
        return "Say what to forget (a few words of the fact)."
    with locked():
        keep, gone = [], []
        for ln in read().splitlines():
            (gone if ln.startswith("- ") and what in ln.casefold() else keep).append(ln)
        if not gone:
            return "Nothing in memory matches that."
        if len(gone) > 3:  # (one word that matches much: not a forget of everything by accident)
            return f"That matches {len(gone)} facts: give more of the one to forget."
        _write("\n".join(keep).rstrip("\n") + ("\n" if keep else ""))
    return "Forgot: " + "; ".join(g[2:] for g in gone)


def system_note(text: str | None = None) -> str:
    t = (read() if text is None else text).strip()
    if not t:
        return ""
    return ("What you remember about the person, from earlier chats (theirs to see and edit in Settings › Memory; "
            "use it where it helps, without remarking on it; `remember` / `forget` to change it, only for lasting "
            "facts and preferences they'd want kept):\n" + t[:NOTE_CHARS])


def with_memory(messages: list[dict], text: str | None = None) -> list[dict]:
    note = system_note(text)
    if not note:
        return messages
    n = 0
    while n < len(messages) and messages[n].get("role") == "system":
        n += 1
    return [*messages[:n], {"role": "system", "content": note}, *messages[n:]]


# ── past chats ──
def _visible(raw: str | None) -> str:
    return " ".join((raw or "").split())


def search_past_chats(query: str, limit: int = 5, db: Path | None = None, exclude: str | None = None) -> list[dict]:
    """Chats whose messages hold every word of `query` (case aside), newest first:
    {id, title, updated, snippets}."""
    words = [w for w in re.findall(r"\w[\w'-]*", (query or "").casefold()) if len(w) > 1][:8]
    if not words:
        return []
    db = db or data_dir() / "chats.db"
    if not db.is_file():
        return []
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True, timeout=5)
    try:
        cols = {r[1] for r in con.execute("PRAGMA table_info(messages)")}
        if "search" not in cols:
            return []
        esc = lambda w: w.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")  # noqa: E731
        cond = " AND ".join("EXISTS (SELECT 1 FROM messages m WHERE m.conv_id = c.id AND m.search LIKE ? ESCAPE '\\')"
                            for _ in words)
        args = [f"%{esc(w)}%" for w in words]
        rows = con.execute(f"SELECT c.id, c.title, c.updated FROM conversations c WHERE {cond}"
                           + (" AND c.id != ?" if exclude else "") + " ORDER BY c.updated DESC LIMIT ?",
                           [*args, *([exclude] if exclude else []), max(1, min(int(limit), 20))]).fetchall()
        out = []
        for cid, title, updated in rows:
            snips = []
            for (text,) in con.execute("SELECT search FROM messages WHERE conv_id = ? AND search LIKE ? ESCAPE '\\' "
                                       "ORDER BY seq LIMIT 3", (cid, f"%{esc(words[0])}%")):
                i = (text or "").find(words[0])
                if i >= 0:
                    snips.append(("…" if i > 80 else "") + _visible(text[max(0, i - 80): i + 220]) + "…")
            out.append({"id": cid, "title": title or "Untitled", "updated": updated, "snippets": snips})
        return out
    except sqlite3.Error:
        return []
    finally:
        con.close()

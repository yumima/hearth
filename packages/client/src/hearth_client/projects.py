"""Projects (3.7): a name, instructions, folders and files of its own, and an
index of its own. A chat in a project answers with the project's instructions,
and looks in the project's files before every question, without being asked.

Kept in the chats database (projects; conversations.project_id). A project's
uploaded files live in <data>/hearth-client/projects/<id>/files/, its index in
<data>/hearth-client/rag-<id>.db (the rag server's store, mcp_servers.rag).
"""

from __future__ import annotations

import json
import os
import re
import secrets
import shutil
import sqlite3
import time
from pathlib import Path

MAX_FILE_BYTES = 20 * 1024 * 1024
MAX_INSTRUCTIONS = 8000
_ID = re.compile(r"[a-f0-9]{12}")


def ensure_schema(con: sqlite3.Connection) -> None:
    con.execute("CREATE TABLE IF NOT EXISTS projects("
                "id TEXT PRIMARY KEY, name TEXT, instructions TEXT, folders TEXT, created REAL, updated REAL)")
    if "project_id" not in {r[1] for r in con.execute("PRAGMA table_info(conversations)")}:
        con.execute("ALTER TABLE conversations ADD COLUMN project_id TEXT")


def valid_id(pid: str) -> bool:
    return bool(_ID.fullmatch(pid or ""))


def files_dir(pid: str) -> Path:
    if not valid_id(pid):
        raise ValueError(f"not a project id: {pid!r}")
    base = os.environ.get("XDG_DATA_HOME") or str(Path.home() / ".local" / "share")
    return Path(base) / "hearth-client" / "projects" / pid / "files"


def clean_folders(folders) -> tuple[list[str], list[str]]:
    """(the folders kept, what was refused and why): existing folders, given
    whole (absolute or ~), none hidden, not / or the home folder itself."""
    kept, refused = [], []
    for f in folders if isinstance(folders, list) else []:
        if not isinstance(f, str) or not f.strip():
            continue
        p = Path(f.strip()).expanduser()
        if not p.is_absolute():
            refused.append(f"{f}: give the whole path")
            continue
        try:
            rp = p.resolve()
        except OSError:
            refused.append(f"{f}: can't be read")
            continue
        if not rp.is_dir():
            refused.append(f"{f}: no such folder")
        elif rp == Path.home().resolve() or Path.home().resolve() not in rp.parents:
            refused.append(f"{f}: a folder inside your home folder, please (not all of it)")
        elif any(part.startswith(".") for part in rp.parts):
            refused.append(f"{f}: a hidden folder")
        elif str(rp) not in kept:
            kept.append(str(rp))
    return kept[:20], refused


def roots(project: dict) -> list[Path]:
    """Where a project's index may read: its own files, then its folders."""
    return [files_dir(project["id"]).resolve(), *(Path(f) for f in project.get("folders") or [])]


def _row(r) -> dict:
    try:
        folders = json.loads(r[3] or "[]")
    except ValueError:
        folders = []
    return {"id": r[0], "name": r[1], "instructions": r[2] or "", "folders": folders if isinstance(folders, list) else [],
            "created": r[4], "updated": r[5]}


def get(con: sqlite3.Connection, pid: str) -> dict | None:
    if not valid_id(pid):
        return None
    r = con.execute("SELECT id, name, instructions, folders, created, updated FROM projects WHERE id=?",
                    (pid,)).fetchone()
    return _row(r) if r else None


def listing(con: sqlite3.Connection) -> list[dict]:
    out = []
    for r in con.execute("SELECT id, name, instructions, folders, created, updated FROM projects ORDER BY updated DESC"):
        p = _row(r)
        p["chats"] = con.execute("SELECT count(*) FROM conversations WHERE project_id=?", (p["id"],)).fetchone()[0]
        out.append(p)
    return out


def create(con: sqlite3.Connection, name: str, instructions: str = "", folders: list[str] | None = None) -> dict:
    pid, now = secrets.token_hex(6), time.time()
    con.execute("INSERT INTO projects(id,name,instructions,folders,created,updated) VALUES(?,?,?,?,?,?)",
                (pid, (name or "Untitled project").strip()[:120], (instructions or "")[:MAX_INSTRUCTIONS],
                 json.dumps(folders or []), now, now))
    con.commit()
    files_dir(pid).mkdir(parents=True, exist_ok=True)
    return get(con, pid)


def update(con: sqlite3.Connection, pid: str, name=None, instructions=None, folders=None) -> dict | None:
    p = get(con, pid)
    if not p:
        return None
    con.execute("UPDATE projects SET name=?, instructions=?, folders=?, updated=? WHERE id=?",
                ((name if isinstance(name, str) and name.strip() else p["name"]).strip()[:120],
                 (instructions if isinstance(instructions, str) else p["instructions"])[:MAX_INSTRUCTIONS],
                 json.dumps(folders if folders is not None else p["folders"]), time.time(), pid))
    con.commit()
    return get(con, pid)


def delete(con: sqlite3.Connection, pid: str, store_path: Path) -> bool:
    """The project, its files and its index; its chats stay, out of any project."""
    if not get(con, pid):
        return False
    con.execute("DELETE FROM projects WHERE id=?", (pid,))
    con.execute("UPDATE conversations SET project_id=NULL WHERE project_id=?", (pid,))
    con.commit()
    shutil.rmtree(files_dir(pid).parent, ignore_errors=True)
    for suffix in ("", "-wal", "-shm"):
        try:
            Path(str(store_path) + suffix).unlink()
        except OSError:
            pass
    return True


def safe_name(name: str) -> str | None:
    """An uploaded file's name as kept: its last part, no hidden or odd names."""
    base = Path((name or "").replace("\\", "/")).name.strip()
    base = re.sub(r"[\x00-\x1f]", "", base)
    if not base or base.startswith(".") or len(base) > 200:
        return None
    return base


def files(pid: str) -> list[dict]:
    d = files_dir(pid)
    if not d.is_dir():
        return []
    return [{"name": f.name, "bytes": f.stat().st_size} for f in sorted(d.iterdir()) if f.is_file()]


def with_user_instructions(messages: list[dict], text: str) -> list[dict]:
    """The user's own instructions for every chat (4.10), as a system message
    after the chat's own system messages."""
    text = (text or "").strip()
    if not text:
        return messages
    note = {"role": "system", "content": f"The user's instructions, for every chat:\n{text}"}
    n = 0
    while n < len(messages) and messages[n].get("role") == "system":
        n += 1
    return [*messages[:n], note, *messages[n:]]


def with_instructions(messages: list[dict], project: dict | None) -> list[dict]:
    """The project's instructions, as a system message after the chat's own (so
    what comes before them, and the engine's cache of it, stays the same)."""
    text = (project or {}).get("instructions", "").strip()
    if not text:
        return messages
    note = {"role": "system", "content": f"Instructions for this project ({project['name']}):\n{text}"}
    n = 0
    while n < len(messages) and messages[n].get("role") == "system":
        n += 1
    return [*messages[:n], note, *messages[n:]]

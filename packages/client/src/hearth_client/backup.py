"""Backups, export and import (4.14).

A backup is one .tar.gz of what the window keeps: the chats (chats.db), the
indexes (rag*.db), the projects' files, the chats' pictures, and the settings
(config.yaml, less any API key). Databases are copied with SQLite's backup
API, so a backup taken while the window runs is whole. The browser profile
(chrome-profile) is not kept: it is the window's cache, not the user's.

The window's server makes one a day in <data>/hearth-client/backups and keeps
the last KEEP. `hearth client backup` makes one now (anywhere), `hearth client
restore` puts one back (the window stopped; what was there is backed up first).
"""

from __future__ import annotations

import io
import json
import os
import re
import shutil
import sqlite3
import tarfile
import tempfile
import time
from pathlib import Path

import yaml

KEEP = 7
EVERY = 24 * 3600
_DB = re.compile(r"(chats|rag(-[a-z0-9]{12})?)\.db")
FORMAT = 1


def data_dir() -> Path:
    base = os.environ.get("XDG_DATA_HOME") or str(Path.home() / ".local" / "share")
    return Path(base) / "hearth-client"


def backups_dir() -> Path:
    d = data_dir() / "backups"
    d.mkdir(parents=True, exist_ok=True, mode=0o700)
    return d


def _config_without_keys() -> bytes | None:
    """The settings, less what may be secret: providers' API keys and MCP
    servers' environments (where tokens go). They stay on this machine."""
    from . import config as cfgmod
    p = cfgmod.config_path()
    if not p.is_file():
        return None
    try:
        data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError):
        return None
    if not isinstance(data, dict):
        return None
    for prov in (data.get("providers") or {}).values():
        if isinstance(prov, dict):
            prov.pop("api_key", None)
    for srv in (data.get("mcp_servers") or {}).values():
        if isinstance(srv, dict) and srv.get("env"):
            srv["env"] = {k: "" for k in srv["env"]}  # (names kept: what to fill in again)
    return yaml.safe_dump(data, sort_keys=False).encode()


_KEPT = {"projects", "images", "memory.md"}


def _restorable(name: str) -> bool:
    return bool(_DB.fullmatch(name)) or name in _KEPT


class RestoreError(Exception):
    def __init__(self, msg: str, saved_first: Path | None):
        super().__init__(msg + (f" (what was there is in {saved_first})" if saved_first else ""))
        self.saved_first = saved_first


def make(dest: Path) -> Path:
    """Write a backup to `dest` (a folder: a dated name in it; or a file path)."""
    src = data_dir()
    if dest.is_dir() or (not dest.exists() and not dest.name.endswith((".tar.gz", ".tgz"))):  # (a folder, new or not)
        dest.mkdir(parents=True, exist_ok=True)
        dest = dest / time.strftime("hearth-backup-%Y%m%d-%H%M%S.tar.gz")
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".backup.", suffix=".part", dir=dest.parent)
    os.close(fd)
    try:
        with tarfile.open(tmp, "w:gz") as tar, tempfile.TemporaryDirectory() as work:
            def add_bytes(name: str, data: bytes) -> None:
                info = tarfile.TarInfo(name)
                info.size, info.mtime, info.mode = len(data), int(time.time()), 0o600
                tar.addfile(info, io.BytesIO(data))
            add_bytes("hearth-backup.json", json.dumps({"format": FORMAT, "made": time.time()}).encode())
            for f in sorted(src.glob("*.db")) if src.is_dir() else ():
                if not _DB.fullmatch(f.name):
                    continue
                copy = Path(work) / f.name
                s, d = sqlite3.connect(f"file:{f}?mode=ro", uri=True), sqlite3.connect(copy)
                try:
                    s.backup(d)
                finally:
                    s.close()
                    d.close()
                tar.add(copy, arcname=f"data/{f.name}")
            for sub in ("projects", "images"):
                if (src / sub).is_dir():
                    tar.add(src / sub, arcname=f"data/{sub}")
            if (src / "memory.md").is_file():  # (5.2)
                tar.add(src / "memory.md", arcname="data/memory.md")
            if (cfg := _config_without_keys()) is not None:
                add_bytes("config.yaml", cfg)
        os.chmod(tmp, 0o600)
        os.replace(tmp, dest)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    return dest


def prune(d: Path | None = None, keep: int = KEEP) -> list[Path]:
    d = d or backups_dir()
    old = sorted(d.glob("hearth-backup-*.tar.gz"))[:-keep] if keep > 0 else []
    for f in old:
        f.unlink(missing_ok=True)
    return old


def latest(d: Path | None = None) -> Path | None:
    got = sorted((d or backups_dir()).glob("hearth-backup-*.tar.gz"))
    return got[-1] if got else None


def due(d: Path | None = None) -> bool:
    last = latest(d)
    return last is None or time.time() - last.stat().st_mtime >= EVERY


def restore(archive: Path) -> dict:
    """Put a backup back (the window's server must not be running). What is
    there now is backed up first; only what the backup holds is replaced (its
    databases, projects, pictures), each whole or not at all. Settings: the
    backup's, with this machine's API keys and MCP environments kept."""
    if not hasattr(tarfile, "data_filter"):
        raise ValueError("this Python can't unpack archives safely (3.11.4 or later is needed)")
    with tarfile.open(archive, "r:gz") as tar:
        try:
            meta = json.loads(tar.extractfile("hearth-backup.json").read())
        except (KeyError, AttributeError, ValueError):
            raise ValueError("not a hearth backup") from None
        if not isinstance(meta, dict) or meta.get("format") != FORMAT:
            raise ValueError(f"a backup of another format ({meta.get('format') if isinstance(meta, dict) else '?'})")
        members = [m for m in tar.getmembers()
                   if m.name == "config.yaml" or (m.name.startswith("data/") and _restorable(m.name.split("/")[1]))]
        before = make(backups_dir()) if data_dir().is_dir() else None
        dst = data_dir()
        dst.mkdir(parents=True, exist_ok=True, mode=0o700)
        restored: list[str] = []
        try:
            with tempfile.TemporaryDirectory(dir=dst) as work:
                tar.extractall(work, members=members, filter="data")  # (no links, no paths outside)
                got = Path(work) / "data"
                for item in sorted(got.iterdir()) if got.is_dir() else ():
                    if not _restorable(item.name):
                        continue
                    target = dst / item.name
                    if item.is_dir():
                        old = dst / f".{item.name}.before-restore"
                        shutil.rmtree(old, ignore_errors=True)
                        if target.exists():
                            target.rename(old)
                        try:
                            item.rename(target)  # (same filesystem: whole, at once)
                        except OSError:
                            if old.exists() and not target.exists():
                                old.rename(target)
                            raise
                        shutil.rmtree(old, ignore_errors=True)
                    else:
                        for side in (f"{item.name}-wal", f"{item.name}-shm"):  # (this database's own, no other's)
                            (dst / side).unlink(missing_ok=True)
                        os.replace(item, target)
                    restored.append(item.name)
                if (Path(work) / "config.yaml").is_file():
                    _put_config(Path(work) / "config.yaml")
                    restored.append("config.yaml")
        except Exception as e:  # noqa: BLE001 (said with where the earlier state is)
            raise RestoreError(f"stopped partway ({', '.join(restored) or 'nothing'} restored): {e}", before) from e
    return {"restored": restored, "saved_first": str(before) if before else None}


def _put_config(new: Path) -> None:
    """The backup's settings in place, with this machine's secrets merged in
    first (and providers with a key that the backup lacks, kept)."""
    from . import config as cfgmod
    p = cfgmod.config_path()
    try:
        here = (yaml.safe_load(p.read_text(encoding="utf-8")) or {}) if p.is_file() else {}
    except (OSError, yaml.YAMLError):
        here = {}
    data = yaml.safe_load(new.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise ValueError("the backup's settings aren't readable")
    here = here if isinstance(here, dict) else {}
    provs = data.setdefault("providers", {}) if isinstance(data.get("providers", {}), dict) else {}
    for name, prov in (here.get("providers") or {}).items():
        if isinstance(prov, dict) and prov.get("api_key"):
            if isinstance(provs.get(name), dict):
                provs[name].setdefault("api_key", prov["api_key"])
            else:
                provs[name] = prov
    servers = data.get("mcp_servers") if isinstance(data.get("mcp_servers"), dict) else {}
    for name, srv in (here.get("mcp_servers") or {}).items():
        mine = srv.get("env") if isinstance(srv, dict) else None
        theirs = servers.get(name) if isinstance(servers.get(name), dict) else None
        if mine and theirs is not None:
            theirs["env"] = {**{k: v for k, v in (theirs.get("env") or {}).items() if v}, **mine}
    p.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".config.", suffix=".tmp", dir=p.parent)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(yaml.safe_dump(data, sort_keys=False))
    os.replace(tmp, p)

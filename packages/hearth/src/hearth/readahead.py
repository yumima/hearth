"""The experts of a model, read into the system's file cache before they are asked for.

With the expert cache a model's experts stay in its file, mapped. After a
reboot, or once another model has pushed them out, each is read from disk by a
page fault when a word first needs it: the first replies ran at 18-48 tokens/s
instead of 76. Read in one go by several threads they take seconds. Only the
experts: Qwen4's 13 GB n-gram table is meant to stay on disk.
"""

from __future__ import annotations

import logging
import os
import struct
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import BinaryIO

import httpx

log = logging.getLogger("hearth.readahead")
_BLOCK = 8 << 20
_THREADS = 8
MOST_S = 20.0             # messages wait for it, so on a slow disk it stops here
_SPARE = 4 << 30          # stays free beside them, or nothing is read
_FIXED = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}  # GGUF value types, bytes
_STRING, _ARRAY = 8, 9
_running = threading.Lock()


def _u32(f: BinaryIO) -> int:
    return struct.unpack("<I", f.read(4))[0]


def _u64(f: BinaryIO) -> int:
    return struct.unpack("<Q", f.read(8))[0]


def _skip(f: BinaryIO, kind: int) -> None:
    if kind == _STRING:
        f.seek(_u64(f), 1)
    elif kind == _ARRAY:
        inner, n = _u32(f), _u64(f)
        if inner in _FIXED:
            f.seek(_FIXED[inner] * n, 1)
        else:
            for _ in range(n):
                _skip(f, inner)
    else:
        f.seek(_FIXED[kind], 1)


def experts(path: Path) -> list[tuple[int, int]]:
    """Where the experts are in a GGUF file, as (offset, bytes); [] for one without."""
    with open(path, "rb") as f:
        if f.read(4) != b"GGUF" or _u32(f) < 2:
            return []
        tensors, values = _u64(f), _u64(f)
        align = 32
        for _ in range(values):
            key, kind = f.read(_u64(f)), _u32(f)
            if key == b"general.alignment" and kind == 4:
                align = _u32(f)
            else:
                _skip(f, kind)
        at = []
        for _ in range(tensors):
            name = f.read(_u64(f))
            f.seek(8 * _u32(f) + 4, 1)  # its shape and type: the next one's offset says how long it is
            at.append((_u64(f), b"_exps." in name))
        start = (f.tell() + align - 1) // align * align
    at.sort()
    ends = [o for o, _ in at[1:]] + [path.stat().st_size - start]
    out: list[tuple[int, int]] = []
    for (o, expert), end in zip(at, ends):
        if not expert:
            continue
        if out and sum(out[-1]) == start + o:
            out[-1] = (out[-1][0], out[-1][1] + end - o)
        else:
            out.append((start + o, end - o))
    return out


def _available() -> int:
    try:
        line = next(x for x in Path("/proc/meminfo").read_text().splitlines() if x.startswith("MemAvailable"))
        return int(line.split()[1]) * 1024
    except (OSError, StopIteration, ValueError, IndexError):
        return 0  # (not Linux: nothing is read)


def read(path: Path) -> int:
    """Reads them, if there is room; the bytes read."""
    parts = experts(path)
    size = sum(n for _, n in parts)
    if not size or not hasattr(os, "pread") or _available() < size + _SPARE:
        return 0
    fd = os.open(path, os.O_RDONLY)
    until = time.monotonic() + MOST_S

    def block(b: tuple[int, int]) -> int:
        return len(os.pread(fd, b[1], b[0])) if time.monotonic() < until else 0
    try:
        blocks = [(o + i, min(_BLOCK, n - i)) for o, n in parts for i in range(0, n, _BLOCK)]
        with ThreadPoolExecutor(_THREADS, thread_name_prefix="readahead") as pool:
            return sum(pool.map(block, blocks))
    finally:
        os.close(fd)


def let_go(path: Path) -> None:
    """The file of a model not in use may leave the cache now. Pages of one that ran
    otherwise outlive the ones read ahead: a third of those were gone again by the
    first reply, which ran at 12 tokens/s instead of 68. Reading twice did not help."""
    if hasattr(os, "posix_fadvise"):
        fd = os.open(path, os.O_RDONLY)
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)


def file_of(ollama: str, model: str) -> Path | None:
    """The file on this computer Ollama loads for a model."""
    shown = httpx.post(f"{ollama}/api/show", json={"model": model}, timeout=10.0).json().get("modelfile") or ""
    path = next((Path(x[5:].strip().strip('"')) for x in shown.splitlines() if x.startswith("FROM ")), None)
    return path if path is not None and path.is_absolute() and path.is_file() else None


def _others(ollama: str, used: set[Path]) -> set[Path]:
    """The files of the models here that are not in use (two names may have one file)."""
    here = httpx.get(f"{ollama}/api/tags", timeout=10.0).json().get("models") or []
    return {p for m in here if (p := file_of(ollama, m["name"])) is not None} - used


def start(ollama: str, models: list[str]) -> threading.Thread | None:
    """In the background, as Ollama starts and has none loaded; one at a time, and what goes wrong costs only the head start."""
    def work() -> None:
        if not _running.acquire(blocking=False):
            return
        try:
            files = {m: p for m in dict.fromkeys(models) if (p := file_of(ollama, m)) is not None}
            for path in _others(ollama, set(files.values())):
                let_go(path)
            for model, path in files.items():
                t = time.monotonic()
                if n := read(path):
                    log.info("%s: %.1f GB of experts read ahead in %.1f s", model, n / 1e9, time.monotonic() - t)
        except Exception as e:  # noqa: BLE001
            log.debug("read ahead: %s", e)
        finally:
            _running.release()
    if not models:
        return None
    thread = threading.Thread(target=work, name="readahead", daemon=True)
    thread.start()
    return thread

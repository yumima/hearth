"""One writer at a time, across processes: flock where there is one, msvcrt on Windows."""

from __future__ import annotations

import contextlib
import errno
import os
import time
from pathlib import Path

if os.name == "nt":
    import msvcrt

    def _lock(f) -> None:
        f.seek(0)
        while True:
            try:
                msvcrt.locking(f.fileno(), msvcrt.LK_LOCK, 1)  # (gives up after ~10 s: go on waiting)
                return
            except OSError as e:  # (held elsewhere: wait on; anything else is an error)
                if e.errno not in (errno.EDEADLOCK, errno.EACCES):
                    raise
                time.sleep(0.05)

    def _unlock(f) -> None:
        f.seek(0)
        msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
else:
    import fcntl

    def _lock(f) -> None:
        fcntl.flock(f, fcntl.LOCK_EX)

    def _unlock(f) -> None:
        fcntl.flock(f, fcntl.LOCK_UN)


@contextlib.contextmanager
def exclusive(path: str | os.PathLike):
    """Hold the lock file at `path` (made if missing) for the block."""
    with open(Path(path), "a+b") as f:
        _lock(f)
        try:
            yield
        finally:
            _unlock(f)

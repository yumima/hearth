"""One writer at a time, across processes: flock where there is one, msvcrt on Windows."""

from __future__ import annotations

import contextlib
import errno
import os
import time
from pathlib import Path

if os.name == "nt":
    import msvcrt

    def _lock(f, wait: bool) -> None:
        f.seek(0)
        while True:
            try:
                msvcrt.locking(f.fileno(), msvcrt.LK_LOCK if wait else msvcrt.LK_NBLCK, 1)  # (gives up after ~10 s: go on waiting)
                return
            except OSError as e:  # (held elsewhere: wait on; anything else is an error)
                if e.errno not in (errno.EDEADLOCK, errno.EACCES):
                    raise
                if not wait:
                    raise BlockingIOError(e.errno, "held elsewhere") from None
                time.sleep(0.05)

    def _unlock(f) -> None:
        f.seek(0)
        msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
else:
    import fcntl

    def _lock(f, wait: bool) -> None:
        fcntl.flock(f, fcntl.LOCK_EX if wait else fcntl.LOCK_EX | fcntl.LOCK_NB)

    def _unlock(f) -> None:
        fcntl.flock(f, fcntl.LOCK_UN)


@contextlib.contextmanager
def exclusive(path: str | os.PathLike, wait: bool = True):
    """Hold the lock file at `path` (made if missing) for the block. Without `wait`,
    BlockingIOError if another holds it."""
    with open(Path(path), "a+b") as f:
        _lock(f, wait)
        try:
            yield
        finally:
            _unlock(f)


import time

class TTLCache:
    """A mapping whose entries expire `ttl` seconds after they were set.
    get(key, default=None) returns default for a missing or expired key
    (and forgets an expired one); set(key, value); len() counts only live
    entries. At most `maxsize` entries: setting a new key when full drops
    the oldest-set one."""

    def __init__(self, ttl: float, maxsize: int = 128, clock=time.monotonic):
        raise NotImplementedError

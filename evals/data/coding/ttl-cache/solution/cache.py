
import time
from collections import OrderedDict

class TTLCache:
    def __init__(self, ttl: float, maxsize: int = 128, clock=time.monotonic):
        self.ttl, self.maxsize, self.clock = ttl, maxsize, clock
        self._d = OrderedDict()

    def set(self, key, value):
        self._d.pop(key, None)
        if len(self._d) >= self.maxsize:
            self._d.popitem(last=False)
        self._d[key] = (self.clock() + self.ttl, value)

    def get(self, key, default=None):
        e = self._d.get(key)
        if e is None:
            return default
        if self.clock() >= e[0]:
            del self._d[key]
            return default
        return e[1]

    def __len__(self):
        now = self.clock()
        return sum(1 for exp, _ in self._d.values() if exp > now)

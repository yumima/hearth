
from cache import TTLCache
class Clock:
    t = 0.0
    def __call__(self): return self.t
def test_expiry():
    c = Clock(); m = TTLCache(10, clock=c)
    m.set("a", 1); c.t = 9.9
    assert m.get("a") == 1
    c.t = 10.1
    assert m.get("a") is None and m.get("a", 5) == 5 and len(m) == 0
def test_maxsize():
    c = Clock(); m = TTLCache(100, maxsize=2, clock=c)
    m.set("a", 1); m.set("b", 2); m.set("c", 3)
    assert m.get("a") is None and m.get("b") == 2 and m.get("c") == 3
def test_reset_on_set():
    c = Clock(); m = TTLCache(10, clock=c)
    m.set("a", 1); c.t = 8; m.set("a", 2); c.t = 15
    assert m.get("a") == 2
def test_len_live_only():
    c = Clock(); m = TTLCache(10, clock=c)
    m.set("a", 1); c.t = 5; m.set("b", 2); c.t = 12
    assert len(m) == 1


from ratelimit import TokenBucket
class C:
    t = 0.0
    def __call__(self): return self.t
def test_burst_then_refill():
    c = C(); b = TokenBucket(2, 3, clock=c)
    assert [b.allow() for _ in range(4)] == [True, True, True, False]
    c.t = 1.0
    assert [b.allow() for _ in range(3)] == [True, True, False]
def test_cap():
    c = C(); b = TokenBucket(5, 2, clock=c); c.t = 100
    assert [b.allow() for _ in range(3)] == [True, True, False]
def test_refused_does_not_spend():
    c = C(); b = TokenBucket(1, 1, clock=c)
    assert b.allow() and not b.allow() and not b.allow()
    c.t = 1.0
    assert b.allow()


from datetime import datetime, timedelta
from when import ago
N = datetime(2026, 12, 7, 12, 0, 0)
def t(**k): return ago(N - timedelta(**k), N)
def test_units():
    assert t(seconds=30) == "just now" and t(minutes=1) == "1 minute ago" and t(minutes=59, seconds=59) == "59 minutes ago"
    assert t(hours=1) == "1 hour ago" and t(hours=23) == "23 hours ago" and t(days=1) == "yesterday"
    assert t(days=29) == "29 days ago" and t(days=30) == "2026-11-07"

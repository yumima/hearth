
import pytest
from client import get_with_retry
def flaky(n, exc=ConnectionError):
    calls = []
    def f():
        calls.append(1)
        if len(calls) <= n:
            raise exc("x")
        return "ok"
    return f, calls
def test_succeeds_after_two():
    f, calls = flaky(2); slept = []
    assert get_with_retry(f, sleep=slept.append) == "ok" and len(calls) == 3 and slept == [0.5, 1.0]
def test_gives_up():
    f, calls = flaky(9); slept = []
    with pytest.raises(ConnectionError):
        get_with_retry(f, retries=3, sleep=slept.append)
    assert len(calls) == 4 and slept == [0.5, 1.0, 2.0]
def test_cap():
    f, _ = flaky(9); slept = []
    with pytest.raises(ConnectionError):
        get_with_retry(f, retries=5, base=1, cap=3, sleep=slept.append)
    assert slept == [1, 2, 3, 3, 3]
def test_other_errors_not_retried():
    f, calls = flaky(1, ValueError)
    with pytest.raises(ValueError):
        get_with_retry(f, sleep=lambda s: None)
    assert len(calls) == 1

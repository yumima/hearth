"""model_check: what a person sees while a model is loaded and checked."""

from __future__ import annotations

import pytest


def test_a_long_step_says_how_long_it_has_taken_and_what_it_read(monkeypatch):
    """A load or check that takes a while says so each second, not one line that
    looks stopped; what it raises still reaches the caller."""
    import time as _t

    from hearth import model_check

    said = []
    c = model_check.Checker("http://127.0.0.1:1", "m", say=said.append)
    try:
        got = c._while("Loading m", lambda: (_t.sleep(1.3), {"ok": 1})[1], lambda: "reading 1.0 GB/s")
        assert got == {"ok": 1}
        assert said[0] == "Loading m… 0 s, reading 1.0 GB/s"
        seconds = [int(t.split("… ")[1].split(" s")[0]) for t in said]
        assert seconds == sorted(seconds) and seconds[-1] >= 1  # it counts on (a slow machine may skip one)

        def broken():
            raise RuntimeError("no room")
        with pytest.raises(RuntimeError, match="no room"):
            c._while("Loading m", broken)
    finally:
        c.close()
    assert model_check._reading("")() == "" and model_check._read_bytes("/no/such/blob") is None

"""Power profile (4.14)."""

import asyncio
import time

from hearth import gpu, power


def _supply(d, name, typ, online):
    p = d / name
    p.mkdir()
    (p / "type").write_text(typ + "\n")
    (p / "online").write_text(online + "\n")


def test_battery_or_mains_is_read_and_unknown_without_a_mains_supply(tmp_path):
    _supply(tmp_path, "ACAD", "Mains", "1")
    _supply(tmp_path, "USB0", "USB", "0")
    assert power.on_battery(tmp_path) is None  # (no battery: a desktop)
    _supply(tmp_path, "BAT1", "Battery", "1")
    assert power.on_battery(tmp_path) is False
    (tmp_path / "ACAD" / "online").write_text("0\n")
    assert power.on_battery(tmp_path) is True
    (tmp_path / "USB0" / "online").write_text("1\n")
    assert power.on_battery(tmp_path) is False  # (a USB-C charger is power too)
    assert power.on_battery(tmp_path / "none") is None


def test_on_battery_the_models_go_once_idle_and_not_twice(monkeypatch):
    calls = []

    async def unload(url):
        calls.append(url)
        return 1
    monkeypatch.setattr(power, "_unload", unload)
    monkeypatch.setattr(power, "on_battery", lambda: True)
    monkeypatch.setenv("HEARTH_BATTERY_IDLE", "0.02")
    s = gpu.Scheduler()
    s.last_used = time.monotonic() - 1

    async def go():
        t = asyncio.create_task(power.saver(s, "http://o", every=0.01))
        await asyncio.sleep(0.08)
        t.cancel()
    asyncio.run(go())
    assert calls == ["http://o"]  # (once: nothing used it since)
    monkeypatch.setattr(power, "on_battery", lambda: False)
    calls.clear()
    s.last_used = time.monotonic() - 1

    async def go2():
        t = asyncio.create_task(power.saver(s, "http://o", every=0.01))
        await asyncio.sleep(0.05)
        t.cancel()
    asyncio.run(go2())
    assert calls == []  # (on mains: kept)

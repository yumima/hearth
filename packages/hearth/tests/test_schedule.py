"""5.9: scheduled tasks."""

import datetime as dt
import json
import subprocess
import time

import pytest

from hearth import cli, schedule


def _at(y, m, d, hh, mm):
    return dt.datetime(y, m, d, hh, mm).timestamp()


def test_when_a_task_is_due():
    t = {"at": "08:30", "days": schedule.parse_days("mon-fri"), "created": _at(2026, 12, 4, 9, 0)}  # a Friday
    assert dt.datetime.fromtimestamp(schedule.next_due(t, t["created"])).strftime("%a %H:%M") == "Mon 08:30"
    assert not schedule.due(t, _at(2026, 12, 6, 12, 0)) and schedule.due(t, _at(2026, 12, 7, 8, 31))
    t["last_run"] = _at(2026, 12, 7, 8, 31)
    assert not schedule.due(t, _at(2026, 12, 7, 23, 0)) and schedule.due(t, _at(2026, 12, 9, 7, 0))  # (missed: once)
    e = {"every": schedule.parse_every("6h"), "created": 0, "last_run": 1000.0}
    assert not schedule.due(e, 1000 + 5 * 3600) and schedule.due(e, 1000 + 6 * 3600)
    assert not schedule.due({**e, "enabled": False}, 10**10)
    assert schedule.parse_days("sat-mon") == [0, 5, 6] and schedule.parse_days(None) == list(range(7))
    for bad in ("5m", "x"):
        with pytest.raises(ValueError):
            schedule.parse_every(bad)
    with pytest.raises(ValueError):
        schedule.parse_at("25:00")


def test_schedule_commands_and_a_run(tmp_path, monkeypatch, capsys):
    work = tmp_path / "w"
    work.mkdir()
    assert cli.main(["schedule", "add", "digest", "--at", "08:30", "--days", "mon-fri", "--dir", str(work),
                     "--", "Summarise", "the", "notes"]) == 0
    assert cli.main(["schedule", "add", "x", "--every", "1h", "--days", "mon", "--", "x"]) == 2
    assert cli.main(["schedule", "add", "edit", "--every", "1h", "--dir", str(work), "--mode", "edits",
                     "--", "x"]) == 2  # (not a folder the person trusts)
    assert cli.main(["schedule", "add", "both", "--at", "08:30", "--every", "1h", "--", "x"]) == 2
    t = schedule.load()["digest"]
    assert t["prompt"] == "Summarise the notes" and t["mode"] == "plan" and t["days"] == [0, 1, 2, 3, 4]
    seen = {}

    class FakeProc:
        pid, returncode = 0, 0

        def __init__(self, argv, **kw):
            seen.update(argv=argv, cwd=kw["cwd"])

        def communicate(self, timeout=None):
            return b"Three notes changed.\n", b""

        def poll(self):
            return 0
    monkeypatch.setattr(schedule.subprocess, "Popen", FakeProc)
    monkeypatch.setattr(schedule, "_notify", lambda *a: None)
    capsys.readouterr()
    assert cli.main(["schedule", "run", "digest"]) == 0
    assert "Three notes changed." in capsys.readouterr().out and seen["cwd"] == str(work)
    assert seen["argv"][-2:] == ["--mode", "plan"] and "--prompt=Summarise the notes" in seen["argv"]
    assert cli.main(["schedule", "log", "digest"]) == 0 and "Three notes" in capsys.readouterr().out
    assert cli.main(["schedule", "off", "digest"]) == 0 and not schedule.load()["digest"]["enabled"]
    assert cli.main(["schedule", "list"]) == 0 and "(off)" in capsys.readouterr().out
    assert cli.main(["schedule", "remove", "digest"]) == 0 and schedule.load() == {}


def test_the_engine_runs_what_is_due_once(tmp_path, monkeypatch):
    import asyncio
    work = tmp_path / "w"
    work.mkdir()
    schedule.save({"t": {"prompt": "p", "dir": str(work), "mode": "plan", "every": 15,
                         "created": time.time() - 3600, "enabled": True}})
    ran = []
    monkeypatch.setattr(schedule, "run_now", lambda n, t: ran.append(n) or (0, tmp_path / "x.md"))
    monkeypatch.setattr(schedule, "TICK_S", 0.01)
    stop = asyncio.Event()

    async def go():
        task = asyncio.create_task(schedule.loop(stop))
        await asyncio.sleep(0.1)
        stop.set()
        await asyncio.wait_for(task, 1)
    asyncio.run(go())
    assert ran == ["t"] and schedule.load()["t"]["last_run"] > time.time() - 3600  # (at its due time: the cadence kept)


def test_a_task_not_whole_or_removed_meanwhile_does_not_run(tmp_path, monkeypatch):
    work = tmp_path / "w"
    work.mkdir()
    schedule.save({"a": {"prompt": "p", "dir": str(work), "mode": "plan", "every": 15, "created": 1},
                   "b": {"prompt": "p", "mode": "plan", "every": 15, "created": 0},           # (no folder)
                   "c": {"prompt": "p", "dir": str(work), "mode": "bypass", "every": 15, "created": 0}})
    assert list(schedule.load()) == ["a"]
    with schedule.editing() as tasks:
        tasks["a"]["enabled"] = True
    assert "b" in json.loads(schedule._store().read_text())  # (not readable, but not dropped)
    assert schedule._claim("a", time.time()) is not None and schedule._claim("a", time.time()) is None  # (once)
    with schedule.editing() as tasks:
        tasks.clear()
    assert schedule._claim("a", time.time() + 10**6) is None

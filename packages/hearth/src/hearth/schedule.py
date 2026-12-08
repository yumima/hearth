"""Scheduled tasks (5.9): a task for the coding agent, run by the engine at a
time, with nobody there.

    hearth schedule add digest --at 08:30 --days mon-fri --dir ~/notes -- "Summarise yesterday's changes"
    hearth schedule add tidy --every 6h --dir ~/proj -- "List TODOs added this week"
    hearth schedule list · run NAME · log NAME · remove NAME · off NAME · on NAME

Each run is `hearth -p` in the task's folder, unattended: it asks nobody, so
what would be asked is refused (no web; commands only where a rule allows them).
--mode plan (the default) changes nothing; --mode edits may change files, and only
in a folder you trust (checked when it is added and again at each run). Its answer is kept in
~/.hearth/schedules/<name>/ (the last 20) and announced on the desktop when it
can be. A run the computer was off for is made once, when the engine is next up.
"""

from __future__ import annotations

import asyncio
import contextlib
import datetime as dt
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

from . import filelock, paths

log = logging.getLogger(__name__)

RUN_TIMEOUT_S = 30 * 60
KEEP_RUNS = 20
TICK_S = 30
_NAME = re.compile(r"^[a-z0-9][a-z0-9_-]{0,31}\Z")
DAYS = ["mon", "tue", "wed", "thu", "fri", "sat", "sun"]


def folder() -> Path:
    d = paths.home() / "schedules"
    d.mkdir(parents=True, exist_ok=True, mode=0o700)
    return d


def _store() -> Path:
    return paths.home() / "schedules" / "schedules.json"


MODES = ("plan", "accept_edits")  # (unattended, "default" edits as well: two honest choices)


def _valid(t) -> bool:
    if not isinstance(t, dict) or not isinstance(t.get("prompt"), str) or not t["prompt"].strip():
        return False
    if not isinstance(t.get("dir"), str) or not t["dir"] or t.get("mode") not in MODES:
        return False
    if t.get("every") is not None:
        return isinstance(t["every"], int) and t["every"] >= 15
    try:
        return parse_at(t.get("at") or "") == t["at"] and all(isinstance(d, int) and 0 <= d < 7 for d in t.get("days") or [])
    except ValueError:
        return False


def load() -> dict[str, dict]:
    """The tasks (one that isn't whole, e.g. edited by hand, is left out)."""
    try:
        d = json.loads(_store().read_text(encoding="utf-8"))
        return {n: t for n, t in d.items() if _NAME.match(n) and _valid(t)} if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


@contextlib.contextmanager
def editing():
    """The tasks, to change and keep, one writer at a time (the engine, `hearth schedule`)."""
    with filelock.exclusive(folder() / ".lock"):
        tasks = load()
        yield tasks
        try:  # (what it couldn't read stays as it was: kept, not dropped)
            raw = json.loads(_store().read_text(encoding="utf-8"))
            kept = {n: t for n, t in raw.items() if n not in tasks and not (_NAME.match(n) and _valid(t))} \
                if isinstance(raw, dict) else {}
        except (OSError, ValueError):
            kept = {}
        save({**kept, **tasks})


def save(tasks: dict[str, dict]) -> None:
    folder()
    paths.write_private(_store(), json.dumps(tasks, indent=1, sort_keys=True) + "\n")


def parse_every(s: str) -> int:
    """'30m', '6h', '1d' → minutes (at least 15)."""
    m = re.fullmatch(r"(\d+)\s*([mhd])", (s or "").strip().lower())
    if not m:
        raise ValueError("every: a number and m, h or d (30m, 6h, 1d)")
    n = int(m.group(1)) * {"m": 1, "h": 60, "d": 1440}[m.group(2)]
    if n < 15:
        raise ValueError("every: 15 minutes at least")
    return n


def parse_days(s: str | None) -> list[int]:
    """'mon-fri', 'sat,sun', 'daily' → weekday numbers (Monday 0)."""
    if not s or s.strip().lower() in ("daily", "every", "all"):
        return list(range(7))
    out: set[int] = set()
    for part in s.lower().replace(" ", "").split(","):
        a, _, b = part.partition("-")
        if a[:3] not in DAYS or (b and b[:3] not in DAYS):
            raise ValueError(f"days: {', '.join(DAYS)}; a range like mon-fri; or daily")
        i, j = DAYS.index(a[:3]), DAYS.index((b or a)[:3])
        out.update(range(i, j + 1) if i <= j else [*range(i, 7), *range(0, j + 1)])
    return sorted(out)


def parse_at(s: str) -> str:
    m = re.fullmatch(r"([01]?\d|2[0-3]):([0-5]\d)", (s or "").strip())
    if not m:
        raise ValueError("at: a time like 08:30")
    return f"{int(m.group(1)):02d}:{m.group(2)}"


def next_due(t: dict, after: float) -> float:
    """When the task is next due after `after` (epoch seconds, local time)."""
    if t.get("every"):
        last = t.get("last_run") or t.get("created") or after
        return max(last + t["every"] * 60, 0)
    hh, mm = map(int, t["at"].split(":"))
    days = t.get("days") or list(range(7))
    base = dt.datetime.fromtimestamp(after)
    for k in range(0, 8):
        d = (base + dt.timedelta(days=k)).replace(hour=hh, minute=mm, second=0, microsecond=0)
        if d.timestamp() > after and d.weekday() in days:
            return d.timestamp()
    return after + 7 * 86400


def due(t: dict, now: float) -> bool:
    """Due now: its time has come since it last ran (once, however many were missed)."""
    if not t.get("enabled", True):
        return False
    since = t.get("last_run") or t.get("created") or now
    return next_due(t, since) <= now


def describe(t: dict) -> str:
    if t.get("every"):
        n = t["every"]
        when = f"every {n // 1440}d" if n % 1440 == 0 else f"every {n // 60}h" if n % 60 == 0 else f"every {n}m"
    else:
        days = t.get("days") or list(range(7))
        span = "daily" if len(days) == 7 else ",".join(DAYS[d] for d in days)
        when = f"at {t['at']} {span}"
    return when + ("" if t.get("enabled", True) else " (off)")


def runs(name: str) -> list[Path]:
    d = folder() / name
    return sorted(d.glob("*.md")) if d.is_dir() else []


_running: subprocess.Popen | None = None


def _kill(p: subprocess.Popen) -> None:
    with contextlib.suppress(OSError, subprocess.SubprocessError):
        if hasattr(os, "killpg"):
            os.killpg(p.pid, 9)  # (its own session: what it started goes too)
        else:  # (and what it started: there is no process group to end)
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(p.pid)], capture_output=True, timeout=10)


def stop_running() -> None:
    """The engine stopping: a run under way ends now (its answer says so), not after it."""
    if _running is not None and _running.poll() is None:
        _kill(_running)


def _notify(title: str, body: str) -> None:
    exe = shutil.which("notify-send")
    if exe:
        with contextlib.suppress(OSError, subprocess.SubprocessError):
            subprocess.run([exe, "-a", "hearth", title, body[:300]], timeout=5, check=False,
                           stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def run_now(name: str, t: dict) -> tuple[int, Path]:
    """One run, in the foreground of the calling thread: (exit code, the kept answer)."""
    started = time.time()
    mode = t.get("mode") if t.get("mode") in MODES else "plan"
    # (--prompt=: a prompt that starts with "-" is still the prompt)
    argv = [sys.executable, "-m", "hearth", f"--prompt={t['prompt']}", "-q", "--mode", mode]
    d = folder() / name
    d.mkdir(exist_ok=True, mode=0o700)
    stamp = dt.datetime.fromtimestamp(started).strftime("%Y-%m-%d_%H%M%S")
    f = d / f"{stamp}.md"
    # (kept from the start: a run the engine's stop cut short still shows in the log)
    paths.write_private(f, f"# {name} · {stamp} · running (or stopped before it ended)\n\n> {t['prompt']}\n")
    dec = lambda b: b.decode("utf-8", "replace") if isinstance(b, bytes) else (b or "")  # noqa: E731
    global _running
    try:
        p = _running = subprocess.Popen(argv, cwd=t["dir"], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                        stdin=subprocess.DEVNULL, env=dict(os.environ), start_new_session=True)
        try:
            o, e = p.communicate(timeout=RUN_TIMEOUT_S)
            rc, out, err = p.returncode, dec(o), dec(e)
            if rc < 0:
                err += "\n(stopped: the engine was stopping)"
        except subprocess.TimeoutExpired:
            _kill(p)
            o, e = p.communicate()
            rc, out, err = 124, dec(o), dec(e) + f"\n(stopped after {RUN_TIMEOUT_S // 60} minutes)"
        finally:
            _running = None
    except OSError as e:
        rc, out, err = 127, "", str(e)
    paths.write_private(f, f"# {name} · {stamp} · exit {rc} · {round(time.time() - started)} s\n\n"
                           f"> {t['prompt']}\n\n{out.strip()}\n" + (f"\n---\n{err.strip()[-4000:]}\n" if err.strip() and rc else ""))
    for old in runs(name)[:-KEEP_RUNS]:
        old.unlink(missing_ok=True)
    first = next((ln for ln in out.strip().splitlines() if ln.strip()), "") or (err.strip().splitlines() or [""])[-1]
    _notify(f"hearth: {name}" + ("" if rc == 0 else f" (exit {rc})"), first)
    return rc, f


def _claim(name: str, now: float) -> dict | None:
    """The task, as it is now, if it is due: marked run (before it runs: a crash
    doesn't make it run again and again). An --every task keeps its cadence: marked
    at the time it was due, unless that is an interval or more ago."""
    with editing() as tasks:
        t = tasks.get(name)
        if t is None or not due(t, now) or not Path(t["dir"]).is_dir():
            return None
        when = now
        if t.get("every"):
            at = next_due(t, t.get("last_run") or t.get("created") or now)
            if now - at < t["every"] * 60:
                when = at
        t["last_run"] = when
        return dict(t)


async def loop(stop: asyncio.Event | None = None) -> None:
    """The engine's scheduler: one task at a time, checked every half minute."""
    while not (stop and stop.is_set()):
        try:
            for name in list(load()):
                t = await asyncio.to_thread(_claim, name, time.time())  # (read again: changed or removed meanwhile)
                if t is not None:
                    log.info("scheduled task %s: running", name)
                    rc, f = await asyncio.to_thread(run_now, name, t)
                    log.info("scheduled task %s: exit %s, %s", name, rc, f)
        except asyncio.CancelledError:
            raise
        except Exception as e:  # noqa: BLE001 (the scheduler outlives one bad task)
            log.warning("scheduler: %s: %s", type(e).__name__, e)
        await asyncio.sleep(TICK_S)

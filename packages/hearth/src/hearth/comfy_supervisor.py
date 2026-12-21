"""On-demand ComfyUI supervisor.

ComfyUI (the SDXL backend for /v1/images/generations) idles at ~6 GB RAM. On a
memory-tight box that is a standing contribution to swap-thrash freezes, even
when no images are being generated. So hearth runs it *on demand*: start it when
an image is requested, then stop it after an idle period to give the RAM back.

Ownership rule: hearth only stops a ComfyUI it started itself. If one is already
running (an operator launched it), hearth uses it and never touches its lifetime.

All the async entry points share hearth's single event loop, so plain module
state guarded by one asyncio.Lock is sufficient — no threads involved.
"""

from __future__ import annotations

import asyncio
import atexit
import json
import logging
import os
import shlex
import subprocess
import time
from pathlib import Path
from urllib.parse import urlparse

import httpx

from . import paths, procs

log = logging.getLogger(__name__)

_URL = os.environ.get("COMFYUI_URL", "http://127.0.0.1:8188")
# Blackwell (sm_120) produces black/NaN images in fp16; --bf16-unet --fp32-vae
# fixes that. --highvram keeps the model resident across prompts within a session.
_ARGS = os.environ.get("HEARTH_COMFY_ARGS", "--bf16-unet --fp32-vae --highvram")
_IDLE = float(os.environ.get("HEARTH_COMFY_IDLE_TIMEOUT", "300"))   # stop after Ns idle
_START_WAIT = float(os.environ.get("HEARTH_COMFY_START_WAIT", "120"))  # readiness timeout

# Set only when WE started ComfyUI (so we never stop an operator-run instance).
_proc: subprocess.Popen | None = None
_lock = asyncio.Lock()
_last_use = 0.0
_active = 0                 # in-flight generations — never idle-stop while > 0
_idle_task: asyncio.Task | None = None


def _state_log() -> Path:
    base = os.environ.get("XDG_STATE_HOME") or str(Path.home() / ".local" / "state")
    return Path(base) / "hearth" / "comfyui.log"


def _resolve_dir() -> Path | None:
    """Locate a ComfyUI checkout (one containing main.py)."""
    env = os.environ.get("HEARTH_COMFY_DIR")
    candidates = [env] if env else []
    # Beside the hearth checkout, wherever that is, then common spots.
    here = paths.find_in_checkout("packages", "hearth", "pyproject.toml")
    if here is not None:
        candidates += [str(here.parents[3] / n) for n in ("comfyui", "ComfyUI")]
    candidates += [
        str(Path.home() / "comfyui"),
        str(Path.home() / "ComfyUI"),
        str(Path.home() / "fin" / "comfyui"),
    ]
    for c in candidates:
        if c and (Path(c) / "main.py").exists():
            return Path(c)
    return None


def guard_config_path() -> Path:
    return paths.data_dir() / "comfyui" / "extra_paths.yaml"


def guard_config() -> Path:
    """An extra-paths file for ComfyUI that loads hearth's Host check
    (comfy_host_guard.py) as a custom node; written fresh, returned for
    ``--extra-model-paths-config``. A ComfyUI started some other way (a service
    of its own) is guarded when it is given the same flag."""
    base = guard_config_path().parent
    node = base / "custom_nodes" / "hearth_host_guard"
    node.mkdir(parents=True, exist_ok=True)
    src = (Path(__file__).with_name("comfy_host_guard.py")).read_text(encoding="utf-8")
    if not (node / "__init__.py").exists() or (node / "__init__.py").read_text(encoding="utf-8") != src:
        (node / "__init__.py").write_text(src, encoding="utf-8")
    cfg = guard_config_path()
    text = f"hearth:\n  base_path: {json.dumps(str(base))}\n  custom_nodes: custom_nodes\n"
    if not cfg.exists() or cfg.read_text(encoding="utf-8") != text:
        cfg.write_text(text, encoding="utf-8")
    return cfg


def _resolve_python(d: Path) -> str:
    env = os.environ.get("HEARTH_COMFY_PYTHON")
    if env:
        return env
    for c in (d / v / sub for v in ("venv", ".venv") for sub in ("bin/python", "Scripts/python.exe")):
        if c.exists():
            return str(c)
    return "python3"


async def _is_up(timeout: float = 2.0) -> bool:
    try:
        async with httpx.AsyncClient(timeout=timeout) as c:
            return (await c.get(f"{_URL}/system_stats")).status_code == 200
    except httpx.HTTPError:
        return False


def _touch() -> None:
    global _last_use
    _last_use = time.monotonic()


_guarded: bool | None = None  # whether the ComfyUI that answers refuses a foreign Host


def guarded() -> bool | None:
    """Whether the running ComfyUI was seen to refuse a foreign Host (None: not
    looked at yet)."""
    return _guarded


async def _check_guard() -> None:
    """Ask ComfyUI with a Host no browser on this machine would send for it. A
    guard that didn't load (an import that failed, --disable-all-custom-nodes, a
    ComfyUI started without the flag) answers 200: said in the log, and by
    guarded(), not silently trusted."""
    global _guarded
    if _guarded is not None:
        return
    try:
        async with httpx.AsyncClient(timeout=2.0) as c:
            r = await c.get(f"{_URL}/system_stats", headers={"Host": "rebinding-check.invalid"})
        _guarded = r.status_code == 403
    except httpx.HTTPError:
        return
    if not _guarded:
        log.warning("ComfyUI at %s answers a foreign Host: a web page can reach it by DNS rebinding. "
                    "Start it with --extra-model-paths-config %s", _URL, guard_config_path())


async def ensure_up() -> bool:
    """Make ComfyUI reachable, starting it if hearth can. Returns False only when
    it isn't up and we have no way to start it (no checkout found / it died)."""
    global _guarded
    _touch()
    if await _is_up():
        await _check_guard()
        _ensure_idle_watcher()
        return True
    async with _lock:
        if await _is_up():            # someone won the race while we waited
            await _check_guard()
            _ensure_idle_watcher()
            return True
        d = _resolve_dir()
        if d is None:
            return False
        py = _resolve_python(d)
        port = urlparse(_URL).port or 8188
        try:
            guard = await asyncio.to_thread(guard_config)
        except OSError as e:
            log.warning("ComfyUI not started: its Host guard can't be written (%s)", e)
            return False
        cmd = [py, "main.py", "--port", str(port), "--extra-model-paths-config", str(guard), *shlex.split(_ARGS)]
        host = (urlparse(_URL).hostname or "").lower()
        env = {**os.environ, "HEARTH_COMFY_HOSTS": host} if host not in ("127.0.0.1", "localhost", "::1") else None
        log_file = _open_log()
        out = log_file or subprocess.DEVNULL
        global _proc
        _guarded = None
        try:
            _proc = subprocess.Popen(
                cmd, cwd=str(d), env=env, **procs.own_group(),
                stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT)
        except OSError:
            _proc = None
            if log_file:
                log_file.close()
            return False
        if log_file:
            log_file.close()  # child inherited the fd
        # Wait for readiness — torch + ComfyUI import is slow (cold ~10-30s).
        deadline = time.monotonic() + _START_WAIT
        while time.monotonic() < deadline:
            if _proc.poll() is not None:   # died during startup
                _proc = None
                return False
            if await _is_up():
                _touch()
                await _check_guard()
                _ensure_idle_watcher()
                return True
            await asyncio.sleep(1.0)
        return await _is_up()


def begin() -> None:
    """Mark a generation in flight (suppresses idle-stop) and refresh last-use."""
    global _active
    _active += 1
    _touch()


def end() -> None:
    global _active
    _active = max(0, _active - 1)
    _touch()


def _open_log():
    lp = _state_log()
    try:
        lp.parent.mkdir(parents=True, exist_ok=True)
        if lp.exists() and lp.stat().st_size > 2_000_000:
            lp.replace(lp.with_name(lp.name + ".1"))
        return open(lp, "a", buffering=1, encoding="utf-8")
    except OSError:
        return None


def _ensure_idle_watcher() -> None:
    global _idle_task
    if _proc is None:                 # we don't own it → don't police its lifetime
        return
    if _idle_task is None or _idle_task.done():
        _idle_task = asyncio.create_task(_idle_loop())


async def _idle_loop() -> None:
    global _proc, _idle_task
    try:
        while _proc is not None:
            await asyncio.sleep(min(_IDLE, 30.0))
            if _proc is None:
                return
            if _proc.poll() is not None:      # exited on its own
                _proc = None
                return
            if _active == 0 and (time.monotonic() - _last_use) >= _IDLE:
                # Serialize the stop with ensure_up() and re-check under the lock:
                # a request that slipped in after the idle check (bumping _active or
                # _last_use) must not be cut off, and no new start can interleave
                # with the kill.
                async with _lock:
                    if _active == 0 and (time.monotonic() - _last_use) >= _IDLE:
                        await _stop()
                        return
                # else: activity resumed — keep watching
    finally:
        _idle_task = None


async def _stop() -> None:
    global _proc
    p, _proc = _proc, None
    if p is None or p.poll() is not None:
        return
    await asyncio.to_thread(procs.end_tree, p.pid)


def shutdown() -> None:
    """Synchronous best-effort stop for atexit — kill the ComfyUI we started so it
    doesn't outlive hearth."""
    p = _proc
    if p is None or p.poll() is not None:
        return
    procs.end_tree(p.pid, wait_s=3)


atexit.register(shutdown)

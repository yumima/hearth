"""The one GPU (4.12): who has it, who else is on it, and whether it is on.

Chat, completions and embeddings hold a *shared* lease for as long as their
request runs (streaming included); image generation takes an *exclusive* one.
An exclusive lease waits for the shared ones to finish, and new shared ones
wait while it is wanted or held (so a stream of chats can't starve it), up to
a timeout: then the image request is refused, not the chats.

Other programs using the GPU (a game, a render, another model server) are
found with nvidia-smi. Hearth yields to them where it can choose: an image
request is refused while they hold much of the GPU's memory, unless asked to
go ahead anyway. Chat isn't refused: Ollama places what fits.

The GPU mode of laptops that can switch the discrete GPU off (ASUS: the
asus-nb-wmi `dgpu_disable` switch) is read too: with it off, every model runs
on the CPU, slowly, and hearth says so.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import subprocess
import time
from pathlib import Path
from typing import AsyncIterator

OTHERS_YIELD_MIB = 2048          # others holding this much GPU memory: image generation waits for them
SHARE_YIELD_S = 5.0              # how long new chats hold back for a waiting image, at most
_OURS = {"ollama", "llama-server", "llama_server", "ollama_llama_server"}  # executables, by their name
_ASUS = Path("/sys/devices/platform/asus-nb-wmi")
_ARMOURY = Path("/sys/class/firmware-attributes/asus-armoury/attributes")


class Busy(Exception):
    """An exclusive lease that couldn't be had in time."""


class Scheduler:
    """One per app (app.state.gpu). Its condition belongs to the loop that runs
    the app; made again if a new loop comes while nothing is held (tests)."""

    def __init__(self) -> None:
        self._cond: asyncio.Condition | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self.shared = 0
        self.exclusive: str | None = None   # what holds it
        self.wanting = 0                    # exclusive leases waiting
        self.since = 0.0
        self.last_used = time.monotonic()   # when a lease last ended (4.14: idle on battery)

    def _c(self) -> asyncio.Condition:
        loop = asyncio.get_running_loop()
        if self._cond is None or (loop is not self._loop and not (self.shared or self.exclusive or self.wanting)):
            self._cond, self._loop = asyncio.Condition(), loop
        return self._cond

    @contextlib.asynccontextmanager
    async def share(self) -> AsyncIterator[None]:
        c = self._c()
        async with c:
            # An image waiting holds new chats back a little (so a run of them
            # can't keep it out for ever), not for as long as it may wait.
            try:
                await asyncio.wait_for(c.wait_for(lambda: self.exclusive is None and not self.wanting), SHARE_YIELD_S)
            except asyncio.TimeoutError:
                await c.wait_for(lambda: self.exclusive is None)
            self.shared += 1
        try:
            yield
        finally:
            async with c:
                self.shared -= 1
                self.last_used = time.monotonic()
                c.notify_all()

    @contextlib.asynccontextmanager
    async def own(self, what: str, timeout: float = 120.0) -> AsyncIterator[None]:
        c = self._c()
        async with c:
            self.wanting += 1
            try:
                await asyncio.wait_for(c.wait_for(lambda: self.exclusive is None and self.shared == 0), timeout)
            except asyncio.TimeoutError:
                raise Busy(f"the GPU stayed busy for {int(timeout)} s") from None
            finally:
                self.wanting -= 1
                c.notify_all()  # (chats held back for this one go on, if it gave up)
            self.exclusive, self.since = what, time.monotonic()
        try:
            yield
        finally:
            async with c:
                self.exclusive = None
                self.last_used = time.monotonic()
                c.notify_all()

    def state(self) -> dict:
        return {"shared": self.shared, "exclusive": self.exclusive, "waiting_exclusive": self.wanting,
                **({"exclusive_for_s": round(time.monotonic() - self.since)} if self.exclusive else {})}


def _cmdline(pid: int) -> str:
    try:
        return Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode("utf-8", "replace")
    except OSError:
        return ""


def _ours(pid: int, name: str) -> bool:
    """Hearth's own: this process, the ComfyUI it started, or a model server by
    its executable's name (not any program whose path says "hearth")."""
    if pid == os.getpid():
        return True
    from . import comfy_supervisor
    p = comfy_supervisor._proc
    if p is not None and p.pid == pid:
        return True
    argv = _cmdline(pid).split()
    exe = Path(argv[0]).name if argv else Path(name).name
    if exe in _OURS or Path(name).name in _OURS:
        return True
    comfy = os.environ.get("HEARTH_COMFY_DIR")
    return bool(comfy) and any(a.startswith(comfy) and a.endswith("main.py") for a in argv[1:3])


def others(run=subprocess.run) -> list[dict]:
    """Programs other than hearth's using the GPU, with the memory they hold (MiB)."""
    try:
        out = run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_gpu_memory",
                   "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    got = []
    for line in (out or "").splitlines():
        p = [x.strip() for x in line.split(",")]
        if len(p) < 3 or not p[0].isdigit():
            continue
        pid, name = int(p[0]), p[1]
        if _ours(pid, name):
            continue
        try:
            mib: int | None = int(float(p[2]))
        except ValueError:
            mib = None  # ("[N/A]": not told — counted as busy)
        got.append({"pid": pid, "name": Path(name).name or name, "mib": mib})
    return got


def mode(base: Path | None = None, armoury: Path | None = None) -> dict:
    """The laptop's GPU mode, where it can be read: {"dgpu": "on"|"off"|"unknown", ...}
    (asus-nb-wmi's switches, or the newer asus-armoury firmware attributes)."""
    base, armoury = base or _ASUS, armoury or _ARMOURY

    def read(name: str) -> str:
        for f in (base / name, armoury / name / "current_value"):
            try:
                return f.read_text().strip()
            except OSError:
                continue
        return ""
    off, mux = read("dgpu_disable"), read("gpu_mux_mode")
    out: dict = {"dgpu": {"1": "off", "0": "on"}.get(off, "unknown")}
    if mux:
        out["mux"] = {"0": "dGPU only (Ultimate)", "1": "hybrid"}.get(mux, mux)
    if out["dgpu"] == "off":
        out["note"] = ("the discrete GPU is switched off (Integrated mode): models run on the CPU, slowly. "
                       "Switch to Hybrid in the laptop's GPU settings; on ASUS laptops it applies at the next restart.")
    return out


def busy_others() -> list[dict]:
    """Other programs to yield to: those with much GPU memory, or memory not told."""
    return [o for o in others() if o["mib"] is None or o["mib"] >= 256]


def heavy(busy: list[dict]) -> bool:
    return any(o["mib"] is None for o in busy) or sum(o["mib"] for o in busy) >= OTHERS_YIELD_MIB


def describe(busy: list[dict]) -> str:
    return ", ".join(f"{o['name']} ({o['mib'] / 1024:.1f} GB)" if o["mib"] is not None else f"{o['name']} (memory not told)"
                     for o in busy[:3])


SHARED_PATHS = ("/v1/chat/completions", "/v1/embeddings")


def _shared(path: str) -> bool:
    if path in SHARED_PATHS:
        return True
    return path == "/v1/audio/transcriptions" and os.environ.get("HEARTH_WHISPER_DEVICE") == "cuda"


class GpuLeaseMiddleware:
    """A shared lease for each model request, held until its response is sent."""

    def __init__(self, app) -> None:
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope.get("type") != "http" or scope.get("method") != "POST" or not _shared(scope.get("path", "")):
            return await self.app(scope, receive, send)
        sched = getattr(scope["app"].state, "gpu", None) if scope.get("app") is not None else None
        if sched is None:
            return await self.app(scope, receive, send)
        async with sched.share():
            await self.app(scope, receive, send)

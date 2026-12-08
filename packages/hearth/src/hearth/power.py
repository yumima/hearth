"""Power profile (4.14): on battery, the models leave GPU memory sooner.

On mains, Ollama keeps a model loaded 30 minutes after its last use (a reload
costs seconds). On battery a loaded model keeps the discrete GPU awake, so
once the GPU has had nothing to do for BATTERY_IDLE seconds the models are
unloaded; the next message loads them again.
"""

from __future__ import annotations

import asyncio
import logging
import os
import time
from pathlib import Path

import httpx

log = logging.getLogger("hearth.power")
_SUPPLIES = Path("/sys/class/power_supply")


def battery_idle() -> float:
    v = os.environ.get("HEARTH_BATTERY_IDLE", "")
    return float(v) if v.replace(".", "", 1).isdigit() else 180.0


_EXTERNAL = ("Mains", "USB", "USB_PD", "USB_C", "USB_PD_DRP", "Wireless")


def on_battery(base: Path | None = None) -> bool | None:
    """True on battery, False on external power (mains, or a USB-C charger),
    None where it can't be told (no battery, another OS)."""
    base = base or _SUPPLIES
    external, battery = [], False
    try:
        for d in base.iterdir():
            try:
                t = (d / "type").read_text().strip()
                if t == "Battery":
                    battery = True
                elif t in _EXTERNAL:
                    external.append((d / "online").read_text().strip() == "1")
            except OSError:
                continue
    except OSError:
        return None
    if not battery or not external:
        return None
    return not any(external)


def state() -> dict:
    b = on_battery()
    return {"power": {True: "battery", False: "mains", None: "unknown"}[b],
            **({"unload_after_idle_s": battery_idle()} if b else {})}


async def _unload(ollama: str) -> int:
    async with httpx.AsyncClient(timeout=10.0) as c:
        ps = (await c.get(f"{ollama}/api/ps")).json().get("models") or []
        for m in ps:
            name = m.get("name") or m.get("model")
            if name:
                await c.post(f"{ollama}/api/generate", json={"model": name, "keep_alive": 0})
        return len(ps)


async def saver(sched, ollama: str, every: float = 30.0) -> None:
    """Runs for the engine's life: unloads the models on battery once idle."""
    unloaded_at = 0.0
    while True:
        await asyncio.sleep(every)
        try:
            if not await asyncio.to_thread(on_battery):
                continue
            busy = sched.shared or sched.exclusive or sched.wanting
            if busy or sched.last_used <= unloaded_at or time.monotonic() - sched.last_used < battery_idle():
                continue
            try:  # (the GPU held while unloading: a chat that comes now waits for it, then loads afresh)
                async with sched.own("battery saver", timeout=0.5):
                    if time.monotonic() - sched.last_used < battery_idle():
                        continue
                    n = await _unload(ollama)
            except Exception as e:  # noqa: BLE001 (busy after all, or Ollama away: next time)
                log.debug("power saver: %s", e)
                continue
            unloaded_at = time.monotonic()
            if n:
                log.info("on battery and idle: %d model(s) unloaded", n)
        except Exception as e:  # noqa: BLE001 (a power check must never take the engine down)
            log.debug("power saver: %s", e)

"""Latency: warm and cold time to first token, prefill and decode rates, speech in and out (M0.5). Lower is better."""

from __future__ import annotations

import io
import math
import struct
import time
import wave

import httpx

from ..record import ENGINE, TaskResult
from ._engine import OLLAMA, stream

VERSION = "1"
KIND = "lower"
ROLE = "fast_chat"
_WORDS = ("river stone market lantern orbit copper meadow signal harbor quiet ").split()


def _model(role):
    return httpx.get(f"{ENGINE}/admin/roles", timeout=5).json()["roles"][role]["model"]


def _native(prompt: str, predict: int) -> dict:
    """Ollama's own timings, through hearth's options (the role's context)."""
    roles = httpx.get(f"{ENGINE}/admin/roles", timeout=5).json()["roles"]
    from hearth import catalog
    m = roles[ROLE]["model"]
    opts = {**catalog.options(m), "num_ctx": roles[ROLE].get("context") or 8192, "num_predict": predict}
    return httpx.post(f"{OLLAMA}/api/generate", json={"model": m, "prompt": prompt, "stream": False, "think": False,
                                                      "options": opts, "raw": False}, timeout=900).json()


def _tone(seconds=3.0, rate=16000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(b"".join(struct.pack("<h", int(3000 * math.sin(2 * math.pi * 220 * i / rate))) for i in range(int(seconds * rate))))
    return buf.getvalue()


def _cases():
    q = [{"role": "user", "content": "Say hello in five words."}]
    yield "warm-ttft-s", lambda: (stream(q, ROLE, max_tokens=30), stream(q, ROLE, max_tokens=30)["ttft"])[1]

    def cold():
        m = _model(ROLE)
        httpx.post(f"{OLLAMA}/api/generate", json={"model": m, "keep_alive": 0}, timeout=120)
        time.sleep(2)
        return stream(q, ROLE, max_tokens=30)["ttft"]
    yield "cold-ttft-s", cold

    def prefill():  # seconds per 1,000 prompt tokens
        text = " ".join(_WORDS[i % len(_WORDS)] for i in range(6000))
        r = _native(f"Summarise in one line: {text}", 8)
        return (r["prompt_eval_duration"] / 1e9) / (r["prompt_eval_count"] / 1000)
    yield "prefill-s-per-1k-tok", prefill

    def decode():  # seconds per 100 generated tokens
        r = _native("Write a long story about a lighthouse keeper.", 400)
        return (r["eval_duration"] / 1e9) / (r["eval_count"] / 100)
    yield "decode-s-per-100-tok", decode

    def tts():
        t0 = time.monotonic()
        with httpx.stream("POST", f"{ENGINE}/v1/audio/speech", json={"input": "Good morning. The kettle is on.", "voice": ""}, timeout=120) as r:
            r.raise_for_status()
            for _ in r.iter_bytes():
                return time.monotonic() - t0
        raise RuntimeError("no audio")
    yield "tts-first-audio-s", tts

    def stt():
        t0 = time.monotonic()
        httpx.post(f"{ENGINE}/v1/audio/transcriptions", files={"file": ("a.wav", _tone(), "audio/wav")}, timeout=120).raise_for_status()
        return time.monotonic() - t0
    yield "stt-3s-clip-s", stt


def run(only=None) -> list[TaskResult]:
    out = []
    for tid, fn in _cases():
        if only and only not in tid:
            continue
        t0 = time.monotonic()
        try:
            v, why = round(float(fn()), 3), ""
        except Exception as e:  # noqa: BLE001
            v, why = None, f"{type(e).__name__}: {e}"
        out.append(TaskResult(tid, None, v, round(time.monotonic() - t0, 1), why))
    return out

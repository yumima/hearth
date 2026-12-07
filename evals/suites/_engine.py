"""Talking to the running engine, for the suites."""

from __future__ import annotations

import json
import time

import httpx

from ..record import ENGINE

OLLAMA = "http://127.0.0.1:11434"


def chat(messages, role="primary_chat", timeout=600, **kw) -> tuple[dict, float]:
    """(the response, seconds)."""
    t0 = time.monotonic()
    r = httpx.post(f"{ENGINE}/v1/chat/completions",
                   json={"model": role, "messages": messages, **kw}, timeout=timeout)
    return r.json(), time.monotonic() - t0


def message(resp: dict) -> dict:
    return ((resp.get("choices") or [{}])[0].get("message")) or {}


def calls(resp: dict) -> list[tuple[str, dict]]:
    out = []
    for c in message(resp).get("tool_calls") or []:
        fn = c.get("function") or {}
        try:
            args = json.loads(fn.get("arguments") or "{}")
        except ValueError:
            args = {"_unparsed": fn.get("arguments")}
        out.append((fn.get("name"), args))
    return out


def tool(name: str, desc: str, props: dict, required: list[str] | None = None) -> dict:
    return {"type": "function", "function": {"name": name, "description": desc, "parameters": {
        "type": "object", "properties": props, "required": required if required is not None else list(props)}}}


def stream(messages, role="primary_chat", timeout=600, **kw) -> dict:
    """Streams a reply: time to first token, total, and the frames."""
    t0 = time.monotonic()
    first = None
    frames = []
    with httpx.stream("POST", f"{ENGINE}/v1/chat/completions",
                      json={"model": role, "messages": messages, "stream": True, **kw}, timeout=timeout) as r:
        for line in r.iter_lines():
            if not line.startswith("data: {"):
                continue
            obj = json.loads(line[6:])
            frames.append(obj)
            d = ((obj.get("choices") or [{}])[0].get("delta")) or {}
            if first is None and (d.get("content") or d.get("reasoning")):
                first = time.monotonic() - t0
    return {"ttft": first, "total": time.monotonic() - t0, "frames": frames}

"""finterm's contract with the engine: structured output, stop, tool_choice, usage, think levels, versions (M0.9)."""

from __future__ import annotations

import json
import time

import httpx

from ..record import ENGINE, TaskResult
from ._engine import calls, chat, message, stream, tool

VERSION = "1"
KIND = "pass"
ROLE = "fast_chat"

T = [tool("lookup", "Look up a ticker", {"symbol": {"type": "string"}}),
     tool("chart", "Draw a chart", {"symbol": {"type": "string"}, "days": {"type": "integer"}})]
SCHEMA = {"type": "object", "properties": {"symbol": {"type": "string"}, "direction": {"type": "string", "enum": ["up", "down", "flat"]},
                                           "confidence": {"type": "number"}}, "required": ["symbol", "direction", "confidence"]}
Q = [{"role": "user", "content": "AAPL closed at 210 yesterday and 214 today. Which way did it move?"}]


def _schema_ok(resp):
    v = json.loads(message(resp).get("content") or "")
    return set(v) >= {"symbol", "direction", "confidence"} and v["direction"] == "up"


def _cases():
    yield "version", lambda: tuple(int(x) for x in httpx.get(f"{ENGINE}/admin/version", timeout=5).json().get("contract", "0").split(".")) >= (0, 4)
    yield "json_schema", lambda: _schema_ok(chat(Q, ROLE, response_format={"type": "json_schema", "json_schema": {"name": "m", "schema": SCHEMA}}, max_tokens=500)[0])
    yield "json_object", lambda: isinstance(json.loads(message(chat(
        [{"role": "user", "content": "Give AAPL's ticker and exchange as JSON with keys ticker and exchange."}], ROLE,
        response_format={"type": "json_object"}, max_tokens=300)[0]).get("content") or ""), dict)
    yield "stop", lambda: "6" not in (message(chat([{"role": "user", "content": "Count from 1 to 10, one number per line."}], ROLE,
                                                    stop=["6"], max_tokens=200)[0]).get("content") or "x6")
    yield "tool_choice-none", lambda: not calls(chat([{"role": "user", "content": "Look up MSFT."}], ROLE, tools=T, tool_choice="none", max_tokens=300)[0])
    yield "tool_choice-named", lambda: [n for n, _ in calls(chat([{"role": "user", "content": "Tell me about MSFT."}], ROLE, tools=T,
                                                                  tool_choice={"type": "function", "function": {"name": "chart"}}, max_tokens=500)[0])] == ["chart"]
    yield "tool_choice-required", lambda: bool(calls(chat([{"role": "user", "content": "Hello!"}], ROLE, tools=T, tool_choice="required", max_tokens=500)[0]))
    yield "max_tokens", lambda: (chat([{"role": "user", "content": "Write a long essay about rivers."}], ROLE, max_tokens=20)[0]
                                 .get("usage", {}).get("completion_tokens", 999)) <= 24
    yield "usage-stream", lambda: any(f.get("usage") and not f.get("choices") for f in
                                      stream([{"role": "user", "content": "hi"}], ROLE, stream_options={"include_usage": True}, max_tokens=20)["frames"])
    yield "no-web-unasked", lambda: "searching" not in json.dumps(chat([{"role": "user", "content": "What is today's top news story?"}], ROLE, max_tokens=300)[0]).lower()
    yield "think-level", lambda: bool(message(chat([{"role": "user", "content": "Is 391 prime?"}], "primary_chat", think="low", max_tokens=2000)[0]).get("content"))
    yield "think-unset-is-off", lambda: not message(chat([{"role": "user", "content": "Is 391 prime?"}], "primary_chat", max_tokens=500)[0]).get("reasoning")


def run(only=None) -> list[TaskResult]:
    out = []
    for tid, fn in _cases():
        if only and only not in tid:
            continue
        t0 = time.monotonic()
        try:
            ok, why = bool(fn()), ""
        except Exception as e:  # noqa: BLE001 - a failure of the contract, recorded
            ok, why = False, f"{type(e).__name__}: {e}"
        out.append(TaskResult(tid, ok, seconds=round(time.monotonic() - t0, 1), detail=why))
    return out

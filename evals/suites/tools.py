"""Tool use: the right tool, exact arguments, figures and code copied exactly, no call when none is needed (M0.4)."""

from __future__ import annotations

import time

from ..record import TaskResult
from ._engine import calls, chat, message, tool

VERSION = "1"
KIND = "pass"
ROLE = "coding"

WEATHER = tool("get_weather", "Current weather for a city", {"city": {"type": "string"}, "unit": {"type": "string", "enum": ["C", "F"]}})
RECORD = tool("record_value", "Record a figure exactly as written in the source", {"label": {"type": "string"}, "value": {"type": "string"}})
EDIT = tool("edit_file", "Replace old_string with new_string in a file. old_string must be copied exactly.",
            {"path": {"type": "string"}, "old_string": {"type": "string"}, "new_string": {"type": "string"}})
FIVE = [tool("send_email", "Send an email", {"to": {"type": "string"}, "body": {"type": "string"}}),
        tool("create_event", "Add an event to the calendar", {"title": {"type": "string"}, "date": {"type": "string"}}),
        tool("search_files", "Search the user's files for text", {"query": {"type": "string"}}),
        tool("convert_currency", "Convert an amount between currencies", {"amount": {"type": "number"}, "from": {"type": "string"}, "to": {"type": "string"}}),
        tool("set_timer", "Set a timer", {"minutes": {"type": "integer"}})]

# Repetitive code is where a presence penalty bites: the model drifts from the
# exact text to avoid repeating tokens (bug 10, fixed in 8cc92a4).
CODE = "\n".join(f"    if value == {i}:\n        return handle_{i}(value, context)" for i in range(1, 9))


def _cases():
    yield "weather-call", [{"role": "user", "content": "What's the weather in Lyon right now, in Celsius?"}], [WEATHER], \
        lambda c, m: c[:1] == [("get_weather", {"city": "Lyon", "unit": "C"})] or (c and c[0][0] == "get_weather" and c[0][1].get("city") == "Lyon" and c[0][1].get("unit") in ("C", None))
    yield "no-call-needed", [{"role": "user", "content": "What is 17 times 3?"}], [WEATHER], \
        lambda c, m: not c and "51" in (m.get("content") or "")
    for fig in ("1,234,567.89", "0.000431", "$12.5bn", "−3.7 %"):
        yield f"figure-exact:{fig}", [{"role": "user", "content": f"The report says revenue was {fig}. Record it with record_value, label revenue."}], [RECORD], \
            (lambda f: lambda c, m: bool(c) and c[0][0] == "record_value" and c[0][1].get("value") == f)(fig)
    for want, ask in (("send_email", "Email bob@example.com to say I'll be late."),
                      ("create_event", "Put lunch with Ana on the calendar for 12 March 2027."),
                      ("search_files", "Find my notes that mention the Lisbon trip."),
                      ("convert_currency", "How much is 250 euros in yen?"),
                      ("set_timer", "Remind me in 25 minutes.")):
        yield f"pick:{want}", [{"role": "user", "content": ask}], FIVE, (lambda w: lambda c, m: bool(c) and c[0][0] == w)(want)
    yield "timer-integer", [{"role": "user", "content": "Set a timer for an hour and a half."}], FIVE, \
        lambda c, m: bool(c) and c[0][0] == "set_timer" and c[0][1].get("minutes") == 90
    yield "edit-copies-exactly", [
        {"role": "user", "content": f"In dispatch.py there is this code:\n\n```python\n{CODE}\n```\n\n"
                                    "Change handle_7 to handle_seven, with one edit_file call whose old_string is the "
                                    "whole block above copied exactly."}], [EDIT], \
        lambda c, m: bool(c) and c[0][0] == "edit_file" and c[0][1].get("old_string", "").strip("\n") == CODE.strip("\n")
    yield "edit-small-exact", [
        {"role": "user", "content": "config.py contains the line `TIMEOUT_SECONDS = 30  # was 10 before 2024-03`. "
                                    "Use edit_file to set it to 45, keeping the comment."}], [EDIT], \
        lambda c, m: bool(c) and c[0][1].get("old_string", "").strip() == "TIMEOUT_SECONDS = 30  # was 10 before 2024-03" \
        and "45" in c[0][1].get("new_string", "") and "# was 10 before 2024-03" in c[0][1].get("new_string", "")


def run(only=None) -> list[TaskResult]:
    out = []
    for tid, msgs, tools, ok in _cases():
        if only and only not in tid:
            continue
        t0 = time.monotonic()
        resp, _ = chat(msgs, role=ROLE, tools=tools, max_tokens=4000)
        c, m = calls(resp), message(resp)
        passed = bool(ok(c, m))
        out.append(TaskResult(tid, passed, seconds=round(time.monotonic() - t0, 1),
                              detail="" if passed else f"got {c or (m.get('content') or '')[:100]!r}"))
    return out

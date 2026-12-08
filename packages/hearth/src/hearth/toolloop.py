"""Server-side tool loop for /v1/chat/completions.

Hosted providers run their built-in tools (web search, code execution) *inside*
the completion: the client sends one request and gets one answer, with the
search round-trips happening invisibly in between. Hearth does the same for the
tools defined in webtools.py, so a client gets live data for one extra field
in its request ("web_search": true) and no code of its own.

The two rules that keep this safe to bolt onto a passthrough gateway:

* **Only ours.** A tool call the engine does not own is forwarded to the client
  untouched, exactly as before. If a single turn mixes engine and client tools
  we forward the whole batch unexecuted, because we cannot half-answer a
  tool_calls turn and still leave the client a valid protocol state.
* **Bounded.** ``max_tool_rounds`` caps the loop; hitting it ends the turn with
  a note rather than looping until the context blows up.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import secrets
import time
from contextlib import aclosing
from typing import AsyncIterator, Awaitable, Callable

from . import webtools

log = logging.getLogger("hearth.toolloop")
_DONE = b"data: [DONE]\n\n"
# Match the compact encoding every OpenAI-compatible server emits. The loop has
# to re-serialize frames (it rewrites id/model so a multi-round turn reads as
# one completion), and json.dumps' default ", "/": " spacing would make our
# output differ byte-for-byte from a plain passthrough.
_SEP = (",", ":")


# ── SSE plumbing ──────────────────────────────────────────────────────────────

async def _iter_sse(raw: AsyncIterator[bytes]):
    """Parse an SSE byte stream into (event_dict | None) — None is [DONE].

    Buffers across chunk boundaries: a backend is free to split a frame
    mid-JSON, and naive per-chunk parsing drops exactly the long tool-call
    frames we care about.
    """
    buf = b""
    async for chunk in raw:
        buf += chunk
        while b"\n\n" in buf:
            frame, buf = buf.split(b"\n\n", 1)
            for line in frame.split(b"\n"):
                if not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if not data:
                    continue
                if data == b"[DONE]":
                    yield None
                    continue
                try:
                    yield json.loads(data)
                except (json.JSONDecodeError, ValueError):
                    continue


def _frame(cid: str, created: int, model: str, delta: dict,
           finish: str | None = None, usage: dict | None = None) -> bytes:
    obj = {
        "id": cid, "object": "chat.completion.chunk", "created": created,
        "model": model,
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
    }
    if usage:
        obj["usage"] = usage
    return ("data: " + json.dumps(obj, separators=_SEP) + "\n\n").encode()


# ── tool-call accumulation ────────────────────────────────────────────────────

# Keys we already model explicitly on a streamed tool-call delta / an assistant
# message. Everything else is provider-specific state that has to survive the
# round-trip untouched (see _accumulate).
_PASSTHROUGH_SKIP = frozenset({"index", "id", "type", "function"})
_MSG_PASSTHROUGH_SKIP = frozenset({"role", "content", "tool_calls"})
# Response-only keys an OpenAI-compatible server may set on a message. Echoing
# them back as REQUEST fields is at best noise and at worst a 400 from a strict
# gateway, so they never join the passthrough.
_RESPONSE_ONLY_KEYS = frozenset({"refusal", "annotations", "audio", "function_call",
                                 "reasoning_details", "logprobs"})


def _accumulate(acc: dict, deltas: list) -> None:
    """Merge streamed tool_call deltas into ``acc`` keyed by index.

    OpenAI streams a tool call across many chunks: the first carries id/name,
    the rest append `arguments` fragments.
    """
    for d in deltas or []:
        idx = d.get("index", 0)
        slot = acc.setdefault(idx, {"id": "", "name": "", "arguments": "", "extra": {}})
        if d.get("id"):
            slot["id"] = d["id"]
        fn = d.get("function") or {}
        if fn.get("name"):
            slot["name"] = fn["name"]
        if fn.get("arguments"):
            slot["arguments"] += fn["arguments"]
        # Anything else riding on the call is provider state we must not drop.
        # Gemini attaches an encrypted `extra_content.google.thought_signature`
        # that has to come back verbatim in the next request or the API rejects
        # the turn — the failure that broke multi-turn tool use in LiteLLM and
        # Codex. We never interpret these fields, we just refuse to lose them,
        # which keeps the fix provider-neutral.
        for k, v in d.items():
            if k not in _PASSTHROUGH_SKIP:
                slot["extra"][k] = v


def _finalize(acc: dict) -> list[dict]:
    out = []
    for idx in sorted(acc):
        s = acc[idx]
        call = {"id": s["id"] or f"call_{secrets.token_hex(6)}",
                "type": "function",
                "function": {"name": s["name"], "arguments": s["arguments"] or "{}"}}
        call.update(s.get("extra") or {})  # provider state — see _accumulate
        out.append(call)
    return out


def _parse_args(raw: str) -> dict:
    return parse_args(raw)[0]


def parse_args(raw) -> tuple[dict, str | None]:
    """A tool call's arguments, and what is wrong with them (None if nothing).

    A small model's JSON slips in a few known ways: a code fence around it, a
    trailing comma, a raw newline inside a string, Python's quotes and
    True/None. Those are repaired; anything else is said precisely, so the model
    can correct the call instead of acting on {}."""
    if isinstance(raw, dict):
        return raw, None
    text = (raw or "").strip() or "{}"
    first_error = None
    for attempt in _repairs(text):
        try:
            v = json.loads(attempt, strict=False)
        except (json.JSONDecodeError, ValueError) as e:
            first_error = first_error or e
            continue
        if isinstance(v, dict):
            return v, None
        if v is None or v == [] or v == "":
            return {}, None  # "no arguments", as some models say it
        return {}, f"the arguments must be a JSON object, not {type(v).__name__}"
    import ast
    for attempt in _repairs(text):  # Python's own literal syntax ('single quotes', True, None)
        try:
            v = ast.literal_eval(attempt)
        except (ValueError, SyntaxError, MemoryError, RecursionError, TypeError):
            continue
        if isinstance(v, dict):
            return v, None
    e = first_error
    where = f" at line {e.lineno} column {e.colno}" if isinstance(e, json.JSONDecodeError) else ""
    return {}, f"the arguments are not valid JSON ({e.msg if isinstance(e, json.JSONDecodeError) else e}{where}): {text[:200]}"


def checked_args(name: str, raw, tools) -> tuple[dict, str | None]:
    """(args, None), or (args, the text to give the model instead of running
    the call): parse_args, then check_args against the tool's own schema."""
    args, err = parse_args(raw)
    if not err:
        schema = next(((t.get("function") or {}).get("parameters") for t in tools or []
                       if (t.get("function") or {}).get("name") == name), None)
        err = check_args(args, schema)
    return args, (f"ERROR: {name} was not run: {err}. Call it again with corrected arguments." if err else None)


def _repairs(text: str):
    yield text
    t = re.sub(r"^```(?:json|python)?\s*|\s*```$", "", text).strip()
    yield t
    yield _drop_trailing_commas(t)


def _drop_trailing_commas(t: str) -> str:
    """A comma before } or ], outside strings only: the text of a string (a
    file write_file is to save) is never changed."""
    out, quote, i = [], None, 0
    while i < len(t):
        c = t[i]
        if quote:
            out.append(c)
            if c == "\\" and i + 1 < len(t):
                out.append(t[i + 1])
                i += 1
            elif c == quote:
                quote = None
        elif c in "\"'":
            quote = c
            out.append(c)
        elif c == ",":
            j = i + 1
            while j < len(t) and t[j] in " \t\r\n":
                j += 1
            if j >= len(t) or t[j] not in "}]":
                out.append(c)
        else:
            out.append(c)
        i += 1
    return "".join(out)


def _coerce(v, want: str):
    if want == "integer":
        if isinstance(v, float) and v.is_integer():
            return int(v)
        if isinstance(v, str) and re.fullmatch(r"-?\d+", v.strip(), re.ASCII):
            return int(v.strip())
    if want == "number" and isinstance(v, str):
        try:
            return float(v)
        except ValueError:
            return None
    if want == "boolean" and isinstance(v, str) and v.strip().lower() in ("true", "false"):
        return v.strip().lower() == "true"
    return None


def check_args(args: dict, schema: dict | None) -> str | None:
    """What is wrong with args against a tool's JSON Schema (the common part:
    required properties, and the type of each one given), or None."""
    if not isinstance(schema, dict):
        return None
    props = schema.get("properties") or {}
    missing = [k for k in schema.get("required") or [] if k not in args]
    if missing:
        return "missing required argument" + ("s " if len(missing) > 1 else " ") + ", ".join(missing)
    kinds = {"string": str, "integer": int, "number": (int, float), "boolean": bool,
             "array": list, "object": dict}
    for k in [k for k, v in args.items() if v is None and k not in (schema.get("required") or [])]:
        del args[k]  # null for an optional argument: not given
    for k, v in args.items():
        want = (props.get(k) or {}).get("type")
        if isinstance(want, str) and want in kinds:
            ok = isinstance(v, kinds[want]) and not (want in ("integer", "number") and isinstance(v, bool))
            if not ok:  # what was meant, said another way: "40", 40.0, "true"
                fixed = _coerce(v, want)
                if fixed is not None:
                    args[k] = fixed
                    continue
                return f"argument {k} should be {want}, not {type(v).__name__}"
    return None


def _label(name: str, args: dict) -> str:
    if name == "web_search":
        return f'Searching the web for "{args.get("query", "")}"'
    if name == "web_fetch":
        return f'Reading {args.get("url", "")}'
    if name == "run_python":
        return "Running Python"
    return f"Running {name}"


_LAST_ROUND = ("You have used all the tool calls this answer may make. Answer the user now "
               "from what the tools have already given you, and say what you could not find out.")


def _round_body(payload: dict, messages: list, n: int, last: bool = False,
                our_names: tuple[str, ...] = ()) -> dict:
    """The request for round n. A tool_choice that asks for a call holds for the
    first round only: after the tools have answered, the model may answer too.
    The last round (after max_rounds of calls) offers no call at all, and says
    so: an answer from what was found beats a reply cut off mid-search."""
    body = {**payload, "messages": messages}
    if n and body.get("tool_choice") not in (None, "none"):
        body["tool_choice"] = "auto"
    if last:
        body["tool_choice"] = "none"
        body["messages"] = [*messages, {"role": "user", "content": _LAST_ROUND}]
        # Only the engine's tools on offer: none at all, for a backend that
        # ignores tool_choice. A client's own stay (its calls go back to it).
        if all(((t.get("function") or {}).get("name") in our_names) for t in body.get("tools") or []):
            body.pop("tools", None)
    return body


def _stopped(max_rounds: int) -> str:
    return f"_(stopped after {max_rounds} tool rounds)_"


def _earlier_rounds(payload: dict) -> str:
    """What the model already wrote this turn in a client's earlier rounds (its
    own tools between ours): the assistant text after the last user message."""
    msgs = payload.get("messages") or []
    last_user = max((i for i, m in enumerate(msgs) if isinstance(m, dict) and m.get("role") == "user"), default=-1)
    return "".join(m["content"] + "\n\n" for m in msgs[last_user + 1:]
                   if isinstance(m, dict) and m.get("role") == "assistant" and isinstance(m.get("content"), str))


SIDE_BY_SIDE = 3  # calls of one round fetched at once, at most


async def _side_by_side(dispatch, calls: list[tuple[str, dict]]) -> None:
    """The network half of a round's calls, at the same time (3.8): a few at
    once, the same call once. Formatting and numbering stay in call order."""
    ahead = getattr(dispatch, "prefetch", None)
    distinct = list({json.dumps([n, a], sort_keys=True, default=str): (n, a) for n, a in calls}.values())
    if not ahead or len(distinct) < 2:
        return
    gate = asyncio.Semaphore(SIDE_BY_SIDE)

    async def one(name, args):
        async with gate:
            await ahead(name, args)
    await asyncio.gather(*(one(n, a) for n, a in distinct))


def budgeted(dispatch: Callable[[str, dict], Awaitable[str]], chars: int) -> Callable[[str, dict], Awaitable[str]]:
    """dispatch, with all its results for one answer held to `chars` together:
    the last one that fits is shrunk (still fenced), and once the budget is
    spent a call is not run and the model is told to answer."""
    left = [chars]

    async def run(name: str, args: dict) -> str:
        if left[0] <= 0:
            return (f"{name}: not run. What the tools may bring back for this answer is used up; "
                    "answer from what you already have.")
        out = await dispatch(name, args)
        if len(out) > left[0]:  # the last that fits: shrunk, and the budget is spent
            out, left[0] = webtools.shrink(out, max(200, left[0] - 300)), 0
            return out
        left[0] -= len(out)
        return out

    if getattr(dispatch, "prefetch", None):
        async def prefetch(name: str, args: dict) -> None:
            if left[0] > 0:
                await dispatch.prefetch(name, args)
        run.prefetch = prefetch
    if getattr(dispatch, "settle", None):
        run.settle = dispatch.settle
    return run


def _frame_usage(last: dict, usage: dict) -> bytes:
    obj = {**last, "choices": [], "usage": usage}
    return ("data: " + json.dumps(obj, separators=_SEP) + "\n\n").encode()


def _summarize(name: str, result: str) -> str:
    """One short line describing what a tool returned, for the UI card."""
    if result.startswith("web_search failed") or result.startswith("web_fetch error"):
        return result.splitlines()[0][:160]
    inner = webtools.unfence(result.split("\nCall web_fetch on a URL above")[0])
    if inner:
        result = inner[2]
    if name == "web_search":
        # Results are numbered "1. title"; counting them beats echoing the blob.
        n = sum(1 for ln in result.splitlines() if re.match(r"^\d+\. ", ln))
        return f"{n} result{'s' if n != 1 else ''}"
    if name == "web_fetch":
        first = result.splitlines()[0] if result else ""
        return f"{first[:120]} · {len(result)} chars"
    return f"{len(result)} chars"


CONDENSED_CHARS = 1500  # what a tool's result keeps in a chat's history (3.1)
STEPS_MAX = 8  # and how many of a turn's steps


def failed(result: str) -> bool:
    """A tool result that is a refusal or a failure, not something found."""
    return result.startswith(("web_search failed", "web_fetch error", "unknown tool", "invalid arguments",
                              "ERROR")) or ": not run. " in result[:80]


def condense(result: str, limit: int = CONDENSED_CHARS) -> str:
    """A tool's result as a chat keeps it for later turns: without the data marks
    (they are put back when it is sent again), the start of it, and its length."""
    base = result.split("\nCall web_fetch on a URL above")[0]
    inside = webtools.unfence(base)
    text = (inside[2] if inside else base).strip()
    return text if len(text) <= limit else text[:limit].rstrip() + f"\n[… {len(text)} chars in all]"


def _progress(cid: str, created: int, model: str, mode: str, phase: str,
              call_id: str, name: str, args: dict, summary: str = "", full: str = "") -> bytes | None:
    """A frame announcing an engine tool call starting or finishing.

    The structured ``hearth_tool`` object is what a UI renders as a tool card
    (the chat window matches call→result on ``id``); the text line in content/reasoning
    is the fallback for clients that only know the OpenAI fields. Emitting a
    result phase as well as a call is what lets a UI show "running…" resolve to
    a real outcome instead of leaving a spinner that never completes.
    """
    if mode == "off":
        return None
    delta: dict = {"hearth_tool": {"phase": phase, "id": call_id, "name": name,
                                   **({"arguments": args} if phase == "call"
                                      else {"ok": not failed(full), "content": summary, "condensed": condense(full),
                                            "sources": webtools.listed(full)})}}
    if phase == "call":
        delta["content" if mode == "content" else "reasoning"] = f"🔎 {_label(name, args)}…\n"
    return _frame(cid, created, model, delta)


# ── streaming ─────────────────────────────────────────────────────────────────

async def stream_with_tools(
    stream_fn: Callable[[dict], AsyncIterator[bytes]],
    payload: dict,
    our_names: tuple[str, ...],
    dispatch: Callable[[str, dict], Awaitable[str]],
    max_rounds: int,
    progress: str = "reasoning",
    after: Callable[[str], dict | None] | None = None,
    closing: Callable[[], dict | None] | None = None,
) -> AsyncIterator[bytes]:
    # after(answer): a frame about the finished answer, if any (3.9: its quotes checked)
    messages = list(payload.get("messages") or [])
    said = ""
    cid, created = "chatcmpl-" + secrets.token_hex(6), int(time.time())
    model = payload.get("model", "")
    # Token usage is summed across rounds, not taken from the last one: the
    # search round-trips are real tokens the caller paid for, and reporting
    # only the final turn would understate a tool-heavy answer several-fold.
    usage: dict = {}
    want_usage = bool((payload.get("stream_options") or {}).get("include_usage"))

    def from_usage(last: bytes) -> bytes:
        """The finishing frame; with include_usage, usage moves to a frame of
        its own after it, with no choices, as OpenAI sends it."""
        if not want_usage:
            return last
        obj = json.loads(last[6:])
        u = obj.pop("usage", None) or {}
        return (b"data: " + json.dumps(obj, separators=_SEP).encode() + b"\n\n"
                + _frame_usage(obj, u))

    rounds = max(1, max_rounds)
    for _round in range(rounds + 1):
        last = _round == rounds
        acc: dict = {}
        content_seen = ""
        msg_extra: dict = {}
        finish: str | None = None
        body = _round_body(payload, messages, _round, last, our_names)
        # aclosing: we can leave this loop early (an error frame, or a client
        # tool batch), and an abandoned async generator would only release the
        # backend's HTTP stream whenever GC got to it.
        async with aclosing(_iter_sse(stream_fn(body))) as events:
            async for evt in events:
                if evt is None:
                    break
                if evt.get("error"):
                    yield ("data: " + json.dumps(evt, separators=_SEP) + "\n\n").encode()
                    yield _DONE
                    return
                if evt.get("usage"):
                    for k, v in evt["usage"].items():
                        if isinstance(v, int):
                            usage[k] = usage.get(k, 0) + v
                model = evt.get("model") or model
                choice = (evt.get("choices") or [{}])[0]
                delta = choice.get("delta") or {}
                if choice.get("finish_reason"):
                    finish = choice["finish_reason"]
                # Message-level provider state (Gemini puts thought_signature in
                # `extra_content` here when the turn has no tool call to hang it
                # on). Collected separately from the per-call extras.
                for k, v in delta.items():
                    if k in _MSG_PASSTHROUGH_SKIP:
                        continue
                    # Strings ACCUMULATE. An opaque blob (Gemini's
                    # extra_content) arrives whole and simply overwrites, but a
                    # provider that streams a text field hearth doesn't model
                    # (reasoning_content / reasoning / thinking on
                    # DeepSeek-R1-style endpoints) sends one fragment per
                    # chunk — last-writer-wins would replay a mid-sentence
                    # fragment into the next round's history.
                    if isinstance(v, str) and isinstance(msg_extra.get(k), str):
                        msg_extra[k] += v
                    else:
                        msg_extra[k] = v
                if delta.get("tool_calls"):
                    # Hold these back: we don't yet know whether they're ours to
                    # run or the client's to receive.
                    _accumulate(acc, delta["tool_calls"])
                    continue
                if delta.get("content"):
                    content_seen += delta["content"]
                # Rewrite the id/model so a multi-round turn looks like one
                # completion to the client instead of several stitched together.
                if delta:
                    yield _frame(cid, created, model, delta)

        calls = _finalize(acc)
        if last:  # the engine's calls aren't made now; a client's own go back to it
            ours = [c for c in calls if c["function"]["name"] in our_names]
            calls = [c for c in calls if c["function"]["name"] not in our_names]
            if ours or not content_seen:
                yield _frame(cid, created, model, {"content": ("\n\n" if content_seen else "") + _stopped(max_rounds)})
            if finish == "tool_calls" and not calls:
                finish = "stop"
        said += content_seen + "\n\n"  # (rounds apart: a quote can't run across two)
        if not calls:
            if after and progress != "off":
                try:  # in a thread: long sources to search; and a failure costs only this note
                    extra = await asyncio.to_thread(after, _earlier_rounds(payload) + said)
                except Exception as e:  # noqa: BLE001
                    log.warning("after-answer check failed: %s: %s", type(e).__name__, e)
                    extra = None
                if extra:
                    yield ("data: " + json.dumps(extra, separators=_SEP) + "\n\n").encode()
            if closing and (last := closing()):  # (whatever the progress setting: the turn's files, 4.17)
                yield ("data: " + json.dumps(last, separators=_SEP) + "\n\n").encode()
            yield from_usage(_frame(cid, created, model, {}, finish or "stop", usage))
            yield _DONE
            return

        if not all(c["function"]["name"] in our_names for c in calls):
            # Client-owned tools (possibly mixed with ours): hand the whole
            # batch over unexecuted and let the client drive the next turn.
            yield _frame(cid, created, model,
                         {"tool_calls": [{"index": i, **c} for i, c in enumerate(calls)]})
            if closing and (last := closing()):  # (files a run of ours wrote before the hand-over: 4.17)
                yield ("data: " + json.dumps(last, separators=_SEP) + "\n\n").encode()
            yield from_usage(_frame(cid, created, model, {}, "tool_calls", usage))
            yield _DONE
            return

        messages.append({"role": "assistant", "content": content_seen or None,
                         "tool_calls": calls, **msg_extra})
        checked = []
        for c in calls:
            name = c["function"]["name"]
            args, bad = checked_args(name, c["function"]["arguments"], payload.get("tools"))
            checked.append((c, name, args, bad))
            frame = _progress(cid, created, model, progress, "call", c["id"], name, args)
            if frame:
                yield frame
        # several searches and pages in one round: fetched side by side (3.8), then
        # formatted below in the order they were asked (so their numbers are too)
        await _side_by_side(dispatch, [(name, args) for _, name, args, bad in checked if not bad])
        for c, name, args, bad in checked:
            result = bad or await dispatch(name, args)
            frame = _progress(cid, created, model, progress, "result", c["id"], name, args,
                              _summarize(name, result), result)
            if frame:
                yield frame
            messages.append({"role": "tool", "tool_call_id": c["id"],
                             "name": name, "content": result})
        if getattr(dispatch, "settle", None):
            dispatch.settle()  # (what a round fetched and didn't use: let go)



# ── non-streaming ─────────────────────────────────────────────────────────────

async def chat_with_tools(
    chat_fn: Callable[[dict], Awaitable[dict]],
    payload: dict,
    our_names: tuple[str, ...],
    dispatch: Callable[[str, dict], Awaitable[str]],
    max_rounds: int,
) -> dict:
    messages = list(payload.get("messages") or [])
    resp: dict = {}
    rounds = max(1, max_rounds)
    for _round in range(rounds + 1):
        last = _round == rounds
        resp = await chat_fn(_round_body(payload, messages, _round, last, our_names))
        msg = ((resp.get("choices") or [{}])[0].get("message")) or {}
        calls = msg.get("tool_calls") or []
        if last:  # the engine's calls aren't made now; a client's own go back to it
            if not resp.get("choices"):
                return resp
            ch = resp["choices"][0]
            ours = [c for c in calls if (c.get("function") or {}).get("name") in our_names]
            theirs = [c for c in calls if c not in ours]
            msg = {k: v for k, v in msg.items() if k != "tool_calls"}
            if theirs:
                msg["tool_calls"] = theirs
            if ours or not msg.get("content"):
                msg["content"] = ((msg.get("content") or "") + ("\n\n" if msg.get("content") else "")
                                  + _stopped(max_rounds))
            ch["message"] = msg
            if ch.get("finish_reason") == "tool_calls" and not theirs:
                ch["finish_reason"] = "stop"
            return resp
        if not calls or not all(
                ((c.get("function") or {}).get("name") in our_names) for c in calls):
            return resp
        messages.append({"role": "assistant", "content": msg.get("content") or None,
                         "tool_calls": calls,
                         # Provider state on the message itself — see _accumulate.
                         **{k: v for k, v in msg.items()
                            if k not in _MSG_PASSTHROUGH_SKIP
                            and k not in _RESPONSE_ONLY_KEYS
                            and v is not None}})
        checked = []
        for c in calls:
            fn = c.get("function") or {}
            name = fn.get("name", "")
            checked.append((c, name, *checked_args(name, fn.get("arguments") or "{}", payload.get("tools"))))
        await _side_by_side(dispatch, [(name, args) for _, name, args, bad in checked if not bad])
        for c, name, args, bad in checked:
            result = bad or await dispatch(name, args)
            messages.append({"role": "tool", "tool_call_id": c.get("id", ""),
                             "name": name, "content": result})
        if getattr(dispatch, "settle", None):
            dispatch.settle()

    return resp  # not reached: the last round returns

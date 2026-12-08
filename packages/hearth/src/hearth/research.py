"""Research mode (3.10): a question is split into sub-questions, read-only
helpers answer them one after another (one GPU: serial) with web search and
pages, each finding backed by a quote; quotes not found in their source are
dropped (3.9); then a writer, given the findings and 1,500-character excerpts
around them, answers with citations. Within a time budget: "heavy" asks more
sub-questions and takes longer.

It is a mode of /v1/chat/completions ({"research": true} or "heavy", with
"stream": true and web search): the helpers' tool calls show as the usual
hearth_tool cards, their notes as reasoning, the writer's answer as content.
"""

from __future__ import annotations

import contextlib
import json
import re
import secrets
import time
from typing import AsyncIterator, Awaitable, Callable

from . import citecheck, toolloop, webtools

BUDGET = {"normal": 8 * 60, "heavy": 25 * 60}         # seconds, all of it
QUESTIONS = {"normal": (3, 4), "heavy": (5, 7)}        # sub-questions: at least, at most
HELPER_ROUNDS = {"normal": 4, "heavy": 6}
WRITER_SHARE = 0.25                                    # of the budget, kept for the writer
EXCERPT = 1500

_PLAN = ("You plan web research. Split the user's question into {lo} to {hi} sub-questions that together "
         "answer it, each one a search could settle, not overlapping. Reply with a JSON list of strings only.")
_HELPER = ("You are a research helper. Answer only this sub-question, from the web: search, then read the "
           "best pages (web_fetch; find= to jump to a section of a long page). Then reply with findings, a "
           "line each: a fact, then a short quotation copied word for word from the page in double quotes, "
           "then its [n]. Like: Freight starts in 2027: \"services begin in spring 2027\" [3]. Only what "
           "the pages say; say plainly what you couldn't find.")
_WRITER = ("Write the answer to the user's question from the research below: the findings (checked: each "
           "quotation is in its source) and excerpts of the sources. Cite with the sources' numbers, [n] "
           "right after each claim; quote word for word, in double quotes, where exact words matter. Don't "
           "use what isn't here; say what the research didn't settle. Answer in the user's language.")


def _frame(cid: str, created: int, model: str, delta: dict, finish: str | None = None) -> bytes:
    return toolloop._frame(cid, created, model, delta, finish)


def _sse_objects(chunk: bytes):
    for line in chunk.decode("utf-8", "replace").split("\n"):
        if line.startswith("data: ") and line.strip() != "data: [DONE]":
            try:
                yield json.loads(line[6:])
            except ValueError:
                continue


def plan(text: str, lo: int, hi: int) -> list[str]:
    """The sub-questions in a planner's reply (a JSON list, or failing that its lines)."""
    m = re.search(r"\[.*\]", text or "", re.S)
    got: list = []
    if m:
        try:
            got = json.loads(m.group(0))
        except ValueError:
            got = []
    if not isinstance(got, list) or not got:
        got = [re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", ln) for ln in (text or "").splitlines()]
    out = [q.strip() for q in got if isinstance(q, str) and len(q.strip()) > 8]
    return list(dict.fromkeys(out))[:hi]


def keep_checked(findings: str, texts: dict[int, str], read: set[int] | None = None) -> tuple[str, int, int]:
    """A helper's findings less the lines whose quotation isn't in the source it
    cites: (what is kept, lines kept, lines dropped). A line without a
    quotation is kept (the writer is told the checked ones are the quoted ones)."""
    kept, dropped = [], 0
    for line in (findings or "").splitlines():
        got = citecheck.check(line, texts, read)
        if got and got["unverified"]:
            dropped += 1
            continue
        if line.strip():
            kept.append(line.rstrip())
    return "\n".join(kept), len(kept), dropped


def excerpts(findings: str, texts: dict[int, str], limit: int) -> str:
    """For each source the findings quote: EXCERPT characters around the quote,
    numbered as the source is, as much as `limit` holds."""
    out, used = [], 0
    for quote, cited in citecheck.quotes(findings):
        for n in cited:
            text = texts.get(n, "")
            words = re.findall(r"\w+", citecheck.norm(quote.split("…")[0].split("...")[0]))[:8]
            m = re.search(r"\W+".join(map(re.escape, words)), text, re.I) if words else None
            if not m:
                continue
            start = max(0, m.start() - EXCERPT // 3)  # (in the page itself, spacing and marks aside)
            piece = text[start:start + EXCERPT].strip()
            if used + len(piece) > limit:
                return "\n\n".join(out)
            out.append(f"[{n}] …{piece}…")
            used += len(piece)
    return "\n\n".join(dict.fromkeys(out))


async def run(question_messages: list[dict], payload: dict, *, mode: str,
              stream_fn: Callable[[dict], AsyncIterator[bytes]],
              dispatch: Callable[[], Callable[[str, dict], Awaitable[str]]],
              sources: webtools.Sources, tool_specs: list[dict], progress: str,
              excerpt_chars: int) -> AsyncIterator[bytes]:
    """The research, as one streamed completion. `dispatch()` makes a helper's
    tools (each helper its own budget of tool results)."""
    mode = mode if mode in BUDGET else "normal"
    start, budget = time.monotonic(), BUDGET[mode]
    cid, created, model = "chatcmpl-" + secrets.token_hex(6), int(time.time()), payload.get("model", "")
    lo, hi = QUESTIONS[mode]
    question = next((m.get("content") for m in reversed(question_messages) if m.get("role") == "user"), "")
    question = question if isinstance(question, str) else " ".join(
        p.get("text", "") for p in question or [] if isinstance(p, dict))
    base = {k: v for k, v in payload.items() if k not in ("messages", "tools", "tool_choice", "stream_options")}

    def note(text: str) -> bytes:
        return _frame(cid, created, model, {"reasoning": text})

    def failed(o: dict) -> bytes:
        return ("data: " + json.dumps({"error": o.get("error")}) + "\n\n").encode()

    deadline = start + budget

    # 1. plan
    yield note(f"Research ({mode}): planning…\n")
    planned = ""
    async with contextlib.aclosing(stream_fn({**base, "stream": True, "messages": [
            {"role": "system", "content": _PLAN.format(lo=lo, hi=hi)},
            {"role": "user", "content": question}]})) as s:
        async for chunk in s:
            for o in _sse_objects(chunk):
                if o.get("error"):  # the model failed: said, and the run ends
                    yield failed(o)
                    yield toolloop._DONE
                    return
                d = ((o.get("choices") or [{}])[0].get("delta") or {})
                planned += d.get("content") or ""
    subs = plan(planned, lo, hi) or [question]
    yield note("Sub-questions:\n" + "\n".join(f"{i + 1}. {q}" for i, q in enumerate(subs)) + "\n")

    # 2. helpers, one after another, while the budget allows
    findings: list[tuple[str, str]] = []
    dropped_all = 0
    for i, sub in enumerate(subs):
        if time.monotonic() - start > budget * (1 - WRITER_SHARE):
            yield note(f"Time's up for research: {len(subs) - i} sub-question(s) not looked into.\n")
            break
        yield note(f"\n— {i + 1}/{len(subs)}: {sub}\n")
        said, out_of_time = "", False
        helper = {**base, "stream": True, "tools": tool_specs,
                  "messages": [{"role": "system", "content": _HELPER + "\n\n" + webtools.system_preamble(
                      type("C", (), {"allow_localhost": False})(), True)},
                               {"role": "user", "content": f"Main question: {question}\nYour sub-question: {sub}"}]}
        # (progress as reasoning: its "🔎 …" lines never land in its findings)
        async with contextlib.aclosing(toolloop.stream_with_tools(
                stream_fn, helper, webtools.TOOL_NAMES, dispatch(), HELPER_ROUNDS[mode], "reasoning")) as s:
            async for chunk in s:
                for o in _sse_objects(chunk):
                    if o.get("error"):
                        yield failed(o)
                        yield toolloop._DONE
                        return
                    d = ((o.get("choices") or [{}])[0].get("delta") or {})
                    if d.get("hearth_tool"):  # its searches and pages, shown as usual
                        yield _frame(cid, created, model, {"hearth_tool": d["hearth_tool"]})
                    if d.get("content"):
                        said += d["content"]
                if time.monotonic() > deadline - budget * WRITER_SHARE:  # its time is up: what it has
                    out_of_time = True
                    break
        if out_of_time:
            yield note("(out of time for this angle: its findings so far)\n")
        kept, n_kept, dropped = keep_checked(said, sources.texts, sources.read)
        dropped_all += dropped
        findings.append((sub, kept))
        yield note(kept + (f"\n({dropped} finding(s) dropped: the quotation wasn't in the page cited)\n"
                           if dropped else "\n"))

    # 3. the writer
    body = "\n\n".join(f"## {sub}\n{kept or '(nothing found)'}" for sub, kept in findings)
    ex = excerpts(body, sources.texts, excerpt_chars)
    writer = {**base, "stream": True, "messages": [
        *[m for m in question_messages if m.get("role") != "system"][:-1],
        {"role": "system", "content": _WRITER},
        {"role": "user", "content": f"Question: {question}\n\n# Findings\n{body}\n\n# Excerpts\n{ex or '(none)'}"}]}
    answer, late = "", deadline + budget * 0.25  # the writer may run a little over, not on and on
    async with contextlib.aclosing(stream_fn(writer)) as s:
        async for chunk in s:
            for o in _sse_objects(chunk):
                if o.get("error"):
                    yield failed(o)
                    yield toolloop._DONE
                    return
                d = ((o.get("choices") or [{}])[0].get("delta") or {})
                if d.get("content"):
                    answer += d["content"]
                    yield _frame(cid, created, model, {"content": d["content"]})
                elif d.get("reasoning"):
                    yield _frame(cid, created, model, {"reasoning": d["reasoning"]})
            if time.monotonic() > late:
                yield _frame(cid, created, model, {"content": "\n\n(stopped: research ran out of time)"})
                break
    if progress != "off":
        checked = citecheck.check(answer, sources.texts, sources.read)
        info = {"mode": mode, "sub_questions": len(subs), "looked_into": len(findings),
                "dropped_findings": dropped_all, "seconds": round(time.monotonic() - start)}
        yield ("data: " + json.dumps({"hearth_citations": checked, "hearth_research": info}
                                     if checked else {"hearth_research": info}) + "\n\n").encode()
    yield _frame(cid, created, model, {}, "stop")
    yield toolloop._DONE

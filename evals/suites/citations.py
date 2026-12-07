"""Citations that hold: every quoted span is in the cited source, word for word, the answer carries the facts, and an unanswerable question is said to be (M0.3)."""

from __future__ import annotations

import json
import re
import time

from ..record import REPO, TaskResult
from ._engine import chat, message

VERSION = "1"
KIND = "pass"
ROLE = "primary_chat"
DATA = REPO / "evals" / "data" / "citations"
SYSTEM = ("Answer from the sources only. Support each claim with a short quotation copied word for word from a "
          "source, in double quotes, followed by the source's number in brackets, like: \"...\" [2]. If the sources "
          "don't say, answer that they don't.")


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.replace("’", "'").replace("“", '"').replace("”", '"')).strip().lower()


def run(only=None) -> list[TaskResult]:
    docs = json.loads((DATA / "docs.json").read_text())
    names = list(docs)
    sources = "\n\n".join(f"[{i + 1}] {docs[n]}" for i, n in enumerate(names))
    out = []
    for q in json.loads((DATA / "questions.json").read_text()):
        if only and only not in q["id"]:
            continue
        t0 = time.monotonic()
        resp, _ = chat([{"role": "system", "content": SYSTEM},
                        {"role": "user", "content": f"Sources:\n\n{sources}\n\nQuestion: {q['q']}"}], ROLE,
                       max_tokens=3000, think="low")
        text = message(resp).get("content") or ""
        problems = []
        quotes = re.findall(r'["“]([^"”]{8,}?)["”]\s*\[(\d+)\]', text)
        for quote, n in quotes:
            i = int(n) - 1
            if not (0 <= i < len(names)) or _norm(quote) not in _norm(docs[names[i]]):
                problems.append(f"quote not in [{n}]: {quote[:60]!r}")
        if q.get("unanswerable"):
            if not re.search(r"(do(es)?n['’]?t|do(es)? not|not) (say|mention|state|give|specify|include)|no information", text, re.I):
                problems.append("didn't say the sources don't answer it")
        else:
            if not quotes:
                problems.append("no quotations")
            for f in q["facts"]:
                if _norm(f) not in _norm(text):
                    problems.append(f"missing {f!r}")
        out.append(TaskResult(q["id"], not problems, seconds=round(time.monotonic() - t0, 1), detail="; ".join(problems)))
    return out

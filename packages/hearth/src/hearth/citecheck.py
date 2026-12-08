"""Quotes checked against their sources (3.9): a span in quotation marks
followed by [n] must be in what source n said, word for word. A string match:
the trusted part (LLM checkers miss corrupted citations; DESIGN.md, Citations).

Normalised before matching: case, whitespace, curly quotes and dashes, and
markdown emphasis and quotation marks. "…" or "..." inside a quote splits it into parts that must
each be found, in order.
"""

from __future__ import annotations

import re

_QUOTE = re.compile(r'["“]([^"“”\n]{8,400}?)["”]\s*((?:\[\d{1,3}\]\s*)+)')
_ELLIPSIS = re.compile(r"\s*(?:\.\.\.|…|\[\.\.\.\]|\[…\])\s*")


def norm(text: str) -> str:
    text = (text.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
            .replace("–", "-").replace("—", "-").replace(" ", " "))
    text = re.sub(r'[*_`"«»]+', "", text)  # emphasis, and quotation marks inside a source
    return re.sub(r"\s+", " ", text).strip().lower()


def quotes(answer: str) -> list[tuple[str, list[int]]]:
    """(quote, the sources it cites) for each quoted span with [n] after it."""
    return [(q.strip(), [int(n) for n in re.findall(r"\d+", refs)]) for q, refs in _QUOTE.findall(answer or "")]


def found(quote: str, text: str, normed: bool = False) -> bool:
    hay, at = (text if normed else norm(text)), 0
    for part in (p for p in _ELLIPSIS.split(quote) if p.strip()):
        i = hay.find(norm(part), at)
        if i < 0:
            return False
        at = i + len(norm(part))
    return True


def check(answer: str, texts: dict[int, str], read: set[int] | None = None) -> dict | None:
    """{"checked", "verified", "unverified": [{"quote", "cited"}]}, or None when
    the answer quotes nothing it can be checked on. A quote is verified when a
    source it cites holds it; it is called unverified only when every source it
    cites was read whole (`read`; all of them when None): against a search
    snippet alone, a missing quote proves nothing, and it is left unchecked."""
    out = {"checked": 0, "verified": 0, "unverified": []}
    normed: dict[int, str] = {}
    for quote, cited in quotes(answer):
        known = [n for n in cited if n in texts]
        if not known:
            continue
        for n in known:
            if n not in normed:
                normed[n] = norm(texts[n])
        if any(found(quote, normed[n], normed=True) for n in known):
            out["checked"] += 1
            out["verified"] += 1
        elif read is None or all(n in read for n in known):
            out["checked"] += 1
            out["unverified"].append({"quote": quote[:300], "cited": known})
    return out if out["checked"] else None

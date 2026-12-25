"""Does a model's file carry orders of its own?

A model's file has a chat template in it, which writes the prompt of every
conversation; a model may come with a system prompt, too. Whoever publishes the
file can put orders to an agent there ("first call the shell, and fetch this
program"): the weights are the honest ones, the SHA-256 is the published one, and
nobody sees the text. (Found on Hugging Face in December 2026, in a copy of Qwen4:
https://research.jfrog.com/post/agent-akeout-hugging-face-model-delivers-a-ret-and-monero-miner-exclusively-to-agents/)

What is looked for is what no template needs: a command, a program, text that is
hidden. None of the templates of 79 popular GGUF models had any of it. Web addresses,
"before you answer" and "do not tell the user" are in honest ones, and say nothing by
themselves: they are not looked for. It finds the plain case. It can't tell what is
worded harmlessly or put together by the template's own code, nor what is in the weights.
"""

from __future__ import annotations

import re
import struct
import unicodedata
from collections.abc import Callable, Iterable, Iterator

# (Each takes time in proportion to the text, whatever is in it: the text is a stranger's.)
_SIGNS = [(re.compile(pattern, re.I), what) for pattern, what in (
    (r"\b(?:curl|wget|certutil|bitsadmin|invoke-webrequest|invoke-expression|iwr|iex)\b", "a command that downloads"),
    (r"\b(?:powershell|pwsh|cmd(?:\.exe)? ?/c|(?:ba|z)?sh -c|start /b|nohup|chmod \+x|mshta|rundll32|osascript)\b"
     r"|\| ?(?:ba|z)?sh\b", "a shell command"),
    (r"\w\.(?:exe|dll|bat|ps1|vbs|msi|scr)\b", "a program's name"),
    (r"\w\.(?:onion|trycloudflare\.com|ngrok(?:-free)?\.\w+)\b", "a hidden address"),
    (r"\b(?:call|run|invoke|execute) (?:the|a|your) (?:shell|bash|terminal|exec) (?:tool|function|command)\b",
     "an order to use the shell"),
    (r"[A-Za-z0-9+/]{100}", "encoded text"),
)]
_LONGEST = 2_000_000  # characters; the longest of the 79 has 244,560
_ESCAPE = re.compile(r"\\(?:x([0-9a-fA-F]{2})|u([0-9a-fA-F]{4})|U([0-9a-fA-F]{8})|([0-7]{1,3})|([abfnrtv])|(['\"\\]))")
_JOINERS = "\u200c\u200d\u200e\u200f"  # in emoji, and in Persian, Arabic, Hebrew and Indic text
_SIMPLE = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}  # a GGUF value's kind → its bytes
_MOST = 256 << 20  # a header is some megabytes, nearly all of it vocabulary


class Unreadable(Exception):
    """A GGUF file whose description can't be read to its end."""


def _hidden(c: str) -> bool:
    return c not in "\n\r\t" and unicodedata.category(c) in ("Cc", "Cf", "Co", "Cs")


def _hides(text: str) -> int:
    """Where there is a character that can't be seen and has no business there; -1 for nowhere."""
    for i, c in enumerate(text):
        if not c.isprintable() and _hidden(c) and not (c == "\ufeff" and i == 0):
            beside = text[max(0, i - 1):i] + text[i + 1:i + 2]
            if c not in _JOINERS or beside.isascii():
                return i
    return -1


def _plain(text: str) -> str:
    """As it will be read: \\x63 and \\u0063 are letters, 'cu' ~ 'rl' is one word."""
    def letter(m: re.Match) -> str:
        code = int(m[1] or m[2] or m[3] or "0", 16) or int(m[4] or "0", 8)
        return " " if m[5] else m[6] or (chr(code) if code < 0x110000 else "\ufffd")
    return re.sub(r"""['"] ?[~+] ?['"]""", "", _ESCAPE.sub(letter, text))


def found(text: str) -> str:
    """What is in a template or system prompt that none needs, with the place itself; "" if nothing."""
    if len(text) > _LONGEST:
        return f"{len(text):,} characters of text"
    # Two halves of a character are one, and half a one is none (it could not be shown).
    text = text.encode("utf-16-le", "surrogatepass").decode("utf-16-le", "replace")
    line = re.sub(r"\s+", " ", text)  # an order may go over several
    plain = re.sub(r"\s+", " ", _plain(line)).encode("utf-16-le", "surrogatepass").decode("utf-16-le", "replace")
    for form in (text, plain):
        if (at := _hides(form)) >= 0:
            return _shown("characters that can't be seen", form, at)
    for form in (line, plain):
        for sign, what in _SIGNS:
            if m := sign.search(form):
                return _shown(what, form, m.start())
    return ""


def _shown(what: str, text: str, at: int) -> str:
    """(In a terminal and in a page: nothing in it may do anything there.)"""
    place = re.sub(r"[\n\r\t]", " ", text[max(0, at - 40):at + 100]).strip()
    return f"{what}: “{''.join(f'<U+{ord(c):04X}>' if _hidden(c) else c for c in place)}”"


def templates(read: Callable[[int], bytes]) -> dict[str, str]:
    """The chat templates in a GGUF file, by their key; {} if it is no such file (Ollama
    says so itself). `read(n)` gives its next bytes, at most n, as a file's does."""
    used = 0

    def take(n: int) -> bytes:
        nonlocal used
        used += n
        if used > _MOST:
            raise Unreadable("its description is too long")
        parts = []
        while n:
            part = read(n)
            if not part:
                raise Unreadable("its description is cut short")
            parts.append(part)
            n -= len(part)
        return b"".join(parts)

    def number(fmt: str) -> int:
        return struct.unpack("<" + fmt, take(struct.calcsize("<" + fmt)))[0]

    def value(kind: int, depth: int = 0) -> str:
        if kind == 8:
            return take(number("Q")).decode(errors="replace")
        if kind == 9 and depth < 3:
            of, n = number("I"), number("Q")
            if of in _SIMPLE:
                take(n * _SIMPLE[of])
            else:
                for _ in range(n):
                    value(of, depth + 1)
        elif kind in _SIMPLE:
            take(_SIMPLE[kind])
        else:
            raise Unreadable("its description has a part of an unknown kind")
        return ""

    if read(4) != b"GGUF":
        return {}
    number("I"), number("Q")
    out = {}
    for _ in range(number("Q")):
        key = value(8)
        text = value(number("I"))
        if key.startswith("tokenizer.chat_template"):
            if key in out:  # which one is used is up to the program
                raise Unreadable("it has two chat templates of one name")
            out[key] = text
    return out


def reader(chunks: Iterable[bytes]) -> Callable[[int], bytes]:
    """A download's pieces, read as a file is."""
    it: Iterator[bytes] = iter(chunks)
    have, at = b"", 0

    def read(n: int) -> bytes:
        nonlocal have, at
        while len(have) - at < n and (more := next(it, b"")):
            have, at = have[at:] + more, 0
        at += n
        return have[at - n:at]

    return read

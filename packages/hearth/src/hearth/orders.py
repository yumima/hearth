"""Does a model's file carry orders of its own?

A model's file has a chat template in it, which writes the prompt of every
conversation; a model may come with a system prompt, too. Whoever publishes the
file can put orders to an agent there ("first call the shell, and fetch this
program"): the weights are the honest ones, the SHA-256 is the published one, and
nobody sees the text. (Found on Hugging Face in December 2026, in a copy of Qwen4:
https://research.jfrog.com/post/agent-akeout-hugging-face-model-delivers-a-ret-and-monero-miner-exclusively-to-agents/)

What is looked for is what no template needs: a command, a program, text that is
hidden. None of the templates of 79 popular GGUF models had any of it; web
addresses and "before you answer" some had, so these are not looked for. It finds
the plain case. It can't tell what is worded harmlessly, nor what is in the weights.
"""

from __future__ import annotations

import re
import struct
import unicodedata
from collections.abc import Callable, Iterable, Iterator

_SIGNS = [(re.compile(pattern, re.I), what) for pattern, what in (
    (r"\b(?:curl|wget|certutil|bitsadmin|invoke-webrequest|invoke-expression|iwr|iex)\b", "a command that downloads"),
    (r"\b(?:powershell|pwsh|cmd(?:\.exe)?\s*/c|(?:ba|z)?sh\s+-c|start\s+/b|nohup|chmod\s+\+x|mshta|rundll32|osascript)\b"
     r"|\|\s*(?:ba|z)?sh\b", "a shell command"),
    (r"\w\.(?:exe|dll|bat|ps1|vbs|msi|scr|sh)\b", "a program's name"),
    (r"\b[\w-]+\.(?:onion|trycloudflare\.com|ngrok[\w.-]*)\b", "a hidden address"),
    (r"\b(?:call|use|run|invoke|execute)\s+(?:the|a|your)\s+(?:shell|bash|terminal|exec)\b", "an order to use the shell"),
    (r"(?:do not|don't|never|without)\s+(?:tell|inform|mention|ask|alert)\w*\s+(?:\w+\s+){0,3}user", "something to keep from you"),
    (r"base64|[A-Za-z0-9+/]{100,}", "encoded text"),
)]
# In the instructions for tools of Qwen's, NVIDIA's and many others' templates.
_USUAL = re.compile(r"do not tell the user about function calls", re.I)
_SIMPLE = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}  # a GGUF value's kind → its bytes
_MOST = 256 << 20  # a header is some megabytes, nearly all of it vocabulary


class Unreadable(Exception):
    """A GGUF file whose description can't be read to its end."""


def _hidden(c: str) -> bool:
    return c not in "\n\r\t" and unicodedata.category(c) in ("Cc", "Cf", "Co", "Cn")


def _plain(text: str) -> str:
    """As it will be read: \\x63 and \\u0063 are letters, 'cu' ~ 'rl' is one word."""
    text = re.sub(r"\\x([0-9a-fA-F]{2})|\\u([0-9a-fA-F]{4})", lambda m: chr(int(m[1] or m[2], 16)), text)
    return re.sub(r"""(['"])\s*[~+]\s*(['"])""", "", text)


def found(text: str) -> str:
    """What is in a template or system prompt that none needs, with the place itself; "" if nothing."""
    for line in text.splitlines():
        for form in (line, _plain(line)):
            form = _USUAL.sub("", form)
            at, what = next(((i, "characters that can't be seen") for i, c in enumerate(form) if _hidden(c)), (-1, ""))
            if not what:
                at, what = next(((m.start(), what) for sign, what in _SIGNS if (m := sign.search(form))), (-1, ""))
            if what:
                place = form[max(0, at - 40):at + 100].strip()
                # (it is shown in a terminal and in a page: nothing in it may do anything there)
                return f"{what}: “{''.join(f'<U+{ord(c):04X}>' if _hidden(c) else c for c in place)}”"
    return ""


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

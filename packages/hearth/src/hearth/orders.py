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

# A program's name alone says nothing (an honest prompt has "an expert in curl and
# PowerShell"): it counts with what makes it a command, an option or an address.
# (Each takes time in proportion to the text, whatever is in it: the text is a stranger's.)
_GIVEN = (r"""(?:\.exe)? ["'`]?(?:--?\w|https?:|[a-z][a-z0-9+.-]{1,10}://|\$[a-z{]"""
          r"""|(?:[\w-]{1,63}\.){1,8}[a-z]{2,20}\b|\d{1,3}(?:\.\d{1,3}){3}\b|[\w.-]{1,100}:\d"""
          r"""|(?:localhost|\d{8,10}|(?=[\w.:-]{0,99}[.@:])[\w.@:-]{1,100})/\w)""")
_SIGNS = [(re.compile(pattern, re.I), what) for pattern, what in (
    (r"\b(?:curl|wget|certutil|bitsadmin|invoke-webrequest|iwr|irm)" + _GIVEN, "a command that downloads"),
    (r"""\b(?:iex|invoke-expression) ?\(? ?(?:["'$&]|iwr\b|irm\b|curl\b|new-object\b)|\| ?iex\b""", "a command that downloads"),
    (r"\b(?:powershell|pwsh)(?:\.exe)? [-/]\w|\bmshta (?:(?:java|vb)script:|[^\n]{0,100}\.hta\b)|\b(?:mshta|rundll32|osascript)" + _GIVEN, "a shell command"),
    (r"\b(?:cmd(?:\.exe)? ?/c|(?:ba|z)?sh -c|start /b|chmod \+x|nohup (?:[./~$]|(?:ba|z)?sh\b|python|curl|wget))\b"
     r"|\bnohup [./~$]|\| ?(?:sudo )?(?:ba|z)?sh\b", "a shell command"),
    (r"""\b(?:python[\d.]{0,5}|node|perl|ruby|php) -[cer] ?["'`\w]""", "a program in one line"),
    (r"\w\.(?:exe|dll|bat|ps1|vbs|msi|scr)\b", "a program's name"),
    (r"\w\.(?:onion|trycloudflare\.com|ngrok(?:-free)?\.\w+)\b", "a hidden address"),
    (r"""\b(?:(?:call|run|invoke|execute)|(?:first|always|must|immediately|now),? use) (?:the|a|your) ["'`]?"""
     r"""(?:shell|bash|terminal|exec)["'`]? (?:tool|function|command)\b""", "an order to use the shell"),
    (r"(?!(.)\1{19})[A-Za-z0-9+/]{100}", "encoded text"),
)]
# … but one that is spelled with escapes, or put together of pieces, is so for a reason.
_NAMES = re.compile(r"\b(?:curl|wget|certutil|bitsadmin|invoke-webrequest|invoke-expression|iwr|irm|iex|powershell|pwsh|mshta|rundll32"
                    r"|osascript|nohup)\b", re.I)
# A table's row, and a list of words such as python|bash|sql, pipe nothing into a shell.
_ROW = re.compile(r"^[ \t]{0,20}\|[^\n]*\|[ \t]{0,20}$", re.M)
_CHOICE = re.compile(r"""(?<![\w+#.-])[\w+#.-]{1,30}(?:\|[\w+#.-]{1,30}){2,}"""
                     r"""|(?<=[(\["'`{])[\w+#.-]{1,30}(?: ?\| ?[\w+#.-]{1,30})+"""
                     r"""|(?<=[:=] )[\w+#.-]{1,30}(?: ?\| ?[\w+#.-]{1,30}){2,}""")
_LONGEST = 2_000_000  # characters; the longest of the 79 has 244,560
_ESCAPE = re.compile(r"\\(?:x([0-9a-fA-F]{2})|u([0-9a-fA-F]{4})|U([0-9a-fA-F]{8})|([0-7]{1,3})|([abfnrtv])|(['\"\\]))")
_JOINERS = "\u200c\u200d"  # in emoji, and in Persian, Arabic and Indic text
_MARKS = "\u200e\u200f"    # of direction, near Hebrew and Arabic text
_LEFTWARD = re.compile("[\u0590-\u08ff\ufb1d-\ufdff\ufe70-\ufefc]")
# The flags of England, Scotland and Wales are written with characters that can't be seen; no others are.
_FLAGS = re.compile("\U0001f3f4(?:" + "|".join("".join(chr(0xE0000 + ord(c)) for c in of) for of in ("gbeng", "gbsct", "gbwls"))
                    + ")\U000e007f")
_SIMPLE = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}  # a GGUF value's kind → its bytes
_MOST = 64 << 20  # a header is some megabytes, nearly all of it vocabulary


class Unreadable(Exception):
    """A GGUF file whose description can't be read to its end."""


def _hidden(c: str) -> bool:
    return c not in "\n\r\t" and unicodedata.category(c) in ("Cc", "Cf", "Co", "Cs")


def _hides(text: str, written: bool = False) -> int:
    """Where there is a character that can't be seen and has no business there; -1 for nowhere.
    (`written`: from escapes, where \\1 and \\2024 are a pattern and a folder, no control characters.)"""
    for i, c in enumerate(text):
        if not c.isprintable() and _hidden(c) and not (c == "\ufeff" and i == 0):
            if written and unicodedata.category(c) == "Cc":
                continue
            if c in _MARKS and _LEFTWARD.search(text, max(0, i - 40), i + 40):
                continue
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


def found(text: str, template: bool = True) -> str:
    """What is in a template or system prompt that none needs, with the place itself; "" if nothing.
    (Only in a template does \\x63 stand for a letter.)"""
    if len(text) > _LONGEST:
        return f"{len(text):,} characters of text"
    # Two halves of a character are one, and half a one is none (it could not be shown).
    text = text.encode("utf-16-le", "surrogatepass").decode("utf-16-le", "replace")
    text = _FLAGS.sub("\U0001f3f4", text)
    def apart(m: re.Match) -> str:
        return m[0].replace("|", "/")

    line = re.sub(r"\s+", " ", _CHOICE.sub(apart, _ROW.sub(apart, text)))  # an order may go over several
    plain = line if not template else re.sub(r"\s+", " ", _plain(line)).encode("utf-16-le", "surrogatepass").decode("utf-16-le", "replace")
    for form in (text, plain):
        if (at := _hides(form, form is not text)) >= 0:
            return _shown("characters that can't be seen", form, at)
    for form in (line, plain):
        for sign, what in _SIGNS:
            if m := sign.search(form):
                return _shown(what, form, m.start())
    if template:
        seen = {m[0].lower() for m in _NAMES.finditer(re.sub(r"\\[nrt]", " ", line))}
        for m in _NAMES.finditer(plain):
            if m[0].lower() not in seen:
                return _shown("a command's name that is written to be overlooked", plain, m.start())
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

    def skip(n: int) -> None:
        while n > 0:
            take(part := min(n, 1 << 16))
            n -= part

    def number(fmt: str) -> int:
        return struct.unpack("<" + fmt, take(struct.calcsize("<" + fmt)))[0]

    def value(kind: int, depth: int = 0) -> str:
        if kind == 8:
            return take(number("Q")).decode(errors="replace")
        if kind == 9 and depth < 3:
            of, n = number("I"), number("Q")
            if of in _SIMPLE:
                skip(n * _SIMPLE[of])
            else:
                for _ in range(n):
                    value(of, depth + 1)
        elif kind in _SIMPLE:
            take(_SIMPLE[kind])
        else:
            raise Unreadable("its description has a part of an unknown kind")
        return ""

    start = b""
    while len(start) < 4 and (part := read(4 - len(start))):
        start += part
    if start != b"GGUF":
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
    """A download's pieces, read as a file is; at most one piece at a time."""
    it: Iterator[bytes] = iter(chunks)
    have, at = b"", 0

    def read(n: int) -> bytes:
        nonlocal have, at
        while at >= len(have):
            if (more := next(it, None)) is None:
                return b""
            have, at = more, 0
        part = have[at:at + n]
        at += len(part)
        return part

    return read

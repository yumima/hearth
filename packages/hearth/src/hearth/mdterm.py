"""Markdown for the terminal (4.18): what `hearth chat` and `hearth code` print.

The answer streams in pieces; a line is shown once it is whole (the text of a
paragraph as it comes, wrapped to the terminal), a code block once it closes
(highlighted), a table once it ends (its columns lined up). Headings, lists,
quotes, rules, **bold**, *italic*, `code` and [links](url) are drawn with the
terminal's own means. NO_COLOR (https://no-color.org) gives the same layout
without colour or weight; output that isn't a terminal gets the markdown as
it came, untouched (a pipe, a file: what the model wrote).
"""

from __future__ import annotations

import os
import re
import shutil
import sys
import unicodedata

_ANSI = re.compile(r"\033(?:\[[0-?]*[ -/]*[@-~]|\][^\007\033]*(?:\007|\033\\)?|.)")
_FENCE = re.compile(r"^(\s*)(`{3,}|~{3,})\s*([\w+#.-]*)[^`]*$")   # (``` closing on its own line is no fence)
_CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")


def clean(text: str) -> str:
    """The model's text without control characters (an escape of its own could
    clear the screen, move the cursor, or set the clipboard): \\n and \\t kept."""
    return _CONTROL.sub("", text.replace("\r\n", "\n"))
_TABLE_SEP = re.compile(r"^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$")


def styled(stream=None) -> bool:
    """Whether to draw markdown at all: a terminal (not a pipe or a file)."""
    s = stream or sys.stdout
    return bool(getattr(s, "isatty", lambda: False)()) and os.environ.get("TERM") != "dumb"


def colour() -> bool:
    return "NO_COLOR" not in os.environ


def width(stream=None) -> int:
    return max(20, min(shutil.get_terminal_size((100, 24)).columns, 120))


def _vis(s: str) -> int:
    """Columns a string takes on screen (escapes none, wide characters two)."""
    s = _ANSI.sub("", s)
    return sum(2 if unicodedata.east_asian_width(c) in "WF" else (0 if unicodedata.combining(c) else 1) for c in s)


class _Style:
    def __init__(self, on: bool):
        c = on
        self.b = "\033[1m" if c else ""
        self.i = "\033[3m" if c else ""
        self.u = "\033[4m" if c else ""
        self.d = "\033[2m" if c else ""
        self.code = "\033[36m" if c else ""
        self.link = "\033[34m" if c else ""
        self.h = "\033[1;35m" if c else ""
        self.r = "\033[0m" if c else ""


def inline(text: str, st: _Style) -> str:
    """**bold**, *italic*/_italic_, `code`, [text](url), ~~strike~~ as the terminal shows them."""
    held: list[str] = []

    def hold(s: str) -> str:  # (code and links set aside: marks around them apply, none inside them)
        held.append(s)
        return f"\x00{len(held) - 1}\x00"
    p = text.replace("\x00", "")
    p = re.sub(r"(?<!`)(`+)(?!`)(.+?)(?<!`)\1(?!`)", lambda m: hold(f"{st.code}{m.group(2).strip()}{st.r}"), p)
    p = re.sub(r"\[([^\]\n]+)\]\((https?://[^)\s]+)\)", lambda m: hold(
        f"{st.u}{m.group(1)}{st.r} {st.link}({m.group(2)}){st.r}" if m.group(1) != m.group(2) else f"{st.link}{m.group(2)}{st.r}"), p)
    p = re.sub(r"https?://[^\s<>()]+", lambda m: hold(f"{st.link}{m.group(0)}{st.r}"), p)
    p = re.sub(r"\*\*(?=\S)(.+?)(?<=\S)\*\*|(?<![^\s(\[])__(?=\S)(.+?)(?<=\S)__(?![\w.])", lambda m: f"{st.b}{m.group(1) or m.group(2)}{st.r}", p)
    p = re.sub(r"(?<![\w*])\*(?=[^\s*])(.+?)(?<=[^\s*])\*(?![\w*])|(?<![^\s(\[])_(?=[^\s_])(.+?)(?<=[^\s_])_(?![\w_.])",
               lambda m: f"{st.i}{m.group(1) or m.group(2)}{st.r}", p)
    p = re.sub(r"~~(?=\S)(.+?)(?<=\S)~~", lambda m: f"{st.d}{m.group(1)}{st.r}", p)
    for _ in range(2):  # (a link held inside a code span's place, or the other way: two rounds)
        p = re.sub(r"\x00(\d+)\x00", lambda m: held[int(m.group(1))], p)
    return p


def wrap(text: str, cols: int, first: str = "", rest: str = "") -> list[str]:
    """Words to lines of at most `cols` columns (escapes not counted)."""
    words = text.split(" ")
    lines, cur, room = [], first, cols - _vis(first)
    used = 0
    for w in words:
        if not w:
            continue
        n = _vis(w)
        if used and used + 1 + n > room:
            lines.append(cur)
            cur, room, used = rest, cols - _vis(rest), 0
        if used:
            cur += " "
            used += 1
        cur += w
        used += n
    lines.append(cur)
    return lines


def highlight(code: str, lang: str, on: bool) -> str:
    if not on or not lang:
        return code
    try:
        from pygments import highlight as _hl
        from pygments.formatters import Terminal256Formatter
        from pygments.lexers import get_lexer_by_name
        return _hl(code, get_lexer_by_name(lang), Terminal256Formatter(style="monokai")).rstrip("\n")
    except Exception:  # noqa: BLE001 (an unknown language: shown as it is)
        return code


def table(rows: list[str], st: _Style, cols: int) -> list[str]:
    cells = []
    for r in rows:
        if _TABLE_SEP.match(r):
            continue
        cells.append([c.strip() for c in r.strip().strip("|").split("|")])
    if not cells:
        return []
    n = max(len(r) for r in cells)
    cells = [r + [""] * (n - len(r)) for r in cells]
    shown = [[inline(c, st) for c in r] for r in cells]
    w = [max(_vis(r[k]) for r in shown) for k in range(n)]
    if sum(w) + 3 * n + 1 > cols:  # (too wide to line up: one cell to a line)
        out = []
        head = shown[0]
        for r in shown[1:]:
            out += [f"{st.d}{head[k]}:{st.r} {r[k]}" for k in range(n)] + [""]
        return out
    line = lambda r: "│ " + " │ ".join(c + " " * (w[k] - _vis(c)) for k, c in enumerate(r)) + " │"  # noqa: E731
    out = ["┌" + "┬".join("─" * (x + 2) for x in w) + "┐", line([f"{st.b}{c}{st.r}" for c in shown[0]]),
           "├" + "┼".join("─" * (x + 2) for x in w) + "┤"]
    out += [line(r) for r in shown[1:]]
    out.append("└" + "┴".join("─" * (x + 2) for x in w) + "┘")
    return out


class Stream:
    """Feed pieces of markdown; get text for the terminal. Plain passthrough
    when `styled` is False."""

    def __init__(self, write=None, styled_: bool | None = None, colour_: bool | None = None, cols: int | None = None):
        self.write = write or (lambda s: (sys.stdout.write(s), sys.stdout.flush()))
        self.styled = styled() if styled_ is None else styled_
        self.st = _Style(colour() if colour_ is None else colour_)
        self.cols = cols or width()
        self.buf = ""
        self.fence: tuple[str, str, list[str]] | None = None  # (marker, language, lines)
        self.rows: list[str] = []

    def feed(self, piece: str) -> None:
        if not self.styled:
            self.write(piece)
            return
        self.buf += clean(piece)
        while "\n" in self.buf:
            line, self.buf = self.buf.split("\n", 1)
            self._line(line)

    def end(self) -> None:
        if not self.styled:
            return
        if self.buf:
            self._line(self.buf)
            self.buf = ""
        self._flush_table()
        if self.fence:  # (never closed: shown as it is)
            self._emit_code()

    # ── one whole line ──
    def _line(self, line: str) -> None:
        st = self.st
        if self.fence:
            m = _FENCE.match(line)
            if m and m.group(2)[0] == self.fence[0][0] and len(m.group(2)) >= len(self.fence[0]) and not m.group(3):
                self._emit_code()
            else:
                self.fence[2].append(line)
            return
        if line.strip().startswith("|") and line.count("|") >= 2:
            self.rows.append(line)
            return
        self._flush_table()
        if m := _FENCE.match(line):
            self.fence = (m.group(2), m.group(3).lower(), [])
            return
        if not line.strip():
            self.write("\n")
            return
        if m := re.match(r"^(#{1,6})\s+(.*)$", line):
            text = inline(m.group(2).strip().rstrip("#").strip(), st)
            lvl = len(m.group(1))
            self.write("\n".join(wrap(f"{st.h}{text}{st.r}" if lvl <= 2 else f"{st.b}{text}{st.r}", self.cols)) + "\n")
            if lvl == 1:
                self.write(f"{st.d}{'─' * min(self.cols, max(4, _vis(text)))}{st.r}\n")
            return
        if re.match(r"^\s*([-*_])(\s*\1){2,}\s*$", line):
            self.write(f"{st.d}{'─' * min(self.cols, 40)}{st.r}\n")
            return
        if m := re.match(r"^(\s*)>\s?(.*)$", line):
            bar = f"{st.d}│{st.r} "
            self.write("\n".join(wrap(inline(m.group(2), st), self.cols, bar, bar)) + "\n")
            return
        if m := re.match(r"^(\s*)([-*+]|\d+[.)])\s+(\[[ xX]\]\s+)?(.*)$", line):
            ind = " " * min(len(m.group(1)), 12)
            mark = m.group(2)
            mark = "•" if mark in "-*+" else mark
            if m.group(3):
                mark = "☑" if m.group(3)[1] in "xX" else "☐"
            first = f"{ind}{st.d}{mark}{st.r} "
            self.write("\n".join(wrap(inline(m.group(4), st), self.cols, first, ind + " " * (_vis(mark) + 1))) + "\n")
            return
        lead = line[:len(line) - len(line.lstrip())].expandtabs(4)
        if len(lead) >= 4 or re.search(r"\S {2,}\S", line):  # (indented code, a diagram, columns: as written)
            self.write(inline(line.expandtabs(4), st) + "\n")
            return
        self.write("\n".join(wrap(inline(line.strip(), st), self.cols, lead, lead)) + "\n")

    def _emit_code(self) -> None:
        marker, lang, lines = self.fence
        self.fence = None
        st = self.st
        code = highlight("\n".join(lines), lang, bool(st.r))
        label = f"{st.d}┌─ {lang}{st.r}\n" if lang else f"{st.d}┌─{st.r}\n"
        self.write(label + "".join(f"{st.d}│{st.r} {ln}\n" for ln in code.split("\n")) + f"{st.d}└─{st.r}\n")

    def _flush_table(self) -> None:
        if not self.rows:
            return
        rows, self.rows = self.rows, []
        if not any(_TABLE_SEP.match(r) for r in rows[1:2]):  # (not a table: lines with bars in them)
            for r in rows:
                self.write("\n".join(wrap(inline(r.strip(), self.st), self.cols)) + "\n")
            return
        self.write("\n".join(table(rows, self.st, self.cols)) + "\n")


def render(text: str, **kw) -> str:
    """The whole of a markdown text, as the terminal would show it."""
    out: list[str] = []
    s = Stream(write=out.append, **kw)
    s.feed(text)
    s.end()
    return "".join(out)

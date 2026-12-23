"""The terminal's own line editor, and its pickers (4.23).

Readline draws one line and knows nothing of what is typed until Enter; what the
terminal is to do as Claude Code does needs more:

- a menu under the line while a /command or an @path is typed (Up/Down move,
  Tab completes, Enter takes it), with what each command does beside its name
- Shift+Tab for the caller (the coding agent's modes), a line under the prompt
  that says where things stand
- several lines in one turn: a paste keeps its lines (a long one is shown as
  "[Pasted text #1 +40 lines]"), backslash+Enter, Alt+Enter or Ctrl-J add one
- Ctrl-R searches what was typed before, in a menu; Up/Down walk through it
- Ctrl-C empties the line, and on an empty one asks to be pressed again to leave
- pick(): a list to choose from with the arrow keys (/model, /resume, an approval)

A POSIX terminal only (termios); term.ask() keeps readline for everything else.
"""

from __future__ import annotations

import codecs
import contextlib
import os
import re
import select
import shutil
import signal
import sys
import unicodedata
from typing import Callable

_ANSI = re.compile(r"\033\[[0-9;?]*[A-Za-z]")
BOLD, DIM, RST, SEL = "\033[1m", "\033[2m", "\033[0m", "\033[36m"
MENU_ROWS = 8
PASTE_LINES, PASTE_CHARS = 5, 800     # a paste longer than this is shown as a placeholder
_CSI = {"A": "up", "B": "down", "C": "right", "D": "left", "H": "home", "F": "end", "Z": "shift-tab",
        "3~": "delete", "1~": "home", "7~": "home", "4~": "end", "8~": "end", "5~": "pgup", "6~": "pgdn",
        "1;5C": "word-right", "1;3C": "word-right", "1;5D": "word-left", "1;3D": "word-left",
        "13;2u": "newline", "27;2;13~": "newline", "13;5u": "newline", "27;5;13~": "newline",
        "3;5~": "kill-word-fwd", "3;3~": "kill-word-fwd"}
_CTRL = {0x0d: "enter", 0x0a: "newline", 0x09: "tab", 0x7f: "backspace", 0x08: "backspace", 0x01: "home",
         0x05: "end", 0x02: "left", 0x06: "right", 0x03: "ctrl-c", 0x04: "ctrl-d", 0x0b: "kill-end",
         0x15: "kill-start", 0x17: "kill-word-back", 0x19: "yank", 0x0c: "ctrl-l", 0x12: "ctrl-r",
         0x10: "up", 0x0e: "down", 0x1a: "ctrl-z"}
_ALT = {0x0d: "newline", 0x0a: "newline", 0x7f: "kill-word-back", 0x08: "kill-word-back",
        ord("b"): "word-left", ord("f"): "word-right", ord("d"): "kill-word-fwd"}


def usable() -> bool:
    """Whether the editor can run here: a POSIX terminal on both ends, not a dumb one."""
    if os.name != "posix" or os.environ.get("HEARTH_PLAIN_INPUT") or os.environ.get("TERM") in ("dumb", ""):
        return False
    try:
        return sys.stdin.isatty() and sys.stdout.isatty()
    except (AttributeError, ValueError):
        return False


def width(text: str) -> int:
    """Columns `text` takes (colours taken out; wide characters two)."""
    return sum(_w(ch) for ch in _ANSI.sub("", text))


def _w(ch: str) -> int:
    if unicodedata.combining(ch) or ch in "\u200b\u200d\ufe0f":
        return 0
    return 2 if unicodedata.east_asian_width(ch) in "WF" else 1


def clip(text: str, cols: int) -> str:
    """`text` (no colours in it) cut to `cols` columns, with … where it was cut."""
    if width(text) <= cols:
        return text
    out, used = [], 0
    for ch in text:
        if used + _w(ch) > max(0, cols - 1):
            break
        out.append(ch)
        used += _w(ch)
    return "".join(out) + "…"


@contextlib.contextmanager
def raw(fd: int):
    """Keys one at a time, unechoed, Ctrl-C as a key; the terminal put back after."""
    import termios
    old = termios.tcgetattr(fd)
    new = termios.tcgetattr(fd)
    new[0] &= ~(termios.IXON | termios.ICRNL | termios.INLCR)
    new[3] &= ~(termios.ICANON | termios.ECHO | termios.ISIG | termios.IEXTEN)
    new[6][termios.VMIN], new[6][termios.VTIME] = 1, 0
    termios.tcsetattr(fd, termios.TCSADRAIN, new)
    try:
        yield
    finally:
        with contextlib.suppress(termios.error, OSError):
            termios.tcsetattr(fd, termios.TCSADRAIN, old)


class Keys:
    """What is typed, as ("text", s), ("paste", s) or ("key", name)."""

    def __init__(self, fd: int) -> None:
        self.fd = fd
        self.buf = b""
        self.dec = codecs.getincrementaldecoder("utf-8")("replace")

    def _more(self, timeout: float | None) -> bool:
        if timeout is not None and not select.select([self.fd], [], [], timeout)[0]:
            return False
        got = os.read(self.fd, 4096)
        if not got:
            raise EOFError
        self.buf += got
        return True

    def next(self) -> tuple[str, str]:
        while True:
            if not self.buf:
                self._more(None)
            b = self.buf[0]
            if b == 0x1b:
                got = self._escape()
            elif b < 0x20 or b == 0x7f:
                self.buf = self.buf[1:]
                got = ("key", _CTRL.get(b, ""))
            else:
                n = next((i for i, c in enumerate(self.buf) if c < 0x20 or c == 0x7f), len(self.buf))
                text, self.buf = self.dec.decode(self.buf[:n]), self.buf[n:]
                got = ("text", text)
            if got[1]:
                return got

    def _escape(self) -> tuple[str, str]:
        if len(self.buf) == 1 and not self._more(0.03):
            self.buf = b""
            return "key", "esc"
        nxt = self.buf[1]
        if nxt == ord("["):
            end = self._final(2)
            if end is None:
                self.buf = self.buf[1:]
                return "key", "esc"
            seq, self.buf = self.buf[2:end + 1].decode("ascii", "replace"), self.buf[end + 1:]
            if seq == "200~":
                return "paste", self._paste()
            return "key", _CSI.get(seq, "")
        if nxt == ord("O"):
            if len(self.buf) < 3 and not self._more(0.03):
                self.buf = self.buf[2:]
                return "key", ""
            seq, self.buf = chr(self.buf[2]), self.buf[3:]
            return "key", _CSI.get(seq, "")
        if nxt == 0x1b:  # (Esc, twice: each its own)
            self.buf = self.buf[1:]
            return "key", "esc"
        self.buf = self.buf[2:]
        return "key", _ALT.get(nxt, "")

    def _final(self, start: int) -> int | None:
        while True:
            for i in range(start, len(self.buf)):
                if 0x40 <= self.buf[i] <= 0x7e:
                    return i
            if len(self.buf) > 32 or not self._more(0.03):
                return None

    def _paste(self) -> str:
        end = b"\033[201~"
        while end not in self.buf:
            self._more(None)
        data, _, self.buf = self.buf.partition(end)
        return data.decode("utf-8", "replace").replace("\r\n", "\n").replace("\r", "\n")


# An item of a menu: what is put in the line, what is shown, what is said of it,
# and whether more is to be typed after it (a command that takes an argument).
Item = tuple[str, str, str, bool]


class Editor:
    """One turn's line(s), read from the terminal.

    menu(text, cursor) → (start, items) | None: what could stand for text[start:cursor].
    keys: name → a function called when that key is pressed (shift-tab).
    footer() → a line shown, dimmed, under the prompt."""

    def __init__(self, history: list[str] | None = None, menu: Callable | None = None,
                 complete: Callable | None = None, keys: dict[str, Callable] | None = None,
                 footer: Callable[[], str] | None = None, inp=None, out=None) -> None:
        self.history = history if history is not None else []
        self.menu_fn, self.complete_fn = menu, complete
        self.key_fns, self.footer_fn = keys or {}, footer
        self.inp, self.out = inp or sys.stdin, out or sys.stdout
        self.pastes: dict[str, str] = {}
        self._npaste = 0

    # ── what is shown ────────────────────────────────────────────────────────
    def _layout(self, cols: int) -> tuple[list[str], tuple[int, int]]:
        pw = width(self.prompt)
        rows: list[str] = []
        cur = (0, pw)
        pos = 0
        for li, line in enumerate(self.buf.split("\n")):
            row, col = (self.prompt if li == 0 else " " * pw), pw
            for k, ch in enumerate(line):
                w = _w(ch)
                if col + w > cols - 1 and col > pw:
                    rows.append(row)
                    row, col = " " * pw, pw
                if pos + k == self.cur:
                    cur = (len(rows), col)
                row += ch
                col += w
            if pos + len(line) == self.cur:
                if col >= cols - 1 and col > pw:
                    rows.append(row)
                    row, col = " " * pw, pw
                cur = (len(rows), col)
            rows.append(row)
            pos += len(line) + 1
        return rows, cur

    def _items(self) -> tuple[int, list[Item]] | None:
        if self.search:
            want = self.buf.lower()
            seen, items = set(), []
            for h in reversed(self.history):
                if want in h.lower() and h not in seen:
                    seen.add(h)
                    items.append((h, h.replace("\n", " ⏎ "), "", True))
                    if len(items) >= 50:
                        break
            return 0, items
        if self.forced is not None:
            return self.forced
        if self.closed or self.menu_fn is None:
            return None
        try:
            return self.menu_fn(self.buf, self.cur)
        except Exception:  # noqa: BLE001 (a menu that fails is no menu: the line is still typed)
            return None

    def _menu_rows(self, cols: int) -> list[str]:
        got = self._items()
        self.items = got[1] if got else []
        self.start = got[0] if got else 0
        if not self.items:
            self.sel = 0
            return []
        self.sel = max(0, min(self.sel, len(self.items) - 1))
        top = max(0, min(self.sel - MENU_ROWS + 1, len(self.items) - MENU_ROWS)) if self.sel >= MENU_ROWS else 0
        shown = self.items[top:top + MENU_ROWS]
        pad = min(max(width(it[1]) for it in shown) + 2, max(12, cols // 2))
        rows = []
        for i, (_, label, desc, _more) in enumerate(shown, top):
            label = clip(label, pad - 1 if desc else cols - 4)
            text = f"  {label}{' ' * max(1, pad - width(label))}"
            desc = clip(desc, max(0, cols - 1 - width(text)))
            rows.append(f"{SEL}{text}{desc}{RST}" if i == self.sel else f"{text}{DIM}{desc}{RST}")
        if len(self.items) > len(shown):
            rows.append(f"{DIM}  … {self.sel + 1} of {len(self.items)}{RST}")
        return rows

    def _foot(self, cols: int) -> list[str]:
        text = self.note or ("search what was typed before: type to narrow · Enter takes it · Esc leaves" if self.search
                             else self.footer_fn() if self.footer_fn else "")
        return [f"{DIM}  {clip(_ANSI.sub('', text), cols - 3)}{RST}"] if text else []

    def _draw(self, final: bool = False) -> None:
        cols, height = shutil.get_terminal_size((80, 24))
        cols = max(cols, 20)
        rows, (cr, cc) = self._layout(cols)
        extra = [] if final else self._menu_rows(cols) + self._foot(cols)
        room = max(3, height - len(extra) - 1)
        if len(rows) > room:  # (taller than the screen: the part with the cursor)
            top = min(max(0, cr - room + 1), len(rows) - room)
            rows, cr = rows[top:top + room], cr - top
        out = [f"\033[{self.up}A" if self.up else "", "\r\033[J", "\r\n".join(rows + extra)]
        back = len(rows) + len(extra) - 1 - cr
        out.append((f"\033[{back}A" if back else "") + "\r" + (f"\033[{cc}C" if cc else ""))
        self.up = cr
        self.out.write("".join(out))
        self.out.flush()

    # ── what is typed ────────────────────────────────────────────────────────
    def _insert(self, text: str) -> None:
        self.buf = self.buf[:self.cur] + text + self.buf[self.cur:]
        self.cur += len(text)

    def _word_left(self) -> int:
        i = self.cur
        while i > 0 and self.buf[i - 1].isspace():
            i -= 1
        while i > 0 and not self.buf[i - 1].isspace():
            i -= 1
        return i

    def _word_right(self) -> int:
        i, n = self.cur, len(self.buf)
        while i < n and self.buf[i].isspace():
            i += 1
        while i < n and not self.buf[i].isspace():
            i += 1
        return i

    def _kill(self, a: int, b: int) -> None:
        if a < b:
            self.killed = self.buf[a:b]
            self.buf, self.cur = self.buf[:a] + self.buf[b:], a

    def _line_bounds(self) -> tuple[int, int]:
        a = self.buf.rfind("\n", 0, self.cur) + 1
        b = self.buf.find("\n", self.cur)
        return a, len(self.buf) if b == -1 else b

    def _vertical(self, down: bool) -> bool:
        """The cursor a line up or down within the turn; False at its edge."""
        a, b = self._line_bounds()
        col = self.cur - a
        if down:
            if b == len(self.buf):
                return False
            nb = self.buf.find("\n", b + 1)
            self.cur = min(b + 1 + col, len(self.buf) if nb == -1 else nb)
        else:
            if a == 0:
                return False
            pa = self.buf.rfind("\n", 0, a - 1) + 1
            self.cur = min(pa + col, a - 1)
        return True

    def _recall(self, step: int) -> None:
        if not self.history:
            return
        if self.hist_at is None:
            if step > 0:
                return
            self.draft, self.hist_at = self.buf, len(self.history)
        at = self.hist_at + step
        if at < 0:
            return
        if at >= len(self.history):
            self.buf, self.hist_at = self.draft, None
        else:
            self.buf, self.hist_at = self.history[at], at
        self.cur, self.closed = len(self.buf), True  # (Up and Down go on through what was typed, not into a menu)

    def _take(self, enter: bool) -> bool:
        """The menu's chosen item put in the line. True: the turn is to be sent as it is now."""
        value, _label, _desc, more = self.items[self.sel]
        was_search, command = self.search, self.start == 0 and value.startswith("/")
        if was_search:
            self.buf, self.cur = value, len(value)
        else:
            tail = "" if value.endswith("/") or (command and enter) else " "
            self.buf = self.buf[:self.start] + value + tail + self.buf[self.cur:]
            self.cur = self.start + len(value) + len(tail)
        self.search, self.forced, self.sel = False, None, 0
        self.closed = was_search
        return enter and command and not was_search

    def _tab(self) -> None:
        if self.complete_fn is None:
            return
        a = max(self.buf.rfind(c, 0, self.cur) for c in " \t\n") + 1
        word = self.buf[a:self.cur]
        try:
            got = self.complete_fn(word, self.buf[:self.cur])
        except Exception:  # noqa: BLE001
            got = []
        if len(got) == 1:
            tail = "" if got[0].endswith("/") else " "
            self.buf, self.cur = self.buf[:a] + got[0] + tail + self.buf[self.cur:], a + len(got[0]) + len(tail)
        elif got:
            common = os.path.commonprefix(got)
            if len(common) > len(word):
                self.buf, self.cur = self.buf[:a] + common + self.buf[self.cur:], a + len(common)
            self.forced, self.sel = (a, [(g, g, "", False) for g in got]), 0

    def _paste(self, text: str) -> None:
        text = text.replace("\t", "    ")
        text = "".join(ch for ch in text if ch == "\n" or ch.isprintable())
        if text.count("\n") >= PASTE_LINES or len(text) > PASTE_CHARS:
            self._npaste += 1
            n = text.count("\n") + 1
            mark = f"[Pasted text #{self._npaste} +{n} lines]"
            self.pastes[mark] = text
            text = mark
        self._insert(text)

    def _suspend(self, fd: int) -> None:
        import termios
        self.out.write("\033[?2004l\r\n")
        self.out.flush()
        now = termios.tcgetattr(fd)
        termios.tcsetattr(fd, termios.TCSADRAIN, self._cooked)
        os.kill(os.getpid(), signal.SIGTSTP)
        termios.tcsetattr(fd, termios.TCSADRAIN, now)
        self.out.write("\033[?2004h")
        self.up = 0

    def _named(self) -> bool:
        """Whether the @word at the cursor is a path that is there already, and no
        other was chosen in the menu: Enter then sends the turn ("what is in @src/")."""
        word = self.buf[self.start:self.cur]
        if self.moved or self.search or not word.startswith("@") or len(word) < 2:
            return False
        return os.path.exists(os.path.expanduser(word[1:].replace("\\ ", " ")))

    def read(self, prompt: str = "> ", prefill: str = "") -> str:
        """The turn typed. EOFError at Ctrl-D on an empty line; KeyboardInterrupt at
        Ctrl-C pressed twice on one."""
        import termios
        fd = self.inp.fileno()
        self.prompt, self.buf, self.cur = prompt, prefill, len(prefill)
        self.up, self.sel, self.items, self.start = 0, 0, [], 0
        self.closed, self.forced, self.search, self.note = False, None, False, ""
        self.hist_at, self.draft, self.killed = None, "", ""
        self.moved = False  # (whether Up or Down chose in the menu, since the line was last typed in)
        self._cooked = termios.tcgetattr(fd)
        keys = Keys(fd)
        leaving = False
        with raw(fd):
            self.out.write("\033[?2004h")  # (bracketed paste: a paste comes as one piece, its newlines kept)
            try:
                while True:
                    self._draw()
                    kind, key = keys.next()
                    before, self.note = self.buf, ""
                    was_leaving, leaving = leaving, False
                    if kind == "text":
                        self._insert(key)
                    elif kind == "paste":
                        self._paste(key)
                    elif key == "enter":
                        if self.search and not self.items:
                            self.note = "nothing typed before has that: Esc leaves the search"  # (not sent as a turn)
                        elif self.items and self.buf[self.start:self.cur] != self.items[self.sel][0] and not self._named():
                            if self._take(True):
                                break
                        elif self.cur and self.buf[self.cur - 1] == "\\" and not self.buf[:self.cur].endswith("\\\\"):
                            self.buf = self.buf[:self.cur - 1] + "\n" + self.buf[self.cur:]
                        else:
                            break
                    elif key == "newline":
                        self._insert("\n")
                    elif key == "tab":
                        self._take(False) if self.items else self._tab()
                        self.moved = False
                    elif key in ("up", "down"):
                        if self.items:
                            self.sel = (self.sel + (1 if key == "down" else -1)) % len(self.items)
                            self.moved = True
                        elif not self._vertical(key == "down"):
                            self._recall(1 if key == "down" else -1)
                    elif key in ("pgup", "pgdn") and self.items:
                        self.sel = max(0, min(len(self.items) - 1, self.sel + (MENU_ROWS if key == "pgdn" else -MENU_ROWS)))
                    elif key == "left":
                        self.cur = max(0, self.cur - 1)
                    elif key == "right":
                        self.cur = min(len(self.buf), self.cur + 1)
                    elif key == "home":
                        self.cur = self._line_bounds()[0]
                    elif key == "end":
                        self.cur = self._line_bounds()[1]
                    elif key == "word-left":
                        self.cur = self._word_left()
                    elif key == "word-right":
                        self.cur = self._word_right()
                    elif key == "backspace":
                        if self.cur:
                            self.buf, self.cur = self.buf[:self.cur - 1] + self.buf[self.cur:], self.cur - 1
                    elif key == "delete":
                        self.buf = self.buf[:self.cur] + self.buf[self.cur + 1:]
                    elif key == "kill-end":
                        self._kill(self.cur, self._line_bounds()[1])
                    elif key == "kill-start":
                        self._kill(self._line_bounds()[0], self.cur)
                    elif key == "kill-word-back":
                        self._kill(self._word_left(), self.cur)
                    elif key == "kill-word-fwd":
                        self._kill(self.cur, self._word_right())
                    elif key == "yank":
                        self._insert(self.killed)
                    elif key == "ctrl-r":
                        self.search, self.sel, self.forced = True, 0, None
                    elif key == "ctrl-l":
                        self.out.write("\033[H\033[2J")
                        self.up = 0
                    elif key == "ctrl-z":
                        self._suspend(fd)
                    elif key == "esc":
                        if self.search or self.items:
                            self.search, self.forced, self.closed = False, None, True
                        elif self.buf and was_leaving:
                            self.buf, self.cur = "", 0
                        elif self.buf:
                            leaving, self.note = True, "Esc again empties the line"
                    elif key == "ctrl-c":
                        if self.buf or self.search:
                            self.buf, self.cur, self.search, self.forced = "", 0, False, None
                        elif was_leaving:
                            raise KeyboardInterrupt
                        else:
                            leaving, self.note = True, "Ctrl-C again leaves"
                    elif key == "ctrl-d":
                        if not self.buf:
                            raise EOFError
                        self.buf = self.buf[:self.cur] + self.buf[self.cur + 1:]
                    elif key in self.key_fns:
                        try:
                            self.note = self.key_fns[key]() or ""
                        except Exception as e:  # noqa: BLE001 (said under the line; the line is kept)
                            self.note = str(e)
                    if self.buf != before and not (kind == "key" and key in ("tab", "enter", "up", "down")):
                        self.sel, self.closed, self.forced = 0, False, None  # (typed: the menu follows it again)
                        self.moved = False
            finally:
                self.cur = len(self.buf)
                self._draw(final=True)
                self.out.write("\r\n\033[?2004l")
                self.out.flush()
        text = self.buf
        for mark, whole in self.pastes.items():
            text = text.replace(mark, whole)
        self.pastes.clear()
        return text


def pick(title: str, items: list[tuple[str, str, str]], current: str | None = None, subtitle: str = "",
         inp=None, out=None, esc: str = "Esc to leave it as it is", letters: bool = False,
         fresh: bool = False, interrupt: bool = False) -> str | None:
    """A list to choose one of, with the arrow keys: (value, label, what it is) each.
    Up/Down (or j/k) move, a digit goes to that line, Enter takes it; Esc, q or
    Ctrl-C: None. The list is taken off the screen after.

    For a question that lets something happen: `letters` takes a one-letter value
    typed (y, n …) as that answer; `fresh` drops what was typed before the list
    was there, so an Enter meant for something else answers nothing; `interrupt`
    makes Ctrl-C a KeyboardInterrupt, not a no."""
    inp, out = inp or sys.stdin, out or sys.stdout
    if not items:
        return None
    fd = inp.fileno()
    sel = next((i for i, it in enumerate(items) if it[0] == current), 0)
    drawn = 0
    typed = ""

    def draw() -> None:
        nonlocal drawn
        cols, height = shutil.get_terminal_size((80, 24))
        cols = max(cols, 20)
        room = max(3, min(len(items), height - 6, 12))
        top = max(0, min(sel - room // 2, len(items) - room))
        shown = items[top:top + room]
        nw = len(str(len(items)))
        pad = min(max(width(it[1]) for it in shown) + 4, max(16, cols * 2 // 3))
        rows = [f" {BOLD}{clip(title, cols - 2)}{RST}"]
        if subtitle:
            rows.append(f" {DIM}{clip(subtitle, cols - 2)}{RST}")
        rows.append("")
        for i, (value, label, desc) in enumerate(shown, top):
            label = clip(label, pad - 3) + (" ✔" if value == current else "")
            text = f" {'❯' if i == sel else ' '} {i + 1:>{nw}}. {label}{' ' * max(1, pad - width(label))}"
            desc = clip(desc, max(0, cols - 1 - width(text)))
            rows.append(f"{SEL}{text}{desc}{RST}" if i == sel else f"{text}{DIM}{desc}{RST}")
        more = f" · {sel + 1} of {len(items)}" if len(items) > room else ""
        rows += ["", f" {DIM}{clip(f'↑/↓ to move · Enter to choose · {esc}' + more, cols - 2)}{RST}"]
        out.write((f"\033[{drawn - 1}A" if drawn > 1 else "") + "\r\033[J" + "\r\n".join(rows))
        out.flush()
        drawn = len(rows)

    got: str | None = None
    with raw(fd):
        if fresh:
            import termios
            with contextlib.suppress(termios.error, OSError):
                termios.tcflush(fd, termios.TCIFLUSH)
        keys = Keys(fd)
        out.write("\033[?25l")
        try:
            while True:
                draw()
                kind, key = keys.next()
                if kind == "key" and key in ("up", "down", "pgup", "pgdn", "home", "end"):
                    typed = ""
                    sel = {"up": (sel - 1) % len(items), "down": (sel + 1) % len(items), "home": 0, "end": len(items) - 1,
                           "pgup": max(0, sel - 8), "pgdn": min(len(items) - 1, sel + 8)}[key]
                elif kind == "key" and key in ("enter", "tab"):
                    got = items[sel][0]
                    break
                elif kind == "key" and key == "ctrl-c" and interrupt:
                    raise KeyboardInterrupt
                elif kind == "key" and key in ("esc", "ctrl-c", "ctrl-d"):
                    break
                elif kind == "text":
                    if letters and len(key) == 1 and key.lower() in [it[0] for it in items]:
                        got = key.lower()
                        break
                    if key in ("j", "k"):
                        sel = (sel + (1 if key == "j" else -1)) % len(items)
                    elif key == "q":
                        break
                    elif key.isascii() and key.isdigit():
                        typed = (typed + key)[-len(str(len(items))):]
                        n = int(typed)
                        if not 1 <= n <= len(items):
                            typed = key
                            n = int(typed)
                        if 1 <= n <= len(items):
                            sel = n - 1
                            if len(items) < 10:  # (one digit says it all: taken at once, as Claude Code does)
                                got = items[sel][0]
                                break
        except EOFError:
            got = None
        finally:
            out.write((f"\033[{drawn - 1}A" if drawn > 1 else "") + "\r\033[J\033[?25h")
            out.flush()
    return got

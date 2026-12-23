"""The person at the terminal: asking a line, and what a line may carry (4.19).

- history kept across sessions (Up, Ctrl-R), in <state>/hearth/history
- Tab completes /commands, and paths (after @, after a command that takes one);
  a path with spaces is written @"like this" 
- a line ending in a backslash goes on to the next; a paste keeps its lines
  (bracketed paste)
- @path puts a file (its text), a folder (its listing) or a picture in the turn
- !command runs a shell line here, its output kept for the next turn
- Esc stops an answer as it streams (as Ctrl-C does)
- /paste takes a picture from the clipboard (wl-paste or xclip)

On a POSIX terminal the turn is typed in hearth's own editor (lineedit: a menu
under the line for /commands and @paths, Shift+Tab, pickers); readline is what
is used elsewhere, and where HEARTH_PLAIN_INPUT is set.
"""

from __future__ import annotations

import base64
import contextlib
import os
import re
import select
import shutil
import subprocess
import sys
import threading
from pathlib import Path

_ESC = re.compile(r"\033\[[0-9;]*m")
HISTORY_LINES = 2000
AT_FILE_MAX = 100_000            # bytes of a file's text put in the turn
AT_DIR_MAX = 200                 # entries of a folder listed
BANG_OUT_MAX = 20_000            # characters of a !command's output kept
_IMAGE = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp", ".gif": "image/gif"}
_rl = None
_commands: list[str] = []


def history_path() -> Path:
    base = os.environ.get("XDG_STATE_HOME") or str(Path.home() / ".local" / "state")
    return Path(base) / "hearth" / "history"


def setup(commands: list[str] | None = None) -> None:
    """Line editing, history and completion (where readline is: not Windows)."""
    global _rl
    if commands is not None:
        _commands[:] = sorted(set(commands))
    if _rl is not None:
        return
    try:
        import readline
    except ImportError:
        return
    _rl = readline
    readline.parse_and_bind("tab: complete")
    readline.parse_and_bind("set enable-bracketed-paste on")
    readline.set_completer_delims(" \t\n")
    readline.set_completer(_complete)
    p = history_path()
    with contextlib.suppress(OSError):
        readline.read_history_file(p)
    readline.set_history_length(HISTORY_LINES)
    start = readline.get_current_history_length()

    def _save():  # (this session's lines added: another session's, running too, aren't lost)
        new = readline.get_current_history_length() - start
        if new <= 0:
            return
        with contextlib.suppress(OSError):
            p.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            os.close(os.open(p, os.O_CREAT | os.O_WRONLY, 0o600))  # (private before anything is in it)
            os.chmod(p, 0o600)
            readline.append_history_file(new, p)
            readline.write_history_file(p) if readline.get_current_history_length() > HISTORY_LINES * 2 else None
    import atexit
    atexit.register(_save)


# ── the editor's part (4.23) ──
class _UI:
    """What the line editor shows for the session that is asking: its commands
    (/name → (what it does, what may follow)), what Shift+Tab does, and the
    line under the prompt."""
    commands: dict[str, tuple[str, str]] = {}
    shift_tab = None
    footer = None


ui = _UI()
_lines: list[str] | None = None   # what was typed before, a turn each (the editor's history)


def interactive() -> bool:
    """Whether the editor and the pickers can be used: a POSIX terminal, both ways."""
    from . import lineedit
    return lineedit.usable()


def _lines_path() -> Path:
    return history_path().with_name("history.jsonl")


def _unescape(line: str) -> str:
    """A line of libedit's history file as it was typed (it writes \\040 for a space)."""
    if "\\" not in line:
        return line
    raw = re.sub(rb"\\([0-7]{3})", lambda m: bytes([int(m.group(1), 8) & 0xFF]), line.encode("utf-8", "replace"))
    return raw.decode("utf-8", "replace")


def _history() -> list[str]:
    """The turns typed before: the editor's own file, or (the first time) readline's."""
    global _lines
    if _lines is not None:
        return _lines
    import json
    _lines = []
    try:
        for row in _lines_path().read_text(encoding="utf-8").splitlines()[-HISTORY_LINES:]:
            with contextlib.suppress(ValueError):
                if isinstance(got := json.loads(row), str):
                    _lines.append(got)
    except OSError:
        with contextlib.suppress(OSError):
            old = history_path().read_text(encoding="utf-8", errors="replace").splitlines()
            _lines = [_unescape(x) for x in old if x and x != "_HiStOrY_V2_"][-HISTORY_LINES:]
        if _lines:  # (kept in the editor's file from now on: the next line typed is added to these)
            _write_lines(_lines_path(), _lines)
    return _lines


def _write_lines(p: Path, lines: list[str]) -> None:
    """The editor's history file, whole and private; left as it was if that fails."""
    import json
    with contextlib.suppress(OSError):
        p.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        tmp = p.with_suffix(".tmp")
        fd = os.open(tmp, os.O_CREAT | os.O_WRONLY | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.writelines(json.dumps(x, ensure_ascii=False) + "\n" for x in lines)
        os.replace(tmp, p)


def _remember(text: str) -> None:
    import json
    lines = _history()
    if not text.strip() or len(text) > 20_000 or (lines and lines[-1] == text):
        return
    lines.append(text)
    p = _lines_path()
    with contextlib.suppress(OSError):
        p.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        fd = os.open(p, os.O_CREAT | os.O_WRONLY | os.O_APPEND, 0o600)  # (private before anything is in it)
        with os.fdopen(fd, "a", encoding="utf-8") as f:
            f.write(json.dumps(text, ensure_ascii=False) + "\n")
        if len(lines) > HISTORY_LINES * 2:  # (kept to a size: rewritten now and then)
            del lines[:-HISTORY_LINES]
            _write_lines(p, lines)


_AT_TYPED = re.compile(r'(?<![\w@])@((?:\\ |[^\s"])*)$')


def menu(text: str, cursor: int):
    """What the menu under the line offers for what is typed up to the cursor:
    the commands a leading /word could be (those that start with it first, then
    those that have it in them), or the paths an @word could be."""
    head = text[:cursor]
    if head.startswith("/") and not any(c in head for c in " \n") and "\n" not in text:
        word = head.lower()
        first = [n for n in ui.commands if n.startswith(word)]
        rest = [n for n in ui.commands if word[1:] and word[1:] in n and n not in first]
        return 0, [(n, f"{n} {ui.commands[n][1]}".rstrip(), ui.commands[n][0], bool(ui.commands[n][1]))
                   for n in sorted(first) + sorted(rest)]
    m = _AT_TYPED.search(head)
    if m:
        return m.start(), [(c, c, "", False) for c in completions("@" + m.group(1), head)[:200]]
    return None


def pick(title: str, items: list[tuple[str, str, str]], current: str | None = None, subtitle: str = "",
         esc: str = "Esc to leave it as it is", **how) -> str | None:
    """One of `items` ((value, label, what it is) each), chosen with the arrow
    keys; None if left as it is. Where there is no terminal for that: a numbered
    list, and the number (or the value itself) typed."""
    if not items:
        return None
    if interactive():
        from . import lineedit
        with _watch_paused():
            return lineedit.pick(title, items, current, subtitle, esc=esc, **how)
    print(f"\033[2m{title}:\033[0m")
    for i, (value, label, desc) in enumerate(items, 1):
        tag = " (current)" if value == current else (f" ·{desc}" if desc else "")
        print(f"  \033[2m{i:>2}\033[0m {label}\033[2m{tag}\033[0m")
    try:
        said = ask("\033[1m#/name>\033[0m ").strip()
    except (EOFError, KeyboardInterrupt):
        print()
        return None
    if said.isascii() and said.isdigit() and 1 <= int(said) <= len(items):
        return items[int(said) - 1][0]
    return said or None


def completions(text: str, line: str) -> list[str]:
    """What Tab may put for `text` (the word being typed) in `line`."""
    if text.startswith("/") and line.lstrip() == text:
        return [c for c in _commands if c.startswith(text)]
    at = text.startswith("@")
    word = text[1:] if at else text
    takes_path = at or re.match(r"^\s*/(image|save|export|add|cd)\s", line) or "/" in word or word.startswith(("~", "."))
    if not takes_path:
        return []
    exp = os.path.expanduser(word.replace("\\ ", " "))
    d, stem = os.path.split(exp)
    try:
        names = sorted(os.listdir(d or "."))
    except OSError:
        return []
    out = []
    for n in names:
        if not n.startswith(stem) or (n.startswith(".") and not stem.startswith(".")):
            continue
        full = os.path.join(os.path.split(word)[0], n)
        if os.path.isdir(os.path.join(d or ".", n)):
            full += "/"
        out.append(("@" if at else "") + full.replace(" ", "\\ "))
    return out


def _complete(text: str, state: int) -> str | None:
    try:
        got = completions(text, _rl.get_line_buffer() if _rl else text)
    except Exception:  # noqa: BLE001 (a completer that raises is silently dropped by readline)
        return None
    return got[state] if state < len(got) else None


def ask(prompt: str, keep: bool = False) -> str:
    """input(), with a prompt that may have colours: readline counts what it thinks
    is shown, and puts the cursor wrong unless it is told what is not. Only a
    turn (`keep`) stays in the history, not a y/n."""
    global _typeahead
    with _watch_paused():
        # Readline draws only a one-line prompt right: what comes before the prompt's
        # last line (a multi-line command to approve) is written out first, as it is.
        lead, nl, rest = prompt.rpartition("\n")
        sys.stdout.write(lead + nl)
        sys.stdout.flush()
        if keep and interactive():  # (a turn: typed in the editor, with its menu and keys)
            from . import lineedit
            text, _typeahead = _typeahead, ""
            got = lineedit.Editor(_history(), menu=menu, complete=completions, footer=ui.footer,
                                  keys={"shift-tab": ui.shift_tab} if ui.shift_tab else None).read(rest, prefill=text)
            _remember(got)
            return got
        rl = _rl if sys.stdin.isatty() else None
        before = rl.get_current_history_length() if rl else 0
        if rl and keep and _typeahead:  # (what was typed while an answer streamed, put back: at a turn, never a y/n)
            text, _typeahead = _typeahead, ""
            rl.set_pre_input_hook(lambda: (rl.insert_text(text), rl.redisplay(), rl.set_pre_input_hook(None)))
        got = input(_ESC.sub(lambda m: f"\001{m.group(0)}\002", rest) if "readline" in sys.modules and sys.stdin.isatty() else rest)
        if rl and not keep and rl.get_current_history_length() > before:
            with contextlib.suppress(ValueError):
                rl.remove_history_item(rl.get_current_history_length() - 1)
        return got


def ask_turn(prompt: str, more: str = "… ") -> str:
    """A turn: a line, and the lines after it while each ends in a backslash."""
    lines = [ask(prompt, keep=True)]
    while lines[-1].endswith("\\") and not lines[-1].endswith("\\\\"):
        lines[-1] = lines[-1][:-1]
        lines.append(ask(more, keep=True))
    return "\n".join(lines)


def material(text: str) -> str:
    """A file's text inside <file>…</file>: a line of its own can't end the block
    early (what follows would pass for the person's words)."""
    return re.sub(r"</(file|folder)>", r"<\\/\1>", text)


# ── @path ──
_AT = re.compile(r'(?<![\w@])@(?:"([^"\n]+)"|((?:\\ |[^\s"])+))')


def expand_at(text: str, root: str | Path = ".") -> tuple[str, list[str], list[str]]:
    """The turn with each @path that exists replaced by its name, and its text
    (or listing) added after, fenced; pictures as data URLs. Returns (text,
    images, notes). An @word that is no path is left as it is (an email, a handle)."""
    root = Path(root)
    blocks, images, notes, seen = [], [], [], set()

    def one(m: re.Match) -> str:
        if m.group(1) is not None:  # @"a path with spaces"
            raw, tail = m.group(1), ""
        else:
            whole = m.group(2).replace("\\ ", " ")
            raw = whole.rstrip(".,;:!?)")  # (a sentence's end isn't part of the path)
            tail = whole[len(raw):]
        if not raw.strip("./~"):  # (@? @. @/ @~: no listing of a whole folder by accident)
            return m.group(0)
        p = Path(os.path.expanduser(raw))
        p = p if p.is_absolute() else root / p
        if not p.exists():
            return m.group(0)
        key = str(p.resolve())
        if key in seen:
            return raw + tail
        seen.add(key)
        try:
            if p.is_dir():
                entries = sorted(p.iterdir(), key=lambda e: (not e.is_dir(), e.name))
                shown = [e.name + ("/" if e.is_dir() else "") for e in entries if not e.name.startswith(".")]
                more = f"\n… and {len(shown) - AT_DIR_MAX} more" if len(shown) > AT_DIR_MAX else ""
                blocks.append(f'<folder path="{raw}">\n' + "\n".join(shown[:AT_DIR_MAX]) + more + "\n</folder>")
                notes.append(f"{raw}/ ({len(shown)} entries)")
            elif p.suffix.lower() in _IMAGE:
                data = p.read_bytes()
                images.append(f"data:{_IMAGE[p.suffix.lower()]};base64,{base64.b64encode(data).decode()}")
                notes.append(f"{raw} (a picture)")
            else:
                data = p.read_bytes()
                if b"\0" in data[:4096]:
                    notes.append(f"{raw}: not text, left out")
                    return raw + tail
                cut = len(data) > AT_FILE_MAX
                body = data[:AT_FILE_MAX].decode("utf-8", "replace")
                blocks.append(f'<file path="{raw}">\n{material(body)}' + ("\n… (cut here)" if cut else "") + "\n</file>")
                notes.append(f"{raw} ({len(data):,} bytes{', cut' if cut else ''})")
        except OSError as e:
            notes.append(f"{raw}: {e.strerror or e}")
        return raw + tail
    out = _AT.sub(one, text)
    if blocks:
        out += "\n\n" + "\n\n".join(blocks)
    return out, images, notes


# ── !command ──
def run_bang(cmd: str | list[str], cwd: str | Path = ".", timeout: float = 120, env: dict | None = None) -> tuple[int, str]:
    """A shell line the person typed, run here; (exit code, output) — output
    shown as it comes, and kept (capped) for the next turn. Stopped at
    `timeout`, or Ctrl-C/Esc, even if it keeps its output open."""
    import time
    got: list[str] = []
    try:
        p = subprocess.Popen(cmd, shell=isinstance(cmd, str), cwd=str(cwd), stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=env, start_new_session=True)
    except OSError as e:
        return 127, str(e)
    deadline, size, rc = time.monotonic() + timeout, 0, None
    fd = p.stdout.fileno()
    try:
        while True:
            left = deadline - time.monotonic()
            if left <= 0:
                raise subprocess.TimeoutExpired(cmd, timeout)
            r, _, _ = select.select([fd], [], [], min(left, 0.5))
            if not r:
                if p.poll() is not None and not select.select([fd], [], [], 0)[0]:
                    break
                continue
            chunk = os.read(fd, 65536)
            if not chunk:
                break
            text = chunk.decode("utf-8", "replace")
            sys.stdout.write(text)
            sys.stdout.flush()
            if size < BANG_OUT_MAX:
                got.append(text)
                size += len(text)
        rc = p.wait(timeout=max(0.1, deadline - time.monotonic()))
    except (KeyboardInterrupt, subprocess.TimeoutExpired) as e:
        with contextlib.suppress(OSError):
            os.killpg(p.pid, 15)
        with contextlib.suppress(subprocess.TimeoutExpired):
            p.wait(2)
        with contextlib.suppress(OSError):
            os.killpg(p.pid, 9)
        rc = 124 if isinstance(e, subprocess.TimeoutExpired) else 130
        got.append(f"\n(stopped{f' after {int(timeout)} s' if rc == 124 else ''})\n")
        sys.stdout.write(got[-1])
    finally:
        p.stdout.close()
    return rc, "".join(got)[:BANG_OUT_MAX]


def bang_note(cmd: str, rc: int, out: str) -> str:
    """How a !command's run is told to the model in the next turn."""
    return f'<shell command="{cmd}" exit="{rc}">\n{out.rstrip()}\n</shell>'


# ── /paste ──
def clipboard_image() -> str | None:
    """A picture on the clipboard, as a data URL (Wayland's wl-paste, or X's xclip)."""
    for argv in (["wl-paste", "--no-newline", "--type", "image/png"],
                 ["xclip", "-selection", "clipboard", "-t", "image/png", "-o"]):
        if not shutil.which(argv[0]):
            continue
        try:
            data = subprocess.run(argv, capture_output=True, timeout=5).stdout
        except (OSError, subprocess.SubprocessError):
            continue
        if data.startswith(b"\x89PNG"):
            return "data:image/png;base64," + base64.b64encode(data).decode()
    return None


# ── Esc stops a streaming answer ──
_typeahead = ""  # (typed while an answer streamed: put back at the next prompt)


class _Watch:
    def __init__(self) -> None:
        self.stop = threading.Event()
        self.lock = threading.Lock()   # (held while it decides to stop the main thread, and while that is undone)
        self.thread: threading.Thread | None = None
        self.saved = None
        self.paused = 0
        self.typed = bytearray()


_watch: _Watch | None = None
_lock = threading.Lock()


def _start(w: _Watch) -> None:
    import termios
    import tty
    fd = sys.stdin.fileno()
    w.saved = termios.tcgetattr(fd)
    tty.setcbreak(fd)
    w.stop.clear()

    def run():
        import signal
        while not w.stop.is_set():
            r, _, _ = select.select([fd], [], [], 0.1)
            if not r or w.stop.is_set():
                continue
            ch = os.read(fd, 1)
            if ch != b"\x1b":
                w.typed += ch  # (kept for the next prompt)
                continue
            r2, _, _ = select.select([fd], [], [], 0.05)  # (an arrow key is Esc and more: not a stop)
            if r2:
                os.read(fd, 16)
                continue
            with w.lock:
                if w.stop.is_set():  # (the turn ended meanwhile: nothing to stop)
                    return
                w.stop.set()
                # a real SIGINT: it breaks a blocking read (a silent model, a long command), as Ctrl-C does
                signal.pthread_kill(threading.main_thread().ident, signal.SIGINT)
            return
    w.thread = threading.Thread(target=run, daemon=True, name="hearth-esc")
    w.thread.start()


def _stop(w: _Watch) -> None:
    import termios
    global _typeahead
    with w.lock:
        w.stop.set()
    if w.saved is not None:  # (the terminal first: whatever comes next, echo is back)
        with contextlib.suppress(termios.error, OSError):
            termios.tcsetattr(sys.stdin.fileno(), termios.TCSADRAIN, w.saved)
        w.saved = None
    if w.thread is not None:
        w.thread.join(0.5)
        w.thread = None
    if w.typed:
        text = w.typed.decode("utf-8", "replace")
        w.typed.clear()
        for ch in text:  # (backspace honoured; a newline or other control dropped)
            if ch in "\x7f\b":
                _typeahead = _typeahead[:-1]
            elif ch.isprintable():
                _typeahead += ch


@contextlib.contextmanager
def esc_stops():
    """While an answer streams: Esc raises KeyboardInterrupt in the main thread
    (paused while a question is asked). Nothing where stdin isn't a terminal."""
    global _watch
    if not sys.stdin.isatty() or os.name != "posix" or _watch is not None:
        yield
        return
    w = _Watch()
    with _lock:
        _watch = w
    try:
        _start(w)
    except Exception:  # noqa: BLE001 (no terminal control here: Ctrl-C still works)
        with _lock:
            _watch = None
        yield
        return
    try:
        yield
    finally:
        # An Esc just as it ended: its SIGINT, sent before _stop said no more, lands
        # here. The terminal is put back all the same (_stop again: it does once).
        for _ in range(3):
            try:
                _watch = None
                _stop(w)
                break
            except KeyboardInterrupt:
                continue


@contextlib.contextmanager
def _watch_paused():
    w = _watch
    if w is None or w.paused:
        yield
        return
    w.paused += 1
    _stop(w)
    try:
        yield
    finally:
        w.paused -= 1
        if _watch is w:
            _start(w)

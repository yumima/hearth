"""The terminal's line editor and pickers (4.23), driven through a pseudo-terminal."""

import io
import os
import sys

import pytest

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="a POSIX terminal (termios, pty)")


class _Tty:
    """A pseudo-terminal with `keys` already typed into it."""

    def __init__(self, keys: bytes):
        import pty
        import tty
        self.master, self.slave = pty.openpty()
        tty.setraw(self.slave)  # (as typed: no line discipline between the keys and the editor)
        os.write(self.master, keys)
        self.inp = os.fdopen(self.slave, "rb", buffering=0)
        self.out = io.StringIO()

    def close(self):
        self.inp.close()
        os.close(self.master)


def _read(typed: bytes, **kw):
    from hearth import lineedit
    t = _Tty(typed)
    try:
        ed = lineedit.Editor(kw.pop("history", []), inp=t.inp, out=t.out, **kw)
        return ed.read("> "), t.out.getvalue()
    finally:
        t.close()


def _menu(text, cursor):
    cmds = {"/model": "choose the model", "/mode": "what is asked", "/clear": "start again"}
    head = text[:cursor]
    if head.startswith("/") and " " not in head:
        return 0, [(n, n, d, n != "/clear") for n, d in sorted(cmds.items()) if n.startswith(head)]
    return None


def test_a_line_is_typed_edited_and_sent():
    assert _read(b"helo\x7flo\x01>\x05!\r")[0] == ">hello!"
    assert _read(b"one two\x17three\r")[0] == "one three"           # Ctrl-W
    assert _read(b"abc\x1b[D\x1b[DX\r")[0] == "aXbc"                # arrows
    assert _read("häß 日本\r".encode())[0] == "häß 日本"


def test_several_lines_in_one_turn():
    assert _read(b"first\\\rsecond\r")[0] == "first\nsecond"         # backslash, Enter
    assert _read(b"a\x1b\rb\nc\r")[0] == "a\nb\nc"                   # Alt+Enter, Ctrl-J
    assert _read(b"\x1b[200~x = 1\ny = 2\x1b[201~\r")[0] == "x = 1\ny = 2"   # a paste keeps its lines


def test_a_long_paste_is_shown_short_and_sent_whole():
    body = "\n".join(f"line {i}" for i in range(40))
    got, shown = _read(b"see \x1b[200~" + body.encode() + b"\x1b[201~\r")
    assert got == "see " + body and "[Pasted text #1 +40 lines]" in shown and "line 30" not in shown


def test_the_menu_follows_a_command_as_it_is_typed():
    got, shown = _read(b"/mo\r", menu=_menu)
    assert got == "/mode" and "choose the model" in shown            # Enter takes the first, and sends it
    assert _read(b"/mo\x1b[B\r", menu=_menu)[0] == "/model"          # Down, then Enter
    assert _read(b"/mo\x1b[B\tfast\r", menu=_menu)[0] == "/model fast"   # Tab completes, more is typed
    assert _read(b"/mo\x1b\x1b\x1b[C\r", menu=_menu)[0] == "/mo"     # Esc closes the menu: sent as typed
    assert _read(b"/nope\r", menu=_menu)[0] == "/nope"


def test_history_up_down_and_search():
    hist = ["git status", "run the tests", "/model"]
    assert _read(b"\x1b[A\x1b[A\r", history=hist, menu=_menu)[0] == "run the tests"
    assert _read(b"draft\x1b[A\x1b[B\r", history=hist)[0] == "draft"   # back down: what was being typed
    assert _read(b"\x12git\r\r", history=hist)[0] == "git status"      # Ctrl-R, narrowed, taken, sent


def test_ctrl_c_empties_then_leaves_and_ctrl_d_leaves():
    from hearth import lineedit
    assert _read(b"oops\x03ok\r")[0] == "ok"
    with pytest.raises(KeyboardInterrupt):
        _read(b"\x03\x03")
    with pytest.raises(EOFError):
        _read(b"\x04")
    assert lineedit.width("\033[1m日本\033[0m!") == 5 and lineedit.clip("abcdef", 4) == "abc…"


def test_shift_tab_is_the_callers_and_keeps_the_line():
    seen = []
    got, shown = _read(b"half\x1b[Z typed\r", keys={"shift-tab": lambda: seen.append(1) or "mode: plan"})
    assert got == "half typed" and seen == [1] and "mode: plan" in shown


def test_tab_completes_a_path():
    def complete(word, line):
        return [w for w in ("src/", "setup.py") if w.startswith(word)]
    assert _read(b"see se\t\r", complete=complete)[0] == "see setup.py "
    assert _read(b"see s\t\t\r", complete=complete)[0] == "see src/"            # two fit: a menu, Tab takes one
    assert _read(b"see s\t\x1b[B\t\r", complete=complete)[0] == "see setup.py "


def test_pick_with_arrows_digits_and_esc():
    from hearth import lineedit
    items = [("a", "alpha", "first"), ("b", "beta", "second"), ("c", "gamma", "")]

    def pick(keys, current=None):
        t = _Tty(keys)
        try:
            return lineedit.pick("Select", items, current, inp=t.inp, out=t.out), t.out.getvalue()
        finally:
            t.close()
    got, shown = pick(b"\x1b[B\r", "a")
    assert got == "b" and "alpha ✔" in shown and "second" in shown
    assert pick(b"\r", "c")[0] == "c"          # starts on the current one
    assert pick(b"\x1b[A\r", "a")[0] == "c"    # wraps
    assert pick(b"2")[0] == "b"                # a digit takes it
    assert pick(b"\x1b")[0] is None and pick(b"q")[0] is None and pick(b"\x03")[0] is None


def test_a_question_takes_its_letters_and_ctrl_c_stops():
    import threading
    import time
    from hearth import lineedit
    items = [("y", "Yes", ""), ("a", "Yes, and always", ""), ("n", "No", "")]

    def ask(keys, later=b"", **kw):
        t = _Tty(keys)
        if later:
            threading.Thread(target=lambda: (time.sleep(0.3), os.write(t.master, later)), daemon=True).start()
        try:
            return lineedit.pick("May it?", items, inp=t.inp, out=t.out, letters=True, **kw)
        finally:
            t.close()
    assert ask(b"n\r") == "n" and ask(b"a") == "a" and ask(b"Y") == "y"    # (n, then Enter out of habit: no)
    assert ask(b"\r") == "y" and ask(b"\x1b") is None
    assert ask(b"\r", later=b"n", fresh=True) == "n"                      # an Enter typed before it was asked: not a yes
    with pytest.raises(KeyboardInterrupt):
        ask(b"\x03", interrupt=True)
    assert ask(b"\x03") is None


def test_enter_sends_a_folder_that_is_named_and_a_search_that_finds_nothing_is_not_sent(tmp_path, monkeypatch):
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "main.py").write_text("")
    monkeypatch.chdir(tmp_path)

    def menu(text, cursor):
        at = text[:cursor].rfind("@")
        if at < 0:
            return None
        word = text[at + 1:cursor]
        d, stem = os.path.split(word)
        names = sorted(n + ("/" if os.path.isdir(os.path.join(d or ".", n)) else "") for n in os.listdir(d or ".")
                       if n.startswith(stem))
        return at, [("@" + os.path.join(d, n), n, "", n.endswith("/")) for n in names]
    assert _read(b"what is in @src/\r", menu=menu)[0] == "what is in @src/"            # there already: sent
    assert _read(b"see @src/ma\r\r", menu=menu)[0].strip() == "see @src/main.py"       # not yet: Enter takes it
    assert _read(b"see @src/\x1b[B\r\r", menu=menu)[0].strip() == "see @src/main.py"  # chosen with Down: taken
    got, shown = _read(b"\x12zzz\r\x03ok\r", history=["git status"])
    assert got == "ok" and "nothing typed before has that" in shown

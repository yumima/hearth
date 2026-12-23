"""The terminal's command table (4.23): one list for the chat and the coding agent."""

import os

from hearth import commands, term


def test_claude_codes_names_and_the_old_ones_reach_the_same_handler():
    assert commands.canonical("/rewind", "code") == "/undo" and commands.canonical("/undo", "code") == "/undo"
    assert commands.canonical("/permissions", "code") == "/rules"
    assert commands.canonical("/cost", "chat") == "/stats" and commands.canonical("/usage", "code") == "/stats"
    assert commands.canonical("/save notes.md", "chat") == "/export notes.md"
    assert commands.canonical("/new", "chat") == "/clear" and commands.canonical("/quit", "code") == "/exit"
    assert commands.canonical("/?", "chat") == "/help"
    assert commands.canonical("/mine arg", "code") == "/mine arg"          # (yours: as typed)
    assert commands.canonical("/rewind", "chat") == "/rewind"              # (the agent's alone)
    assert commands.canonical("fix /undo in the docs", "code") == "fix /undo in the docs"


def test_both_modes_list_the_shared_commands_under_one_name():
    chat, code = commands.menu("chat"), commands.menu("code")
    for name in ("/model", "/clear", "/context", "/cost", "/copy", "/export", "/status", "/help", "/exit"):
        assert name in chat and name in code and chat[name] == code[name]
    assert "/rewind" in code and "/rewind" not in chat and "/think" in chat and "/think" not in code
    mine = commands.menu("code", {"fix": {"description": "Fix it", "hint": "[what]", "source": "project"},
                                  "model": {"description": "shadowed", "hint": "", "source": "user"}})
    assert mine["/fix"] == ("Fix it (project)", "[what]") and mine["/model"] == code["/model"]
    text = commands.help_text("code")
    assert "/rewind" in text and "(also /undo, /checkpoint)" in text and "Shift+Tab" in text
    assert "/undo" in commands.names("code") and "/think" not in commands.names("code")


def test_the_menu_under_the_line_and_the_list_without_a_terminal(monkeypatch, capsys):
    term.ui.commands = commands.menu("code")
    start, items = term.menu("/re", 3)
    assert start == 0 and [i[0] for i in items][:3] == ["/resume", "/review", "/rewind"]
    assert term.menu("/model fast", 11) is None and term.menu("plain words", 5) is None
    # no terminal (a test, a pipe): the list is numbered, and the number or the name is typed
    monkeypatch.setattr(term, "ask", lambda _p="", keep=False: "2")
    assert term.pick("Select model", [("a", "a", "role"), ("b", "b", "")], "a") == "b"
    assert "(current)" in capsys.readouterr().out
    monkeypatch.setattr(term, "ask", lambda _p="", keep=False: "other:7b")
    assert term.pick("Select model", [("a", "a", "")]) == "other:7b"
    monkeypatch.setattr(term, "ask", lambda _p="", keep=False: "")
    assert term.pick("Select model", [("a", "a", "")]) is None


def test_the_editors_history_takes_over_readlines(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    monkeypatch.setattr(term, "_lines", None)
    (tmp_path / "hearth").mkdir()
    (tmp_path / "hearth" / "history").write_text("_HiStOrY_V2_\ngit\\040status\nplain\n")
    assert term._history() == ["git status", "plain"]
    term._remember("two\nlines")
    term._remember("two\nlines")                                            # (said twice running: kept once)
    monkeypatch.setattr(term, "_lines", None)
    assert term._history() == ["git status", "plain", "two\nlines"]         # (its own file now, the old lines in it)
    if os.name == "posix":  # (private to the person; Windows has no such bits)
        assert (tmp_path / "hearth" / "history.jsonl").stat().st_mode & 0o777 == 0o600
    monkeypatch.setattr(term, "_lines", None)


def test_a_command_of_your_own_keeps_a_name_it_had_first():
    mine = {"review": {"body": "Review the staged diff. $ARGUMENTS", "description": "mine", "hint": "", "source": "yours"},
            "help": {"body": "x", "description": "", "hint": "", "source": "yours"}}
    assert commands.gives_way("/review auth", "code", mine)                 # (new in 4.23: yours was there first)
    assert commands.gives_way("/review", "chat", mine)
    assert not commands.gives_way("/help", "code", mine)                    # (was hearth's before, and still is)
    assert not commands.gives_way("/diff", "code", mine) and not commands.gives_way("review", "code", mine)
    assert commands.menu("code", mine)["/review"][0] == "mine (yours)"
    assert commands.menu("code", mine)["/help"][0] == "what can be typed here"

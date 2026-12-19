"""The agent core and /agent/v1: sessions in the engine, events, approvals, transcripts."""

from __future__ import annotations

import json
import os
import threading
import time

import pytest
from fastapi.testclient import TestClient

from hearth import agent_core, app as appmod, config as cfgmod
from hearth.routes import agent as agent_routes


def _call(name, **args):
    return {"id": f"c-{name}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("HEARTH_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(agent_routes, "_sessions", agent_core.Sessions())
    script: list = []

    def turn(self):
        content, calls = script.pop(0) if script else ("done.", [])
        if content:
            self._out("text", content)
            self._out("text_end")
        self._checkpoint_stop()
        return content, calls

    monkeypatch.setattr(agent_core.Session, "_stream_turn", turn)
    client = TestClient(appmod.create_app(cfgmod.Config(), backends_override={}), base_url="http://127.0.0.1:11435")
    root = tmp_path / "proj"
    root.mkdir()
    return client, root, script, {agent_core.TOKEN_HEADER: agent_core.token()}


def _answer_when_asked(client, headers, answers):
    """Answers each approval as it is asked (the stream is read to its end by the test client)."""
    asked = []

    def run():
        deadline = time.time() + 10
        while answers and time.time() < deadline:
            for s in list(agent_routes._sessions._live.values()):
                for aid in list(s._pending):
                    asked.append(aid)
                    client.post(f"/agent/v1/approvals/{aid}", headers=headers, json={"answer": answers.pop(0)})
            time.sleep(0.02)

    t = threading.Thread(target=run, daemon=True)
    t.start()
    return t, asked


def _events(r) -> list[dict]:
    return [json.loads(line[6:]) for line in r.text.splitlines() if line.startswith("data: ")]


def test_the_api_needs_the_token(env):
    client, root, _, _ = env
    assert client.post("/agent/v1/sessions", json={"root": str(root)}).status_code == 401
    assert client.post("/agent/v1/sessions", json={"root": str(root)},
                       headers={agent_core.TOKEN_HEADER: "x" * 43}).status_code == 401
    tok = agent_core.folder() / "token"
    assert oct(tok.stat().st_mode & 0o777) == "0o600" or os.name != "posix"


def test_a_turn_with_an_approved_edit(env):
    client, root, script, h = env
    sid = client.post("/agent/v1/sessions", headers=h, json={"root": str(root)}).json()["id"]
    script += [("", [_call("write_file", path="a.txt", content="hi\n")]), ("Wrote a.txt.", [])]
    t, asked = _answer_when_asked(client, h, ["y"])
    r = client.post(f"/agent/v1/sessions/{sid}/messages", headers=h, json={"text": "make a.txt"})
    t.join()
    ev = _events(r)
    kinds = [e["type"] for e in ev]
    assert kinds.index("tool") < kinds.index("approval") < kinds.index("tool_result") < kinds.index("done")
    assert ev[-1] == {"type": "done", "text": "Wrote a.txt."}
    assert "+hi" in next(e for e in ev if e["type"] == "approval")["shown"]
    assert (root / "a.txt").read_text() == "hi\n" and len(asked) == 1
    # kept: listed, and readable back
    assert client.get("/agent/v1/sessions", headers=h).json()["sessions"][0]["title"] == "make a.txt"
    got = client.get(f"/agent/v1/sessions/{sid}", headers=h).json()
    assert [m["role"] for m in got["transcript"]] == ["user", "assistant", "tool", "assistant"]


def test_a_refused_edit_is_not_made(env):
    client, root, script, h = env
    sid = client.post("/agent/v1/sessions", headers=h, json={"root": str(root)}).json()["id"]
    script += [("", [_call("write_file", path="a.txt", content="x")]), ("ok", [])]
    t, _ = _answer_when_asked(client, h, ["n"])
    ev = _events(client.post(f"/agent/v1/sessions/{sid}/messages", headers=h, json={"text": "go"}))
    t.join()
    assert not (root / "a.txt").exists()
    assert next(e for e in ev if e["type"] == "tool_result")["text"].startswith("DENIED by user")


def test_resume_and_fork_from_the_transcript(env):
    client, root, script, h = env
    sid = client.post("/agent/v1/sessions", headers=h, json={"root": str(root)}).json()["id"]
    script += [("first answer", [])]
    client.post(f"/agent/v1/sessions/{sid}/messages", headers=h, json={"text": "q1"})
    agent_routes._sessions = agent_core.Sessions()  # as after a restart of the engine
    got = client.get(f"/agent/v1/sessions/{sid}", headers=h).json()
    assert [m.get("content") for m in got["transcript"]] == ["q1", "first answer"]
    script += [("second answer", [])]
    client.post(f"/agent/v1/sessions/{sid}/messages", headers=h, json={"text": "q2"})
    head, msgs = agent_core.read(sid)
    assert [m.get("content") for m in msgs] == ["q1", "first answer", "q2", "second answer"]  # nothing twice
    fid = client.post(f"/agent/v1/sessions/{sid}/fork", headers=h).json()["id"]
    assert fid != sid and [m.get("content") for m in agent_core.read(fid)[1]] == ["q1", "first answer", "q2", "second answer"]
    assert client.delete(f"/agent/v1/sessions/{fid}", headers=h).status_code == 200
    assert client.get(f"/agent/v1/sessions/{fid}", headers=h).status_code == 404


def test_an_interrupt_while_asking_ends_the_turn(env):
    client, root, script, h = env
    sid = client.post("/agent/v1/sessions", headers=h, json={"root": str(root)}).json()["id"]
    script += [("", [_call("run_shell", command="touch made-by-agent")])]

    def stop():
        for _ in range(500):
            s = agent_routes._sessions._live.get(sid)
            if s and s._pending:
                client.post(f"/agent/v1/sessions/{sid}/interrupt", headers=h)
                return
            time.sleep(0.02)

    t = threading.Thread(target=stop, daemon=True)
    t.start()
    ev = _events(client.post(f"/agent/v1/sessions/{sid}/messages", headers=h, json={"text": "run it"}))
    t.join()
    assert ev[-1]["type"] == "done" and any(e.get("text") == "(interrupted)" for e in ev)
    msgs = agent_routes._sessions._live[sid].messages
    assert msgs[-2]["content"] == "INTERRUPTED by user" and not agent_routes._sessions._live[sid].busy


def test_bad_requests(env):
    client, root, _, h = env
    assert client.post("/agent/v1/sessions", headers=h, json={"root": "relative"}).status_code == 400
    assert client.post("/agent/v1/sessions", headers=h, json={"root": str(root / "nope")}).status_code == 400
    assert client.get("/agent/v1/sessions/../../etc", headers=h).status_code == 404
    assert client.get("/agent/v1/sessions/nope", headers=h).status_code == 404
    sid = client.post("/agent/v1/sessions", headers=h, json={"root": str(root)}).json()["id"]
    assert client.post(f"/agent/v1/sessions/{sid}/messages", headers=h, json={"text": " "}).status_code == 400
    agent_routes._sessions._live[sid]._lock.acquire()
    assert client.post(f"/agent/v1/sessions/{sid}/messages", headers=h, json={"text": "x"}).status_code == 409
    assert client.post("/agent/v1/approvals/zzz", headers=h, json={"answer": "y"}).status_code == 404


def test_settings_and_context(env):
    client, root, script, h = env
    sid = client.post("/agent/v1/sessions", headers=h, json={"root": str(root)}).json()["id"]
    assert client.post(f"/agent/v1/sessions/{sid}/settings", headers=h, json={"auto": True, "model": "m2"}).json()["auto"]
    client.post(f"/agent/v1/sessions/{sid}/context", headers=h, json={"text": "ref"})
    s = agent_routes._sessions._live[sid]
    assert s.model == "m2" and s.messages[-1] == {"role": "user", "content": "ref"}
    script += [("", [_call("write_file", path="b", content="y")]), ("ok", [])]
    client.post(f"/agent/v1/sessions/{sid}/messages", headers=h, json={"text": "go"})
    assert (root / "b").read_text() == "y"  # auto: nothing asked


def test_transcripts_are_private(env):
    client, root, script, h = env
    sid = client.post("/agent/v1/sessions", headers=h, json={"root": str(root)}).json()["id"]
    client.post(f"/agent/v1/sessions/{sid}/messages", headers=h, json={"text": "hi"})
    if os.name == "posix":
        assert oct(agent_core._path(sid).stat().st_mode & 0o777) == "0o600"
        assert oct((agent_core.folder() / "sessions").stat().st_mode & 0o777) == "0o700"


def test_settings_survive_a_resume(env):
    client, root, script, h = env
    sid = client.post("/agent/v1/sessions", headers=h, json={"root": str(root), "auto": True, "max_rounds": 7}).json()["id"]
    client.post(f"/agent/v1/sessions/{sid}/messages", headers=h, json={"text": "hi"})
    client.post(f"/agent/v1/sessions/{sid}/settings", headers=h, json={"model": "m3"})
    agent_routes._sessions = agent_core.Sessions()
    got = client.get(f"/agent/v1/sessions/{sid}", headers=h).json()
    assert got["auto"] is True and got["model"] == "m3"
    assert agent_routes._sessions._live[sid].max_rounds == 7


def test_a_session_deleted_mid_turn_stays_deleted(env):
    client, root, script, h = env
    sid = client.post("/agent/v1/sessions", headers=h, json={"root": str(root)}).json()["id"]
    client.post(f"/agent/v1/sessions/{sid}/messages", headers=h, json={"text": "first"})
    script += [("", [_call("run_shell", command="touch made-by-agent")])]

    def delete_when_asked():
        for _ in range(500):
            s = agent_routes._sessions._live.get(sid)
            if s and s._pending:
                client.delete(f"/agent/v1/sessions/{sid}", headers=h)
                return
            time.sleep(0.02)

    t = threading.Thread(target=delete_when_asked, daemon=True)
    t.start()
    client.post(f"/agent/v1/sessions/{sid}/messages", headers=h, json={"text": "second"})
    t.join()
    assert not agent_core._path(sid).exists()
    assert all(x["id"] != sid for x in client.get("/agent/v1/sessions", headers=h).json()["sessions"])


@pytest.mark.skipif(os.name != "posix", reason="sleep")
def test_an_interrupt_ends_a_running_command(env):
    client, root, script, h = env
    sid = client.post("/agent/v1/sessions", headers=h, json={"root": str(root), "auto": True}).json()["id"]
    script += [("", [_call("run_shell", command="sleep 30", timeout=60)])]

    def stop():
        for _ in range(500):
            s = agent_routes._sessions._live.get(sid)
            if s and s._running is not None:
                client.post(f"/agent/v1/sessions/{sid}/interrupt", headers=h)
                return
            time.sleep(0.02)

    t = threading.Thread(target=stop, daemon=True)
    t.start()
    t0 = time.time()
    ev = _events(client.post(f"/agent/v1/sessions/{sid}/messages", headers=h, json={"text": "wait"}))
    t.join()
    assert time.time() - t0 < 10 and any(e.get("text") == "(interrupted)" for e in ev)


def test_max_rounds_must_be_a_number(env):
    client, root, _, h = env
    for bad in ("lots", 0, 10**6, [1]):
        assert client.post("/agent/v1/sessions", headers=h, json={"root": str(root), "max_rounds": bad}).status_code == 400


def test_the_client_reports_engine_errors(env, monkeypatch, capsys):
    from hearth.agent_client import RemoteAgent
    import httpx
    client, root, _, h = env
    monkeypatch.setattr(RemoteAgent, "_new", lambda self: "nope")
    a = RemoteAgent(str(root), "http://127.0.0.1:1", "coding")

    def refuse(*a, **k):
        raise httpx.ConnectError("down")

    monkeypatch.setattr(httpx, "request", refuse)
    a.model = "other"
    a.auto = True
    assert a.model == "coding" and a.auto is False and "down" in capsys.readouterr().err
    with pytest.raises(ValueError):
        a.add_context("x")


def test_a_compaction_is_kept_in_the_transcript_and_resumed(env, monkeypatch):
    client, root, script, h = env
    monkeypatch.setattr(agent_core.Session, "_summarise", lambda self, msgs, limit, focus: "the summary of q1")
    sid = client.post("/agent/v1/sessions", headers=h, json={"root": str(root)}).json()["id"]
    script += [("first answer", [])]
    client.post(f"/agent/v1/sessions/{sid}/messages", headers=h, json={"text": "q1"})
    r = client.post(f"/agent/v1/sessions/{sid}/compact", headers=h, json={"how": "summary"})
    assert r.status_code == 200 and r.json()["said"].startswith("summarised")
    script += [("second answer", [])]
    client.post(f"/agent/v1/sessions/{sid}/messages", headers=h, json={"text": "q2"})
    _, msgs = agent_core.read(sid)
    assert "the summary of q1" in msgs[0]["content"] and [m["content"] for m in msgs[-2:]] == ["q2", "second answer"]
    assert all(m.get("content") != "q1" for m in msgs)
    agent_routes._sessions = agent_core.Sessions()  # a restart: the session goes on from the summary
    got = client.get(f"/agent/v1/sessions/{sid}", headers=h).json()
    assert "the summary of q1" in got["transcript"][0]["content"]
    assert client.post(f"/agent/v1/sessions/{sid}/compact", headers=h, json={"how": "sideways"}).status_code == 400


def test_an_undo_from_before_a_summary_stays_undone_after_a_restart(env, monkeypatch):
    client, root, script, h = env
    monkeypatch.setattr(agent_core.Session, "_summarise", lambda self, msgs, limit, focus: "S")
    sid = client.post("/agent/v1/sessions", headers=h, json={"root": str(root)}).json()["id"]
    s = agent_routes._sessions._live[sid]
    script += [("a1", [])]
    client.post(f"/agent/v1/sessions/{sid}/messages", headers=h, json={"text": "q1"})
    s.checkpoints = [("c1", 1), ("c2", 1)]
    agent_core.save(s)
    client.post(f"/agent/v1/sessions/{sid}/compact", headers=h, json={})
    monkeypatch.setattr("hearth.code_agent.checkpoints.restore", lambda root, c: (None, []))
    s.undo()
    assert agent_core.read(sid)[0]["checkpoints"] == [("c1", -2)]  # c2 is gone from the transcript too

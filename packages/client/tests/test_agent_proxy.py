"""The window's Code mode: /api/agent relays to the engine's /agent/v1 with the
agent token added (the page never has it), for the paths the page needs only."""

from __future__ import annotations

import json

import httpx
import pytest
from fastapi.testclient import TestClient

from hearth_client import config as cfgmod
from hearth_client.app import create_app

TOKEN = "t" * 40


def _client(monkeypatch, tmp_path, base="http://127.0.0.1:11435/v1", seen=None, name="hearth"):
    (tmp_path / "agent").mkdir()
    (tmp_path / "agent" / "token").write_text(TOKEN + "\n")
    monkeypatch.setenv("HEARTH_HOME", str(tmp_path))
    seen = seen if seen is not None else []

    def engine(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/admin/version":
            return httpx.Response(200, json={"name": name}) if name else httpx.Response(404)
        seen.append(req)
        if req.headers.get("x-hearth-agent-token") != TOKEN:
            return httpx.Response(401, json={"detail": "no token"})
        if req.url.path.endswith("/messages"):
            body = "".join(f"data: {json.dumps(e)}\n\n" for e in
                           [{"type": "text", "text": "hi"}, {"type": "done"}])
            return httpx.Response(200, text=body, headers={"content-type": "text/event-stream"})
        if req.url.path == "/agent/v1/sessions" and req.method == "POST":
            return httpx.Response(200, json={"id": "0123456789abcdef", "root": "/p", "mode": "default"})
        return httpx.Response(200, json={"ok": True, "path": req.url.path})

    cfg = cfgmod.Config()
    cfg.provider = "hearth"
    cfg.providers = {"hearth": cfgmod.Provider(base_url=base)}
    app = create_app(cfg)
    app.state.http = httpx.AsyncClient(transport=httpx.MockTransport(engine))
    return TestClient(app, base_url="http://localhost"), seen


def test_the_token_is_added_by_the_server(monkeypatch, tmp_path):
    c, seen = _client(monkeypatch, tmp_path)
    r = c.post("/api/agent/sessions", json={"root": "/p"})
    assert r.status_code == 200 and r.json()["id"] == "0123456789abcdef"
    assert seen[-1].url == "http://127.0.0.1:11435/agent/v1/sessions"
    assert TOKEN not in r.text


def test_a_turn_streams_through(monkeypatch, tmp_path):
    c, _ = _client(monkeypatch, tmp_path)
    r = c.post("/api/agent/sessions/0123456789abcdef/messages", json={"text": "x"})
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
    events = [json.loads(line[5:]) for line in r.text.splitlines() if line.startswith("data:")]
    assert [e["type"] for e in events] == ["text", "done"]


@pytest.mark.parametrize("path", ["../admin/shutdown", "sessions/0123456789abcdef/jobs", "sessions/zz",
                                  "approvals/../../x", "jobs"])
def test_only_the_pages_paths(monkeypatch, tmp_path, path):
    c, seen = _client(monkeypatch, tmp_path)
    assert c.post(f"/api/agent/{path}", json={}).status_code == 404
    assert seen == []


def test_approvals_mode_and_undo_go_through(monkeypatch, tmp_path):
    c, seen = _client(monkeypatch, tmp_path)
    for path in ("approvals/0123456789ab", "sessions/0123456789abcdef/settings", "sessions/0123456789abcdef/undo",
                 "sessions/0123456789abcdef/interrupt", "sessions/0123456789abcdef/compact",
                 "sessions/0123456789abcdef/fork"):
        assert c.post(f"/api/agent/{path}", json={"answer": "y"}).status_code == 200
    assert [r.url.path for r in seen] == ["/agent/v1/approvals/0123456789ab", "/agent/v1/sessions/0123456789abcdef/settings",
                                          "/agent/v1/sessions/0123456789abcdef/undo",
                                          "/agent/v1/sessions/0123456789abcdef/interrupt",
                                          "/agent/v1/sessions/0123456789abcdef/compact",
                                          "/agent/v1/sessions/0123456789abcdef/fork"]


def test_a_session_is_deleted_but_not_all_of_them(monkeypatch, tmp_path):
    c, seen = _client(monkeypatch, tmp_path)
    assert c.delete("/api/agent/sessions/0123456789abcdef").status_code == 200
    assert [(r.method, r.url.path) for r in seen] == [("DELETE", "/agent/v1/sessions/0123456789abcdef")]
    assert c.delete("/api/agent/sessions").status_code == 405
    assert c.delete("/api/agent/sessions/0123456789abcdef/undo").status_code == 405
    assert len(seen) == 1


def test_not_for_a_backend_other_than_the_local_engine(monkeypatch, tmp_path):
    c, seen = _client(monkeypatch, tmp_path, base="https://api.example.com/v1")
    r = c.post("/api/agent/sessions", json={"root": "/p"})
    assert r.status_code == 400 and seen == []


def test_another_site_cannot_drive_the_agent(monkeypatch, tmp_path):
    c, seen = _client(monkeypatch, tmp_path)
    r = c.post("/api/agent/sessions", json={"root": "/"}, headers={"Origin": "https://evil.example.com"})
    assert r.status_code == 403 and seen == []


def test_a_local_server_that_is_not_hearth_gets_no_token(monkeypatch, tmp_path):
    c, seen = _client(monkeypatch, tmp_path, base="http://127.0.0.1:11434/v1", name="")
    assert c.post("/api/agent/sessions", json={"root": "/p"}).status_code == 400
    assert seen == []  # not even the request that would make a token


def test_odd_paths_and_methods(monkeypatch, tmp_path):
    c, seen = _client(monkeypatch, tmp_path)
    from hearth_client.app import _AGENT_PATHS
    assert _AGENT_PATHS.fullmatch("sessions\n") is None and _AGENT_PATHS.fullmatch("sessions")
    assert c.get("/api/agent/sessions/0123456789abcdef/messages").status_code == 405
    assert seen == []


def test_a_broken_stream_is_said(monkeypatch, tmp_path):
    c, _ = _client(monkeypatch, tmp_path)

    class Broken(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b'data: {"type": "text", "text": "par"}\n\n'
            raise httpx.ReadError("gone")

    def engine(req):
        if req.url.path == "/admin/version":
            return httpx.Response(200, json={"name": "hearth"})
        return httpx.Response(200, stream=Broken(), headers={"content-type": "text/event-stream"})

    c.app.state.http = httpx.AsyncClient(transport=httpx.MockTransport(engine))
    r = c.post("/api/agent/sessions/0123456789abcdef/messages", json={"text": "x"})
    kinds = [json.loads(x[5:])["type"] for x in r.text.splitlines() if x.startswith("data:")]
    assert kinds == ["text", "error"]

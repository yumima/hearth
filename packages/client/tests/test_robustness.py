"""Failures the person sees, with their reason, and settings that are never lost:
an unreadable config.yaml, changes made by the CLI while the window runs, an old
server after an update, slow or failing MCP servers, a hung tool, bad request
bodies, failed backups, and the window's fallbacks."""

from __future__ import annotations

import argparse
import asyncio
import sys
import time

import pytest
from fastapi.testclient import TestClient

from hearth_client import cli, desktop, mcp_host
from hearth_client import config as cfgmod
from hearth_client.app import create_app


def _cfg() -> cfgmod.Config:
    return cfgmod.Config(providers={"hearth": cfgmod.Provider(base_url="http://127.0.0.1:1/v1")})


# ── R1: an unreadable settings file is kept, and said ─────────────────────────

BROKEN = "provider: hearth\nproviders:\n  cloud: {base_url: x, api_key: sk-mine\n"


def _broken():
    p = cfgmod.config_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(BROKEN, encoding="utf-8")
    return p


def test_an_unreadable_file_is_not_saved_over():
    p = _broken()
    cfg = cfgmod.load()
    assert cfg.load_error.startswith(f"{p} line ") and cfg.web_search is False
    with pytest.raises(cfgmod.ConfigError, match="not saved"):
        cfgmod.save(cfg)
    with pytest.raises(cfgmod.ConfigError):
        cfgmod.update(lambda c: setattr(c, "model", "x"))
    assert p.read_text(encoding="utf-8") == BROKEN


@pytest.mark.parametrize("text", ["- a list\n", "providers:\n  cloud: just-a-string\n"])
def test_a_file_of_the_wrong_shape_is_unreadable_not_a_crash(text):
    p = cfgmod.config_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")
    assert cfgmod.load().load_error


def test_the_window_says_so_and_refuses_to_save():
    p = _broken()
    c = TestClient(create_app(cfgmod.load()), base_url="http://localhost")
    assert "line" in c.get("/api/health").json()["config_error"]
    r = c.put("/api/instructions", json={"instructions": "be brief"})
    assert r.status_code == 409 and "fix the file" in r.json()["error"]
    assert p.read_text(encoding="utf-8") == BROKEN


def test_the_icon_tells_the_person(monkeypatch):
    _broken()
    told = []
    monkeypatch.setattr(cli, "_tell_person", lambda title, msg: told.append((title, msg)))
    monkeypatch.setattr(cli, "_ensure_server", lambda cfg: None)
    monkeypatch.setattr(desktop, "open_window", lambda url: 0)
    assert cli.cmd_open(argparse.Namespace()) == 0
    assert told and "can't be read" in told[0][0] and "line" in told[0][1]


def test_the_cli_says_so_too(capsys):
    p = _broken()
    assert cli.main(["remote", "on"]) == 1
    assert "not saved" in capsys.readouterr().err and p.read_text(encoding="utf-8") == BROKEN


# ── R2: the window's saves keep what the CLI changed meanwhile ────────────────

def test_a_save_from_the_window_keeps_the_clis_changes():
    cfgmod.save(_cfg())
    c = TestClient(create_app(cfgmod.load()), base_url="http://localhost")
    assert cli.main(["remote", "on"]) == 0  # (the CLI, while the window runs)
    later = cfgmod.load()
    later.providers["cloud"] = cfgmod.Provider(base_url="https://api.example.com/v1", api_key="sk-x")
    cfgmod.save(later)
    assert c.put("/api/voice", json={"voice": "amy", "model": "piper"}).status_code == 200
    now = cfgmod.load()
    assert now.tts_voice == "amy" and now.tts_model == "piper"   # the window's change
    assert now.remote is True and now.providers["cloud"].api_key == "sk-x"  # and the CLI's
    assert c.app.state.cfg.tts_voice == "amy"                    # live in the window


def test_update_changes_the_file_as_it_is_now():
    from hearth_client.mcp_host import ServerConfig
    cfg = _cfg()
    cfg.mcp_servers = {"t": ServerConfig(command="x", enabled=True, auto_approve=["*"])}
    cfgmod.save(cfg)
    changed = cfgmod.update(lambda c: mcp_host.set_policy(c.mcp_servers["t"], "rm", "deny"))
    assert cfgmod.load().mcp_servers["t"].deny == changed.mcp_servers["t"].deny == [mcp_host.exact("rm")]


# ── R3: a server of another version is replaced ───────────────────────────────

def test_an_old_server_is_stopped_and_this_one_started(monkeypatch):
    versions = ["0.0.1"]  # an old one is up
    stopped = []

    def version(cfg, timeout=0.5):
        return versions[-1]

    def stop(args):
        stopped.append(1)
        versions.append(None)
        return 0

    started = []

    class P:
        returncode = None

        def poll(self):
            return None

    def popen(*a, **k):
        started.append(a[0])
        versions.append(cli.__version__)
        return P()

    monkeypatch.setattr(cli, "_server_version", version)
    monkeypatch.setattr(cli, "cmd_stop", stop)
    monkeypatch.setattr(cli.subprocess, "Popen", popen)
    assert cli._ensure_server(_cfg()) is None
    assert stopped and started and started[0][-2:] == ["hearth_client", "serve"]


def test_this_versions_server_is_reused(monkeypatch):
    monkeypatch.setattr(cli, "_server_version", lambda cfg, timeout=0.5: cli.__version__)
    monkeypatch.setattr(cli, "cmd_stop", lambda a: pytest.fail("stopped its own version"))
    assert cli._ensure_server(_cfg()) is None


def test_a_newer_server_is_kept(monkeypatch):
    monkeypatch.setattr(cli, "_server_version", lambda cfg, timeout=0.5: "99.0.0")
    monkeypatch.setattr(cli, "cmd_stop", lambda a: pytest.fail("a newer server was replaced by an older one"))
    assert cli._ensure_server(_cfg()) is None
    assert cli._newer("0.4.10", "0.4.9") and not cli._newer("0.4.0", "0.4.1")


def test_an_old_server_that_will_not_stop_is_named(monkeypatch):
    monkeypatch.setattr(cli, "_server_version", lambda cfg, timeout=0.5: "0.0.1")
    monkeypatch.setattr(cli, "cmd_stop", lambda a: 1)
    why = cli._ensure_server(_cfg())
    assert "0.0.1" in why and "hearth client stop" in why


# ── R4/R5: served at once; a failed start is said ─────────────────────────────

class _SlowHost:
    def __init__(self):
        self.errors = {}

    async def start(self):
        await asyncio.sleep(3)

    async def stop(self):
        pass

    def openai_tools(self, without=frozenset()):
        return []

    def tools_info(self):
        return []


def test_the_window_is_served_while_the_tool_servers_start(monkeypatch):
    from hearth_client import app as appmod
    monkeypatch.setattr(appmod, "_build_host", lambda cfg: _SlowHost())
    t0 = time.monotonic()
    with TestClient(create_app(_cfg()), base_url="http://localhost") as c:
        assert c.get("/api/health").status_code == 200
        assert c.get("/api/servers").json()["starting"] is True
        assert time.monotonic() - t0 < 2.5


def test_a_tool_host_that_fails_to_start_says_why(monkeypatch):
    from hearth_client import app as appmod

    def boom(cfg):
        raise RuntimeError("no npx here")
    monkeypatch.setattr(appmod, "_build_host", boom)
    with TestClient(create_app(_cfg()), base_url="http://localhost") as c:
        for _ in range(50):
            if not c.get("/api/servers").json()["starting"]:
                break
            time.sleep(0.05)
        for path in ("/api/servers", "/api/tools"):
            got = c.get(path).json()
            assert got["starting"] is False and "no npx here" in got["error"]


# ── R6: a hung tool ends; a dead server is said ───────────────────────────────

class _Session:
    def __init__(self, fail=None):
        self.fail = fail

    async def call_tool(self, name, args):
        if self.fail:
            raise self.fail
        await asyncio.sleep(30)


def _host_with(session) -> mcp_host.MCPHost:
    h = mcp_host.MCPHost({})
    h._sessions["s"] = session
    h._tools["s__t"] = mcp_host._Tool(server="s", name="t", description="", schema={}, qualified="s__t",
                                      auto_approve=["*"])
    return h


async def test_a_hung_tool_times_out_at_its_servers_limit():
    h = _host_with(_Session())
    h._servers["s"] = mcp_host.ServerConfig(command="x", call_timeout=0.1)
    res = await h.call("s__t", {})
    assert res["ok"] is False and "did not answer within" in res["content"] and "call_timeout" in res["content"]


def test_a_servers_call_timeout_is_kept_in_the_settings_file(tmp_path, monkeypatch):
    from hearth_client import config as cfgmod
    p = tmp_path / "config.yaml"
    p.write_text("mcp_servers:\n  rag:\n    command: x\n    call_timeout: 1800\n  web:\n    command: y\n")
    monkeypatch.setattr(cfgmod, "config_path", lambda: p)
    cfg = cfgmod.load()
    assert cfg.mcp_servers["rag"].call_timeout == 1800 and cfg.mcp_servers["web"].call_timeout == 600
    cfgmod.save(cfg)
    text = p.read_text()
    assert "call_timeout: 1800" in text and text.count("call_timeout") == 1


async def test_a_dead_server_is_said_in_its_errors():
    from mcp.shared.exceptions import McpError
    from mcp.types import CONNECTION_CLOSED, ErrorData
    h = _host_with(_Session(McpError(ErrorData(code=CONNECTION_CLOSED, message="Connection closed"))))
    res = await h.call("s__t", {})
    assert res["ok"] is False and "stopped" in h.errors["s"]
    again = await h.call("s__t", {})
    assert "not connected" in again["content"] and "stopped" in again["content"]


async def test_a_tools_own_error_is_not_a_dead_server():
    h = _host_with(_Session(ValueError("bad argument")))
    res = await h.call("s__t", {})
    assert "bad argument" in res["content"] and h.errors == {} and "s" in h._sessions


# ── R11: a failed backup is shown ─────────────────────────────────────────────

def test_a_failed_backup_is_in_health(monkeypatch):
    from hearth_client import backup

    def full():
        raise OSError(28, "No space left on device")
    monkeypatch.setattr(backup, "due", full)
    with TestClient(create_app(_cfg()), base_url="http://localhost") as c:
        for _ in range(50):
            if c.get("/api/health").json()["backup_error"]:
                break
            time.sleep(0.05)
        assert "No space left" in c.get("/api/health").json()["backup_error"]


# ── R12: a bad body is a 400 with its reason ──────────────────────────────────

@pytest.mark.parametrize("method,path", [("put", "/api/voice"), ("put", "/api/chats/abc"), ("post", "/api/projects"),
                                          ("post", "/api/chat"), ("post", "/api/tutor/es/review")])
@pytest.mark.parametrize("body", [b"{not json", b"[1, 2]", b'"text"'])
def test_a_bad_body_is_a_400(method, path, body):
    c = TestClient(create_app(_cfg()), base_url="http://localhost")
    r = c.request(method.upper(), path, content=body, headers={"content-type": "application/json"})
    assert r.status_code == 400 and "body" in r.json()["error"]


# ── R10: the window's fallbacks ───────────────────────────────────────────────

def test_no_pywebview_on_linux_without_gtk_or_qt(monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(desktop.importlib.util, "find_spec", lambda name: None)
    assert desktop._webview_backend() is False


def test_the_browser_tab_does_not_block(monkeypatch):
    monkeypatch.setattr(desktop, "_webview_backend", lambda: False)
    monkeypatch.setattr(desktop, "_app_mode_browser", lambda: None)
    opened = []
    monkeypatch.setattr(desktop.webbrowser, "open", lambda url: opened.append(url) or True)
    assert desktop.open_window("http://127.0.0.1:1/") == 0 and opened
    monkeypatch.setattr(desktop.webbrowser, "open", lambda url: False)
    assert desktop.open_window("http://127.0.0.1:1/") == 1


def test_a_browser_that_fails_at_once_falls_back_to_a_tab(monkeypatch, tmp_path):
    monkeypatch.setattr(desktop, "_webview_backend", lambda: False)
    monkeypatch.setattr(desktop, "_app_mode_browser", lambda: [sys.executable, "-c", "raise SystemExit(3)", "--"])
    opened = []
    monkeypatch.setattr(desktop.webbrowser, "open", lambda url: opened.append(url) or True)
    assert desktop.open_window("http://127.0.0.1:1/") == 0 and opened

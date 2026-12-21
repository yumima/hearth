"""ComfyUI is started with hearth's Host check, which refuses a rebound name.

The check runs inside ComfyUI (aiohttp), which this environment doesn't have;
it is loaded here against stand-ins for aiohttp's web module and ComfyUI's
server, and was checked against a real ComfyUI by hand (403 for a foreign Host
and Origin, 200 for 127.0.0.1)."""

from __future__ import annotations

import json
import asyncio
import importlib
import sys
import types

import pytest

from hearth import comfy_supervisor


@pytest.fixture
def guard(monkeypatch):
    added = []
    web = types.SimpleNamespace(middleware=lambda f: f, Request=object,
                                Response=lambda status=200, text="": ("response", status))
    aiohttp = types.ModuleType("aiohttp")
    aiohttp.web = web
    server = types.ModuleType("server")
    server.PromptServer = types.SimpleNamespace(
        instance=types.SimpleNamespace(app=types.SimpleNamespace(middlewares=added)))
    monkeypatch.setitem(sys.modules, "aiohttp", aiohttp)
    monkeypatch.setitem(sys.modules, "server", server)
    sys.modules.pop("hearth.comfy_host_guard", None)
    mod = importlib.import_module("hearth.comfy_host_guard")
    assert added == [mod.hearth_host_guard]
    return mod


@pytest.mark.parametrize("host, ok", [
    ("127.0.0.1:8188", True), ("localhost:8188", True), ("[::1]:8188", True), ("LOCALHOST", True),
    ("evil.example:8188", False), ("127.0.0.1.evil.example", False), ("", False), ("[::2]:8188", False),
])
def test_only_this_machines_names_get_through(guard, host, ok):
    request = types.SimpleNamespace(headers={"Host": host} if host else {})
    got = asyncio.run(guard.hearth_host_guard(request, lambda r: _done()))
    assert (got == "handled") is ok, (host, got)


async def _done():
    return "handled"


def test_comfyui_is_found_beside_the_checkout(tmp_path, monkeypatch):
    monkeypatch.delenv("HEARTH_COMFY_DIR", raising=False)
    project = tmp_path / "anywhere" / "hearth" / "packages" / "hearth" / "pyproject.toml"
    monkeypatch.setattr(comfy_supervisor.paths, "find_in_checkout", lambda *p: project)
    comfy = tmp_path / "anywhere" / "comfyui"
    comfy.mkdir(parents=True)
    (comfy / "main.py").touch()
    assert comfy_supervisor._resolve_dir() == comfy


def test_comfyui_is_started_with_the_guard(tmp_path, monkeypatch):
    monkeypatch.setenv("HEARTH_DATA", str(tmp_path))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    cfg = comfy_supervisor.guard_config()
    node = tmp_path / "comfyui" / "custom_nodes" / "hearth_host_guard" / "__init__.py"
    assert "hearth_host_guard" in node.read_text() and "custom_nodes: custom_nodes" in cfg.read_text()
    assert json.dumps(str(tmp_path / "comfyui")) in cfg.read_text()  # quoted, as YAML (Windows' \ escaped)

    started = []
    monkeypatch.setattr(comfy_supervisor, "_resolve_dir", lambda: tmp_path)
    monkeypatch.setattr(comfy_supervisor, "_resolve_python", lambda d: "python")

    async def never_up(timeout=2.0):
        return False

    monkeypatch.setattr(comfy_supervisor, "_is_up", never_up)
    monkeypatch.setattr(comfy_supervisor.subprocess, "Popen", lambda cmd, **k: started.append(cmd) or (_ for _ in ()).throw(OSError()))
    assert asyncio.run(comfy_supervisor.ensure_up()) is False
    assert started and started[0][started[0].index("--extra-model-paths-config") + 1] == str(cfg)


def test_a_configured_network_name_is_let_through(monkeypatch):
    monkeypatch.setenv("HEARTH_COMFY_HOSTS", "192.168.1.5, gpu-box")
    added = []
    web = types.SimpleNamespace(middleware=lambda f: f, Request=object,
                                Response=lambda status=200, text="": ("response", status))
    aiohttp = types.ModuleType("aiohttp")
    aiohttp.web = web
    server = types.ModuleType("server")
    server.PromptServer = types.SimpleNamespace(
        instance=types.SimpleNamespace(app=types.SimpleNamespace(middlewares=added)))
    monkeypatch.setitem(sys.modules, "aiohttp", aiohttp)
    monkeypatch.setitem(sys.modules, "server", server)
    sys.modules.pop("hearth.comfy_host_guard", None)
    mod = importlib.import_module("hearth.comfy_host_guard")
    for host, ok in (("192.168.1.5:8188", True), ("gpu-box:8188", True), ("evil.example", False)):
        got = asyncio.run(mod.hearth_host_guard(types.SimpleNamespace(headers={"Host": host}), lambda r: _done()))
        assert (got == "handled") is ok, host


def test_a_guard_that_is_not_there_is_noticed(monkeypatch, caplog):
    import httpx

    class Client:
        def __init__(self, **k):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def get(self, url, headers=None):
            return httpx.Response(200)  # answers a foreign Host: unguarded

    monkeypatch.setattr(comfy_supervisor.httpx, "AsyncClient", Client)
    monkeypatch.setattr(comfy_supervisor, "_guarded", None)
    asyncio.run(comfy_supervisor._check_guard())
    assert comfy_supervisor.guarded() is False and "DNS rebinding" in caplog.text


def test_an_unwritable_guard_means_no_comfyui(tmp_path, monkeypatch):
    monkeypatch.setattr(comfy_supervisor, "_resolve_dir", lambda: tmp_path)
    monkeypatch.setattr(comfy_supervisor, "_resolve_python", lambda d: "python")

    async def never_up(timeout=2.0):
        return False

    def no_write():
        raise PermissionError("read-only")

    monkeypatch.setattr(comfy_supervisor, "_is_up", never_up)
    monkeypatch.setattr(comfy_supervisor, "guard_config", no_write)
    monkeypatch.setattr(comfy_supervisor.subprocess, "Popen", lambda *a, **k: pytest.fail("started unguarded"))
    assert asyncio.run(comfy_supervisor.ensure_up()) is False


def test_the_cli_prints_the_flag(tmp_path, monkeypatch, capsys):
    from hearth import cli
    monkeypatch.setenv("HEARTH_DATA", str(tmp_path))
    assert cli.main(["comfyui-guard"]) == 0
    out = capsys.readouterr().out.strip()
    assert out.startswith("--extra-model-paths-config ") and (tmp_path / "comfyui" / "extra_paths.yaml").exists()

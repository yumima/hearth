"""CLI command-surface dispatch + config save/load roundtrip."""

from __future__ import annotations

import pytest

from hearth_client import config as cfgmod
from hearth_client.cli import build_parser


def _d(argv):
    a = build_parser().parse_args(argv)
    return a.func.__name__, getattr(a, "action", None)


def test_bare_opens_window():
    assert _d([])[0] == "cmd_open"


def test_command_dispatch():
    assert _d(["setup"])[0] == "cmd_setup"
    assert _d(["status"])[0] == "cmd_status"
    assert _d(["doctor"])[0] == "cmd_doctor"
    assert _d(["models"])[0] == "cmd_models"
    assert _d(["serve"])[0] == "cmd_serve"
    assert _d(["config"]) == ("cmd_config", "show")
    assert _d(["config", "edit"]) == ("cmd_config", "edit")
    assert _d(["mcp", "list"]) == ("cmd_mcp", "list")
    assert _d(["mcp", "enable", "fs"]) == ("cmd_mcp", "enable")
    assert _d(["provider", "use", "openai"]) == ("cmd_provider", "use")
    assert _d(["install"])[0] == "cmd_install"
    assert _d(["uninstall"])[0] == "cmd_uninstall"


@pytest.mark.parametrize("argv", [["bogus"], ["mcp", "bogus"], ["mcp"], ["provider"]])
def test_invalid_commands_rejected(argv):
    with pytest.raises(SystemExit):
        build_parser().parse_args(argv)


def test_config_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    from hearth_client.mcp_host import ServerConfig

    cfg = cfgmod.Config()
    cfg.provider = "hearth"
    cfg.model = "qwen3:8b"
    cfg.mcp_servers = {"fs": ServerConfig(command="npx", args=["-y", "srv", "/home"],
                                          enabled=True, auto_approve=["read_*"])}
    path = cfgmod.save(cfg)
    assert path.exists()

    loaded = cfgmod.load()
    assert loaded.provider == "hearth" and loaded.model == "qwen3:8b"
    s = loaded.mcp_servers["fs"]
    assert s.command == "npx" and s.enabled is True and s.auto_approve == ["read_*"]


def test_a_busy_port_is_refused_at_once_and_named(tmp_path):
    """A port another program holds must fail the start in a moment with words the
    person can act on — not a silent wait (2026-12-19: a stray http.server on 8765)."""
    import socket

    import pytest

    from hearth_client import cli

    other = socket.socket()
    other.bind(("127.0.0.1", 0))
    other.listen()
    port = other.getsockname()[1]
    try:
        with pytest.raises(OSError) as e:
            cli._bind("127.0.0.1", [], port)
        assert f"port {port} on 127.0.0.1 is already in use" in e.value.strerror
        assert "config edit" in e.value.strerror
    finally:
        other.close()
    log = tmp_path / "log"
    log.write_text("old run\n[hearth client] port 1 is already in use\n\n")
    assert cli._last_line(log, 0) == "port 1 is already in use"
    assert cli._last_line(log, log.stat().st_size) == ""

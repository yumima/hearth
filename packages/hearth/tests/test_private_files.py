"""What hearth writes is its owner's: config, logs, the folders it trusts, the
chats. And an API key stays out of the process list."""

from __future__ import annotations

import os
import stat

import pytest

from hearth import cli, config as cfgmod, paths

posix = pytest.mark.skipif(os.name != "posix", reason="POSIX permissions")


def _mode(p):
    return stat.S_IMODE(p.stat().st_mode)


@pytest.fixture
def engine_umask(monkeypatch):
    """make_private changes the process's umask: given back after the test."""
    old = os.umask(0o022)
    monkeypatch.setattr(paths, "_child_umask", None)
    yield
    os.umask(old)


@posix
def test_the_engine_makes_its_folder_private(tmp_path, monkeypatch, engine_umask):
    home = tmp_path / "h"
    home.mkdir()
    home.chmod(0o775)
    for name in ("hearth.log", "config.yaml", "ollama.log.1", "notes.sh"):
        (home / name).write_text("x")
        os.chmod(home / name, 0o664)
    monkeypatch.setenv("HEARTH_HOME", str(home))
    monkeypatch.setenv("HEARTH_CONFIG", str(tmp_path / "conf" / "config.yaml"))
    (tmp_path / "conf").mkdir()
    (tmp_path / "conf" / "trusted.json").write_text("[]")
    os.chmod(tmp_path / "conf" / "trusted.json", 0o644)
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    paths.make_private()
    for name in ("hearth.log", "config.yaml", "ollama.log.1"):
        assert _mode(home / name) == 0o600, name
    assert _mode(home / "notes.sh") == 0o664  # not hearth's
    assert _mode(home) == 0o775  # a folder named by HEARTH_HOME keeps its mode: it may be shared
    assert _mode(tmp_path / "conf" / "trusted.json") == 0o600  # HEARTH_CONFIG's folder too
    (home / "new.log").write_text("x")
    assert _mode(home / "new.log") == 0o600  # what it writes from now on


@posix
def test_what_the_engine_starts_keeps_the_umask_it_had(engine_umask, monkeypatch, tmp_path):
    from hearth import procs
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    monkeypatch.setenv("HEARTH_HOME", str(tmp_path / "h"))
    paths.make_private()
    assert procs.own_group()["umask"] == 0o022
    import subprocess
    out = subprocess.run(["sh", "-c", "umask"], capture_output=True, text=True, **procs.own_group()).stdout
    assert out.strip() in ("0022", "022")


@posix
def test_written_private_from_the_first_byte(tmp_path, monkeypatch):
    seen = []
    real = os.open

    def watch(path, flags, mode=0o777, *a, **k):
        seen.append(mode)
        return real(path, flags, mode, *a, **k)

    monkeypatch.setattr(os, "open", watch)
    old = os.umask(0o022)
    try:
        paths.write_private(tmp_path / "trusted.json", "[]")
    finally:
        os.umask(old)
    assert seen == [0o600] and _mode(tmp_path / "trusted.json") == 0o600


@posix
def test_a_saved_config_is_the_owners(tmp_path):
    cfg = cfgmod.default_config()
    cfg.path = tmp_path / "config.yaml"
    cfgmod.save(cfg)
    assert _mode(cfg.path) == 0o600


def test_the_key_can_come_from_the_environment(monkeypatch, capsys):
    import argparse
    monkeypatch.setenv("HEARTH_API_KEY", "from-env")
    assert cli._api_key(argparse.Namespace(api_key=None, unsafe_bind=True)) == "from-env"
    assert capsys.readouterr().err == ""
    assert cli._api_key(argparse.Namespace(api_key="on-the-line", unsafe_bind=True)) == "on-the-line"
    assert "HEARTH_API_KEY" in capsys.readouterr().err
    # a loopback engine: hearth's own tools send no key, so none is asked for
    assert cli._api_key(argparse.Namespace(api_key=None, unsafe_bind=False)) is None
    monkeypatch.delenv("HEARTH_API_KEY")
    assert cli._api_key(argparse.Namespace(api_key=None, unsafe_bind=True)) is None


@pytest.mark.parametrize("token, ok", [("secret", True), ("secre", False), ("secretx", False), ("sécret", False), ("", False)])
def test_the_key_is_checked_exactly(token, ok):
    from fastapi.testclient import TestClient

    from hearth.app import create_app
    from tests.test_routes import FakeBackend

    app = create_app(cfgmod.default_config(), backends_override={"ollama": FakeBackend()},
                     allow_any_host=True, api_key="secret")
    r = TestClient(app).get("/v1/models", headers={"Authorization": f"Bearer {token}".encode("latin-1")} if token else {})
    assert (r.status_code != 401) is ok, (token, r.status_code)

"""5.13: per-client API tokens."""

import sys

from fastapi.testclient import TestClient

from hearth import cli, tokens
from hearth import config as cfgmod
from hearth.app import create_app


def test_tokens_are_per_client_and_off_until_required(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("HEARTH_HOME", str(tmp_path))
    tokens._cache = None
    c = TestClient(create_app(cfgmod.default_config()), base_url="http://localhost")
    assert c.get("/admin/roles").status_code == 200  # (off: as before)
    assert cli.main(["token", "add", "finterm"]) == 0
    t = capsys.readouterr().out.strip()
    assert t.startswith("hth_") and (tmp_path / "tokens" / "finterm").read_text().strip() == t
    assert sys.platform == "win32" or ((tmp_path / "tokens" / "finterm").stat().st_mode & 0o077) == 0
    assert t not in (tmp_path / "tokens" / "tokens.json").read_text()  # (only its hash is kept)
    assert cli.main(["token", "add", "hearth"]) == 2 and cli.main(["token", "add", "Bad Name"]) == 2
    assert cli.main(["token", "require", "on"]) == 0
    assert c.get("/admin/roles").status_code == 401
    assert c.get("/admin/health").status_code in (200, 503)  # (a probe needs none)
    assert c.get("/admin/roles", headers={"Authorization": f"Bearer {t}"}).status_code == 200
    assert c.get("/admin/roles", headers=tokens.own_header()).status_code == 200  # (hearth's own)
    assert c.get("/admin/roles", headers={"Authorization": "Bearer hth_nope"}).status_code == 401
    assert cli.main(["token", "remove", "finterm"]) == 0
    assert c.get("/admin/roles", headers={"Authorization": f"Bearer {t}"}).status_code == 401
    assert cli.main(["token", "require", "off"]) == 0 and c.get("/admin/roles").status_code == 200
    assert tokens.own_header() == {}


def test_a_damaged_store_is_closed_not_open(tmp_path, monkeypatch):
    monkeypatch.setenv("HEARTH_HOME", str(tmp_path))
    tokens._cache = None
    (tmp_path / "tokens").mkdir()
    (tmp_path / "tokens" / "tokens.json").write_text("{nope")
    assert tokens.required() and tokens.who("anything") is None


def test_a_damaged_store_is_never_written_over(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("HEARTH_HOME", str(tmp_path))
    tokens._cache = None
    (tmp_path / "tokens").mkdir()
    (tmp_path / "tokens" / "tokens.json").write_text("{nope")
    assert tokens.own_header() == {}
    assert cli.main(["token", "add", "x"]) == 2 and "can't be read" in capsys.readouterr().err
    assert (tmp_path / "tokens" / "tokens.json").read_text() == "{nope"
    assert cli.main(["token", "remove", "hearth"]) == 2


def test_where_a_provider_is():
    assert cli._where("http://nas:8000/v1") == "local" and cli._where("http://100.101.1.2/v1") == "local"
    assert cli._where("http://localhost.evil.com/v1") == "off" and cli._where("http://[::ffff:8.8.8.8]/v1") == "off"

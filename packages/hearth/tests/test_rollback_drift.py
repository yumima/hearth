"""hearth status says what differs from the defaults and whether each model is
the build hearth tested; hearth model rollback puts the roles back."""

from __future__ import annotations

import yaml

from hearth import cli, config as cfgmod


def _cfg(tmp_path, monkeypatch):
    p = tmp_path / "config.yaml"
    monkeypatch.setenv("HEARTH_CONFIG", str(p))
    cfg = cfgmod.default_config()
    cfg.path = p
    cfgmod.save(cfg)
    return cfg, p


def _quiet(monkeypatch):
    import httpx
    monkeypatch.setattr(cli, "_model_builds", lambda cfg: [])
    monkeypatch.setattr(cli, "_admin_base", lambda cfg: "http://127.0.0.1:1")

    def down(*a, **k):
        raise httpx.ConnectError("down")

    monkeypatch.setattr(httpx, "post", down)
    monkeypatch.setattr(httpx, "put", down)


def test_a_change_of_several_roles_is_rolled_back_whole_and_the_rollback_undone(tmp_path, monkeypatch, capsys):
    cfg, p = _cfg(tmp_path, monkeypatch)
    _quiet(monkeypatch)
    before = {n: r.model for n, r in cfg.roles.items()}
    monkeypatch.setattr(cli, "_ensure_ollama", lambda cfg: None)  # (what is here is not known)
    assert cli.main(["model", "use", "other:1b", "--for", "primary_chat", "--for", "coding"]) == 0
    assert cli.main(["model", "rollback"]) == 0
    assert {n: r.model for n, r in cfgmod.load().roles.items()} == before
    assert "applies when it starts" in capsys.readouterr().out
    assert cli.main(["model", "rollback"]) == 0
    now = cfgmod.load().roles
    assert now["primary_chat"].model == now["coding"].model == "other:1b"


def test_a_role_the_change_added_is_taken_away(tmp_path, monkeypatch):
    cfg, p = _cfg(tmp_path, monkeypatch)
    _quiet(monkeypatch)
    cfg.roles.pop("vision", None)
    cfgmod.save(cfg)
    cfgmod.remember_roles(cfg)
    cfg.roles["vision"] = cfgmod.RoleBinding(model="seeing:1b", backend="ollama")
    cfgmod.save(cfg)
    assert cli.main(["model", "rollback"]) == 0
    assert "vision" not in cfgmod.load().roles


def test_nothing_to_roll_back(tmp_path, monkeypatch, capsys):
    _cfg(tmp_path, monkeypatch)
    assert cli.main(["model", "rollback"]) == 1 and "nothing to roll back" in capsys.readouterr().out


def test_a_provider_that_is_gone_is_said(tmp_path, monkeypatch, capsys):
    cfg, p = _cfg(tmp_path, monkeypatch)
    _quiet(monkeypatch)
    cfg.backends["cloud"] = cfgmod.Backend(name="cloud", type="openai", base_url="https://x.example/v1")
    cfg.roles["primary_chat"] = cfgmod.RoleBinding(model="big", backend="cloud")
    cfgmod.save(cfg)
    cfgmod.remember_roles(cfg)
    cfg.roles["primary_chat"] = cfgmod.RoleBinding(model="small", backend="ollama")
    del cfg.backends["cloud"]
    cfgmod.save(cfg)
    assert cli.main(["model", "rollback"]) == 1 and "cloud" in capsys.readouterr().err


def test_a_broken_file_is_said_not_a_traceback(tmp_path, monkeypatch, capsys):
    cfg, p = _cfg(tmp_path, monkeypatch)
    cfgmod.previous_roles_path(p).write_text("roles: [unclosed")
    assert cli.main(["model", "rollback"]) == 1 and "can't be read" in capsys.readouterr().out
    cfgmod.previous_roles_path(p).write_text("- a\n- b\n")
    assert cli.main(["model", "rollback"]) == 1


def test_drift_names_what_differs_and_marks_the_risky():
    cfg = cfgmod.default_config()
    assert cfgmod.drift(cfg) == []
    cfg.search.allow_localhost = True
    cfg.search.max_tool_rounds = 9
    got = {k: risky for k, live, d, risky in cfgmod.drift(cfg)}
    assert got == {"search.allow_localhost": True, "search.max_tool_rounds": False}


def test_a_model_that_is_not_the_tested_build_is_said(monkeypatch):
    import httpx

    from hearth import catalog
    cfg = cfgmod.default_config()
    model = cfg.roles["primary_chat"].model
    want = catalog.digest_of(model)

    class R:
        def __init__(self, digest):
            self.digest = digest

        def json(self):
            return {"models": [{"name": model if ":" in model else model + ":latest", "digest": self.digest}]}

    monkeypatch.setattr(httpx, "get", lambda url, timeout=None: R(want))
    assert any("✓" in line for line in cli._model_builds(cfg)) or not want
    monkeypatch.setattr(httpx, "get", lambda url, timeout=None: R("f" * 64))
    if want:
        assert any("not the build hearth tested" in line for line in cli._model_builds(cfg))

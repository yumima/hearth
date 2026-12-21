"""`hearth update ollama`: a newer Ollama than hearth came with, and back."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from hearth import cli, install, ollama_supervisor, ollama_update, paths
from hearth import config as cfgmod
from hearth.provision import Problem

PINS = json.loads((Path(__file__).resolve().parents[3] / "installer" / "pins.json").read_text())["ollama"]


@pytest.fixture
def world(tmp_path, monkeypatch):
    """An installed hearth with Ollama 0.40.21; `w.answers`: what its chat model says with the version that runs."""
    monkeypatch.setenv("HEARTH_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("HEARTH_DATA", str(tmp_path / "data"))
    monkeypatch.delenv("HEARTH_OLLAMA_BIN", raising=False)
    monkeypatch.setattr(ollama_supervisor.paths, "find_in_checkout", lambda *p: None)
    monkeypatch.setattr(ollama_supervisor, "which", lambda n: None)

    class W:
        cfg = cfgmod.load()
        answers = {"0.40.21": "hi", "0.40.25": "hi"}
        runs, restarts, said, starts = "0.40.21", [], [], True

        def restart(self):
            self.runs = paths.ollama_version() if self.starts or not self.restarts else self.runs
            self.restarts.append(paths.ollama_version())
            return 0

        def update(self, version="0.40.25"):
            ollama_update.update(self.cfg, install.Release({"ollama": {"version": version, "archives": {}}}, ""),
                                 self.restart, self.said.append)
    w = W()
    w.restarts, w.said = [], []

    def put(version):
        exe = paths.data_dir() / "ollama" / version / install.exe("ollama")
        exe.parent.mkdir(parents=True, exist_ok=True)
        exe.write_text("")
        return version

    put("0.40.21")
    (paths.data_dir() / "current.json").write_text('{"version": "1", "ollama": "0.40.21"}')
    monkeypatch.setattr(install, "get_ollama", lambda rel, hw, say: put(rel.data["ollama"]["version"]))
    monkeypatch.setattr(ollama_update, "_ours", lambda cfg: None)
    model = w.cfg.roles["primary_chat"].model

    def get(url, **kw):
        return httpx.Response(200, json={"version": w.runs} if url.endswith("/api/version") else {"models": [{"name": model}]})

    def post(url, **kw):
        text = w.answers[w.runs]
        return httpx.Response(200, json={"choices": [{"message": {"content": text}}]}) if text is not None else \
            httpx.Response(500, json={"error": "CUDA error: too many resources requested for launch"})

    monkeypatch.setattr(ollama_update.httpx, "get", get)
    monkeypatch.setattr(ollama_update.httpx, "post", post)
    monkeypatch.setattr(ollama_update.time, "monotonic", iter(range(0, 10**6, 20)).__next__)
    return w


def _there():
    return sorted(p.name for p in (paths.data_dir() / "ollama").iterdir() if p.is_dir())


def test_a_newer_one_is_run_and_back(world):
    world.update()
    assert world.runs == "0.40.25" and "0.40.25" in world.said[-1]
    assert "0.40.25" in ollama_supervisor.ollama_binary()
    assert _there() == ["0.40.21", "0.40.25"]  # the one it came with stays
    ollama_update.rollback(world.cfg, world.restart, world.said.append)
    assert world.runs == "0.40.21" and _there() == ["0.40.21"]
    with pytest.raises(Problem, match="nothing to go back"):
        ollama_update.rollback(world.cfg, world.restart, world.said.append)


@pytest.mark.parametrize("answer", [None, ""])
def test_one_the_chat_model_does_not_answer_with_is_taken_back(world, answer):
    """As 0.40.23 to 0.40.25 with a GTX 10 (ollama/ollama#20619)."""
    world.answers["0.40.25"] = answer
    with pytest.raises(Problem, match="back on the Ollama it had"):
        world.update()
    assert world.runs == "0.40.21" and world.restarts == ["0.40.25", "0.40.21"]
    assert _there() == ["0.40.21"]  # 2.6 GB nobody uses


def test_one_that_does_not_start_is_taken_back(world):
    world.starts = False
    world.restarts.append("x")
    with pytest.raises(Problem, match="did not start"):
        world.update()
    assert paths.ollama_version() == "0.40.21"


def test_ctrl_c_in_the_middle_goes_back(world, monkeypatch):
    def stopped(*a):
        raise KeyboardInterrupt
    monkeypatch.setattr(ollama_update, "_check", stopped)
    with pytest.raises(KeyboardInterrupt):
        world.update()
    assert world.runs == paths.ollama_version() == "0.40.21"


def test_a_hearth_that_comes_with_a_newer_one_runs_that(world):
    world.update()
    (paths.data_dir() / "ollama" / "0.40.27").mkdir()
    (paths.data_dir() / "current.json").write_text('{"version": "2", "ollama": "0.40.27", "previous": {"version": "1", "ollama": "0.40.21"}}')
    assert paths.ollama_version() == "0.40.27"
    install._tidy()
    assert _there() == ["0.40.21", "0.40.27"] and not paths.chosen_ollama().exists()


def test_one_that_is_not_hearths_is_left_alone(tmp_path, monkeypatch):
    monkeypatch.setenv("HEARTH_HOME", str(tmp_path))
    cfg = cfgmod.load()
    monkeypatch.setattr(ollama_supervisor, "is_up", lambda url: True)
    with pytest.raises(Problem, match="not started by hearth"):
        ollama_update._ours(cfg)
    monkeypatch.setenv("HEARTH_OLLAMA_BIN", "/x")
    with pytest.raises(Problem, match="HEARTH_OLLAMA_BIN"):
        ollama_update._ours(cfg)


def _github(monkeypatch, **changes):
    assets = [{"name": n, "size": 5, "digest": "sha256:" + "a" * 64, "browser_download_url": f"https://github.com/x/{n}"}
              for n in ollama_update.FILES.values()]
    data = {"tag_name": "v0.50.1", "assets": assets, **changes}
    monkeypatch.setattr(ollama_update.httpx, "get", lambda *a, **k: httpx.Response(200, json=data))


def test_what_its_makers_publish(monkeypatch):
    from hearth.hardware import Gpu, Hardware

    _github(monkeypatch)
    hw = Hardware("linux", "x86_64")
    hw.gpus = [Gpu("amd", "x", 16384, None, None, "rocm")]
    version, files = ollama_update.latest().ollama(hw)
    assert version == "0.50.1" and [f["url"].rsplit("/", 1)[1] for f in files] == [
        "ollama-linux-amd64.tar.zst", "ollama-linux-amd64-rocm.tar.zst"] and files[0]["sha256"] == "a" * 64
    for bad in ({"assets": []}, {"tag_name": "../../x"}):
        _github(monkeypatch, **bad)
        with pytest.raises(Problem, match="not complete"):
            ollama_update.latest()


def test_the_files_are_those_hearth_comes_with():
    assert {k: v[0]["url"].rsplit("/", 1)[1] for k, v in PINS["archives"].items()} == ollama_update.FILES


def test_on_the_command_line(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("HEARTH_HOME", str(tmp_path))
    monkeypatch.setattr(cli, "_restarter", lambda cfg, args: None)
    monkeypatch.setattr(ollama_update, "running", lambda cfg: "0.40.21")
    monkeypatch.setattr(ollama_update, "update", lambda *a: pytest.fail("nobody said yes"))
    monkeypatch.setattr("builtins.input", lambda q: "n")
    monkeypatch.setattr(cli.hardware, "probe", lambda: __import__("hearth.hardware").hardware.Hardware("linux", "x86_64"))
    _github(monkeypatch)
    assert cli.main(["update", "ollama", "--check"]) == 0 and "0.50.1 is available (you have 0.40.21)" in capsys.readouterr().out
    assert cli.main(["update", "ollama"]) == 0
    monkeypatch.setattr(ollama_update, "running", lambda cfg: "0.50.1")
    assert cli.main(["update", "ollama"]) == 0 and "is the latest" in capsys.readouterr().out


def test_a_hearth_that_cannot_be_started_again_is_told_before_the_download(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("HEARTH_HOME", str(tmp_path))
    monkeypatch.setattr(cli, "_has_service", lambda: False)
    monkeypatch.setattr(ollama_update, "latest", lambda: pytest.fail("looked for a newer one"))
    for pid, answers, how in ((7, None, []), (7, "hearth/1", ["--unsafe-bind"]), (None, "hearth/1", [])):
        monkeypatch.setattr(cli, "_engine_pid", lambda pid=pid: (pid, "pidfile"))
        monkeypatch.setattr(cli, "_gateway_identity", lambda cfg, a=answers: a)
        monkeypatch.setattr(cli.procs, "argv", lambda pid, how=how: ["hearth", "serve", *how])
        assert cli.main(["update", "ollama"]) == 1 and "End it" in capsys.readouterr().err


def test_without_a_console(monkeypatch):
    monkeypatch.setattr(cli, "cmd_status", lambda args: 0)
    monkeypatch.setattr(cli.sys, "stdout", None)  # hearthw, at login on Windows
    assert cli.main(["status"]) == 0

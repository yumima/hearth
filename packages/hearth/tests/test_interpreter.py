"""The code interpreter (5.4)."""

import pytest

from hearth import interpreter as interp

pytestmark = pytest.mark.skipif(not interp.available(), reason="needs bubblewrap")


def test_it_runs_confined_and_keeps_a_sessions_files(tmp_path, monkeypatch):
    monkeypatch.setenv("HEARTH_HOME", str(tmp_path / "hh"))
    monkeypatch.setattr(interp.paths, "data_dir", lambda: tmp_path / "data")
    code = (
        "import os, socket\n"
        f"print(os.path.exists({__file__!r}), os.getcwd())\n"
        "open('out.csv', 'w').write('a,b\\n1,2\\n')\n"
        "try:\n"
        "    socket.create_connection(('1.1.1.1', 80), timeout=2); print('NET')\n"
        "except OSError as e:\n"
        "    print('no net')\n"
        "print(os.environ.get('HOME'), 'SECRET' in os.environ)\n")
    monkeypatch.setenv("SECRET", "x")
    r = interp.run_code(code, "chat1")
    assert r["exit"] == 0, r["stderr"]
    assert "False /tmp/work" in r["stdout"]  # (the person's files: not there) and "no net" in r["stdout"] and "NET\n" not in r["stdout"]
    assert "/tmp/work False" in r["stdout"]
    assert [f["name"] for f in r["files"]] == ["out.csv"] and r["files"][0]["url"] == "/v1/files/chat1/out.csv"
    again = interp.run_code("print(open('out.csv').read())", "chat1")
    assert "1,2" in again["stdout"] and again["files"] == []  # (there from before; nothing new written)
    assert interp.file_path("chat1", "out.csv").read_text() == "a,b\n1,2\n"
    assert interp.file_path("chat1", "../x") is None and interp.file_path("../etc", "passwd") is None
    assert "files written" in interp.as_result(r)


def test_limits_hold(tmp_path, monkeypatch):
    monkeypatch.setattr(interp.paths, "data_dir", lambda: tmp_path / "data")
    r = interp.run_code("x = bytearray(3 * 1024**3)", None)
    assert r["exit"] != 0 and "MemoryError" in r["stderr"]
    r = interp.run_code("import time; time.sleep(5)", None, timeout=1)
    assert r["exit"] == 124 and "stopped after 1 s" in r["stderr"]
    assert "run_python" == interp.tool_spec()["function"]["name"]


def test_a_chat_gets_run_python_only_when_it_asks(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from hearth import config as cfgmod
    from hearth.app import create_app
    from tests.test_routes import FakeBackend, _tool_names
    monkeypatch.setattr(interp.paths, "data_dir", lambda: tmp_path / "data")

    def chat(**body):
        b = FakeBackend()
        app = create_app(cfgmod.default_config(), backends_override={"ollama": b})
        c = TestClient(app, base_url="http://localhost")
        r = c.post("/v1/chat/completions", json={"model": "primary_chat", "messages": [{"role": "user", "content": "hi"}], **body})
        assert r.status_code == 200
        return b, c
    b, _ = chat()
    assert "run_python" not in _tool_names(b) and "code_interpreter" not in b.last_payload
    b, c = chat(code_interpreter=True, interpreter_session="chat9")
    assert _tool_names(b) == ["run_python"] and "interpreter_session" not in b.last_payload
    assert interp.argv_hides(interp.paths.data_dir())
    interp.run_code("open('r.txt','w').write('hi')", "chat9")
    assert [f["name"] for f in c.get("/v1/files/chat9").json()["files"]] == ["r.txt"]
    got = c.get("/v1/files/chat9/r.txt")
    assert got.text == "hi" and "attachment" in got.headers["content-disposition"]
    assert c.get("/v1/files/chat9/..%2Fx").status_code == 404 and c.get("/v1/files/a.b").status_code == 400


def test_what_a_run_cannot_do_to_the_disk_or_the_server(tmp_path, monkeypatch):
    if not interp.available():
        pytest.skip("no bwrap")
    monkeypatch.setattr(interp.paths, "data_dir", lambda: tmp_path / "data")
    monkeypatch.setattr(interp, "FOLDER_BYTES", 3 * 1024**2)
    r = interp.run_code("for i in range(20): open(f'f{i}.bin','wb').write(b'0'*1024*1024)", "s1")
    assert r["files"] == [] and ("removed" in r["stderr"] or "passed" in r["stderr"])
    assert interp.listing("s1") == []
    interp.run_code("import os; os.symlink('/nonexistent','x'); os.symlink('/etc/hostname','y'); open('ok.txt','w').write('1')", "s1")
    assert [f["name"] for f in interp.listing("s1")] == ["ok.txt"]
    assert interp.open_file("s1", "y") is None and interp.open_file("s1", "ok.txt") is not None
    assert interp._SESSION.match("chat\n") is None
    # hearth's own folders are hidden, wherever they are
    r = interp.run_code(f"import os; print(os.listdir({str(tmp_path / 'data')!r}))", None)
    assert r["exit"] != 0 or "interpreter" not in r["stdout"]


def test_a_python_reached_through_links_in_hidden_folders_runs(tmp_path, monkeypatch):
    # uv's venvs: python -> python3.12 -> ~/.local/share/uv/python/cpython-3.12-…/bin/python3.12,
    # that folder a link to cpython-3.12.N-…: each link must be there inside, or nothing starts
    import os
    import subprocess
    import sys
    monkeypatch.setattr(interp.paths, "data_dir", lambda: tmp_path / "data")
    real = os.path.realpath(sys.executable)
    alias = tmp_path / "cpython-alias"
    alias.symlink_to(os.path.dirname(os.path.dirname(real)))
    subprocess.run([str(alias / "bin" / os.path.basename(real)), "-m", "venv", "--without-pip", str(tmp_path / "venv")],
                   check=True)
    monkeypatch.setenv("HEARTH_INTERPRETER_PYTHON", str(tmp_path / "venv" / "bin" / "python"))
    r = interp.run_code("import sys; print(sys.prefix)", None)
    assert r["exit"] == 0, r["stderr"]
    assert r["stdout"].strip() == str(tmp_path / "venv")
    assert "--ro-bind" not in [a for a, b in zip(interp._argv(tmp_path, interp.python()),
                                                 interp._argv(tmp_path, interp.python())[1:]) if b == "/tmp"]

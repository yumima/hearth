"""Pure-function tests for the built-in MCP servers (no backend/network needed)."""

from __future__ import annotations

import pytest

from hearth_client.mcp_servers import rag, web


def test_web_ssrf_blocks_internal_allows_public():
    for h in ["127.0.0.1", "localhost", "169.254.169.254", "192.168.1.1", "10.0.0.1", "::1", ""]:
        assert web._host_is_blocked(h) is True, h
    for h in ["8.8.8.8", "1.1.1.1"]:  # public literals — no DNS needed
        assert web._host_is_blocked(h) is False, h


def test_web_fetch_refuses_internal_and_bad_scheme():
    # Blocked hosts are refused before any connection is attempted.
    assert "refused" in web._do_fetch("http://127.0.0.1:11435/admin/version")["error"]
    assert "refused" in web._do_fetch("http://169.254.169.254/latest/meta-data/")["error"]
    assert "http(s)" in web._do_fetch("ftp://example.com/x")["error"]


def test_web_html_to_text_strips_scripts():
    assert web._html_to_text("<p>Hi <b>there</b></p><script>evil()</script>") == "Hi\nthere"


def test_rag_chunk_boundaries():
    assert rag._chunk("") == []
    assert rag._chunk("short") == ["short"]
    big = rag._chunk("word " * 600)            # well over CHUNK_CHARS
    assert len(big) >= 2
    assert all(c.strip() for c in big)         # no empty/whitespace chunks


def test_web_fetch_connects_where_the_check_said(monkeypatch):
    """DNS rebinding: a name that is public to the check and 127.0.0.1 to the
    connection must not reach what listens on loopback."""
    import socket
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    class H(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.send_header("content-length", "6")
            self.end_headers()
            self.wfile.write(b"secret")

        def log_message(self, *a):
            pass

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    real, answers = socket.getaddrinfo, ["93.184.215.14", "127.0.0.1"]

    def fake(host, *a, **k):
        name = host.decode() if isinstance(host, bytes) else str(host)
        if name.endswith(".test"):
            return real(answers.pop(0) if len(answers) > 1 else answers[0], *a, **k)
        return real(host, *a, **k)

    monkeypatch.setattr(socket, "getaddrinfo", fake)
    try:
        r = web._do_fetch(f"http://rebind.test:{srv.server_address[1]}/")
    finally:
        srv.shutdown()
    assert "secret" not in str(r) and "error" in r


def test_web_only_public_addresses():
    for h in ["100.64.1.1", "192.0.2.1", "::ffff:127.0.0.1", "fd00::1"]:
        assert web._host_is_blocked(h) is True, h


def test_rag_indexes_only_allowed_folders_and_never_hidden_ones(tmp_path, monkeypatch):
    docs, secret = tmp_path / "docs", tmp_path / "home" / ".ssh"
    (docs / ".git").mkdir(parents=True)
    secret.mkdir(parents=True)
    (docs / "notes.md").write_text("ok")
    (docs / ".env").write_text("TOKEN=x")
    (docs / ".git" / "config").write_text("x")
    (secret / "id_rsa").write_text("key")
    try:
        (docs / "link.md").symlink_to(secret / "id_rsa")
    except OSError:  # Windows without the privilege to make links
        (docs / "link.md").write_text("x")
        (docs / "link.md").unlink()
    monkeypatch.setenv("HEARTH_RAG_ROOTS", str(docs))
    roots = rag._roots()
    assert rag._allowed(docs / "notes.md", roots)
    for p in (secret, secret / "id_rsa", docs / ".env", docs / ".git" / "config", docs / "link.md", tmp_path):
        assert not rag._allowed(p, roots), p
    r = rag._do_index(str(secret))
    assert "refused" in r["error"] and str(docs) in r["error"]
    assert "refused" in rag._do_index("~/.ssh")["error"]


def test_seeded_servers_are_pinned_and_not_rooted_at_home():
    from pathlib import Path

    from hearth_client import cli
    seeds = cli._example_mcp_servers()
    for name in ("filesystem", "memory"):
        pkg = next(a for a in seeds[name].args if a.startswith("@modelcontextprotocol/"))
        assert "@" in pkg[1:], pkg  # a version
    assert str(Path.home()) not in [a.rstrip("/") for a in seeds["filesystem"].args]
    assert seeds["rag"].env["HEARTH_RAG_ROOTS"] == seeds["filesystem"].args[-1]
    assert not any(s.enabled for s in seeds.values())


def test_an_old_seed_is_upgraded_and_a_changed_one_is_not(tmp_path, monkeypatch):
    from pathlib import Path

    import yaml

    from hearth_client import config as cfgmod
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path / "home"))
    (tmp_path / "home").mkdir()
    home = str(tmp_path / "home")
    p = tmp_path / "config.yaml"
    p.write_text(yaml.safe_dump({"mcp_servers": {
        "filesystem": {"command": "npx", "args": ["-y", "@modelcontextprotocol/server-filesystem", home]},
        "memory": {"command": "npx", "args": ["-y", "@modelcontextprotocol/server-memory"]},
        "rag": {"command": "python", "args": ["-m", "hearth_client.mcp_servers.rag"]},
        "myfiles": {"command": "npx", "args": ["-y", "@modelcontextprotocol/server-filesystem", home]}}}))
    monkeypatch.setattr(cfgmod, "config_path", lambda: p)
    cfg = cfgmod.load()
    docs = str(tmp_path / "home" / "Documents")
    assert cfg.mcp_servers["filesystem"].args == ["-y", cfgmod._PINS["filesystem"], docs]
    assert Path(docs).is_dir()  # made: the file server won't start on a folder that isn't there
    assert cfg.mcp_servers["memory"].args == ["-y", cfgmod._PINS["memory"]]
    assert cfg.mcp_servers["rag"].env["HEARTH_RAG_ROOTS"] == docs
    assert cfg.mcp_servers["myfiles"].args[-1] == home  # not a seed: someone's own


def test_search_does_not_show_what_is_outside_the_bounds(tmp_path, monkeypatch):
    docs = tmp_path / "docs"
    docs.mkdir()
    monkeypatch.setenv("HEARTH_RAG_ROOTS", str(docs))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setattr(rag, "_embed", lambda texts, kind="document": [[1.0, 0.0] for _ in texts])
    con = rag._db()
    for src in (str(docs / "a.md"), str(tmp_path / "home" / ".ssh" / "config"), str(docs / ".env")):
        con.execute("INSERT INTO chunks(source,chunk_idx,text,dim,vec,mtime) VALUES(?,?,?,?,?,?)",
                    (src, 0, "t", 2, rag._pack([1.0, 0.0]), 0))
    con.commit()
    con.close()
    assert [h["source"] for h in rag._do_search("q", 10)] == [str(docs / "a.md")]


@pytest.fixture
def rag_env(tmp_path, monkeypatch):
    docs = tmp_path / "docs"
    docs.mkdir()
    monkeypatch.setenv("HEARTH_RAG_ROOTS", str(docs))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.delenv("HEARTH_CLIENT_EMBED_PREFIXES", raising=False)
    monkeypatch.setattr(rag, "EMBED_MODEL", "embedding")
    sent = []

    def fake(texts, kind="document"):
        pre = rag._prefixes().get(kind, "")
        sent.extend(pre + t for t in texts)
        return [[1.0, 0.0] for _ in texts]

    monkeypatch.setattr(rag, "_embed", fake)
    return docs, sent


def _old_rows(docs, n):
    """An index from before schemes were kept: a table with no scheme column."""
    import sqlite3
    con = sqlite3.connect(rag._db_path())
    con.execute("CREATE TABLE chunks(id INTEGER PRIMARY KEY, source TEXT, chunk_idx INTEGER, text TEXT, "
                "dim INTEGER, vec BLOB, mtime REAL)")
    con.executemany("INSERT INTO chunks(source,chunk_idx,text,dim,vec,mtime) VALUES(?,?,?,?,?,?)",
                    [(str(docs / f"old{i}.md"), 0, f"old text {i}", 2, rag._pack([0.0, 1.0]), 0) for i in range(n)])
    con.commit()
    con.close()


def test_nomic_gets_its_task_prefixes_and_old_vectors_are_made_again(rag_env):
    docs, sent = rag_env
    (docs / "a.md").write_text("the cat sat on the mat")
    _old_rows(docs, 1)
    out = rag._do_index(str(docs))
    assert "search_document: old text 0" in sent and out["remade"] == 1  # from the stored text
    assert "search_document: the cat sat on the mat" in sent
    sent.clear()
    rag._do_search("cat", 3)
    assert sent == ["search_query: cat"]  # nothing made again the second time


def test_a_search_makes_again_only_a_slice_and_compares_like_with_like(rag_env, monkeypatch):
    docs, sent = rag_env
    _old_rows(docs, 10)
    monkeypatch.setattr(rag, "REEMBED_PER_SEARCH", 4)
    monkeypatch.setattr(rag, "EMBED_BATCH", 2)
    hits = rag._do_search("q", 20)
    assert len(hits) == 4 and len([t for t in sent if t.startswith("search_document")]) == 4


def test_a_failed_batch_costs_that_batch_only(rag_env, monkeypatch):
    import httpx
    docs, sent = rag_env
    _old_rows(docs, 4)
    monkeypatch.setattr(rag, "EMBED_BATCH", 2)
    calls = []

    def flaky(texts, kind="document"):
        calls.append(texts)
        if len(calls) == 1:
            raise httpx.HTTPError("500")
        return [[1.0, 0.0] for _ in texts]

    monkeypatch.setattr(rag, "_embed", flaky)
    con = rag._db()
    assert rag._reembed(con) == 2  # the second batch kept
    assert rag._reembed(con) == 2  # and the first tried again
    con.close()


def test_without_prefixes_an_old_index_is_not_made_again(rag_env, monkeypatch):
    docs, sent = rag_env
    monkeypatch.setenv("HEARTH_CLIENT_EMBED_PREFIXES", "none")
    _old_rows(docs, 3)
    rag._do_search("q", 5)
    assert sent == ["q"]


def test_a_prefix_setting_that_is_not_known_means_none(monkeypatch, capsys):
    monkeypatch.setenv("HEARTH_CLIENT_EMBED_PREFIXES", "off")
    assert rag._prefixes() == {} and "not none or nomic" in capsys.readouterr().err

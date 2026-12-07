"""Pure-function tests for the built-in MCP servers (no backend/network needed)."""

from __future__ import annotations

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

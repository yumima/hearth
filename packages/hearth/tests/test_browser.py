"""5.15: the browser helper's browser — only the internet, acts asked first."""

from __future__ import annotations

import http.server
import socket
import threading

import pytest

from hearth import browser


def _addr(ip):
    return lambda host, port, *a, **k: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, 0))]


def test_only_the_internet(monkeypatch):
    for url in ("http://localhost:8765/", "http://127.0.0.1/", "http://192.168.1.1/", "http://printer/",
                "http://nas.local/", "file:///etc/passwd", "chrome://settings", "http://[::1]/", "http://100.100.1.1/"):
        assert browser.allowed(url), url
    monkeypatch.setattr(browser.socket, "getaddrinfo", _addr("10.0.0.5"))
    assert browser.allowed("http://rebind.example/")  # (a name with a local address)
    assert browser.resolve("rebind.example", 443)[0] is None
    monkeypatch.setattr(browser.socket, "getaddrinfo", _addr("93.184.215.14"))
    assert browser.allowed("https://example.com/x") == "" and browser.allowed("data:image/png;base64,AA")


def test_what_acts_for_the_person():
    assert browser.acts({"tag": "button", "submits": True, "form": True, "text": "Go"}) == "send a form (Go)"
    assert browser.acts({"tag": "button", "submits": True, "form": True, "get": True, "text": "Search"}) == ""
    assert browser.acts({"tag": "a", "text": "Buy now"}).startswith("press")
    assert browser.acts({"tag": "a", "text": "Next page", "href": "https://x.example/2"}) == ""
    assert browser.acts({"tag": "input", "form": True}, "enter") == "send a form"
    assert browser.acts({"tag": "input", "form": True, "get": True}, "enter") == ""
    assert browser.acts({"tag": "textarea", "editable": True}, "enter").startswith("send what was typed")
    assert browser.acts({"tag": "iframe", "frame": True, "text": "js.stripe.com"}).startswith("use something inside")


@pytest.mark.skipif(not browser.find_chrome(), reason="no Chrome or Chromium")
def test_a_page_is_read_clicked_and_its_form_found(monkeypatch):
    page = (b"<title>T</title><h1>Hello</h1><a href='/two'>Next</a><form method=post action=/sent>"
            b"<input name=q aria-label=Name><input type=password aria-label=Secret><button>Send it</button></form>")

    class H(http.server.BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            body = page if self.path == "/" else b"<title>Two</title><p>second</p>"
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    other = socket.socket()
    other.bind(("127.0.0.1", 0))
    other.listen(4)
    other.settimeout(0.5)

    def check(host, port):  # (the test's page is on this computer: that one port only)
        if host == "127.0.0.1" and port == srv.server_port:
            return socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)[0], ""
        return None, "local"
    try:
        with browser.Browser(check=check) as b:
            base = f"http://127.0.0.1:{srv.server_port}/"
            assert b.open(base).startswith("opened") and "Hello" in b.text()
            send = b.find("Send it")
            assert browser.acts(b.at(send["x"], send["y"])).startswith("send a form")
            field = b.find("Secret")
            b.click(field["x"], field["y"])
            assert b.focused().get("password")
            nxt = b.find("Next")
            assert browser.acts(b.at(nxt["x"], nxt["y"])) == ""
            assert "/two" in b.click(nxt["x"], nxt["y"]) and b.title() == "Two" and b.shot().startswith("data:image/jpeg;base64,")
            op = other.getsockname()[1]
            b.js(f"try {{ new WebSocket('ws://127.0.0.1:{op}/'); }} catch (e) {{}}; fetch('http://127.0.0.1:{op}/x').catch(() => 0); 1")
            import time
            time.sleep(1.0)
            with pytest.raises(OSError):  # (nothing reached the other port)
                other.accept()
            assert any(str(op) in r for r in b.refused)
            profile = b.profile
    finally:
        srv.shutdown()
        other.close()
    import os
    assert not os.path.exists(profile)

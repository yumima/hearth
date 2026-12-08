"""Web fetch — a local MCP server giving the agent read access to web pages.

``fetch(url)`` GETs an http(s) URL and returns its readable text (HTML tags
stripped, script/style dropped). No API key, no search provider — just retrieval
of pages/APIs the agent (on the user's behalf) asks for. The user enables it from
the Tools & Settings panel; tool calls remain deny-by-default in the host.

Run standalone over stdio:  python -m hearth_client.mcp_servers.web
"""

from __future__ import annotations

import ipaddress
import os
import re
import socket
import ssl
from html.parser import HTMLParser
from urllib.parse import urlparse

import httpcore
import anyio
import httpx
from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations

MAX_CHARS = 20000
_MAX_REDIRECTS = 5
# Allow fetching private/loopback hosts only with an explicit opt-in.
_ALLOW_PRIVATE = os.environ.get("HEARTH_CLIENT_FETCH_ALLOW_PRIVATE", "").lower() in ("1", "true", "yes")
_SKIP_TAGS = {"script", "style", "noscript", "template", "svg", "head"}


_SHARED = ipaddress.ip_network("100.64.0.0/10")  # carrier-grade NAT; Tailscale's addresses


def _address_is_blocked(addr) -> bool:
    """Only public addresses (``is_global``); ``_ALLOW_PRIVATE`` adds the user's
    own machine and networks (private, loopback, 100.64/10). Link-local (cloud
    metadata) never. On this box hearth, Ollama, ComfyUI, SearXNG, finterm and
    this window all listen on loopback."""
    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped:
        addr = addr.ipv4_mapped
    if addr.is_multicast or addr.is_unspecified or addr.is_link_local:
        return True
    if addr.is_global:
        return False
    return not (_ALLOW_PRIVATE and (addr.is_private or addr.is_loopback or addr in _SHARED))


class _Refused(Exception):
    pass


def _resolve_allowed(host: str) -> list[str]:
    """The addresses of ``host`` to connect to, if every address it has is
    allowed; raises _Refused saying why."""
    if not host:
        raise _Refused("no host")
    try:
        infos = socket.getaddrinfo(host, None, type=socket.SOCK_STREAM)
    except (socket.gaierror, UnicodeError, ValueError):
        raise _Refused(f"{host!r} could not be resolved") from None
    found: list[str] = []
    for info in infos:
        try:
            addr = ipaddress.ip_address(str(info[4][0]).split("%")[0])
        except ValueError:
            raise _Refused(f"{host!r} resolved to something that is not an address") from None
        if _address_is_blocked(addr):
            raise _Refused(f"{host!r} is not a public address on the internet")
        if str(addr) not in found:
            found.append(str(addr))
    if not found:
        raise _Refused(f"{host!r} could not be resolved")
    return found


def _host_is_blocked(host: str) -> bool:
    try:
        _resolve_allowed(host)
        return False
    except _Refused:
        return True


class _PinnedBackend(httpcore.NetworkBackend):
    """Connects only to checked addresses, from the same lookup, each in turn:
    checking a name and letting the client resolve it again is open to DNS
    rebinding (public to the check, 127.0.0.1 to the connection). TLS still
    checks the name."""

    def __init__(self) -> None:
        self._inner = httpcore.SyncBackend()

    def connect_tcp(self, host, port, timeout=None, local_address=None, socket_options=None):
        try:
            ips = _resolve_allowed(host)
        except _Refused as e:
            raise httpcore.ConnectError(f"refused: {e}") from None
        last: Exception | None = None
        for ip in ips:
            try:
                return self._inner.connect_tcp(ip, port, timeout=timeout, local_address=local_address,
                                               socket_options=socket_options)
            except (httpcore.ConnectError, httpcore.ConnectTimeout) as e:
                last = e
        raise last or httpcore.ConnectError(f"could not connect to {host!r}")

    def connect_unix_socket(self, path, timeout=None, socket_options=None):
        raise httpcore.ConnectError("refused: no unix sockets")

    def sleep(self, seconds: float) -> None:
        self._inner.sleep(seconds)


_PROXY_VARS = ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy")


def _ssl_context() -> ssl.SSLContext:
    cafile, capath = os.environ.get("SSL_CERT_FILE"), os.environ.get("SSL_CERT_DIR")
    if cafile or capath:
        return ssl.create_default_context(cafile=cafile, capath=capath)
    return httpx.create_ssl_context()


def _client(**kwargs) -> httpx.Client:
    """No proxy (it would resolve names itself), and a pool that connects only
    where the check said; if httpx changed shape, no fetch rather than an
    unguarded one."""
    transport = httpx.HTTPTransport(verify=_ssl_context())
    pool = getattr(transport, "_pool", None)
    if not isinstance(pool, httpcore.ConnectionPool) or not hasattr(pool, "_network_backend"):
        raise RuntimeError("web fetch is unavailable: this httpx/httpcore can't be guarded")
    pool._network_backend = _PinnedBackend()
    return httpx.Client(transport=transport, trust_env=False, **kwargs)


class _TextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._skip = 0
        self.parts: list[str] = []

    def handle_starttag(self, tag, attrs):
        if tag in _SKIP_TAGS:
            self._skip += 1

    def handle_endtag(self, tag):
        if tag in _SKIP_TAGS and self._skip:
            self._skip -= 1

    def handle_data(self, data):
        if not self._skip:
            t = data.strip()
            if t:
                self.parts.append(t)


def _html_to_text(html: str) -> str:
    p = _TextExtractor()
    try:
        p.feed(html)
    except Exception:
        return re.sub(r"<[^>]+>", " ", html)  # last-resort tag strip
    return re.sub(r"\n{3,}", "\n\n", "\n".join(p.parts)).strip()


def _do_fetch(url: str, max_chars: int = MAX_CHARS) -> dict:
    # Follow redirects manually so each hop's host is re-validated (a public URL
    # can 30x to http://127.0.0.1/...). httpx auto-redirects would bypass the check.
    target = url
    proxy = next((v for v in _PROXY_VARS if os.environ.get(v)), None)
    if proxy:
        return {"error": f"fetch is off: a proxy is set ({proxy}), and fetches don't go through one"}
    try:
        with _client(timeout=30.0, follow_redirects=False,
                     headers={"User-Agent": "hearth-client-fetch/0.1"}) as client:
            for _ in range(_MAX_REDIRECTS + 1):
                if not re.match(r"^https?://", target, re.I):
                    return {"error": "only http(s) URLs are allowed"}
                host = urlparse(target).hostname or ""
                try:
                    _resolve_allowed(host)
                except _Refused as e:
                    return {"error": f"refused: {e}"}
                r = client.get(target)
                if r.is_redirect and r.headers.get("location"):
                    target = str(r.url.join(r.headers["location"]))
                    continue
                break
            else:
                return {"error": "too many redirects"}
    except httpx.HTTPError as e:
        return {"error": f"fetch failed: {str(e) or type(e).__name__}"}
    ctype = r.headers.get("content-type", "")
    text = _html_to_text(r.text) if "html" in ctype.lower() else r.text.strip()
    return {"status": r.status_code, "url": str(r.url), "content_type": ctype,
            "text": text[: max(1, max_chars)], "truncated": len(text) > max_chars}


mcp = FastMCP("web")


@mcp.tool(annotations=ToolAnnotations(readOnlyHint=True, openWorldHint=True))
async def fetch(url: str, max_chars: int = MAX_CHARS) -> str:
    """Fetch a web page or HTTP API by URL and return its readable text (HTML tags
    stripped). Use to read documentation, articles, or web data. http/https only."""
    r = await anyio.to_thread.run_sync(_do_fetch, url, max_chars)  # (in a thread: fetches overlap, 3.8)
    if "error" in r:
        return r["error"]
    head = f"[{r['status']}] {r['url']} ({r['content_type']})\n\n"
    return head + r["text"] + ("\n\n…(truncated)" if r["truncated"] else "")


if __name__ == "__main__":
    mcp.run()

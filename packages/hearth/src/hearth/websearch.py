"""Live web access for the engine — search providers + page fetch.

Hearth's own answer to "the model only knows what it was trained on". This is
deliberately in the *engine*, not in a client: any consumer of /v1 can have
live data by asking ("web_search": true) without shipping its own scraper.

Provider chain (config `search.provider: auto`), in order of preference:

1. **SearXNG** — a metasearch instance on this machine: `search.searxng_url`
   if one is set, otherwise the one the installer puts in every installation
   (searxng.py starts it on the first search). First because it is the only provider that reaches Google's index, and it
   does so without a key, an account, or a third party seeing the query: it
   runs on the user's own machine and aggregates the upstream engines itself.
   Google's own Custom Search JSON API is closed to new customers and retires
   on 2027-01-01, so this is the practical route to those results.
2. **Brave Search API** — the same source Anthropic licenses for Claude's
   web_search. Clean JSON, dated results, no scraping, and far steadier than
   any scrape — but it needs a (free-tier) key, read from an env var by default
   so it never lands in config.yaml or git.
3. **Brave HTML** — scrape search.brave.com. No key, works out of the box, but
   brittle by nature (a markup change breaks it) and rate-limited in practice —
   it starts answering 429 well inside a single agent session. DuckDuckGo is
   deliberately NOT in the chain: both its lite and html endpoints answer a bot
   challenge here, so it returns zero results.
4. **Wikipedia** — always-available last resort. Not a general web index, but
   for encyclopedic questions it beats returning nothing.

Fetch keeps the SSRF guard every LLM-driven fetcher needs (a model can be
talked into requesting http://169.254.169.254/…), with an explicit opt-in for
loopback so the agent can actually diagnose the services running on this box.
"""

from __future__ import annotations

import asyncio
import html as _html
import ipaddress
import json
import os
import re
import socket
import ssl
import time
from dataclasses import dataclass
from html.parser import HTMLParser
from urllib.parse import quote_plus, urlparse

import anyio
import httpcore
import httpx

from . import searxng

# A real browser UA. Brave's HTML endpoint serves a degraded/blocked page to an
# obvious bot string; this is the difference between 58 results and zero.
_UA = ("Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) "
       "Chrome/126.0.0.0 Safari/537.36")
_BRAVE_API = "https://api.search.brave.com/res/v1/web/search"
_BRAVE_HTML = "https://search.brave.com/search"
_WIKI_API = "https://en.wikipedia.org/w/api.php"
# Wikimedia's UA policy is enforced, not advisory: it 403s both a bare tool
# string ("hearth-search/0.1") and a browser string. What it accepts is a
# descriptive name plus a contact URL, so this identifies the project rather
# than impersonating a browser like the other providers require.
_WIKI_UA = "hearth/0.1 (local AI engine; https://github.com/yumima/hearth)"

_MAX_REDIRECTS = 5
_SKIP_TAGS = {"script", "style", "noscript", "template", "svg", "head",
              "nav", "footer", "header", "aside", "form"}


@dataclass
class Result:
    title: str
    url: str
    snippet: str = ""
    age: str = ""       # "2 days ago" / "2026-07-24" — providers that date results
    source: str = ""    # which provider produced it (shown to the model)

    def to_dict(self) -> dict:
        d = {"title": self.title, "url": self.url, "snippet": self.snippet}
        if self.age:
            d["age"] = self.age
        return d


class SearchError(RuntimeError):
    """No provider could answer. Carries the per-provider reasons for the model."""


# ── SSRF guard ────────────────────────────────────────────────────────────────

_SHARED = ipaddress.ip_network("100.64.0.0/10")  # carrier-grade NAT; Tailscale's addresses


def address_is_blocked(addr: ipaddress.IPv4Address | ipaddress.IPv6Address, allow_local: bool = False) -> bool:
    """Whether a model-driven fetch may not connect to this address.

    On this box Ollama, hearth, its window, ComfyUI, SearXNG and finterm all
    listen on loopback, and cloud metadata sits at 169.254.169.254: a fetch must
    not reach them. Only public addresses are allowed (``is_global``: not
    private, loopback, link-local, carrier-grade NAT / Tailscale 100.64/10,
    documentation, benchmarking or reserved space). ``allow_local`` is the
    operator's opt-in (config ``search.allow_localhost``) to reach their own
    machine and networks (private, loopback, 100.64/10); link-local metadata
    stays blocked even then.
    """
    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped:
        addr = addr.ipv4_mapped
    if addr.is_multicast or addr.is_unspecified or addr.is_link_local:
        return True
    if addr.is_global:
        return False
    return not (allow_local and (addr.is_private or addr.is_loopback or addr in _SHARED))


class Refused(Exception):
    """A fetch that may not, or cannot, go where it was asked to."""


def resolve_allowed(host: str, allow_local: bool = False) -> list[str]:
    """The addresses of ``host`` a fetch may connect to, in the resolver's order.
    Every address the name has must be allowed: a name that also points somewhere
    private is refused, not tried on its public half. Raises Refused, saying why."""
    if not host:
        raise Refused("no host")
    try:
        infos = socket.getaddrinfo(host, None, type=socket.SOCK_STREAM)
    except (socket.gaierror, UnicodeError, ValueError):
        raise Refused(f"{host!r} could not be resolved") from None
    found: list[str] = []
    for info in infos:
        try:
            addr = ipaddress.ip_address(str(info[4][0]).split("%")[0])
        except ValueError:
            raise Refused(f"{host!r} resolved to something that is not an address") from None
        if address_is_blocked(addr, allow_local):
            raise Refused(f"{host!r} is not a public address on the internet")
        if str(addr) not in found:
            found.append(str(addr))
    if not found:
        raise Refused(f"{host!r} could not be resolved")
    return found


def host_is_blocked(host: str, allow_local: bool = False) -> bool:
    """Whether ``host`` resolves to any address a fetch may not reach.
    Unresolvable → blocked."""
    try:
        resolve_allowed(host, allow_local)
        return False
    except Refused:
        return True


class _PinnedBackend(httpcore.AsyncNetworkBackend):
    """Connects only to addresses that were checked, from the same lookup.
    Checking a name and then letting the HTTP client resolve it again is open to
    DNS rebinding: a name with a zero TTL answers a public address to the check
    and 127.0.0.1 to the connection. Each checked address is tried in turn, as a
    resolver's order would be. TLS still verifies the certificate against the
    name (httpcore passes the URL's host as the server name)."""

    def __init__(self, allow_local: bool) -> None:
        self._inner = httpcore.AnyIOBackend()
        self._allow_local = allow_local

    async def connect_tcp(self, host, port, timeout=None, local_address=None, socket_options=None):
        try:
            ips = await anyio.to_thread.run_sync(resolve_allowed, host, self._allow_local)
        except Refused as e:
            raise httpcore.ConnectError(f"refused: {e}") from None
        last: Exception | None = None
        for ip in ips:
            try:
                return await self._inner.connect_tcp(ip, port, timeout=timeout, local_address=local_address,
                                                     socket_options=socket_options)
            except (httpcore.ConnectError, httpcore.ConnectTimeout) as e:
                last = e
        raise last or httpcore.ConnectError(f"could not connect to {host!r}")

    async def connect_unix_socket(self, path, timeout=None, socket_options=None):
        raise httpcore.ConnectError("refused: no unix sockets")

    async def sleep(self, seconds: float) -> None:
        await self._inner.sleep(seconds)


_PROXY_VARS = ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy")


def proxy_in_use() -> str | None:
    """A proxy set in the environment. Fetches don't go through one: a proxy
    resolves the name itself, out of the check's reach."""
    return next((v for v in _PROXY_VARS if os.environ.get(v)), None)


def _ssl_context() -> ssl.SSLContext:
    """The default CA bundle, or the one SSL_CERT_FILE / SSL_CERT_DIR name (a
    network that inspects TLS hands out its own)."""
    cafile, capath = os.environ.get("SSL_CERT_FILE"), os.environ.get("SSL_CERT_DIR")
    if cafile or capath:
        return ssl.create_default_context(cafile=cafile, capath=capath)
    return httpx.create_ssl_context()


def guarded_client(allow_local: bool = False, **kwargs) -> httpx.AsyncClient:
    """An HTTP client for model-driven fetches: every connection goes to an
    address checked by ``address_is_blocked``, and no proxy is used."""
    transport = httpx.AsyncHTTPTransport(verify=_ssl_context())
    pool = getattr(transport, "_pool", None)
    if not isinstance(pool, httpcore.AsyncConnectionPool) or not hasattr(pool, "_network_backend"):
        # httpx or httpcore changed shape: refuse to fetch rather than fetch unguarded.
        raise RuntimeError("web fetch is unavailable: this httpx/httpcore can't be guarded")
    pool._network_backend = _PinnedBackend(allow_local)
    return httpx.AsyncClient(transport=transport, trust_env=False, **kwargs)


# ── HTML → text ───────────────────────────────────────────────────────────────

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


def html_to_text(raw: str) -> str:
    p = _TextExtractor()
    try:
        p.feed(raw)
    except Exception:
        return re.sub(r"<[^>]+>", " ", raw)
    return re.sub(r"\n{3,}", "\n\n", "\n".join(p.parts)).strip()


def _strip_tags(fragment: str) -> str:
    return _html.unescape(re.sub(r"<[^>]+>", " ", fragment)).strip()


def _clean(text: str, limit: int = 400) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    return text[:limit]


# ── providers ─────────────────────────────────────────────────────────────────

async def _brave_api(client: httpx.AsyncClient, query: str, count: int, key: str,
                     freshness: str = "") -> list[Result]:
    params: dict = {"q": query, "count": min(20, max(1, count)),
                    "text_decorations": 0, "result_filter": "web"}
    if freshness:
        params["freshness"] = freshness  # pd | pw | pm | py
    r = await client.get(_BRAVE_API, params=params, headers={
        "Accept": "application/json", "X-Subscription-Token": key})
    if r.status_code == 401:
        raise SearchError("brave api: key rejected (401)")
    if r.status_code == 429:
        raise SearchError("brave api: rate limited (429)")
    r.raise_for_status()
    out: list[Result] = []
    for item in ((r.json().get("web") or {}).get("results") or []):
        url = item.get("url") or ""
        if not url:
            continue
        out.append(Result(
            title=_clean(_strip_tags(item.get("title") or url), 200),
            url=url,
            snippet=_clean(_strip_tags(item.get("description") or "")),
            age=item.get("age") or item.get("page_age") or "",
            source="brave-api"))
    return out[:count]


async def _searxng(client: httpx.AsyncClient, query: str, count: int,
                   base: str) -> list[Result]:
    r = await client.get(f"{base.rstrip('/')}/search", params={
        "q": query, "format": "json", "categories": "general", "language": "en"})
    if r.status_code == 403:
        raise SearchError("searxng: JSON API disabled (add 'json' to "
                          "search.formats in settings.yml)")
    r.raise_for_status()
    out: list[Result] = []
    for item in (r.json().get("results") or []):
        url = item.get("url") or ""
        # Some engines hand back their own redirect path with no host
        # (Brave's "http:///go/v1/…"): nothing a model could fetch.
        if not urlparse(url).hostname:
            continue
        out.append(Result(
            title=_clean(item.get("title") or url, 200),
            url=url,
            snippet=_clean(item.get("content") or ""),
            age=(item.get("publishedDate") or "")[:10],
            source="searxng"))
    return out[:count]


# Brave renders each organic hit as a <div class="snippet …" data-type="web">
# containing a title div and a description div. Every anchor here is a
# *semantic* class or attribute (data-type, search-snippet-title,
# line-clamp-dynamic) rather than one of the hashed svelte-xxxxx names beside
# them, so a routine redeploy that rehashes the CSS doesn't break parsing.
_BRAVE_BLOCK = re.compile(
    r'<div[^>]*class="[^"]*\bsnippet\b[^"]*"[^>]*data-type="web"[^>]*>', re.I)
_BRAVE_TITLE = re.compile(
    r'<div[^>]*class="[^"]*search-snippet-title[^"]*"[^>]*>(.*?)</div>', re.I | re.S)
_BRAVE_DESC = re.compile(
    r'<div[^>]*class="[^"]*line-clamp-dynamic[^"]*"[^>]*>(.*?)</div>', re.I | re.S)
_HREF = re.compile(r'<a[^>]+href="(https?://[^"#]+)"[^>]*>(.*?)</a>', re.I | re.S)
# Brave prefixes a dated description with "4 days ago - " / "Jul 24, 2026 - ".
# Splitting it out gives the model the same title/snippet/age triple the API
# returns — and recency is exactly what it needs to judge a stale source.
_AGE_PREFIX = re.compile(
    r"^((?:\d+\s+(?:second|minute|hour|day|week|month|year)s?\s+ago)"
    r"|(?:\w{3,9}\s+\d{1,2},\s+\d{4}))\s+-\s+", re.I)


async def _brave_html(client: httpx.AsyncClient, query: str, count: int) -> list[Result]:
    r = await client.get(_BRAVE_HTML, params={"q": query, "source": "web"},
                         headers={"User-Agent": _UA,
                                  "Accept-Language": "en-US,en;q=0.9"})
    r.raise_for_status()
    body = r.text
    starts = [m.start() for m in _BRAVE_BLOCK.finditer(body)]
    out: list[Result] = []
    seen: set[str] = set()
    for i, start in enumerate(starts):
        end = starts[i + 1] if i + 1 < len(starts) else min(len(body), start + 8000)
        block = body[start:end]
        m = _HREF.search(block)
        if not m:
            continue
        url = _html.unescape(m.group(1))
        host = urlparse(url).hostname or ""
        if not host or host.endswith("brave.com") or url in seen:
            continue
        seen.add(url)
        tm = _BRAVE_TITLE.search(block)
        # Fall back to the anchor's own text if the title div moved: it carries
        # site name and breadcrumbs too, but a noisy result beats a dropped one.
        title = _clean(_strip_tags(tm.group(1) if tm else m.group(2)), 200)
        dm = _BRAVE_DESC.search(block)
        snippet = _clean(_strip_tags(dm.group(1)) if dm else "", 400)
        age = ""
        am = _AGE_PREFIX.match(snippet)
        if am:
            age, snippet = am.group(1), snippet[am.end():]
        out.append(Result(title=title or url, url=url, snippet=snippet,
                          age=age, source="brave-html"))
        if len(out) >= count:
            break
    if not out:
        raise SearchError("brave html: no results parsed (markup changed or "
                          "the request was challenged)")
    return out


async def _wikipedia(client: httpx.AsyncClient, query: str, count: int) -> list[Result]:
    r = await client.get(_WIKI_API, params={
        "action": "query", "list": "search", "srsearch": query,
        "srlimit": min(10, count), "format": "json"},
        headers={"User-Agent": _WIKI_UA})
    r.raise_for_status()
    out: list[Result] = []
    for item in ((r.json().get("query") or {}).get("search") or []):
        title = item.get("title") or ""
        if not title:
            continue
        out.append(Result(
            title=title,
            url=f"https://en.wikipedia.org/wiki/{quote_plus(title.replace(' ', '_'))}",
            snippet=_clean(_strip_tags(item.get("snippet") or "")),
            age=(item.get("timestamp") or "")[:10],
            source="wikipedia"))
    return out[:count]


# ── public API ────────────────────────────────────────────────────────────────

# Order the `auto` chain walks. A provider that isn't configured is skipped
# (with its reason recorded), so this order is a preference, not a requirement.
_CHAIN = ("searxng", "brave", "brave_html", "wikipedia")

# Short-lived result cache. An agent loop re-searches the same phrase often —
# refining a query, or a second round after a fetch — and the keyless providers
# rate-limit at agent speed (Brave's HTML endpoint starts 429ing well before a
# session is over). Caching identical queries is the cheapest way to stay under
# that ceiling without weakening results.
_CACHE_TTL = 600.0
_CACHE_MAX = 128
_cache: dict[tuple, tuple[float, list[Result]]] = {}


def _first_line(e: object) -> str:
    """Providers surface httpx errors that carry a trailing MDN advice line.
    Keep the first line: the rest is noise in a log and wasted tokens when the
    text is handed to a model."""
    if isinstance(e, httpx.HTTPStatusError):
        # "Client error '429 Too Many Requests' for url '…'" is ~150 chars of
        # which the status is the only signal; the UI card truncates the
        # joined chain at 160, so the long form hid every later provider.
        return f"HTTP {e.response.status_code} {e.response.reason_phrase}".strip()
    return str(e).strip().splitlines()[0]


async def search(query: str, cfg, count: int = 0, freshness: str = "") -> list[Result]:
    """Run ``query`` through the configured provider chain.

    Returns the first provider's results that come back non-empty. Raises
    ``SearchError`` listing every provider's failure if none did — the model
    sees that text and can tell the user search is down rather than
    hallucinating an answer.
    """
    query = (query or "").strip()
    if not query:
        raise SearchError("empty query")
    count = count or cfg.max_results
    now = time.monotonic()
    ckey = (query.lower(), count, freshness, cfg.provider)
    hit = _cache.get(ckey)
    if hit and now - hit[0] < _CACHE_TTL:
        return hit[1]
    want = list(_CHAIN) if cfg.provider == "auto" else [cfg.provider]
    key = cfg.resolve_brave_key()
    errors: list[str] = []
    async with httpx.AsyncClient(timeout=httpx.Timeout(20.0, connect=5.0),
                                 follow_redirects=True) as client:
        for name in want:
            try:
                if name == "brave":
                    if not key:
                        errors.append("brave api: no key (set "
                                      f"${cfg.brave_api_key_env} or search.brave_api_key)")
                        continue
                    res = await _brave_api(client, query, count, key, freshness)
                elif name == "searxng":
                    base = cfg.searxng_url
                    if not base and searxng.python() is not None:
                        base = await searxng.ensure_up()
                        if not base:
                            errors.append("searxng: hearth's own did not start (see ~/.hearth/searxng.log)")
                            continue
                    if not base:
                        errors.append("searxng: not installed (search.searxng_url, or reinstall hearth)")
                        continue
                    res = await _searxng(client, query, count, base)
                elif name == "brave_html":
                    res = await _brave_html(client, query, count)
                elif name == "wikipedia":
                    res = await _wikipedia(client, query, count)
                else:
                    errors.append(f"{name}: unknown provider")
                    continue
            except (SearchError, httpx.HTTPError, json.JSONDecodeError,
                    ValueError, asyncio.TimeoutError) as e:
                errors.append(f"{name}: {_first_line(e)}")
                continue
            if res:
                if len(_cache) >= _CACHE_MAX:  # crude bound; entries are small
                    _cache.clear()
                _cache[ckey] = (now, res)
                return res
            errors.append(f"{name}: no results")
    raise SearchError("; ".join(errors) or "no providers configured")


_TEXT_TYPES = ("text/", "json", "xml", "javascript", "ecmascript", "yaml", "csv", "markdown",
               "x-www-form-urlencoded", "x-sh", "x-shellscript", "x-tex", "sql", "x-httpd-php",
               "x-python", "toml", "x-perl", "x-ruby")
_BINARY_TYPES = ("image/", "audio/", "video/", "font/", "application/pdf", "application/zip",
                 "application/gzip", "application/x-tar", "application/vnd.", "application/msword",
                 "application/x-7z", "application/x-rar", "application/wasm", "model/")


def _is_text(ctype: str, head: bytes) -> bool:
    """A body that is text: by its type when it gives one, else by its first
    bytes (no NUL, and mostly decodable as UTF-8)."""
    c = ctype.lower()
    if any(t in c for t in _TEXT_TYPES):
        return True
    if any(c.startswith(t) for t in _BINARY_TYPES):
        return False
    # No type, octet-stream, or one not known: by the bytes. No NUL, and text in
    # some 8-bit encoding (UTF-8, or latin-1/cp1252: mostly printable).
    if b"\x00" in head:
        return False
    try:
        head.decode("utf-8")
        return True
    except UnicodeDecodeError as e:
        if len(head) == 4096 and e.start > len(head) - 4:
            return True  # a character cut at the 4 KiB edge
    printable = sum(1 for b in head if b >= 32 or b in (9, 10, 13))
    return printable >= 0.95 * len(head)


def page_limit(asked: int, cfg) -> int:
    """The model may ask for less, never for more than the configured page size
    (which the route has already fitted to the context window)."""
    return min(asked, cfg.fetch_max_chars) if asked > 0 else cfg.fetch_max_chars


async def fetch(url: str, cfg, max_chars: int = 0) -> dict:
    """GET an http(s) URL and return its readable text.

    Redirects are followed manually so *every* hop is re-validated: a public URL
    is free to 30x to http://127.0.0.1/… and httpx's own redirect handling would
    sail straight past the guard.
    """
    max_chars = page_limit(max_chars, cfg)
    target = (url or "").strip()
    if not re.match(r"^https?://", target, re.I):
        # Bare host:port is what a model reaches for when asked to poke a local
        # service; treat it as http rather than erroring on a technicality.
        if re.match(r"^[\w.-]+(:\d+)?(/|$)", target):
            target = "http://" + target
        else:
            return {"error": "only http(s) URLs are supported"}
    if proxy_in_use():
        return {"error": f"fetch is off: a proxy is set ({proxy_in_use()}), and fetches don't go "
                         "through one (it would choose where the request goes, past hearth's checks)"}
    async with guarded_client(cfg.allow_localhost, timeout=httpx.Timeout(30.0, connect=5.0),
                              follow_redirects=False, headers={"User-Agent": _UA}) as client:
        for _ in range(_MAX_REDIRECTS + 1):
            host = urlparse(target).hostname or ""
            try:
                await anyio.to_thread.run_sync(resolve_allowed, host, cfg.allow_localhost)
            except Refused as e:
                return {"error": f"refused: {e}"}
            try:
                r = await client.get(target)
            except httpx.HTTPError as e:
                return {"error": f"fetch failed: {str(e) or type(e).__name__}"}
            if r.is_redirect and r.headers.get("location"):
                target = str(r.url.join(r.headers["location"]))
                continue
            break
        else:
            return {"error": "too many redirects"}
    ctype = r.headers.get("content-type", "")
    if not _is_text(ctype, r.content[:4096]):
        # A PDF, an image, an archive: its bytes read as text are noise that fills
        # the context and that the model then "summarises". Said, not passed on.
        kind = ctype.split(";")[0].strip() or "binary"
        return {"error": f"{str(r.url)} is {kind} ({len(r.content):,} bytes), not a page of text: "
                         "web_fetch can't read it. Look for an HTML version of it, or say it couldn't be read."}
    text = html_to_text(r.text) if "html" in ctype.lower() else r.text.strip()
    return {"status": r.status_code, "url": str(r.url), "content_type": ctype,
            "text": text[: max(1, max_chars)], "truncated": len(text) > max_chars}

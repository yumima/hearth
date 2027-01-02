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
import dataclasses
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
from urllib.parse import quote_plus, urlparse, urlsplit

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
_WIKI_UA = "hearth/0.1 (local AI engine; https://github.com/hanlexon/hearth)"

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


_brave_gate = asyncio.Lock()
_brave_last = [0.0]


async def _one(name: str, client: httpx.AsyncClient, query: str, count: int, cfg, key: str,
               freshness: str) -> list[Result]:
    """One provider's results; SearchError (with why) when it can't be asked."""
    if name == "brave":
        if not key:
            raise SearchError(f"no key (set ${cfg.brave_api_key_env} or search.brave_api_key)")
        async with _brave_gate:  # its API allows a request a second (side-by-side rounds, 3.8)
            wait = _brave_last[0] + 1.05 - time.monotonic()
            if wait > 0:
                await asyncio.sleep(wait)
            try:
                return await _brave_api(client, query, count, key, freshness)
            finally:
                _brave_last[0] = time.monotonic()
    if name == "searxng":
        base = cfg.searxng_url
        if not base and searxng.python() is not None:
            base = await searxng.ensure_up()
            if not base:
                raise SearchError("hearth's own did not start (see ~/.hearth/searxng.log)")
        if not base:
            raise SearchError("not installed (search.searxng_url, or reinstall hearth)")
        return await _searxng(client, query, count, base)
    if name == "brave_html":
        return await _brave_html(client, query, count)
    if name == "wikipedia":
        return await _wikipedia(client, query, count)
    raise SearchError("unknown provider")


_STOP = set("""a an and are as at be by can could did do does for from had has have how i if in into is it its
me my of on or should so than that the their them then there these they this to was were what when where which
who whom whose why will with would you your please tell show find explain about latest current""".split())


def rewrite(query: str) -> list[str]:
    """The query as asked, and for a long question its keywords too (3.3): search
    engines match terms, and a sentence's small words dilute them."""
    if re.search(r'["“”]|\b[a-z]+:\S', query, re.I):  # operators (site:, "a phrase"): as written
        return [query]
    words = query.split()
    if len(words) < 5:
        return [query]
    keys = [w for w in words if w.lower().strip("?,.!;") not in _STOP]
    short = " ".join(keys)
    return [query, short] if keys and len(keys) < len(words) and short.lower() != query.lower() else [query]


def _norm_url(url: str) -> str:
    """One page, however its URL is written: no scheme, www, fragment, tracking or trailing slash."""
    try:
        u = urlsplit(url)
    except ValueError:
        return url
    host = (u.netloc.lower().rsplit("@", 1)[-1]).removeprefix("www.")
    q = "&".join(p for p in u.query.split("&") if p and not re.match(r"(utm_\w*|fbclid|gclid|ref_src)(=|$)", p))
    return f"{host}{u.path.rstrip('/')}" + (f"?{q}" if q else "")


def merge(lists: list[list[Result]], query: str, count: int) -> list[Result]:
    """Several result lists as one (3.3): the same page once, ranked by reciprocal
    rank fusion (a page high in several lists first) and how many of the query's
    terms its title and snippet hold."""
    terms = {w.lower() for w in re.findall(r"\w+", query) if w.lower() not in _STOP and len(w) > 1}
    score: dict[str, float] = {}
    best: dict[str, Result] = {}
    seen_by: dict[str, set] = {}
    for results in lists:
        for rank, r in enumerate(results):
            k = _norm_url(r.url)
            score[k] = score.get(k, 0.0) + 1.0 / (60 + rank)
            seen_by.setdefault(k, set()).add(r.source)
            if k not in best:
                best[k] = r
            elif len(r.snippet) > len(best[k].snippet):  # the first URL kept, the fuller snippet taken
                best[k] = dataclasses.replace(best[k], snippet=r.snippet, age=best[k].age or r.age)
    for k, r in best.items():
        text = f"{r.title} {r.snippet}".lower()
        if terms:  # a tie-breaker only: below the gap between two neighbouring ranks
            words = set(re.findall(r"\w+", text))
            score[k] += 0.0002 * sum(t in words for t in terms) / len(terms)
    order = sorted(best, key=lambda k: -score[k])
    return [dataclasses.replace(best[k], source="+".join(sorted(s for s in seen_by[k] if s)) or best[k].source)
            for k in order[:count]]


async def search(query: str, cfg, count: int = 0, freshness: str = "") -> list[Result]:
    """Search, merged (3.3): with the provider "auto", the query (and its keywords,
    for a long question) goes to SearXNG and, with a key, Brave's API, side by side;
    their results are merged, the same page once, and ranked. Only when none of
    them brings anything do the scraped fallbacks (Brave's page, Wikipedia) run.
    Raises SearchError listing every provider's failure if nothing came back: the
    model sees that and can say search is down rather than make an answer up."""
    query = (query or "").strip()
    if not query:
        raise SearchError("empty query")
    count = count or cfg.max_results
    now = time.monotonic()
    ckey = (query.lower(), count, freshness, cfg.provider)
    hit = _cache.get(ckey)
    if hit and now - hit[0] < _CACHE_TTL:
        return hit[1]
    key = cfg.resolve_brave_key()
    errors: list[str] = []
    auto = cfg.provider == "auto"
    primary = ["searxng"] + (["brave"] if key else []) if auto else [cfg.provider]
    queries = rewrite(query) if auto else [query]
    async with httpx.AsyncClient(timeout=httpx.Timeout(20.0, connect=5.0),
                                 follow_redirects=True) as client:
        async def ask(name: str, q: str):
            try:
                return name, await _one(name, client, q, count, cfg, key, freshness)
            except Exception as e:  # noqa: BLE001 (one provider failing, however, costs only its own results)
                return name, e

        # the keyword form to SearXNG only: Brave's API is metered (and 1 request a second, free)
        got = await asyncio.gather(*(ask(n, q) for n in primary for q in (queries if n == "searxng" else queries[:1])))
        lists = []
        for name, r in got:
            if isinstance(r, Exception):
                errors.append(f"{name}: {_first_line(r)}")
            elif r:
                lists.append(r)
            else:
                errors.append(f"{name}: no results")
        if not lists and auto:
            if not key:
                errors.append(f"brave api: no key (set ${cfg.brave_api_key_env} or search.brave_api_key)")
            for name in ("brave_html", "wikipedia"):  # one at a time: the first that brings something
                name, r = await ask(name, query)
                if isinstance(r, Exception):
                    errors.append(f"{name}: {_first_line(r)}")
                elif r:
                    lists.append(r)
                    break
                else:
                    errors.append(f"{name}: no results")
    if not lists:
        raise SearchError("; ".join(dict.fromkeys(errors)) or "no results")
    res = merge(lists, query, count) if len(lists) > 1 else lists[0][:count]
    if len(_cache) >= _CACHE_MAX:  # crude bound; entries are small
        _cache.clear()
    _cache[ckey] = (now, res)
    return res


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


EXCERPT = 1500  # what one excerpt around a found phrase holds (3.9: ≥1,500 characters)


def window(text: str, max_chars: int, offset: int = 0, find: str = "") -> dict:
    """Which part of a page goes back (3.9): from `offset`, or, with `find`,
    excerpts of EXCERPT characters around each place the phrase is (case and
    spacing ignored), as many as fit. A long page's later sections can then be
    read, not only its first max_chars."""
    total = len(text)
    out = {"total_chars": total}
    if find.strip():
        words = [re.escape(w) for w in find.split()]
        spots = [m.start() for m in re.finditer(r"\s+".join(words), text, re.I)] if words else []
        if not spots:
            return {**out, "text": f"(\"{find}\" is not in this page's {total:,} characters)", "truncated": False,
                    "found": 0}
        parts, used, last_end, cut = [], 0, -1, False
        for at in spots:
            if at < last_end:  # inside the excerpt before: shown already
                continue
            start = max(0, last_end, at - EXCERPT // 3)  # (not back over what was shown)
            end = min(total, start + EXCERPT)
            if used + (end - start) > max_chars and parts:
                cut = True  # the rest didn't fit
                break
            parts.append(f"[… from character {start:,} …]\n{text[start:end]}")
            used += end - start
            last_end = end
        return {**out, "text": "\n\n".join(parts), "truncated": cut, "found": len(spots)}
    offset = max(0, min(offset, total))
    piece = text[offset: offset + max(1, max_chars)]
    return {**out, "text": (f"[… from character {offset:,} …]\n" if offset else "") + piece,
            "truncated": offset + len(piece) < total, "next_offset": offset + len(piece)}


async def fetch(url: str, cfg, max_chars: int = 0, offset: int = 0, find: str = "") -> dict:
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
                r, cut = await _get_capped(client, target, _BODY_MAX)
            except httpx.HTTPError as e:
                return {"error": f"fetch failed: {str(e) or type(e).__name__}"}
            if cut and not r.is_redirect:
                return {"error": f"{target} is over {_BODY_MAX // 1_000_000} MB: too big to read here"}
            if r.is_redirect and r.headers.get("location"):
                target = str(r.url.join(r.headers["location"]))
                continue
            break
        else:
            return {"error": "too many redirects"}
    ctype = r.headers.get("content-type", "")
    if b"%PDF-" in r.content[:1024]:  # a PDF, by its bytes (3.4)
        try:
            with anyio.fail_after(_PDF_SECONDS):
                title, text = await anyio.to_thread.run_sync(pdf_to_text, r.content, abandon_on_cancel=True)
        except TimeoutError:
            return {"error": f"{str(r.url)} is a PDF that took over {_PDF_SECONDS}s to read: given up"}
        if text == _ENCRYPTED:
            return {"error": f"{str(r.url)} is an encrypted PDF: it can't be read without its password"}
        if not text.strip():
            return {"error": f"{str(r.url)} is a PDF with no text in it (scanned pages?): it couldn't be read"}
        return {"status": r.status_code, "url": str(r.url), "content_type": "application/pdf", "title": title,
                **window(text, max_chars, offset, find)}
    if not _is_text(ctype, r.content[:4096]):
        # A PDF, an image, an archive: its bytes read as text are noise that fills
        # the context and that the model then "summarises". Said, not passed on.
        kind = ctype.split(";")[0].strip() or "binary"
        return {"error": f"{str(r.url)} is {kind} ({len(r.content):,} bytes), not a page of text: "
                         "web_fetch can't read it. Look for an HTML version of it, or say it couldn't be read."}
    title = ""
    if "html" in ctype.lower():
        title, text = await anyio.to_thread.run_sync(readable, r.text, str(r.url))
    else:
        text = r.text.strip()
    return {"status": r.status_code, "url": str(r.url), "content_type": ctype, "title": title,
            **window(text, max_chars, offset, find)}


_BODY_MAX = 30_000_000  # what a fetch reads at most (a page, a PDF)
_PDF_PAGES = 200
_PDF_CHARS = 2_000_000
_PDF_SECONDS = 60
_ENCRYPTED = "\x00encrypted"


async def _get_capped(client: httpx.AsyncClient, url: str, cap: int) -> tuple[httpx.Response, bool]:
    """GET, reading at most `cap` bytes of the body: (the response, whether it was cut)."""
    async with client.stream("GET", url) as resp:
        if int(resp.headers.get("content-length") or 0) > cap and not resp.is_redirect:
            return httpx.Response(resp.status_code, headers=resp.headers, request=resp.request), True
        body, cut = bytearray(), False
        async for part in resp.aiter_bytes():
            body += part
            if len(body) > cap:
                cut = True
                break
    # the body is decoded already (aiter_bytes): not to be decoded again
    headers = [(k, v) for k, v in resp.headers.multi_items() if k.lower() not in ("content-encoding", "content-length")]
    return httpx.Response(resp.status_code, headers=headers, content=bytes(body), request=resp.request), cut


def _title_of(raw: str) -> str:
    """The page's own <title>, in its head (not an SVG's further down)."""
    head = re.split(r"<body[\s>]", raw[:200_000], maxsplit=1, flags=re.I)[0]
    m = re.search(r"<title(?:\s[^>]*)?>(.*?)</title>", head, re.I | re.S)
    return _clean(_strip_tags(m.group(1)), 200) if m else ""


try:  # once, here: urllib3 (which it brings) warns on import about SOCKS support it doesn't need
    import warnings as _warnings
    with _warnings.catch_warnings():
        _warnings.simplefilter("ignore")
        import trafilatura as _trafilatura
except Exception:  # noqa: BLE001 (not installed, or broken): the plain extractor
    _trafilatura = None


def readable(raw: str, url: str = "") -> tuple[str, str]:
    """(title, the page's main text) (3.4): trafilatura takes the article out of
    the menus, footers and ads, keeping headings, lists and tables as markdown;
    where it finds nothing (or isn't installed), every visible text, as before."""
    title, text = _title_of(raw), ""
    if _trafilatura is not None:
        try:
            text = _trafilatura.extract(raw, url=url or None, output_format="markdown", include_tables=True,
                                        include_links=False, include_comments=False, favor_recall=True) or ""
        except Exception:  # noqa: BLE001 (a page it trips on): the plain extractor
            text = ""
        if not title:
            try:
                meta = _trafilatura.extract_metadata(raw)
                title = _clean(getattr(meta, "title", "") or "", 200) if meta else ""
            except Exception:  # noqa: BLE001
                pass
    if len(text.strip()) < 200:  # too little: likely not an article (a listing, an app); all of it
        plain = html_to_text(raw)
        text = plain if len(plain) > len(text) else text
    return title, text.strip()


def pdf_to_text(data: bytes) -> tuple[str, str]:
    """(title, text, page by page) of a PDF; ("", "") if it can't be read, and
    text _ENCRYPTED if it needs a password. A page that can't be read is skipped,
    not the whole file."""
    try:
        import io

        from pypdf import PdfReader
        pdf = PdfReader(io.BytesIO(data))
        if pdf.is_encrypted:
            try:
                if not pdf.decrypt(""):
                    return "", _ENCRYPTED
            except Exception:  # noqa: BLE001 (AES without the cryptography package, …)
                return "", _ENCRYPTED
        n_pages = len(pdf.pages)
    except Exception:  # noqa: BLE001 (not installed, or damaged past opening)
        return "", ""
    title = ""
    try:
        title = _clean(str((pdf.metadata.title if pdf.metadata else "") or ""), 200)
    except Exception:  # noqa: BLE001
        pass
    pages, size = [], 0
    for i in range(min(n_pages, _PDF_PAGES)):
        try:
            t = (pdf.pages[i].extract_text() or "").strip()
        except Exception:  # noqa: BLE001 (a broken font or stream on this page)
            continue
        if t:
            pages.append(f"[page {i + 1}]\n{t}")
            size += len(t)
            if size > _PDF_CHARS:
                break
    rest = n_pages - (i + 1) if n_pages else 0
    return title, "\n\n".join(pages) + (f"\n\n[… {rest} more pages not read]" if pages and rest > 0 else "")

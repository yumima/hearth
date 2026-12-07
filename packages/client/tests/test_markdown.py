"""The window's markdown renderer — the page's own code, run by node — can't be
made to emit markup: a reply is text from the model, which may have read a hostile
page, and it is saved and shown again every time the chat is opened."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from html.parser import HTMLParser
from pathlib import Path

import pytest

PAGE = Path(__file__).resolve().parents[1] / "src" / "hearth_client" / "webui" / "index.html"

pytestmark = pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")


def _render(texts: list[str]) -> list[str]:
    js = re.findall(r"<script(?![^>]*src)[^>]*>(.*?)</script>", PAGE.read_text(encoding="utf-8"), re.S)[0]
    i = js.index("function normBraces(")
    code = ('function icon(){ return "<svg></svg>"; }\n'
            + js[i:js.index("function setFresh(", i)]
            + f"console.log(JSON.stringify({json.dumps(texts)}.map(renderMarkdown)));")
    r = subprocess.run(["node", "-e", code], capture_output=True, text=True, timeout=30)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


class _Tags(HTMLParser):
    def __init__(self):
        super().__init__()
        self.tags: list[tuple[str, dict]] = []

    def handle_starttag(self, tag, attrs):
        self.tags.append((tag, dict(attrs)))


def _tags(html: str) -> list[tuple[str, dict]]:
    p = _Tags()
    p.feed(html)
    return p.tags


ALLOWED = {"p", "strong", "em", "a", "span", "code", "pre", "ul", "ol", "li", "h1", "h2", "h3",
           "blockquote", "table", "thead", "tbody", "tr", "th", "td", "div", "svg", "hr", "br"}
ATTRS = {"href", "target", "rel", "class", "data-say", "title", "style", "data-lang", "start"}

ATTACKS = [
    # the audit's proof: a bare URL inside a {{phrase}} ate data-say's closing quote
    "{{a (https://e.co/x/onmouseover=location='javascript:alert\\x281\\x29'//}}",
    "{{https://e.co/\" onmouseover=\"alert(1)}}",
    "[x](https://e.co/\"onmouseover=\"alert(1))",
    "[{{https://e.co/x onfocus=alert(1) autofocus}}](https://e.co)",
    "**https://e.co/\"><img src=x onerror=alert(1)>**",
    "<img src=x onerror=alert(1)> <script>alert(1)</script>",
    "[click](javascript:alert(1))",
    "`{{https://e.co/\" onclick=\"x}}`",
    "| a | b |\n|---|---|\n| {{https://e.co/\"onmouseover=\"x}} | https://e.co/\"x |",
    "- **[a](https://e.co/\"\u0000 onclick=x)** {{b https://e.co/'onclick='x'}}",
    "\u00000\u0000 \u00001\u0000 {{x}}",
]


@pytest.mark.parametrize("text", ATTACKS)
def test_no_markup_from_a_reply(text):
    html = _render([text])[0]
    for tag, attrs in _tags(html):
        assert tag in ALLOWED, (tag, html)
        for name, value in attrs.items():
            assert name in ATTRS, (name, html)
            if name == "href":
                assert re.match(r"https?://", value or ""), (value, html)
    assert "<script" not in html and "<img" not in html


def test_ordinary_markdown_still_renders():
    html = _render(["**bold** and *it* and `code` and [site](https://example.com/a?b=1&c=2) "
                    "and https://example.org/x and {{bonjour}}"])[0]
    assert "<strong>bold</strong>" in html and "<em>it</em>" in html
    assert '<code class="inline">code</code>' in html
    assert '<a href="https://example.com/a?b=1&amp;c=2" target="_blank" rel="noopener">site</a>' in html
    assert '<a href="https://example.org/x" target="_blank" rel="noopener">https://example.org/x</a>' in html
    assert '<span class="tl" data-say="bonjour" title="Click to hear it">bonjour</span>' in html


def test_bold_link_and_phrase_inside_link_text():
    html = _render(["**[a](https://e.co)** [{{oui}}](https://e.co/y)"])[0]
    assert '<strong><a href="https://e.co" target="_blank" rel="noopener">a</a></strong>' in html
    assert '<a href="https://e.co/y" target="_blank" rel="noopener"><span class="tl" data-say="oui"' in html


def test_page_is_served_with_a_script_pinning_csp():
    from fastapi.testclient import TestClient

    from hearth_client import app as appmod
    from hearth_client import config as cfgmod

    client = TestClient(appmod.create_app(cfgmod.Config()), base_url="http://127.0.0.1:8765")
    r = client.get("/")
    csp = r.headers["content-security-policy"]
    assert "'sha256-" in csp.split("script-src")[1].split(";")[0] and "unsafe-inline" not in csp.split("script-src")[1].split(";")[0]
    assert "object-src 'none'" in csp and "frame-ancestors 'none'" in csp


@pytest.mark.parametrize("text, link, after", [
    ("**Source: https://e.co/a**", "https://e.co/a", "</a></strong>"),
    ("*see https://e.co/b*", "https://e.co/b", "</a></em>"),
    ("see https://e.co/c.", "https://e.co/c", "</a>."),
    ("(https://e.co/d), and", "https://e.co/d", "</a>), and"),
    ("say https://e.co/e'", "https://e.co/e", "</a>&#39;"),
    ("q https://e.co/f?a=1&b=2 end", "https://e.co/f?a=1&amp;b=2", "</a> end"),
])
def test_bare_url_ends_where_the_url_ends(text, link, after):
    html = _render([text])[0]
    assert f'<a href="{link}" target="_blank" rel="noopener">{link}{after}' in html, html


def test_no_link_inside_a_link_and_no_bold_across_one():
    html = _render(["[see https://a.com](https://b.com) and **a [b** c](https://x.com)"])[0]
    assert '<a href="https://b.com" target="_blank" rel="noopener">see https://a.com</a>' in html
    assert html.count("<a ") == 2
    # the ** inside the link text has no partner there, so nothing is bold across the link's edge
    assert "<strong>" not in html


def test_every_inline_script_is_in_the_csp():
    import base64
    import hashlib

    from hearth_client import app as appmod

    page = PAGE.read_text(encoding="utf-8")
    csp = appmod._csp(page + "<script type=\"module\">x()</script>")
    for body in re.findall(r"<script(?![^>]*\bsrc)[^>]*>(.*?)</script>", page + "<script type=\"module\">x()</script>", re.S):
        h = base64.b64encode(hashlib.sha256(body.encode()).digest()).decode()
        assert f"'sha256-{h}'" in csp

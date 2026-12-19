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


ALLOWED = {"p", "strong", "em", "del", "a", "span", "code", "pre", "ul", "ol", "li", "h1", "h2", "h3", "h4", "h5", "h6",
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


def test_a_numbered_list_split_by_blank_lines_or_code_keeps_counting():
    html = _render(["1. one\n\n2. two\n\n```\nx\n```\n\n3. three\n4. four\n\n1. again"])[0]
    assert html.startswith("<ol><li>one</li></ol>"), html
    assert '<ol start="2"><li>two</li></ol>' in html
    assert '<ol start="3"><li>three</li><li>four</li></ol>' in html
    assert html.endswith("<ol><li>again</li></ol>"), html


def test_small_headings_rules_and_strikethrough():
    html = _render(["#### four\n\n###### six\n\nabove\n\n---\n\n* * *\n\n~~old~~ new\n\n- item\n\n#######  seven"])[0]
    assert "<h4>four</h4>" in html and "<h6>six</h6>" in html
    assert html.count("<hr>") == 2 and "<del>old</del> new" in html
    assert "<li>item</li>" in html and "<h7" not in html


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


def test_a_streaming_answer_s_finished_blocks_render_as_in_the_whole():
    """4.1: blocks before stableEnd are drawn once, alone; that must be what the
    whole answer would draw."""
    js = re.findall(r"<script(?![^>]*src)[^>]*>(.*?)</script>", PAGE.read_text(encoding="utf-8"), re.S)[0]
    i = js.index("function normBraces(")
    s = js.index("function stableEnd(")
    texts = [
        "# Title\n\nFirst para with **bold**.\n\n- a\n- b\n  - c\n\n1. one\n2. two\n\nEnd.",
        "Intro\n\n```py\nx = 1\n\ny = 2\n```\n\nAfter the code.\n\n| a | b |\n|---|---|\n| 1 | 2 |\n\nTail",
        "> quote\n\nText [1] and `code`\n\n```\nunclosed fence\n\nstill code",
        "see ```inline\n\nstill fenced``` then\n\n* item\n\n  \n\nlast",
        "Math $x^2$ and\n\n$$\\frac{a}{b}$$\n\n- item $$E=mc^2$$\n- two\n\na stray `tick\n\nthen $y$ and \\(z\\)",
        "$$\\begin{aligned}a\\\\\n\nb\\end{aligned}$$ and \\[0\\] here\n\n\\[x+1\\]\n\nend",
    ]
    code = ('function icon(){ return "<svg></svg>"; }\n' + js[i:js.index("function setFresh(", i)]
            + js[s:js.index("// Finished code blocks", s)]
            + "const out = [];\n"
            + f"for (const t of {json.dumps(texts)}) for (let k = 1; k <= t.length; k++) {{\n"
            + "  const p = t.slice(0, k), c = stableEnd(p);\n"
            + "  const whole = renderMarkdown(t, true), parts = renderMarkdown(t.slice(0, c), true) + renderMarkdown(t.slice(c), true);\n"
            + "  if (whole !== parts) out.push([k, c]);\n}\n"
            + "console.log(JSON.stringify(out));")
    r = subprocess.run(["node", "-e", code], capture_output=True, text=True, timeout=30)
    assert r.returncode == 0, r.stderr
    assert json.loads(r.stdout) == []


MATH_TAGS = {"math", "mrow", "mi", "mn", "mo", "mfrac", "msqrt", "mroot", "msup", "msub", "msubsup", "mover",
             "mtext", "mtable", "mtr", "mtd"}
SVG_TAGS = {"svg", "defs", "marker", "path", "line", "rect", "text", "polygon", "ellipse", "details", "summary",
            "button"}


def test_math_and_diagrams_are_drawn_from_escaped_text_only():
    """4.2: TeX becomes MathML, a Mermaid flowchart an SVG; neither can carry markup."""
    out = _render([
        "Area $\\pi r^2$, prices $5 and $10, and $$\\frac{a}{b}\\sum_{i=1}^n x_i$$",
        "\\(<img src=x onerror=alert(1)>\\) and $\\text{</math><script>alert(1)</script>}$",
        "```mermaid\ngraph LR\n  A[\"<img src=x onerror=alert(1)>\"] -->|\"<b>x</b>\"| B{ok}\n```",
        "```mermaid\nsequenceDiagram\n  A->>B: hi\n```",
    ])
    assert "<mfrac>" in out[0] and "<msubsup>" in out[0] and "$5 and $10" in out[0]
    assert "<svg" in out[2] and "&lt;img" in out[2] and "<svg" not in out[3] and 'data-lang="mermaid"' in out[3]
    for html in out:
        for tag, attrs in _tags(html):
            assert tag in ALLOWED | MATH_TAGS | SVG_TAGS, (tag, html)
            assert not any(a.startswith("on") for a in attrs), (attrs, html)


def test_code_is_highlighted_by_the_window_itself():
    from fastapi.testclient import TestClient
    from hearth_client import config as cfgmod
    from hearth_client.app import create_app
    c = TestClient(create_app(cfgmod.Config()), base_url="http://localhost")
    got = c.post("/api/highlight", json={"blocks": [{"code": "x = '<b>'", "lang": "python"},
                                                    {"code": "x", "lang": "no-such"}, "junk"]}).json()["html"]
    assert 'class="hl-' in got[0] and "&lt;b&gt;" in got[0] and "<b>" not in got[0] and got[1:] == [None, None]
    assert c.post("/api/highlight", content=b"{").status_code == 400


def test_math_is_not_found_in_brackets_money_or_links_and_stays_in_its_block():
    out = _render(["array\\[0\\] and f(x)", "- E: $$E=mc^2$$\n- two", "see https://a.com/?q=$\\mathrm{x}$ now",
                   "$$a &= b \\\\ c &= d$$", "$$\\begin{array}{cc} 1 & 2 \\end{array}$$", "$\\constructor$"])
    assert "<math" not in out[0]
    assert out[1].count("<ul>") == 1 and 'display="block"' in out[1]
    assert "<math" not in re.findall(r'href="([^"]*)"', out[2])[0] and "mathvariant" not in out[2].split(">")[0]
    assert out[3].count("<mtr>") == 2 and ">d<" in out[3]
    assert ">c<" not in out[4] and out[4].count("<mtd>") == 2
    assert "native code" not in out[5]


def test_an_artifact_is_a_card_and_its_title_stays_text():
    out = _render(['```html artifact title="<img src=x onerror=alert(1)>"\n<script>alert(2)</script>\n```',
                   "```html\n" + "<p>x</p>\n" * 6 + "```", '```svg artifact\n<svg onload="x"></svg>\n```'])
    assert 'class="artcard"' in out[0] and "<img" not in out[0] and "<script" not in out[0]
    assert "Preview" in out[1] and "artcard" not in out[1]
    assert "Image (SVG)" in out[2] and "<svg onload" not in out[2]


def test_a_document_fenced_with_four_holds_code_fenced_with_three():
    doc = '````markdown artifact title="README"\n# Use\n```bash\nmake\n```\nThe end.\n````\nafter'
    out = _render([doc, "```js\nconst a = 1\n```\ntext"])
    assert out[0].count('class="artcard"') == 1 and "after" in out[0] and "make" not in out[0].split("artcard")[0]
    assert "<pre><code" not in out[0]  # (the inner block stays inside the document, not in the chat)
    assert 'data-lang="js"' in out[1] and "<p>text</p>" in out[1]


def test_bold_around_inline_code():
    """Models write **`name`**: the bold wraps the code (it showed as literal ** marks)."""
    out = _render(["**`mean`**: fixed, and `a*b` and `**` stay code"])[0]
    assert "<strong><code class=\"inline\">mean</code></strong>:" in out
    assert "<code class=\"inline\">a*b</code>" in out and "<code class=\"inline\">**</code>" in out

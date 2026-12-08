"""The window's accessibility basics (4.7), checked on its markup."""

import re
from html.parser import HTMLParser
from pathlib import Path

PAGE = Path(__file__).resolve().parents[1] / "src" / "hearth_client" / "webui" / "index.html"


class _Buttons(HTMLParser):
    def __init__(self):
        super().__init__()
        self.open, self.out = None, []

    def handle_starttag(self, tag, attrs):
        if tag == "button":
            self.open = {"attrs": dict(attrs), "text": ""}

    def handle_data(self, data):
        if self.open is not None:
            self.open["text"] += data

    def handle_endtag(self, tag):
        if tag == "button" and self.open is not None:
            self.out.append(self.open)
            self.open = None


def test_one_live_region_dialogs_take_focus_and_every_button_has_a_name():
    html = PAGE.read_text(encoding="utf-8")
    body = html.split("<script>", 1)[0]
    assert len(re.findall(r'aria-live="', body)) == 1 and 'id="announce"' in body
    for m in re.finditer(r'<div class="modal[^"]*"[^>]*>', body):
        assert 'role="dialog"' in m.group(0) and 'aria-modal="true"' in m.group(0) and 'tabindex="-1"' in m.group(0)
    p = _Buttons()
    p.feed(body)
    unnamed = [b for b in p.out if not b["text"].strip() and not b["attrs"].get("aria-label")]
    assert not unnamed, unnamed
    assert 'class="skip" href="#input"' in body

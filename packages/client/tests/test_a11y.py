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
    # one region speaks; the conversation's log role is quieted (B5: else a streaming answer is read twice)
    assert len(re.findall(r'aria-live="(polite|assertive)"', body)) == 1 and 'id="announce"' in body
    assert re.search(r'<div id="thread" role="log" aria-live="off"', body)
    for m in re.finditer(r'<div class="modal[^"]*"[^>]*>', body):
        assert 'role="dialog"' in m.group(0) and 'aria-modal="true"' in m.group(0) and 'tabindex="-1"' in m.group(0)
    p = _Buttons()
    p.feed(body)
    unnamed = [b for b in p.out if not b["text"].strip() and not b["attrs"].get("aria-label")]
    assert not unnamed, unnamed
    assert 'class="skip" href="#input"' in body


def test_a_turn_waits_longer_for_words_that_go_on_and_less_for_a_finished_sentence():
    """4.11: the end of a turn judged by its words as well as silence."""
    import json
    import shutil
    import subprocess

    import pytest
    if not shutil.which("node"):
        pytest.skip("node")
    html = PAGE.read_text(encoding="utf-8")
    a = html.index("function turnEndMs(")
    fn = html[a:html.index("\n}\n", a) + 3]
    cases = ["", "I want to go to Lisbon and", "Book me a train to Lisbon.", "um", "so the thing is, the",
             "What time is it?", "Yes.", "so I was thinking that."]
    out = subprocess.run(["node", "-e", fn + f"console.log(JSON.stringify([...{json.dumps(cases)}.map(t => turnEndMs(1000, t)), turnEndMs(1000, 'What time is it?', false)]))"],
                         capture_output=True, text=True, check=True).stdout
    assert json.loads(out) == [1000, 1600, 700, 1600, 1600, 700, 1000, 1600, 1000]

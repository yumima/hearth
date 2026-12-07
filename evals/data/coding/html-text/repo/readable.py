
from html.parser import HTMLParser

class _P(HTMLParser):
    def __init__(self):
        super().__init__()
        self.out = []
    def handle_data(self, d):
        self.out.append(d)

def html_to_text(html: str) -> str:
    p = _P()
    p.feed(html)
    return "".join(p.out).strip()

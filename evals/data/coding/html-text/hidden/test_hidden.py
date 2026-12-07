
from readable import html_to_text as h
def test_script_style(): assert h("<p>Hi</p><script>var x=1;</script><style>p{}</style>") == "Hi"
def test_blocks():
    t = h("<h1>Title</h1><p>One</p><p>Two<br>Three</p><ul><li>a</li><li>b</li></ul>")
    assert [l.strip() for l in t.splitlines() if l.strip()] == ["Title", "One", "Two", "Three", "a", "b"]
def test_no_double_blank(): assert "\n\n\n" not in h("<p>a</p><p></p><p></p><p>b</p>")
def test_inline_kept(): assert h("<p>a <b>bold</b> word</p>") == "a bold word"

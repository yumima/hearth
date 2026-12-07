
from tokens import estimate_tokens as e
def test_empty(): assert e("") == 1
def test_ascii(): assert e("a" * 400) == 101 and e("abc") == 1
def test_cjk(): assert e("日本語") == 4
def test_mixed(): assert e("abcd日本") == 4

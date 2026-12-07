
from slug import slugify as s
def test_basic(): assert s("Hello, World!") == "hello-world"
def test_accents(): assert s("Crème brûlée à Paris") == "creme-brulee-a-paris"
def test_runs(): assert s("  a -- b__c  ") == "a-b-c"
def test_empty(): assert s("") == "untitled" and s("!!!") == "untitled" and s("日本") == "untitled"
def test_cut(): assert s("abc def ghi", max_len=8) == "abc-def" and len(s("x" * 100)) == 40

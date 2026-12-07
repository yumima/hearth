
from search import merge_results as m
def R(u): return {"url": u}
def test_interleave(): assert [r["url"] for r in m([[R("a.com/1"), R("a.com/2")], [R("b.com/1")]])] == ["a.com/1", "b.com/1", "a.com/2"]
def test_dupes():
    out = m([[R("https://www.x.com/p/"), R("https://y.com")], [R("http://x.com/p"), R("https://z.com")]])
    assert [r["url"] for r in out] == ["https://www.x.com/p/", "https://y.com", "https://z.com"]
def test_limit(): assert len(m([[R(f"a{i}") for i in range(20)]], limit=5)) == 5

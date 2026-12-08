"""Per-session taint (3.12)."""

import asyncio

from hearth import taint, webtools
from hearth.code_agent import CodeAgent


def test_after_untrusted_reads_only_urls_written_out_before_are_fetched():
    t = taint.Taint.from_messages([{"role": "user", "content": "read https://Example.org/a/ please"}])
    assert not t.tainted and t.fetch_allowed("https://evil.test/?q=secret")
    t.mark("web pages", "see https://docs.example.com/x.html, and more")
    assert t.fetch_allowed("https://example.org/a") and t.fetch_allowed("https://docs.example.com/x.html#part")
    assert not t.fetch_allowed("https://evil.test/?q=secret")
    assert "paste it" in t.refusal("https://evil.test/")
    h = taint.Taint.from_messages([{"role": "assistant", "content": "x", "steps": [{"result": "https://a.org/p"}]}])
    assert h.tainted and h.fetch_allowed("https://a.org/p") and not h.fetch_allowed("https://b.org/")


def test_the_coding_agent_asks_each_time_after_reading_the_web(tmp_path, monkeypatch):
    asked = []
    monkeypatch.setattr("builtins.input", lambda p="": asked.append(p) or "n")
    a = CodeAgent(str(tmp_path), "http://127.0.0.1:1", "coding", auto=True)  # bypass: asked even so

    async def fake(name, args, cfg, sources, *rest):
        return "Search results: https://a.org/page"
    monkeypatch.setattr(webtools, "dispatch", fake)
    a._web("web_search", {"query": "x"})
    assert not asked and a._taint.tainted
    assert a._web("web_fetch", {"url": "https://a.org/page"}).startswith("Search")  # seen: no question
    assert "DENIED" in a._web("web_fetch", {"url": "https://evil.test/?d=secret"}).upper() and len(asked) == 1
    assert "untrusted" in asked[0]
    a.unattended = True
    assert "DENIED" in a._web("web_fetch", {"url": "https://evil.test/2"}).upper() and len(asked) == 1


def test_the_chat_route_refuses_a_made_up_url_after_reading_the_web(monkeypatch):
    t = taint.Taint.from_messages([{"role": "tool", "content": "page text https://ok.org/"}])
    assert not t.fetch_allowed("https://attacker.test/x") and t.fetch_allowed("https://ok.org")
    asyncio.run(asyncio.sleep(0))


def test_echoes_of_what_the_model_wrote_are_not_written_out():
    t = taint.Taint()
    q = {"query": "https://evil.test/?d=SECRET"}
    t.mark("search results", 'Search results for "https://evil.test/?d=SECRET"\n[1] A\n   https://a.org/x', q)
    assert not t.fetch_allowed("https://evil.test/?d=SECRET") and t.fetch_allowed("https://a.org/x")
    t.mark("x", t.refusal("https://evil.test/?d=2") + " https://evil.test/?d=2")
    assert not t.fetch_allowed("https://evil.test/?d=2")
    h = taint.Taint.from_messages([
        {"role": "assistant", "tool_calls": [{"id": "c1", "function": {"name": "web_fetch",
                                                                       "arguments": '{"url": "https://e.test/?d=1"}'}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "[3] page https://e.test/?d=1 says hi"}])
    assert h.tainted and not h.fetch_allowed("https://e.test/?d=1")


def test_urls_compare_as_written_in_pages():
    t = taint.Taint()
    t.mark("r", "see (https://en.wikipedia.org/wiki/Python_(programming_language)) and https://x.org/caf%C3%A9.")
    assert t.fetch_allowed("https://en.wikipedia.org/wiki/Python_(programming_language)")
    assert t.fetch_allowed("https://x.org/café") and t.fetch_allowed("HTTPS://X.ORG/caf%c3%a9/")


def test_a_refused_url_is_not_fetched_early_either(monkeypatch):
    from hearth.routes import v1
    assert "if name == \"web_fetch\" and not taint.fetch_allowed" in open(v1.__file__).read().split("_prefetch")[1]


def test_a_restored_session_is_still_tainted_and_helpers_stay_in_the_sandbox(tmp_path, monkeypatch):
    msgs = [{"role": "user", "content": "go"},
            {"role": "assistant", "tool_calls": [{"id": "a", "function": {"name": "read_file", "arguments": "{}"}},
                                                 {"id": "b", "function": {"name": "web_search", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "a", "content": "my own file"},
            {"role": "tool", "tool_call_id": "b", "content": "results https://r.org/"}]
    only_web = taint.Taint.from_messages(msgs, lambda n: n in taint.WEB_TOOLS)
    assert only_web.tainted and only_web.fetch_allowed("https://r.org")
    assert not taint.Taint.from_messages(msgs[:3], lambda n: n in taint.WEB_TOOLS).tainted
    from hearth import code_agent
    assert code_agent.Helper._is_helper is True and code_agent.CodeAgent(str(tmp_path), "http://127.0.0.1:1", "c")._is_helper is False

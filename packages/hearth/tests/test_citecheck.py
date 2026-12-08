"""Quotes checked against their sources (3.9)."""

import asyncio
import json

from hearth import citecheck, toolloop, webtools, websearch


def test_a_quote_is_found_word_for_word_or_flagged():
    texts = {1: "The Port of Velmora handled 4.2 million containers in 2025.",
             2: "Rail freight to Ossan starts in “spring 2027” — after tunnel tests."}
    answer = ('Velmora "handled 4.2 million containers in 2025" [1], and freight starts in '
              '"spring 2027 — after tunnel tests" [2]. It "moved five million boxes" [1]. '
              'Elsewhere "a span with no source seen" [9].')
    got = citecheck.check(answer, texts)
    assert got["checked"] == 3 and got["verified"] == 2
    assert got["unverified"] == [{"quote": "moved five million boxes", "cited": [1]}]
    assert citecheck.found("Port of Velmora … 4.2 million", texts[1])
    assert not citecheck.found("4.2 million … Port of Velmora", texts[1])  # in order
    assert citecheck.check("no quotes here [1]", texts) is None


def test_sources_keep_what_each_said_even_from_earlier_turns():
    src = webtools.Sources()
    text = webtools._format_results([websearch.Result("A", "https://a.org", "alpha says this"),
                                     websearch.Result("B", "https://b.org", "beta says that")], "q", src)
    src.take(webtools.fence(text, "web_search"))
    assert "alpha says this" in src.texts[1] and "beta says that" not in src.texts[1] and not src.read
    again = webtools.Sources.from_messages([{"role": "tool", "content": webtools.fence(text, "web_search")}])
    assert "beta says that" in again.texts[2] and "alpha" not in again.texts[2]


def test_the_check_comes_at_the_end_of_an_answer():
    def sse(o):
        return ("data: " + json.dumps(o) + "\n\n").encode()

    async def agen(chunks):
        for c in chunks:
            yield c

    rounds = [[sse({"choices": [{"delta": {"content": 'It "handled 4.2 million" [1].'}}]}), b"data: [DONE]\n\n"]]

    async def run():
        return [c async for c in toolloop.stream_with_tools(
            lambda body: agen(rounds[0]), {"model": "m", "messages": []}, ("web_search",), None, 4,
            progress="reasoning", after=lambda a: {"hearth_citations": citecheck.check(a, {1: "it handled 4.2 million"})})]
    body = b"".join(asyncio.run(run())).decode()
    assert '"hearth_citations": {"checked": 1, "verified": 1' in body.replace(":", ": ").replace(":  ", ": ") \
        or '"hearth_citations":{"checked":1,"verified":1' in body
    assert body.index("hearth_citations") < body.index("[DONE]")


def test_hearth_s_own_notes_are_not_taken_for_the_page_and_snippets_prove_nothing():
    src = webtools.Sources()
    src.take(webtools.fence('[4] [200] P\n   https://p.org (text/html)\n\n("JIT on by default" is not in this '
                            "page's 107,543 characters)", "web_fetch https://p.org"))
    assert 4 not in src.texts
    src.take(webtools.fence("[5] [200] Q\n   https://q.org (text/html)\n\nReal words here.\n\n…(cut: the page has "
                            "9,000 characters. To read further, call web_fetch again with offset=20)", "web_fetch q"))
    assert src.texts[5].strip().endswith("Real words here.") and 5 in src.read
    assert citecheck.check('"JIT on by default" [4]', {4: "snippet only"}, read=set()) is None  # unchecked
    got = citecheck.check('"Words that are not there" [5]', src.texts, src.read)
    assert got["unverified"] and got["checked"] == 1

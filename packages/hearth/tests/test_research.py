"""Research mode (3.10)."""

import asyncio
import json

from hearth import research, webtools, websearch


def test_a_plan_is_read_from_json_or_lines():
    assert research.plan('Sure: ["When does it open?", "Who builds it?"]', 2, 4) == ["When does it open?", "Who builds it?"]
    assert research.plan("1. When does the tunnel open?\n2) Who is building it?\n- ok", 2, 4) == [
        "When does the tunnel open?", "Who is building it?"]


def test_findings_whose_quotation_is_not_in_the_page_are_dropped():
    texts = {1: "Freight services begin in spring 2027 after tunnel tests.", 2: "The tunnel is 9.4 km long."}
    kept, n, dropped = research.keep_checked(
        'Opens 2027: "services begin in spring 2027" [1]\nLength: "the tunnel is 12 km" [2]\nNo date for passengers.',
        texts)
    assert n == 2 and dropped == 1 and "12 km" not in kept and "No date" in kept
    ex = research.excerpts(kept, texts, 5000)
    assert ex.startswith("[1] …") and "spring 2027" in ex


def test_a_research_run_plans_asks_helpers_one_by_one_and_writes():
    def sse(delta):
        return ("data: " + json.dumps({"choices": [{"delta": delta}]}) + "\n\n").encode()

    asked = []

    async def stream_fn(body):
        sys = body["messages"][0]["content"]
        asked.append(sys[:20])
        if sys.startswith("You plan"):
            yield sse({"content": '["Sub one about X?", "Sub two about Y?"]'})
        elif sys.startswith("You are a research helper"):
            if not any(m.get("role") == "tool" for m in body["messages"]):
                yield sse({"tool_calls": [{"index": 0, "id": "c1", "function": {
                    "name": "web_search", "arguments": json.dumps({"query": body["messages"][1]["content"][-12:]})}}]})
            else:
                yield sse({"content": 'Fact: "alpha beta gamma" [1]\nWrong: "not in any page" [1]'})
        else:
            yield sse({"content": 'Answer: "alpha beta gamma" [1].'})
        yield b"data: [DONE]\n\n"

    sources = webtools.Sources()

    async def dispatch(name, args):  # as the engine's: a page read, and what it said noted
        n = sources.number("https://a.org", "A")
        out = webtools.fence(f"[{n}] [200] A\n   https://a.org (text/html)\n\nalpha beta gamma delta",
                             "web_fetch https://a.org")
        sources.take(out)
        return out

    async def go():
        return [c async for c in research.run(
            [{"role": "user", "content": "Tell me about X and Y"}], {"model": "m"}, mode="normal",
            stream_fn=stream_fn, dispatch=lambda: dispatch, sources=sources, tool_specs=[], progress="reasoning",
            excerpt_chars=6000)]
    out = b"".join(asyncio.run(go())).decode()
    assert asked[0].startswith("You plan") and asked[-1].startswith("Write the answer")
    assert out.count('"hearth_tool"') >= 2  # the helpers' searches, shown
    assert "1 finding(s) dropped" in out
    assert '"hearth_research"' in out and '"verified":1' in out.replace(" ", "")
    assert out.rstrip().endswith("data: [DONE]")


def test_excerpts_find_the_quote_in_the_page_itself_and_errors_end_the_run():
    page = ("intro\n\n\n   " * 4000) + "Freight services   begin in\nspring 2027." + " tail" * 50
    ex = research.excerpts('"services begin in spring 2027" [1]', {1: page}, 5000)
    assert "spring 2027" in ex

    async def broken(body):
        yield ('data: {"error": {"message": "model unloaded"}}\n\n').encode()

    async def go():
        return [c async for c in research.run([{"role": "user", "content": "q?"}], {"model": "m"}, mode="normal",
                                              stream_fn=broken, dispatch=lambda: None, sources=webtools.Sources(),
                                              tool_specs=[], progress="reasoning", excerpt_chars=6000)]
    out = b"".join(asyncio.run(go())).decode()
    assert "model unloaded" in out and out.rstrip().endswith("[DONE]") and "Sub-questions" not in out

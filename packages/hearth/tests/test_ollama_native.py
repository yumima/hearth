"""Native (/api/chat) translation in the Ollama backend.

The think-toggle path talks to Ollama's native API and translates its NDJSON
back into OpenAI shapes. These tests drive that translation with a fake httpx
client — no Ollama needed — covering the happy path and the in-band error
case (HTTP 200 + an {"error": ...} line with no `done` frame) that must still
surface and terminate the stream.
"""

from __future__ import annotations

import asyncio

from hearth.backends.ollama import OllamaBackend


class _FakeStream:
    def __init__(self, lines: list[str]):
        self._lines = lines

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    def raise_for_status(self):
        pass

    async def aiter_lines(self):
        for ln in self._lines:
            yield ln


class _FakeResp:
    def __init__(self, obj: dict):
        self._obj = obj

    def raise_for_status(self):
        pass

    def json(self):
        return self._obj


class _FakeClient:
    def __init__(self, lines=None, post_obj=None):
        self._lines = lines or []
        self._post_obj = post_obj or {}
        self.posted: dict | None = None

    def stream(self, method, url, json=None):
        self.posted = json
        return _FakeStream(self._lines)

    async def post(self, url, json=None):
        self.posted = json
        return _FakeResp(self._post_obj)


def _backend(client) -> OllamaBackend:
    b = OllamaBackend("ollama", "http://127.0.0.1:0")
    asyncio.run(b._client.aclose())  # drop the real client created in __init__
    b._client = client
    return b


def _drain(agen) -> bytes:
    async def collect():
        return b"".join([c async for c in agen])
    return asyncio.run(collect())


def test_native_stream_translates_thinking_and_content():
    client = _FakeClient(lines=[
        '{"message":{"role":"assistant","thinking":"hmm"}}',
        '{"message":{"content":"4"}}',
        '{"message":{"content":""},"done":true,"done_reason":"stop","eval_count":3}',
    ])
    out = _drain(_backend(client).chat_stream_native({"model": "m", "messages": []}, False))
    assert b'"reasoning": "hmm"' in out      # thinking -> reasoning
    assert b'"content": "4"' in out          # content -> content
    assert b'"finish_reason": "stop"' in out
    assert out.count(b"data: [DONE]") == 1   # terminated exactly once
    assert client.posted["think"] is False   # think forwarded to native body


def test_native_stream_surfaces_error_line_and_still_terminates():
    # HTTP 200 then an error line, no `done` frame — the pre-fix blind spot.
    client = _FakeClient(lines=['{"error":"model failed to load"}'])
    out = _drain(_backend(client).chat_stream_native({"model": "m", "messages": []}, True))
    assert b"model failed to load" in out
    assert b'"error"' in out
    assert b"data: [DONE]" in out            # stream still terminated


def test_native_stream_terminates_without_done_frame():
    # Stream ends cleanly but Ollama never sent done:true (truncation / drop).
    client = _FakeClient(lines=['{"message":{"content":"hi"}}'])
    out = _drain(_backend(client).chat_stream_native({"model": "m", "messages": []}, False))
    assert b'"content": "hi"' in out
    assert out.count(b"data: [DONE]") == 1


def test_native_nonstream_raises_on_error_object():
    client = _FakeClient(post_obj={"error": "boom"})
    backend = _backend(client)
    try:
        asyncio.run(backend.chat_native({"model": "m", "messages": []}, False))
    except RuntimeError as e:
        assert "boom" in str(e)
    else:
        raise AssertionError("expected RuntimeError on in-band error object")


def test_native_nonstream_translates_message():
    client = _FakeClient(post_obj={
        "model": "qwen3:8b",
        "message": {"role": "assistant", "content": "4", "thinking": "t"},
        "done_reason": "stop", "prompt_eval_count": 5, "eval_count": 2,
    })
    out = asyncio.run(_backend(client).chat_native({"model": "m", "messages": []}, False))
    assert out["choices"][0]["message"]["content"] == "4"
    assert out["choices"][0]["message"]["reasoning"] == "t"
    assert out["choices"][0]["finish_reason"] == "stop"
    assert out["usage"]["total_tokens"] == 7
    assert out["object"] == "chat.completion"


def test_native_options_put_the_request_over_hearths_defaults():
    b = _backend(_FakeClient())
    body = b._to_native({"model": "m", "messages": [], "temperature": 0.2, "presence_penalty": 0.0, "num_ctx": 4096,
                         "_options": {"temperature": 0.7, "top_k": 20, "presence_penalty": 1.5,
                                      "draft_num_predict": 2}}, False, False)
    assert body["options"] == {"temperature": 0.2, "top_k": 20, "presence_penalty": 0.0,
                               "draft_num_predict": 2, "num_ctx": 4096}
    assert "_options" not in body


# ── 1.1: what an OpenAI request asks for reaches /api/chat ───────────────────

_TOOLS = [{"type": "function", "function": {"name": n, "parameters": {"type": "object"}}} for n in ("a", "b")]


def _native(**req):
    b = OllamaBackend("ollama", "http://127.0.0.1:0")
    asyncio.run(b._client.aclose())
    return b._to_native({"model": "m", "messages": [{"role": "user", "content": "hi"}], **req}, False, False)


def test_response_format_becomes_native_format():
    assert _native(response_format={"type": "json_object"})["format"] == "json"
    schema = {"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]}
    assert _native(response_format={"type": "json_schema", "json_schema": {"name": "s", "schema": schema}})["format"] == schema
    assert "format" not in _native(response_format={"type": "text"})


def test_stop_and_max_completion_tokens_reach_the_options():
    assert _native(stop="END")["options"]["stop"] == ["END"]
    assert _native(stop=["a", "b"])["options"]["stop"] == ["a", "b"]
    assert _native(max_completion_tokens=7)["options"]["num_predict"] == 7


def test_tool_choice():
    assert "tools" not in _native(tools=_TOOLS, tool_choice="none")
    assert _native(tools=_TOOLS, tool_choice="auto")["tools"] == _TOOLS
    named = _native(tools=_TOOLS, tool_choice={"type": "function", "function": {"name": "b"}})
    assert [t["function"]["name"] for t in named["tools"]] == ["b"]
    assert named["messages"][0] == {"role": "system", "content": "Answer by calling the b tool."}
    req = _native(tools=_TOOLS, tool_choice="required",
                  messages=[{"role": "system", "content": "Be brief."}, {"role": "user", "content": "hi"}])
    assert req["messages"][0]["content"] == "Be brief.\n\nAnswer by calling one of the tools." and len(req["messages"]) == 2


_DONE_LINE = '{"message":{"content":""},"done":true,"done_reason":"stop","prompt_eval_count":5,"eval_count":3}'


def test_a_stream_reports_its_usage():
    import json
    out = _drain(_backend(_FakeClient(lines=['{"message":{"content":"x"}}', _DONE_LINE]))
                 .chat_stream_native({"model": "m", "messages": []}, False))
    last = json.loads(out.decode().split("data: ")[-2])
    assert last["usage"] == {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8}
    out = _drain(_backend(_FakeClient(lines=['{"message":{"content":"x"}}', _DONE_LINE]))
                 .chat_stream_native({"model": "m", "messages": [], "stream_options": {"include_usage": True}}, False))
    frames = [json.loads(f) for f in out.decode().split("data: ")[1:-1]]
    assert frames[-1]["choices"] == [] and frames[-1]["usage"]["total_tokens"] == 8
    assert "usage" not in frames[-2]  # once, as OpenAI sends it


class _Seq:
    """A client that answers each post with the next object, and keeps what it was sent."""

    def __init__(self, *objs):
        self.objs, self.sent = list(objs), []

    async def post(self, url, json=None):
        self.sent.append(json)
        return _FakeResp(self.objs.pop(0))


def test_a_required_call_comes_even_when_the_model_answers_in_words():
    import json
    words = {"message": {"role": "assistant", "content": "Hello!"}, "done": True, "prompt_eval_count": 4, "eval_count": 2}
    args = {"message": {"role": "assistant", "content": '{"tz": "UTC"}'}, "done": True, "prompt_eval_count": 6, "eval_count": 3}
    tools = [{"type": "function", "function": {"name": "get_time", "parameters": {"type": "object", "properties": {"tz": {"type": "string"}}}}}]
    c = _Seq(words, args)
    out = _backend(c).chat_native({"model": "m", "messages": [{"role": "user", "content": "hi"}], "tools": tools,
                                   "tool_choice": "required"}, False)
    out = asyncio.run(out)
    call = out["choices"][0]["message"]["tool_calls"][0]
    assert call["function"] == {"name": "get_time", "arguments": '{"tz": "UTC"}'} and out["choices"][0]["finish_reason"] == "tool_calls"
    assert c.sent[1]["format"] == tools[0]["function"]["parameters"] and "tools" not in c.sent[1]
    assert out["usage"]["total_tokens"] == 15
    assert json.loads(call["function"]["arguments"]) == {"tz": "UTC"}


def test_a_forced_call_streams_whole():
    tools = [{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}]
    call = {"message": {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "f", "arguments": {}}}]}, "done": True}
    out = _drain(_backend(_Seq(call)).chat_stream_native(
        {"model": "m", "messages": [], "tools": tools, "tool_choice": "required", "stream": True}, False))
    assert b'"tool_calls"' in out and b'"finish_reason": "tool_calls"' in out and out.endswith(b"data: [DONE]\n\n")


def test_a_grammar_waits_for_a_round_without_tools():
    body = _native(tools=_TOOLS, response_format={"type": "json_object"})
    assert "format" not in body and "a JSON object" in body["messages"][0]["content"]
    assert _native(response_format={"type": "json_object"})["format"] == "json"


def test_a_named_tool_that_is_not_offered_is_not_asked_for():
    body = _native(tools=_TOOLS, tool_choice={"type": "function", "function": {"name": "c"}})
    assert body["tools"] == _TOOLS and body["messages"][0]["role"] == "user"


def test_an_explicit_zero_is_kept():
    assert _native(max_completion_tokens=0, max_tokens=500)["options"]["num_predict"] == 0


def test_a_think_level_reaches_ollama():
    b = OllamaBackend("ollama", "http://127.0.0.1:0")
    asyncio.run(b._client.aclose())
    assert b._to_native({"model": "m", "messages": []}, "low", False)["think"] == "low"

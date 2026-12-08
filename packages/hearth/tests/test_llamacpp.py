"""llama-server as a runtime (3.13), against a fake server."""

import asyncio
import json

import httpx

from hearth.backends import LlamaServerBackend, build
from hearth.backends.base import Capabilities


def _fake(props, seen):
    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/props":
            return httpx.Response(200, json=props)
        if req.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        if req.url.path == "/v1/chat/completions":
            body = json.loads(req.read())
            seen.append(body)
            if body.get("stream"):
                sse = ('data: {"choices":[{"delta":{"reasoning_content":"hmm"}}]}\n\n'
                       'data: {"choices":[{"delta":{"content":"hi"}}]}\n\ndata: [DONE]\n\n')
                return httpx.Response(200, stream=httpx.ByteStream(sse.encode()), headers={"content-type": "text/event-stream"})
            return httpx.Response(200, json={"choices": [{"message": {"content": "hi"}}]})
        return httpx.Response(404)
    return handler


def _backend(props, seen):
    b = build("llama", "llamacpp", "http://127.0.0.1:8080/v1")
    assert isinstance(b, LlamaServerBackend)
    b._client = httpx.AsyncClient(base_url=b.base_url, transport=httpx.MockTransport(_fake(props, seen)))
    return b


def test_capabilities_come_from_the_servers_props():
    b = _backend({"total_slots": 3, "modalities": {"vision": True}}, [])
    assert asyncio.run(b.health()) is True
    c = b.capabilities
    assert c.slots == 3 and c.vision and c.grammar and c.json_schema and c.think and not c.load_unload


def test_think_options_and_slot_are_put_as_llama_server_takes_them():
    seen = []
    b = _backend({}, seen)

    async def go():
        return [c async for c in b.chat_stream_native(
            {"model": "m", "messages": [], "stream": True, "num_ctx": 8192, "slot": 1,
             "_options": {"temperature": 0.6, "num_gpu": 99, "top_k": 20}}, "high")]
    out = b"".join(asyncio.run(go())).decode()
    body = seen[0]
    assert body["chat_template_kwargs"] == {"enable_thinking": True} and body["id_slot"] == 1
    assert body["temperature"] == 0.6 and body["top_k"] == 20
    assert not {"num_ctx", "num_gpu", "_options", "slot"} & set(body)
    assert '"reasoning":"hmm"' in out and "reasoning_content" not in out  # (renamed as hearth names thought)
    asyncio.run(b.chat({"model": "m", "messages": [], "slot": 0}))
    assert seen[1]["id_slot"] == 0 and "chat_template_kwargs" not in seen[1]


def test_the_ollama_backend_has_one_slot_and_no_grammar():
    from hearth.backends.ollama import _CAPS
    assert isinstance(_CAPS, Capabilities) and _CAPS.slots == 1 and not _CAPS.grammar and _CAPS.json_schema


def test_an_event_split_across_reads_is_still_renamed_and_mtp_needs_a_draft_model():
    from hearth.backends import llamacpp

    async def pieces():
        yield b'data: {"choices":[{"delta":{"reasoning_con'
        yield b'tent":"x"}}]}\n\ndata: [DONE]\n\n'

    async def go():
        return b"".join([c async for c in llamacpp._events_named(pieces())]).decode()
    out = asyncio.run(go())
    assert '"reasoning":"x"' in out and out.endswith("data: [DONE]\n\n")
    b = _backend({"total_slots": 1, "default_generation_settings": {"n_ctx": 8192, "speculative.n_max": 16}}, [])
    asyncio.run(b.refresh())
    assert not b.capabilities.mtp and b.n_ctx == 8192
    assert llamacpp._message_named({"choices": [{"message": {"reasoning_content": "r", "content": "c"}}]}) == {
        "choices": [{"message": {"reasoning": "r", "content": "c"}}]}

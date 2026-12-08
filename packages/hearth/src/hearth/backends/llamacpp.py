"""llama.cpp's llama-server as a runtime (3.13, DESIGN.md "Runtime layer").

What it brings over Ollama: several slots (a sub-agent keeps its own cache
instead of evicting the main conversation's), GBNF and JSON-schema
constrained decoding (tool calls that always parse), speculative decoding /
MTP, and GGUFs Ollama can't import. Adopted for a role only when it wins on
the suites (`hearth model use … --provider <a llamacpp backend>`, then the
evals); Ollama stays the default.

The person runs llama-server (one model per server, `--jinja` for tool calls):

    llama-server -m qwen.gguf --jinja -c 65536 -np 2 --port 8080
    hearth provider add llama --type llamacpp --base-url http://127.0.0.1:8080/v1

It speaks OpenAI's API, so this is the OpenAI adapter plus what is its own:
capabilities read from /props, hearth's `think` as the chat template's
enable_thinking, hearth's slot as id_slot, and Ollama's load options left out.
"""

from __future__ import annotations

import json
import time
from typing import AsyncIterator

import httpx

from .base import Capabilities
from .openai import OpenAIBackend

_PROPS_TTL_S = 60.0
_PROPS_RETRY_S = 5.0  # (after a failed look: not one per request while the server is down)
# sampling it understands; Ollama's load options (num_ctx, num_gpu, …) are the server's own flags here
_SAMPLING = ("temperature", "top_p", "top_k", "min_p", "presence_penalty", "frequency_penalty",
             "repeat_penalty", "seed", "stop", "max_tokens")
_BASE_CAPS = Capabilities(chat=True, embeddings=True, streaming=True, tools=True, vision=False,
                          json_mode=True, json_schema=True, grammar=True, think=True, slots=1,
                          mtp=False, prefix_cache=True, load_unload=False)


class LlamaServerBackend(OpenAIBackend):
    kind = "llamacpp"

    def __init__(self, name: str, base_url: str, timeout: float = 3600.0):
        super().__init__(name, base_url, "", timeout)
        self.capabilities = _BASE_CAPS
        self._props_at, self._props_ok = 0.0, False
        self.n_ctx: int | None = None  # the context the server was started with (-c), once known

    @property
    def _root(self) -> str:
        return self.base_url[: -len("/v1")] if self.base_url.endswith("/v1") else self.base_url

    async def refresh(self) -> Capabilities:
        """What this server can do, from /props (slots, vision, a draft model)."""
        if time.monotonic() - self._props_at < (_PROPS_TTL_S if self._props_ok else _PROPS_RETRY_S):
            return self.capabilities
        try:
            r = await self._client.get(self._root + "/props")
            p = r.json() if r.status_code == 200 else {}
        except (httpx.HTTPError, ValueError):
            p = {}
        self._props_at, self._props_ok = time.monotonic(), isinstance(p, dict) and bool(p)
        if isinstance(p, dict) and p:
            mods = p.get("modalities") if isinstance(p.get("modalities"), dict) else {}
            settings = p.get("default_generation_settings") if isinstance(
                p.get("default_generation_settings"), dict) else {}
            spec = p.get("speculative") if isinstance(p.get("speculative"), dict) else {}
            n_ctx = settings.get("n_ctx") or p.get("n_ctx")
            self.n_ctx = int(n_ctx) if isinstance(n_ctx, int) and n_ctx > 0 else None
            self.capabilities = Capabilities(**{
                **_BASE_CAPS.__dict__,
                "slots": max(1, int(p.get("total_slots") or 1)),
                "vision": bool(mods.get("vision")),
                # (only a draft model actually loaded: n_max has a default either way)
                "mtp": bool(spec.get("draft_model") or spec.get("model_draft") or p.get("model_draft")),
            })
        return self.capabilities

    async def health(self) -> bool:
        try:
            r = await self._client.get(self._root + "/health")
            ok = r.status_code == 200
        except httpx.HTTPError:
            return False
        if ok:
            await self.refresh()
        return ok

    @staticmethod
    def _body(payload: dict, think: bool | str | None) -> dict:
        """hearth's request as llama-server takes it."""
        opts = next((payload[k] for k in ("_options", "options") if isinstance(payload.get(k), dict)), {})
        body = {k: v for k, v in payload.items() if k not in ("_options", "options", "num_ctx", "keep_alive", "slot")}
        for k in _SAMPLING:  # (from the native path's options: the model makers' sampling)
            if k in opts and k not in body:
                body[k] = opts[k]
        if think is not None:
            body["chat_template_kwargs"] = {**(body.get("chat_template_kwargs") or {}),
                                            "enable_thinking": bool(think)}
            body.setdefault("reasoning_format", "deepseek")  # thought apart, as reasoning_content
        if isinstance(payload.get("slot"), int) and not isinstance(payload.get("slot"), bool):
            body["id_slot"] = payload["slot"]  # a sub-agent's own cache
        return body

    async def chat(self, payload: dict) -> dict:
        return _message_named(await super().chat(self._body(payload, None)))

    def chat_stream(self, payload: dict) -> AsyncIterator[bytes]:
        return _events_named(super().chat_stream(self._body(payload, None)))

    async def chat_native(self, payload: dict, think: bool | str) -> dict:
        return _message_named(await super().chat(self._body(payload, think)))

    def chat_stream_native(self, payload: dict, think: bool | str) -> AsyncIterator[bytes]:
        return _events_named(super().chat_stream(self._body(payload, think)))

    async def pull(self, model: str) -> AsyncIterator[bytes]:
        yield json.dumps({"status": "error: llama-server serves the GGUF it was started with; "
                                    "start it with another -m to change models"}).encode() + b"\n"

    async def delete(self, model: str) -> None:
        raise NotImplementedError("llama-server doesn't manage model files")


def _named(d: dict) -> None:
    """llama-server calls thought reasoning_content; hearth calls it reasoning
    (as Ollama's path does). Renamed, not copied: it isn't sent back twice."""
    if isinstance(d, dict) and "reasoning_content" in d:
        rc = d.pop("reasoning_content")
        if rc and not d.get("reasoning"):
            d["reasoning"] = rc


def _message_named(out: dict) -> dict:
    for c in (out.get("choices") or []) if isinstance(out, dict) else []:
        if isinstance(c, dict):
            _named(c.get("message"))
    return out


async def _events_named(chunks: AsyncIterator[bytes]) -> AsyncIterator[bytes]:
    """The stream, an SSE event at a time (a network read can end mid-event),
    with thought named as hearth names it."""
    buf = b""
    async for chunk in chunks:
        buf += chunk
        while b"\n\n" in buf:
            event, buf = buf.split(b"\n\n", 1)
            yield _event_named(event) + b"\n\n"
    if buf:
        yield _event_named(buf)


def _event_named(event: bytes) -> bytes:
    if b"reasoning_content" not in event:
        return event
    out = []
    for line in event.split(b"\n"):
        if line.startswith(b"data: {"):
            try:
                o = json.loads(line[6:])
                for c in o.get("choices") or []:
                    _named(c.get("delta"))
                line = b"data: " + json.dumps(o, separators=(",", ":")).encode()
            except (ValueError, AttributeError, TypeError):
                pass
        out.append(line)
    return b"\n".join(out)

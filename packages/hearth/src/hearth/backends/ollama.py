"""Ollama backend adapter.

Ollama already serves an OpenAI-compatible surface (`/v1/chat/completions`,
`/v1/embeddings`, `/v1/models`) plus a native lifecycle API (`/api/pull`,
`/api/delete`, `/api/tags`, `/api/version`). Hearth fronts it to add the
role registry, unified admin, host-header security, and (M2) tool-call
repair — so this adapter is mostly a faithful streaming proxy.

The single standalone Ollama binary bundles its own CUDA runtime, so on this
box it lights up the RTX 5070 Ti (Blackwell / CUDA 13) without a system CUDA
toolkit. We never touch the GL/Vulkan display path the dGPU is wedged on.
"""

from __future__ import annotations

import json
import secrets
import time
from typing import AsyncIterator

import httpx

from .base import Capabilities, ModelInfo


class _NoThink(Exception):
    """Internal: a non-reasoning model rejected `think:true`; retry without it."""

# Ollama serves both chat and embeddings, streams, and (for tool-capable
# models like Qwen2.5) emits OpenAI `tool_calls`.
_CAPS = Capabilities(
    chat=True, embeddings=True, streaming=True, tools=True, vision=True, json_mode=True,
    json_schema=True, think=True, load_unload=True,  # (format: <schema>; one request at a time on one GPU)
)


class OllamaBackend:
    def __init__(self, name: str, base_url: str, timeout: float = 3600.0):
        self.name = name
        self.base_url = base_url.rstrip("/")
        self.capabilities = _CAPS
        # Long read timeout: a non-streaming request is silent until it finishes,
        # and a model partly on the CPU can take most of an hour over a long
        # reasoning answer (about 3 tok/s). Connect timeout stays short so a dead backend fails
        # fast into the consumer's no-failover banner.
        self._client = httpx.AsyncClient(
            base_url=self.base_url,
            timeout=httpx.Timeout(timeout, connect=5.0),
        )

    async def health(self) -> bool:
        try:
            r = await self._client.get("/api/version")
            return r.status_code == 200
        except httpx.HTTPError:
            return False

    async def list_models(self) -> list[ModelInfo]:
        r = await self._client.get("/api/tags")
        r.raise_for_status()
        data = r.json()
        out: list[ModelInfo] = []
        for m in data.get("models", []):
            details = m.get("details") or {}
            out.append(
                ModelInfo(
                    id=m.get("name") or m.get("model", ""),
                    size_bytes=m.get("size"),
                    family=details.get("family"),
                )
            )
        return out

    # ---- chat ------------------------------------------------------------
    async def chat(self, payload: dict) -> dict:
        r = await self._client.post("/v1/chat/completions", json=payload)
        r.raise_for_status()
        return r.json()

    async def chat_stream(self, payload: dict) -> AsyncIterator[bytes]:
        body = {**payload, "stream": True}
        async with self._client.stream(
            "POST", "/v1/chat/completions", json=body
        ) as r:
            r.raise_for_status()
            async for chunk in r.aiter_raw():
                if chunk:
                    yield chunk

    # ---- chat with explicit reasoning control (native /api/chat) ----------
    #
    # Ollama's OpenAI `/v1` surface can't toggle a reasoning model's thinking;
    # only the native `/api/chat` honours a `think` boolean. When a consumer
    # sets `think` we route here and translate the native NDJSON back into the
    # OpenAI shapes the rest of the stack already speaks (message.thinking ->
    # reasoning, message.content -> content) so callers see no difference.
    @staticmethod
    def _to_native_messages(messages: list) -> list:
        """Translate an OpenAI message list into native /api/chat shape.

        The native API is not merely a different envelope — three fields differ
        in *type*, and each one is a hard 400 if passed through unchanged:

        * assistant ``tool_calls[].function.arguments`` is an object here, but a
          JSON string in OpenAI. Replaying our own tool history without this
          gets "Value looks like object, but can't find closing '}' symbol".
        * a tool result identifies its tool by ``tool_name``, not ``name``.
        * multimodal content is a plain string plus a base64 ``images`` list,
          not a list of typed parts.
        """
        out: list[dict] = []
        for m in messages:
            role = m.get("role", "user")
            content = m.get("content")
            images: list[str] = []
            if isinstance(content, list):
                # OpenAI content parts → native text + images.
                texts: list[str] = []
                for part in content:
                    if not isinstance(part, dict):
                        continue
                    if part.get("type") == "text":
                        texts.append(part.get("text") or "")
                    elif part.get("type") == "image_url":
                        url = ((part.get("image_url") or {}).get("url") or "")
                        # Native takes raw base64, so strip any data: prefix.
                        # A remote URL has nothing to strip and is passed as-is
                        # for Ollama to reject clearly rather than us guessing.
                        images.append(url.split(",", 1)[1] if url.startswith("data:") else url)
                content = "\n".join(t for t in texts if t)
            nm: dict = {"role": role, "content": content or ""}
            if images:
                nm["images"] = images
            elif m.get("images"):
                nm["images"] = m["images"]
            if role == "assistant" and m.get("tool_calls"):
                calls = []
                for tc in m["tool_calls"]:
                    fn = tc.get("function") or {}
                    args = fn.get("arguments")
                    if isinstance(args, str):
                        try:
                            args = json.loads(args or "{}")
                        except (json.JSONDecodeError, ValueError):
                            args = {}
                    calls.append({"function": {"name": fn.get("name", ""),
                                               "arguments": args if isinstance(args, dict) else {}}})
                nm["tool_calls"] = calls
            elif role == "tool":
                name = m.get("name") or m.get("tool_name")
                if name:
                    nm["tool_name"] = name
            out.append(nm)
        return out

    def _to_native(self, payload: dict, think: bool | str, stream: bool) -> dict:
        body = {
            "model": payload["model"],
            "messages": self._to_native_messages(payload.get("messages", [])),
            "stream": stream,
            "think": think,
        }
        if payload.get("tools"):
            body["tools"] = payload["tools"]
        self._tool_choice(body, payload.get("tool_choice"))
        # Structured output: OpenAI's response_format is native `format`
        # ("json", or the JSON Schema itself, which Ollama enforces by grammar).
        # A grammar holds every token, so with tools on offer (a call is not JSON
        # of that shape) the model is told instead, and the grammar waits for a
        # round with no tools.
        rf = payload.get("response_format") or {}
        fmt = None
        if rf.get("type") == "json_object":
            fmt = "json"
        elif rf.get("type") == "json_schema":
            fmt = (rf.get("json_schema") or {}).get("schema") or "json"
        if fmt is not None and not body.get("tools"):
            body["format"] = fmt
        elif fmt is not None:
            want = "a JSON object" if fmt == "json" else f"JSON matching this schema: {json.dumps(fmt)}"
            self._note(body, f"When you answer rather than call a tool, answer with {want} and nothing else.")
        # Hearth's own defaults for the model (routes/v1.py), under what the
        # request itself sets.
        opts: dict = dict(payload.get("_options") or {})
        for name in ("temperature", "top_p", "presence_penalty", "frequency_penalty", "seed"):
            if payload.get(name) is not None:
                opts[name] = payload[name]
        most = payload.get("max_completion_tokens")
        most = payload.get("max_tokens") if most is None else most
        if most is not None:
            opts["num_predict"] = most
        stop = payload.get("stop")
        if stop:
            opts["stop"] = [stop] if isinstance(stop, str) else list(stop)
        # Per-request context window. Ollama's OpenAI-compatible surface has no
        # field for this, so a role that needs a bigger window (tool results and
        # fetched pages are long) can only get one down this native path —
        # otherwise the daemon-wide default applies and Ollama silently drops
        # the oldest messages, i.e. the system prompt and the user's request.
        if payload.get("num_ctx"):
            opts["num_ctx"] = int(payload["num_ctx"])
        if opts:
            body["options"] = opts
        return body

    @staticmethod
    def _tool_choice(body: dict, choice) -> None:
        """OpenAI's tool_choice, which /api/chat has no field for. "none" offers
        no tools; a named function offers only that one; "required" and a named
        one also tell the model, in the system message, that it must call one
        (the model decides in the end: there is no grammar for "a call")."""
        tools = body.get("tools")
        if not tools or choice in (None, "auto"):
            return
        if choice == "none":
            body.pop("tools")
            return
        name = ((choice or {}).get("function") or {}).get("name") if isinstance(choice, dict) else None
        if name:
            only = [t for t in tools if (t.get("function") or {}).get("name") == name]
            if not only:  # a tool that isn't offered: no one to call, so none is asked for
                return
            body["tools"] = only
        if choice == "required" or name:
            OllamaBackend._note(body, f"Answer by calling the {name} tool." if name
                                else "Answer by calling one of the tools.")

    @staticmethod
    def _note(body: dict, note: str) -> None:
        """A line added to the system message (one made if there is none)."""
        msgs = body["messages"]
        if msgs and msgs[0].get("role") == "system":
            msgs[0] = {**msgs[0], "content": f"{msgs[0].get('content') or ''}\n\n{note}".strip()}
        else:
            msgs.insert(0, {"role": "system", "content": note})

    @staticmethod
    def _native_tool_calls(msg: dict) -> list[dict]:
        """Translate native tool calls into the OpenAI shape.

        Two differences to bridge: native `arguments` is a JSON *object* where
        OpenAI wants a JSON *string*, and native calls carry no id, which the
        tool-result protocol needs to correlate on.
        """
        out: list[dict] = []
        for i, tc in enumerate(msg.get("tool_calls") or []):
            fn = tc.get("function") or {}
            args = fn.get("arguments")
            if not isinstance(args, str):
                args = json.dumps(args if args is not None else {})
            out.append({"index": i,
                        "id": tc.get("id") or f"call_{secrets.token_hex(6)}",
                        "type": "function",
                        "function": {"name": fn.get("name", ""), "arguments": args}})
        return out

    @staticmethod
    def _usage(obj: dict) -> dict:
        pt, ct = obj.get("prompt_eval_count") or 0, obj.get("eval_count") or 0
        return {"prompt_tokens": pt, "completion_tokens": ct, "total_tokens": pt + ct}

    @staticmethod
    def _err_text(err) -> str:
        if isinstance(err, dict):
            return err.get("message") or err.get("error") or str(err)
        return str(err)

    @staticmethod
    def _is_no_think(err) -> bool:
        # Ollama rejects `think:true` on non-reasoning models (e.g. glm4) with
        # "<model> does not support thinking". That's a capability mismatch, not
        # a failure — we degrade to a plain answer rather than erroring.
        return err is not None and "does not support thinking" in OllamaBackend._err_text(err).lower()

    @staticmethod
    def _forced(payload: dict) -> bool:
        tc, tools = payload.get("tool_choice"), payload.get("tools") or []
        if isinstance(tc, dict):
            name = (tc.get("function") or {}).get("name")
            return any((t.get("function") or {}).get("name") == name for t in tools)
        return bool(tools) and tc == "required"

    async def chat_native(self, payload: dict, think: bool | str) -> dict:
        out = await self._chat_native_once(payload, think)
        if not self._forced(payload) or out["choices"][0]["message"].get("tool_calls"):
            return out
        # tool_choice said a call must come, and the model answered in words.
        # One tool: ask for its arguments with its schema as the grammar, which
        # can't come back as anything else. Several: once more, said plainly.
        body = self._to_native(payload, think, False)
        tools = body.get("tools") or []
        if len(tools) == 1:
            fn = tools[0].get("function") or {}
            ask = {**payload, "tools": None, "tool_choice": None,
                   "response_format": {"type": "json_schema", "json_schema": {
                       "schema": fn.get("parameters") or {"type": "object"}}},
                   "messages": [*payload.get("messages", []), {"role": "user", "content":
                       f"Call the {fn.get('name')} tool now: give only its arguments, as JSON."}]}
            got = await self._chat_native_once(ask, False)
            args = got["choices"][0]["message"].get("content") or "{}"
            try:
                json.loads(args)
            except ValueError:
                return out
            call = {"id": "call_" + secrets.token_hex(6), "type": "function",
                    "function": {"name": fn.get("name"), "arguments": args}}
            out["choices"][0]["message"] = {"role": "assistant", "content": "", "tool_calls": [call]}
            out["choices"][0]["finish_reason"] = "tool_calls"
            for k, v in got.get("usage", {}).items():
                out["usage"][k] = out["usage"].get(k, 0) + v
            return out
        again = {**payload, "messages": [*payload.get("messages", []), {"role": "user", "content":
                 "Answer by calling one of the tools, not in words."}]}
        return await self._chat_native_once(again, think)

    async def _chat_native_once(self, payload: dict, think: bool | str) -> dict:
        r = await self._client.post("/api/chat", json=self._to_native(payload, think, False))
        r.raise_for_status()
        obj = r.json()
        # Non-reasoning model asked to think → retry once without thinking so the
        # caller gets a normal completion instead of an error.
        if think and self._is_no_think(obj.get("error")):
            r = await self._client.post("/api/chat", json=self._to_native(payload, False, False))
            r.raise_for_status()
            obj = r.json()
        # Ollama can answer 200 with an in-band error object — turn it into an
        # exception so the route surfaces a 502 instead of an empty completion.
        if obj.get("error"):
            raise RuntimeError(self._err_text(obj["error"]))
        msg = obj.get("message") or {}
        out_msg: dict = {"role": msg.get("role") or "assistant", "content": msg.get("content") or ""}
        if msg.get("thinking"):
            out_msg["reasoning"] = msg["thinking"]
        calls = self._native_tool_calls(msg)
        if calls:
            out_msg["tool_calls"] = [{k: v for k, v in c.items() if k != "index"}
                                     for c in calls]
        return {
            "id": "chatcmpl-" + secrets.token_hex(6),
            "object": "chat.completion",
            "created": int(time.time()),
            "model": obj.get("model") or payload["model"],
            "choices": [{"index": 0, "message": out_msg,
                         "finish_reason": "tool_calls" if calls
                         else (obj.get("done_reason") or "stop")}],
            "usage": self._usage(obj),
        }

    async def chat_stream_native(self, payload: dict, think: bool | str) -> AsyncIterator[bytes]:
        cid, created = "chatcmpl-" + secrets.token_hex(6), int(time.time())
        if self._forced(payload):
            # A call that must come is made sure of whole (chat_native), then
            # streamed: a model can't be held to a call midway through a stream.
            out = await self.chat_native(payload, think)
            ch = out["choices"][0]
            delta = {k: v for k, v in ch["message"].items() if k in ("content", "reasoning") and v}
            if ch["message"].get("tool_calls"):
                delta["tool_calls"] = [{"index": i, **c} for i, c in enumerate(ch["message"]["tool_calls"])]
            chunk = {"id": cid, "object": "chat.completion.chunk", "created": created, "model": out["model"],
                     "choices": [{"index": 0, "delta": delta, "finish_reason": ch["finish_reason"]}]}
            if (payload.get("stream_options") or {}).get("include_usage"):
                yield f"data: {json.dumps(chunk)}\n\n".encode()
                chunk = {**chunk, "choices": [], "usage": out["usage"]}
            else:
                chunk["usage"] = out["usage"]
            yield f"data: {json.dumps(chunk)}\n\n".encode()
            yield b"data: [DONE]\n\n"
            return
        try:
            async for chunk in self._stream_once(payload, think, cid, created, allow_degrade=bool(think)):
                yield chunk
        except _NoThink:
            # Non-reasoning model: nothing was emitted yet (the error is the first
            # line), so re-run the same request without thinking. Seamless to the client.
            async for chunk in self._stream_once(payload, False, cid, created, allow_degrade=False):
                yield chunk

    async def _stream_once(self, payload: dict, think: bool | str, cid: str, created: int,
                           allow_degrade: bool) -> AsyncIterator[bytes]:
        body = self._to_native(payload, think, True)
        done_emitted = False
        saw_tool_calls = False
        tool_index = 0
        async with self._client.stream("POST", "/api/chat", json=body) as r:
            r.raise_for_status()
            async for line in r.aiter_lines():
                if not line.strip():
                    continue
                try:
                    obj = json.loads(line)
                except (json.JSONDecodeError, ValueError):
                    continue
                # Ollama may emit an {"error": ...} line over an already-200
                # stream (model load failed, OOM, …) and close with no `done`
                # frame — surface it as an OpenAI error frame, don't swallow.
                if obj.get("error"):
                    if allow_degrade and self._is_no_think(obj["error"]):
                        raise _NoThink  # retry without thinking (no chunk emitted yet)
                    yield f"data: {json.dumps({'error': {'message': self._err_text(obj['error'])}})}\n\n".encode()
                    break
                msg = obj.get("message") or {}
                delta: dict = {}
                if msg.get("thinking"):
                    delta["reasoning"] = msg["thinking"]
                if msg.get("content"):
                    delta["content"] = msg["content"]
                # Native emits a tool call whole (not fragmented across chunks
                # the way OpenAI does), so one delta carries the complete call.
                calls = self._native_tool_calls(msg)
                if calls:
                    # _native_tool_calls numbers from 0 within its own message,
                    # but `index` identifies a call across the WHOLE stream —
                    # a model emitting two calls in separate chunks would send
                    # index 0 twice, and a consumer accumulating by index would
                    # concatenate their arguments into one corrupt call.
                    for c in calls:
                        c["index"] += tool_index
                    tool_index += len(calls)
                    delta["tool_calls"] = calls
                    saw_tool_calls = True
                done = bool(obj.get("done"))
                if delta or done:
                    finish = None
                    if done:
                        finish = "tool_calls" if saw_tool_calls else (obj.get("done_reason") or "stop")
                    chunk = {
                        "id": cid, "object": "chat.completion.chunk", "created": created,
                        "model": obj.get("model") or body["model"],
                        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
                    }
                    # Usage: as OpenAI sends it when asked (a last chunk with no
                    # choices), else on the finishing chunk, where hearth's tool
                    # loop sums it across rounds.
                    want_usage = bool((payload.get("stream_options") or {}).get("include_usage"))
                    if done and not want_usage:
                        chunk["usage"] = self._usage(obj)
                    yield f"data: {json.dumps(chunk)}\n\n".encode()
                    if done and want_usage:
                        yield f"data: {json.dumps({**chunk, 'choices': [], 'usage': self._usage(obj)})}\n\n".encode()
                if done:
                    yield b"data: [DONE]\n\n"
                    done_emitted = True
                    break
        # Always terminate the SSE stream, even if Ollama closed it without a
        # clean `done` frame (error line above, truncation, dropped connection)
        # — OpenAI-SDK consumers wait on the [DONE] sentinel.
        if not done_emitted:
            yield b"data: [DONE]\n\n"

    # ---- embeddings ------------------------------------------------------
    async def embeddings(self, payload: dict) -> dict:
        r = await self._client.post("/v1/embeddings", json=payload)
        r.raise_for_status()
        return r.json()

    # ---- lifecycle -------------------------------------------------------
    async def pull(self, model: str) -> AsyncIterator[bytes]:
        body = {"model": model, "stream": True}
        async with self._client.stream("POST", "/api/pull", json=body) as r:
            r.raise_for_status()
            async for line in r.aiter_lines():
                if line.strip():
                    yield (line + "\n").encode()

    async def delete(self, model: str) -> None:
        r = await self._client.request(
            "DELETE", "/api/delete", json={"model": model}
        )
        r.raise_for_status()

    async def ps(self) -> list[dict]:
        r = await self._client.get("/api/ps")
        r.raise_for_status()
        return r.json().get("models", [])

    async def aclose(self) -> None:
        await self._client.aclose()

    # Convenience for the CLI's blocking pull (prints progress nicely).
    @staticmethod
    def parse_progress(line: bytes) -> str | None:
        try:
            obj = json.loads(line)
        except (json.JSONDecodeError, ValueError):
            return None
        status = obj.get("status")
        if not status:
            return None
        total, completed = obj.get("total"), obj.get("completed")
        if total and completed:
            pct = 100.0 * completed / total
            return f"{status} {pct:5.1f}% ({completed/1e9:.2f}/{total/1e9:.2f} GB)"
        return status

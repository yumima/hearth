"""MCP host — connect to configured MCP servers, aggregate their tools, and
execute tool calls on the model's behalf.

The client is an MCP *host*: for each enabled server it opens a long-lived stdio
session, lists the tools, and exposes them to the backend model as OpenAI
function tools (namespaced ``<server>__<tool>``). Tool calls route back to the
owning server.

Each tool has a policy (4.9): **allow** (its name matches one of its server's
``auto_approve`` globs), **deny** (one of its ``deny`` globs), or else **ask**:
the window shows an approval card (allow once, allow always, deny) and the call
runs only on the user's yes. ``call`` itself still refuses a tool that isn't
allowed unless the caller says the user approved it: the safe floor stays.
"""

from __future__ import annotations

import asyncio
import fnmatch
import os
import re
from contextlib import AsyncExitStack
from dataclasses import dataclass, field
from typing import Any

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

_CONNECT_TIMEOUT = 20.0  # per-server cap on connect+initialize+list_tools


@dataclass
class ServerConfig:
    command: str
    args: list[str] = field(default_factory=list)
    env: dict[str, str] = field(default_factory=dict)
    enabled: bool = False
    auto_approve: list[str] = field(default_factory=list)   # globs over tool names
    deny: list[str] = field(default_factory=list)           # globs: never run, never asked (4.9)
    ask: list[str] = field(default_factory=list)            # globs: always asked, whatever else matches


def exact(name: str) -> str:
    """A tool's name as a glob that matches it alone."""
    return re.sub(r"([*?\[])", r"[\1]", name)


def set_policy(sc: ServerConfig, name: str, policy: str) -> None:
    """One tool set to allow, ask or deny, by its exact name (4.9): an exact
    entry wins over the server's wider patterns (a seeded "*", say). In place:
    the host reads these very lists."""
    e = exact(name)
    for lst in (sc.auto_approve, sc.deny, sc.ask):
        lst[:] = [p for p in lst if p != e]
    {"allow": sc.auto_approve, "deny": sc.deny, "ask": sc.ask}[policy].append(e)


@dataclass
class _Tool:
    server: str
    name: str               # the tool's name on its server
    description: str
    schema: dict
    qualified: str          # OpenAI tool name exposed to the model: <server>__<tool>
    auto_approve: list[str]
    deny: list[str] = field(default_factory=list)
    ask: list[str] = field(default_factory=list)
    read_only: bool = False  # the server says it changes nothing (MCP's readOnlyHint): may run beside others


def _sanitize(s: str) -> str:
    # OpenAI tool names must match [a-zA-Z0-9_-]; map anything else to "_".
    return re.sub(r"[^a-zA-Z0-9_-]", "_", s)


class MCPHost:
    """Owns the live MCP sessions. Start it inside the app's lifespan (one task),
    call its tools from request handlers, stop it on shutdown."""

    def __init__(self, servers: dict[str, ServerConfig] | None = None):
        self._servers = servers or {}
        self._stack = AsyncExitStack()
        self._sessions: dict[str, ClientSession] = {}
        self._tools: dict[str, _Tool] = {}     # qualified name -> _Tool
        self.errors: dict[str, str] = {}       # server name -> connection error

    async def start(self) -> None:
        for name, sc in self._servers.items():
            if not sc.enabled:
                continue
            try:
                params = StdioServerParameters(
                    command=sc.command, args=sc.args, env={**os.environ, **sc.env})
                read, write = await self._stack.enter_async_context(stdio_client(params))
                session = await self._stack.enter_async_context(ClientSession(read, write))
                # Bound the handshake: a server that connects but never responds
                # to initialize must not hang start() (and thus app startup).
                await asyncio.wait_for(session.initialize(), timeout=_CONNECT_TIMEOUT)
                listed = await asyncio.wait_for(session.list_tools(), timeout=_CONNECT_TIMEOUT)
                self._sessions[name] = session
                for t in listed.tools:
                    q = f"{_sanitize(name)}__{_sanitize(t.name)}"[:64]
                    if q in self._tools:  # truncation/sanitize collision → disambiguate
                        q = f"{q[:60]}_{len(self._tools)}"[:64]
                    self._tools[q] = _Tool(
                        server=name, name=t.name, description=t.description or "",
                        schema=t.inputSchema or {"type": "object"},
                        qualified=q, auto_approve=sc.auto_approve, deny=sc.deny, ask=sc.ask,  # (the config's own lists: changed live)
                        read_only=bool(getattr(getattr(t, "annotations", None), "readOnlyHint", False)))
            except Exception as e:  # a bad server must not sink the rest
                self.errors[name] = str(e)

    async def stop(self) -> None:
        try:
            await self._stack.aclose()
        except Exception:
            pass
        self._sessions.clear()
        self._tools.clear()

    def read_only(self, qualified: str) -> bool:
        t = self._tools.get(qualified)
        return bool(t and t.read_only)

    def has_tools(self) -> bool:
        return bool(self._tools)

    def openai_tools(self, without: frozenset[str] | set[str] = frozenset()) -> list[dict]:
        """The aggregated tools as OpenAI function-tool schemas (less the servers
        named in `without`)."""
        return [{
            "type": "function",
            "function": {
                "name": t.qualified,
                "description": (f"[{t.server}] {t.description}").strip()[:1024],
                "parameters": t.schema,
            },
        } for t in self._tools.values() if t.server not in without]

    def _approved(self, t: _Tool) -> bool:
        return any(fnmatch.fnmatch(t.name, pat) for pat in t.auto_approve)

    def policy(self, qualified: str) -> str:
        """"allow", "deny" or "ask" (4.9); an unknown tool: "deny". An entry
        naming the tool exactly decides first (deny, then ask, then allow);
        then patterns: deny, then allow; else ask."""
        t = self._tools.get(qualified)
        if t is None:
            return "deny"
        e = exact(t.name)
        for lst, pol in ((t.deny, "deny"), (t.ask, "ask"), (t.auto_approve, "allow")):
            if e in lst:
                return pol
        if any(fnmatch.fnmatchcase(t.name, pat) for pat in t.deny):
            return "deny"
        if any(fnmatch.fnmatchcase(t.name, pat) for pat in t.ask):
            return "ask"
        return "allow" if self._approved(t) else "ask"

    def tool(self, qualified: str) -> _Tool | None:
        return self._tools.get(qualified)

    def tools_info(self) -> list[dict]:
        return [{"name": t.qualified, "server": t.server, "tool": t.name, "description": t.description,
                 "read_only": t.read_only, "policy": self.policy(t.qualified)} for t in self._tools.values()]

    async def call(self, qualified: str, arguments: dict[str, Any] | None, *, user_approved: bool = False) -> dict:
        """Execute one tool call. Returns a dict with ``ok``, ``content``, and
        (on a policy refusal) ``denied`` — never raises. ``user_approved``: the
        user said yes to this call (an approval card), so an "ask" tool runs."""
        t = self._tools.get(qualified)
        if t is None:
            return {"ok": False, "tool": qualified, "content": f"unknown tool '{qualified}'"}
        if self.policy(qualified) == "deny":
            return {"ok": False, "denied": True, "server": t.server, "tool": t.name,
                    "content": f"Tool '{t.name}' on server '{t.server}' is set to never run."}
        if not (user_approved or self.policy(qualified) == "allow"):
            return {"ok": False, "denied": True, "server": t.server, "tool": t.name,
                    "content": (f"Tool '{t.name}' on server '{t.server}' is not auto-approved. "
                                f"Add it to that server's auto_approve list to allow it.")}
        session = self._sessions.get(t.server)
        if session is None:
            return {"ok": False, "server": t.server, "tool": t.name,
                    "content": f"server '{t.server}' is not connected"}
        try:
            result = await session.call_tool(t.name, arguments or {})
            return {"ok": not result.isError, "server": t.server, "tool": t.name,
                    "content": _result_text(result)}
        except Exception as e:
            return {"ok": False, "server": t.server, "tool": t.name, "content": f"tool error: {e}"}


def _result_text(result) -> str:
    """Flatten an MCP CallToolResult's content blocks to text."""
    parts: list[str] = []
    for c in (result.content or []):
        if getattr(c, "type", None) == "text":
            parts.append(c.text)
        else:
            parts.append(str(getattr(c, "text", c)))
    return "\n".join(parts)

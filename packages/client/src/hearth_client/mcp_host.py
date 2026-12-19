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
import hashlib
import json
import os
import re
import sys
import tempfile
from pathlib import Path
from contextlib import AsyncExitStack
from dataclasses import dataclass, field
from typing import Any

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

_CONNECT_TIMEOUT = 20.0  # per-server cap on connect+initialize+list_tools
# One tool call's limit is its server's `call_timeout` (config.yaml): a hung server must not hang the turn.


# ── pins (5.8): each server's tools as first seen; a changed one asks until accepted ──
def pins_path() -> Path:
    base = os.environ.get("XDG_DATA_HOME") or str(Path.home() / ".local" / "share")
    return Path(base) / "hearth-client" / "mcp-pins.json"


def read_pins() -> dict:
    try:
        d = json.loads(pins_path().read_text(encoding="utf-8"))
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def write_pins(d: dict) -> None:
    p = pins_path()
    p.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    fd, tmp = tempfile.mkstemp(prefix=".pins.", dir=p.parent)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(d, f, indent=1, sort_keys=True)
    os.replace(tmp, p)


def digest(t) -> str:
    ann = getattr(t, "annotations", None)
    ann = ann.model_dump(exclude_none=True) if hasattr(ann, "model_dump") else (ann or {})
    return hashlib.sha256(json.dumps([t.description or "", t.inputSchema or {}, ann], sort_keys=True,
                                     default=str).encode()).hexdigest()[:16]


def _ours(sc: "ServerConfig") -> bool:
    """hearth's own servers (memory, web, rag, image): they change with hearth, not behind its back.
    (`python -m hearth_client.mcp_servers.<x>`, whichever python: a new install moves it.)"""
    a = [str(x) for x in sc.args]
    return (os.path.basename(sc.command).startswith("python") and len(a) >= 2 and a[0] == "-m"
            and re.fullmatch(r"hearth_client\.mcp_servers\.[a-z_]+", a[1]) is not None and not sc.env)


@dataclass
class ServerConfig:
    command: str
    args: list[str] = field(default_factory=list)
    env: dict[str, str] = field(default_factory=dict)
    enabled: bool = False
    auto_approve: list[str] = field(default_factory=list)   # globs over tool names
    deny: list[str] = field(default_factory=list)           # globs: never run, never asked (4.9)
    ask: list[str] = field(default_factory=list)            # globs: always asked, whatever else matches
    call_timeout: float = 600.0  # s for one tool call; a tool that indexes a big folder may need more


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
    changed: bool = False    # (5.8) new or different since the server's tools were pinned: asks until accepted
    digest: str = ""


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
        pins, pins_changed = read_pins(), False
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
                key = f"{name}:{sc.command}:{' '.join(map(str, sc.args))}"
                pinned = pins.get(key)
                first: dict = {}
                for t in listed.tools:  # (a name listed twice: the first only)
                    first.setdefault(t.name, t)
                if not isinstance(pinned, dict) or _ours(sc):  # (first seen, or hearth's own: pinned as it is)
                    pinned = {n: digest(t) for n, t in first.items()}
                    if pins.get(key) != pinned:
                        pins[key], pins_changed = pinned, True
                for t in first.values():
                    q = f"{_sanitize(name)}__{_sanitize(t.name)}"[:64]
                    if q in self._tools:  # truncation/sanitize collision → disambiguate
                        q = f"{q[:60]}_{len(self._tools)}"[:64]
                    self._tools[q] = _Tool(
                        server=name, name=t.name, description=t.description or "",
                        schema=t.inputSchema or {"type": "object"},
                        qualified=q, auto_approve=sc.auto_approve, deny=sc.deny, ask=sc.ask,  # (the config's own lists: changed live)
                        read_only=bool(getattr(getattr(t, "annotations", None), "readOnlyHint", False)),
                        changed=pinned.get(t.name) != (d := digest(t)), digest=d)
            except Exception as e:  # a bad server must not sink the rest
                self.errors[name] = str(e)
        if pins_changed:
            try:
                write_pins(pins)
            except OSError:
                pass

    def accept_changes(self, server: str, seen: dict[str, str] | None = None) -> int:
        """The person has read a server's changed tools and accepts them as they were shown
        (`seen`: tool → digest; one that has changed again since stays changed)."""
        sc = self._servers.get(server)
        mine = [t for t in self._tools.values() if t.server == server]
        if sc is None or server not in self._sessions or not mine:
            return 0
        key = f"{server}:{sc.command}:{' '.join(map(str, sc.args))}"
        ok = [t for t in mine if t.changed and (seen is None or seen.get(t.name) == t.digest)]
        pins = read_pins()
        pinned = dict(pins.get(key) or {})
        pinned.update({t.name: t.digest for t in ok})
        pins[key] = pinned
        write_pins(pins)
        for t in ok:
            t.changed = False
        return len(ok)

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
        } for t in self._tools.values() if t.server not in without and not t.changed]  # (5.8: a changed tool waits)

    def _approved(self, t: _Tool) -> bool:
        return any(fnmatch.fnmatch(t.name, pat) for pat in t.auto_approve)

    def policy(self, qualified: str) -> str:
        """"allow", "deny" or "ask" (4.9); an unknown tool: "deny". An entry
        naming the tool exactly decides first (deny, then ask, then allow);
        then patterns: deny, then allow; else ask."""
        t = self._tools.get(qualified)
        if t is None:
            return "deny"
        if t.changed:  # (5.8: not what was approved: a card each time, or a deny, until accepted)
            return "deny" if (exact(t.name) in t.deny or any(fnmatch.fnmatchcase(t.name, p) for p in t.deny)) else "ask"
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
                 "read_only": t.read_only, "policy": self.policy(t.qualified), "changed": t.changed,
                 **({"digest": t.digest, "schema": t.schema} if t.changed else {})}
                for t in self._tools.values()]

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
            why = self.errors.get(t.server)
            return {"ok": False, "server": t.server, "tool": t.name,
                    "content": f"server '{t.server}' is not connected" + (f" ({why})" if why else "")}
        limit = float(getattr(self._servers.get(t.server), "call_timeout", 600.0) or 600.0)
        try:
            result = await asyncio.wait_for(session.call_tool(t.name, arguments or {}), timeout=limit)
            return {"ok": not result.isError, "server": t.server, "tool": t.name,
                    "content": _result_text(result)}
        except asyncio.TimeoutError:
            return {"ok": False, "server": t.server, "tool": t.name,
                    "content": f"tool error: '{t.name}' on server '{t.server}' did not answer within {limit:.0f} s "
                               f"(raise `call_timeout` for '{t.server}' in config.yaml if it needs longer)"}
        except Exception as e:
            if _gone(e):  # the server has ended: said in Settings, not "tool error" on every call
                self._sessions.pop(t.server, None)
                self.errors[t.server] = f"stopped: {str(e) or type(e).__name__} (switch it off and on to start it again)"
            return {"ok": False, "server": t.server, "tool": t.name, "content": f"tool error: {str(e) or type(e).__name__}"}


def _gone(e: BaseException) -> bool:
    """Is this the server's connection ending (the process died), not a tool's own failure?"""
    import anyio
    from mcp.shared.exceptions import McpError
    from mcp.types import CONNECTION_CLOSED
    if isinstance(e, McpError):
        return getattr(e.error, "code", None) == CONNECTION_CLOSED
    return isinstance(e, (anyio.ClosedResourceError, anyio.BrokenResourceError, anyio.EndOfStream,
                          BrokenPipeError, ConnectionError))


def _result_text(result) -> str:
    """Flatten an MCP CallToolResult's content blocks to text."""
    parts: list[str] = []
    for c in (result.content or []):
        if getattr(c, "type", None) == "text":
            parts.append(c.text)
        else:
            parts.append(str(getattr(c, "text", c)))
    return "\n".join(parts)

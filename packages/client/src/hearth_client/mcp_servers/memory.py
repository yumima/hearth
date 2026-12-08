"""Memory across chats (5.2), as tools the chat model uses: an MCP server the
window starts on its own (unless memory is off in Settings).

  search_past_chats(query, limit)  — earlier chats that mention it (reads only)
  recall()                         — the memory file as it is now (reads only)
  remember(fact)                   — a lasting fact or preference, kept
  forget(what)                     — facts that contain it, taken out

Run standalone over stdio:  python -m hearth_client.mcp_servers.memory
"""

from __future__ import annotations

import json

import anyio
from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations

from hearth_client import memory

mcp = FastMCP("memory")


@mcp.tool(annotations=ToolAnnotations(readOnlyHint=True, openWorldHint=False))
async def search_past_chats(query: str, limit: int = 5, exclude: str = "") -> str:
    """Search the person's earlier chats with you for something they mentioned
    ("what did we decide about…", "the recipe from last week"). Every word must
    appear; newest first. Returns titles, dates and snippets. (exclude: set by
    the window; leave it out.)"""
    got = await anyio.to_thread.run_sync(memory.search_past_chats, query, limit, None, exclude or None)
    if not got:
        return "No earlier chat mentions that."
    return json.dumps(got, ensure_ascii=False)


@mcp.tool(annotations=ToolAnnotations(readOnlyHint=True, openWorldHint=False))
async def recall() -> str:
    """The memory file as it is now (it is in your instructions already; this reads it again after a change)."""
    return memory.read() or "(nothing remembered yet)"


@mcp.tool(annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=False, openWorldHint=False))
async def remember(fact: str) -> str:
    """Keep a lasting fact or preference about the person for later chats (one
    short sentence: "Prefers metric units", "Works on a Rust project called
    Velorbit"). Only what they'd want kept; never secrets, passwords or health,
    money or other sensitive details unless they ask you to remember them."""
    return await anyio.to_thread.run_sync(memory.remember, fact)


@mcp.tool(annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=True, openWorldHint=False))
async def forget(what: str) -> str:
    """Take out of memory the facts that contain these words (when the person asks, or a fact is wrong)."""
    return await anyio.to_thread.run_sync(memory.forget, what)


if __name__ == "__main__":
    mcp.run()

"""Per-session taint (3.12): break the lethal trifecta by construction.

Once a conversation has read something untrusted (web pages, search results,
what read tools returned), the model may be steered by it. What could then
carry the user's data out is held to the user's say:

- a fetch goes only to a URL that was written out before it, in the user's own
  messages or in what tools returned (a page's link can't hold data its author
  never saw). A URL the model wrote (in a call's arguments, a search query,
  anything a tool merely echoed back) doesn't count. Otherwise it is refused,
  and the user's pasting it in a message is the approval;
- the coding agent asks about every outbound call and unsandboxed command,
  whatever "always", bypass or a rule said (code_agent);
- the window holds MCP actions with side effects until the user allows one.

Search queries go out after taint too: to the search provider only, which the
page's author can't read.
"""

from __future__ import annotations

import json
import re
from urllib.parse import quote, unquote, urlsplit, urlunsplit

WEB_TOOLS = frozenset({"web_search", "web_fetch"})


def untrusted_tool(name: str) -> bool:
    """A tool whose results come from outside: the web, or an MCP server (5.1)."""
    return name in WEB_TOOLS or name.startswith("mcp__") or name == "mcp_resource"
_URL = re.compile(r"https?://[^\s<>\"'`\]}]+", re.I)
# hearth's own replies that repeat what the model asked for: not "written out" by anyone else
_OWN = ("NOT FETCHED:", "DENIED", "HELD:", "ERROR", "not run")


def norm_url(url: str) -> str:
    """A URL as compared: scheme and host lowercased (IDNA), path and query
    percent-decoded then re-encoded alike, no fragment, no trailing slash."""
    url = url.strip()
    try:
        p = urlsplit(url if "://" in url else "http://" + url)
        host = p.hostname or ""
        try:
            host = host.encode("idna").decode("ascii")
        except UnicodeError:
            pass
        netloc = host + (f":{p.port}" if p.port else "")
    except ValueError:
        return url
    path = quote(unquote(p.path), safe="/:@!$&'()*+,;=-._~").rstrip("/")
    q = quote(unquote(p.query), safe="=&/:@!$'()*+,;-._~?")
    return urlunsplit((p.scheme.lower(), netloc, path, q, ""))


def urls_in(text: str) -> set[str]:
    out = set()
    for u in _URL.findall(text or ""):
        u = u.rstrip(".,;:!?")
        while u.endswith(")") and u.count(")") > u.count("("):  # (a closing bracket around it, not of it)
            u = u[:-1].rstrip(".,;:!?")
        out.add(norm_url(u))
    return out


def _text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(p.get("text", "") for p in content if isinstance(p, dict) and isinstance(p.get("text"), str))
    return ""


def _args_text(args) -> str:
    if isinstance(args, str):
        return args
    try:
        return json.dumps(args, ensure_ascii=False)
    except (TypeError, ValueError):
        return str(args)


class Taint:
    """What a conversation has read that it can't trust, and the URLs written
    out so far (by the user, or in what tools returned)."""

    def __init__(self) -> None:
        self.reasons: list[str] = []
        self.seen: set[str] = set()

    @property
    def tainted(self) -> bool:
        return bool(self.reasons)

    def flag(self, reason: str) -> None:
        if reason not in self.reasons:
            self.reasons.append(reason)

    def mark(self, reason: str, result: str = "", args=None) -> None:
        """A tool's result was read: the session is tainted, and the URLs the
        result wrote out are seen, less those it only echoed from `args`."""
        self.flag(reason)
        if (result or "").lstrip().startswith(_OWN):
            return
        self.seen |= urls_in(result) - urls_in(_args_text(args or ""))

    def user_said(self, text: str) -> None:
        self.seen |= urls_in(text)

    @classmethod
    def from_messages(cls, messages: list[dict], untrusted=None) -> "Taint":
        """As a conversation's history leaves it. Tool results are untrusted
        (all, or those of the tools `untrusted(name)` says), steps as a client
        sends them back too; a client's own "hearth_tainted" says so outright."""
        t, call_args = cls(), {}
        for m in messages or []:
            if not isinstance(m, dict):
                continue
            role = m.get("role")
            if role == "user":
                t.user_said(_text(m.get("content")))
            elif role == "assistant":
                for c in m.get("tool_calls") or []:
                    f = (c or {}).get("function") or {}
                    call_args[c.get("id")] = (f.get("name", ""), f.get("arguments"))
                for s in m.get("steps") or [] if isinstance(m.get("steps"), list) else []:
                    if isinstance(s, dict) and (untrusted is None or untrusted(str(s.get("name", "")))):
                        t.mark("earlier tool results", str(s.get("result", "")), s.get("args"))
            elif role == "tool":
                name, args = call_args.get(m.get("tool_call_id"), ("", None))
                if untrusted is None or untrusted(name):
                    t.mark("earlier tool results", _text(m.get("content")), args)
        return t

    def fetch_allowed(self, url: str) -> bool:
        return not self.tainted or norm_url(url) in self.seen

    def refusal(self, url: str) -> str:
        return (f"NOT FETCHED: that URL doesn't appear in the user's messages or in any result so far, and this "
                f"conversation has read untrusted content ({', '.join(self.reasons)}). A URL put together after "
                "that could carry the user's data out. Search for the page instead and fetch a URL from the results "
                "(or one the user wrote); failing that, ask the user to paste it in a message.")

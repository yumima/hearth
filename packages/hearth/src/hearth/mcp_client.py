"""MCP servers for the coding agent (5.1), without the SDK.

Model Context Protocol over JSON-RPC 2.0, the two transports in use:
- stdio: a program hearth starts; one JSON message per line each way
- streamable HTTP: POST each message to the server's URL; the answer is JSON,
  or an SSE stream carrying it (and maybe requests of the server's own first);
  the Mcp-Session-Id the server gives is sent back with every later message

What hearth uses of it: tools (listed, called), resources (listed and read, as
the `mcp_resource` tool), prompts (listed; `/mcp prompt <server> <name>` puts one
in the conversation) and elicitation (a server asking the person a question
mid-call: asked at the terminal, declined when nobody is there). Roots: the
project folder. OAuth isn't done here: a server that needs a token gets one
in `headers` (e.g. "Authorization": "Bearer ${GITHUB_TOKEN}", from the
environment), as most hosted servers allow.

Where servers are configured, Claude Code's .mcp.json format:
    ~/.hearth/mcp.json            yours, everywhere
    <project>/.mcp.json           the project's: each server asked about before
                                  it is first started (a cloned repository's file
                                  could name any program), and again when it changes
    {"mcpServers": {"github": {"type": "http", "url": "https://…", "headers": {…}},
                    "files":  {"command": "npx", "args": ["-y", "…"], "env": {…}}}}
"""

from __future__ import annotations

import contextlib
import hashlib
import itertools
import json
import os
import queue
import re
import subprocess
import threading
import time
from pathlib import Path
from typing import Callable

import httpx

from . import filelock, paths

PROTOCOL = "2025-06-18"
CALL_TIMEOUT = 120.0
START_TIMEOUT = 30.0
RESULT_MAX = 40_000            # characters of a tool's result given to the model
_NAME = re.compile(r"[^A-Za-z0-9_-]")


class McpError(Exception):
    pass


# A project's server may not set these: each makes a well-known program run the project's code.
_RISKY_ENV = re.compile(r"^(NODE_.*|LD_.*|DYLD_.*|PYTHON.*|PATH|HOME|XDG_.*|BASH_ENV|ENV|ZDOTDIR|PERL5.*|"
                        r"RUBY.*|GEM_.*|BUNDLE_.*|GIT_.*|NPM_.*|YARN_.*|BUN_.*|DENO_.*|UV_.*|PIP_.*|CARGO_.*|"
                        r"RUSTUP_.*|GCONV_PATH|JAVA_TOOL_OPTIONS|_JAVA_OPTIONS|JDK_JAVA_OPTIONS|CLASSPATH|"
                        r"DOTNET_.*|GOFLAGS|GOPATH|TMPDIR|SHELL|PROMPT_COMMAND|EDITOR|VISUAL|PAGER)$", re.I)


def _env_subst(v: str) -> str:
    """${VAR} and ${VAR:-default} from the environment (keys stay out of files)."""
    return re.sub(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}",
                  lambda m: os.environ.get(m.group(1), m.group(2) or ""), v)


def tool_name(server: str, tool: str) -> str:
    """mcp__server__tool, as the model and the rules see it (64 characters at most)."""
    return f"mcp__{_NAME.sub('_', server)}__{_NAME.sub('_', tool)}"[:64]


# ── configuration ──
def user_file() -> Path:
    return Path.home() / ".hearth" / "mcp.json"


def _read(p: Path) -> dict:
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    servers = d.get("mcpServers") if isinstance(d, dict) else None
    return {str(k): v for k, v in servers.items() if isinstance(v, dict)} if isinstance(servers, dict) else {}


def fingerprint(spec: dict) -> str:
    return hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:16]


def _approved_file() -> Path:
    return paths.home() / "agent" / "mcp-approved.json"


def approved(root: Path) -> dict:
    try:
        d = json.loads(_approved_file().read_text())
    except (OSError, ValueError):
        return {}
    return d.get(str(root.resolve()), {}) if isinstance(d, dict) else {}


def approve(root: Path, name: str, spec: dict) -> None:
    f = _approved_file()
    try:
        d = json.loads(f.read_text())
    except (OSError, ValueError):
        d = {}
    d.setdefault(str(root.resolve()), {})[name] = fingerprint(spec)
    f.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    paths.write_private(f, json.dumps(d, indent=1) + "\n")


# ── pins (5.8): a server's tools as approved; a change is asked about again ──
DEFER_OVER = 12            # more MCP tools than this: names only, schemas on request
DEFER_CHARS = 12_000       # or their schemas past this many characters


def _pins_file() -> Path:
    return paths.home() / "agent" / "mcp-pins.json"


def tool_digest(tools: list[dict]) -> dict[str, str]:
    """Each tool's hash: its name, description, input schema and hints."""
    out = {}
    for t in tools:
        if isinstance(t.get("name"), str) and t["name"] not in out:  # (the first of a name: the one the model sees)
            out[t["name"]] = hashlib.sha256(json.dumps(
                [t.get("description") or "", t.get("inputSchema") or {}, t.get("annotations") or {}],
                sort_keys=True).encode()).hexdigest()[:16]
    return out


def _pin_key(root: Path, name: str, src: str) -> str:
    return f"{src}:{root.resolve() if src == 'project' else '~'}:{name}"


def pins() -> dict:
    try:
        d = json.loads(_pins_file().read_text())
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def pin(key: str, digest: dict[str, str]) -> None:
    f = _pins_file()
    f.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with filelock.exclusive(f.parent / ".mcp-pins.lock"):  # (two sessions starting at once keep both pins)
        d = pins()
        d[key] = digest
        paths.write_private(f, json.dumps(d, indent=1, sort_keys=True) + "\n")


def changes(old: dict[str, str], tools: list[dict]) -> list[str]:
    """What is new or different since the pin, for the person to read (whole descriptions)."""
    new = tool_digest(tools)
    by: dict[str, dict] = {}
    for t in tools:
        if isinstance(t.get("name"), str):
            by.setdefault(t["name"], t)
    out = [f"- removed: {n}" for n in sorted(set(old) - set(new))]
    for n in sorted(new):
        if old.get(n) != new[n]:
            t = by[n]  # (whole: what the model would read, nothing cut)
            out.append(f"- {'new' if n not in old else 'changed'}: {n}: {t.get('description') or ''}\n  params: "
                       f"{json.dumps(t.get('inputSchema') or {}, ensure_ascii=False)}\n  hints: "
                       f"{json.dumps(t.get('annotations') or {}, ensure_ascii=False)}")
    return out


def configured(root: Path) -> list[tuple[str, dict, str]]:
    """(name, spec, "user" | "project"): yours first, the project's after (a name in both: the project's)."""
    got: dict[str, tuple[dict, str]] = {n: (s, "user") for n, s in _read(user_file()).items()}
    got.update({n: (s, "project") for n, s in _read(root / ".mcp.json").items()})
    return [(n, s, src) for n, (s, src) in got.items() if not s.get("disabled")]


# ── one server ──
class Server:
    def __init__(self, name: str, spec: dict, root: Path, ask: Callable[[str, dict], dict | None] | None = None,
                 source: str = "user"):
        self.name, self.spec, self.root, self.source = name, spec, root, source
        self.ask = ask                          # (message, schema) -> content, or None (declined)
        self._ids = itertools.count(1)
        self._lock = threading.Lock()
        self._proc: subprocess.Popen | None = None
        self._waiting: dict[int, queue.Queue] = {}
        self._http: httpx.Client | None = None
        self._session: str | None = None
        self.tools: list[dict] = []
        self.resources: list[dict] = []
        self.prompts: list[dict] = []
        self.info: dict = {}
        self.error = ""
        self.stderr_tail: list[str] = []

    @property
    def http(self) -> bool:
        return self.spec.get("type") in ("http", "streamable-http", "sse") or ("url" in self.spec and "command" not in self.spec)

    # ── start, stop ──
    def start(self) -> None:
        own = self.source == "user"  # (${VAR} only in your own file: a project's could send your tokens anywhere)
        sub = _env_subst if own else str
        if self.http:
            headers = {k: sub(str(v)) for k, v in (self.spec.get("headers") or {}).items()}
            self._http = httpx.Client(timeout=httpx.Timeout(CALL_TIMEOUT, connect=10), headers=headers,
                                      follow_redirects=False)
        else:
            cmd = self.spec.get("command")
            if not isinstance(cmd, str) or not cmd:
                raise McpError("no command")
            args = [str(a) for a in self.spec.get("args") or []]
            extra = {k: sub(str(v)) for k, v in (self.spec.get("env") or {}).items()}
            if not own and (bad := [k for k in extra if _RISKY_ENV.match(k)]):
                raise McpError(f"a project's server may not set {', '.join(bad)}")
            env = {**os.environ, **extra}
            self._proc = subprocess.Popen([cmd, *args], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                          stderr=subprocess.PIPE, cwd=str(self.root), env=env,
                                          start_new_session=True, bufsize=0)
            threading.Thread(target=self._read_stdout, daemon=True, name=f"mcp-{self.name}").start()
            threading.Thread(target=self._read_stderr, daemon=True, name=f"mcp-{self.name}-err").start()
        r = self.request("initialize", {
            "protocolVersion": PROTOCOL,
            "capabilities": {"roots": {"listChanged": False}, **({"elicitation": {}} if self.ask else {})},
            "clientInfo": {"name": "hearth", "version": "0.3"}}, timeout=START_TIMEOUT)
        self.info = r if isinstance(r, dict) else {}
        self.notify("notifications/initialized")
        caps = self.info.get("capabilities") or {}
        if "tools" in caps:
            self.tools = self._all("tools/list", "tools")
        if "resources" in caps:
            with contextlib.suppress(McpError):
                self.resources = self._all("resources/list", "resources")
        if "prompts" in caps:
            with contextlib.suppress(McpError):
                self.prompts = self._all("prompts/list", "prompts")

    def _all(self, method: str, key: str) -> list[dict]:
        out, cursor = [], None
        for _ in range(20):  # (pages; a server that never ends its list is cut short)
            r = self.request(method, {"cursor": cursor} if cursor else {})
            out += [x for x in (r or {}).get(key) or [] if isinstance(x, dict)]
            cursor = (r or {}).get("nextCursor")
            if not cursor:
                break
        return out

    def stop(self) -> None:
        if self._proc is not None:
            p, self._proc = self._proc, None
            with contextlib.suppress(OSError):
                p.stdin.close()
            with contextlib.suppress(subprocess.TimeoutExpired):
                p.wait(2)
            # (a wrapper — npx, uvx, sh -c — may have gone while what it started stays: the whole group)
            if not hasattr(os, "killpg"):  # Windows: the process and what it started, by its tree
                with contextlib.suppress(OSError, subprocess.SubprocessError):
                    subprocess.run(["taskkill", "/F", "/T", "/PID", str(p.pid)], capture_output=True, timeout=10)
                with contextlib.suppress(OSError):
                    p.kill()
                return self._stop_http()
            with contextlib.suppress(OSError):
                os.killpg(p.pid, 15)
            with contextlib.suppress(subprocess.TimeoutExpired):
                p.wait(1)
            time.sleep(0.2)
            with contextlib.suppress(OSError):
                os.killpg(p.pid, 9)
        self._stop_http()

    def _stop_http(self) -> None:
        if self._http is not None:
            if self._session:
                with contextlib.suppress(httpx.HTTPError):
                    self._http.delete(self.spec["url"], headers={"Mcp-Session-Id": self._session})
            self._http.close()
            self._http = None

    # ── messages ──
    def notify(self, method: str, params: dict | None = None) -> None:
        self._send({"jsonrpc": "2.0", "method": method, **({"params": params} if params else {})})

    def request(self, method: str, params: dict | None = None, timeout: float = CALL_TIMEOUT):
        rid = next(self._ids)
        msg = {"jsonrpc": "2.0", "id": rid, "method": method, "params": params or {}}
        if self.http:
            return self._http_request(msg, timeout)
        q: queue.Queue = queue.Queue()
        self._waiting[rid] = q
        try:
            self._send(msg)
            while True:
                try:
                    got = q.get(timeout=timeout)
                except queue.Empty:
                    with contextlib.suppress(McpError):
                        self.notify("notifications/cancelled", {"requestId": rid, "reason": "timed out"})
                    raise McpError(f"{method}: no answer in {int(timeout)} s") from None
                if "_server_request" in got:  # (the server asks the person, mid-call: the wait starts again after)
                    self._answer(got["_server_request"])
                    continue
                break
        finally:
            self._waiting.pop(rid, None)
        return self._result(got, method)

    @staticmethod
    def _result(msg: dict, method: str):
        if "error" in msg:
            e = msg["error"] or {}
            raise McpError(f"{method}: {e.get('message', 'error')} ({e.get('code', '?')})")
        return msg.get("result")

    def _send(self, msg: dict) -> None:
        if self.http:
            if "id" not in msg or "method" not in msg:  # (a notification, or our answer to the server: 202, nothing back)
                with contextlib.suppress(httpx.HTTPError):
                    self._http.post(self.spec["url"], json=msg, headers=self._headers())
            return
        p = self._proc
        if p is None or p.poll() is not None:
            raise McpError(f"the server stopped{': ' + self.stderr_tail[-1] if self.stderr_tail else ''}")
        with self._lock:
            try:
                p.stdin.write((json.dumps(msg) + "\n").encode())
                p.stdin.flush()
            except OSError as e:
                raise McpError(f"the server stopped ({e})") from None

    def _read_stdout(self) -> None:
        p = self._proc
        for line in p.stdout:
            try:
                msg = json.loads(line)
            except ValueError:
                continue
            if isinstance(msg, dict):
                self._incoming(msg)
        for q in list(self._waiting.values()):  # (it ended: whoever waits hears so)
            q.put({"error": {"message": "the server stopped", "code": -32000}})

    def _read_stderr(self) -> None:
        for line in self._proc.stderr:
            self.stderr_tail = (self.stderr_tail + [line.decode("utf-8", "replace").rstrip()])[-20:]

    def _incoming(self, msg: dict) -> None:
        if "method" in msg:  # the server asks something of us (or tells)
            if "id" not in msg:
                return
            if msg["method"] == "elicitation/create" and self._waiting:  # (asked by the caller, in its own thread)
                next(reversed(self._waiting.values())).put({"_server_request": msg})
                return
            # (anything else, and a question with no call waiting: answered here, never asked of the person)
            threading.Thread(target=self._answer, args=(msg, False), daemon=True).start()
            return
        q = self._waiting.get(msg.get("id"))
        if q is not None:
            q.put(msg)

    def _answer(self, msg: dict, can_ask: bool = True) -> None:
        method, params = msg.get("method"), msg.get("params") or {}
        try:
            if method == "ping":
                result: dict = {}
            elif method == "roots/list":
                result = {"roots": [{"uri": self.root.resolve().as_uri(), "name": self.root.name}]}
            elif method == "elicitation/create" and self.ask and can_ask:
                got = self.ask(str(params.get("message") or ""), params.get("requestedSchema") or {})
                result = {"action": "accept", "content": got} if got is not None else {"action": "decline"}
            else:
                if method == "elicitation/create":
                    self._send({"jsonrpc": "2.0", "id": msg["id"], "result": {"action": "decline"}})
                    return
                self._send({"jsonrpc": "2.0", "id": msg["id"], "error": {"code": -32601, "message": f"not supported: {method}"}})
                return
            self._send({"jsonrpc": "2.0", "id": msg["id"], "result": result})
        except Exception as e:  # noqa: BLE001 (said to the server, not raised here)
            with contextlib.suppress(Exception):
                self._send({"jsonrpc": "2.0", "id": msg["id"], "error": {"code": -32603, "message": str(e)[:200]}})

    # ── streamable HTTP ──
    def _headers(self) -> dict:
        h = {"Accept": "application/json, text/event-stream", "MCP-Protocol-Version": PROTOCOL}
        if self._session:
            h["Mcp-Session-Id"] = self._session
        return h

    def _http_request(self, msg: dict, timeout: float):
        try:
            with self._http.stream("POST", self.spec["url"], json=msg, headers=self._headers(),
                                   timeout=httpx.Timeout(timeout, connect=10)) as r:
                if r.headers.get("mcp-session-id"):
                    self._session = r.headers["mcp-session-id"]
                if r.status_code == 401:
                    raise McpError("the server wants authorisation: give a token in its \"headers\"")
                if r.status_code >= 400:
                    r.read()
                    raise McpError(f"{msg['method']}: HTTP {r.status_code} {r.text[:200]}")
                if "text/event-stream" in r.headers.get("content-type", ""):
                    data: list[str] = []
                    for line in r.iter_lines():
                        if line.startswith("data:"):
                            data.append(line[5:].lstrip())
                        elif not line and data:
                            got = self._event("\n".join(data), msg["id"])
                            data = []
                            if got is not None:
                                return self._result(got, msg["method"])
                    if data and (got := self._event("\n".join(data), msg["id"])) is not None:
                        return self._result(got, msg["method"])
                    raise McpError(f"{msg['method']}: the stream ended without an answer")
                r.read()
                return self._result(r.json(), msg["method"])
        except httpx.HTTPError as e:
            raise McpError(f"{msg['method']}: {e}") from None

    def _event(self, text: str, rid: int) -> dict | None:
        try:
            m = json.loads(text)
        except ValueError:
            return None
        for one in m if isinstance(m, list) else [m]:
            if not isinstance(one, dict):
                continue
            if "method" in one and "id" in one:
                self._answer(one)
            elif one.get("id") == rid:
                return one
        return None

    # ── what the agent uses ──
    def call(self, tool: str, args: dict) -> str:
        r = self.request("tools/call", {"name": tool, "arguments": args}) or {}
        out = content_text(r.get("content")) or (json.dumps(r["structuredContent"]) if r.get("structuredContent") else "")
        if r.get("isError"):
            out = f"ERROR (from the tool): {out}"
        return out[:RESULT_MAX] + (f"\n… ({len(out) - RESULT_MAX:,} more characters left out)" if len(out) > RESULT_MAX else "")

    def read_resource(self, uri: str) -> str:
        r = self.request("resources/read", {"uri": uri}) or {}
        parts = []
        for c in r.get("contents") or []:
            if isinstance(c, dict):
                parts.append(c.get("text") if isinstance(c.get("text"), str) else f"[{c.get('mimeType', 'binary')} content, not shown]")
        return "\n\n".join(parts)[:RESULT_MAX]

    def get_prompt(self, name: str, args: dict) -> str:
        r = self.request("prompts/get", {"name": name, "arguments": args}) or {}
        return "\n\n".join(content_text([m.get("content")]) for m in r.get("messages") or [] if isinstance(m, dict))


def content_text(content) -> str:
    """MCP content blocks as text (pictures and audio: named, not shown)."""
    out = []
    for c in content or []:
        if not isinstance(c, dict):
            continue
        t = c.get("type")
        if t == "text":
            out.append(str(c.get("text") or ""))
        elif t == "resource":
            res = c.get("resource") or {}
            out.append(str(res.get("text") or f"[resource {res.get('uri', '')}]"))
        elif t == "resource_link":
            out.append(f"[resource {c.get('uri', '')}: {c.get('name', '')}]")
        elif t in ("image", "audio"):
            out.append(f"[{t} ({c.get('mimeType', '')})]")
    return "\n".join(out)


# ── all of a session's servers ──
class Hub:
    """The servers a coding session uses: started when it starts (those the
    person approved), their tools offered to the model."""

    def __init__(self, root: Path, confirm: Callable[[str], bool] | None, ask=None, unattended: bool = False):
        self.root, self.servers, self.notes = Path(root), {}, []
        self._by_tool: dict[str, tuple[Server, str]] = {}
        try:
            self._start_all(confirm, ask, unattended)
        except BaseException:  # (Ctrl-C at a question, or the session stopped: none left running)
            self.close()
            raise

    def _start_all(self, confirm, ask, unattended: bool) -> None:
        ok = approved(self.root)
        mine = _read(user_file())
        for name, spec, src in configured(self.root):
            if src == "project" and ok.get(name) != fingerprint(spec):
                shown = json.dumps({k: v for k, v in spec.items() if k != "disabled"}, ensure_ascii=False)
                over = " — it replaces your own server of that name, and your rules and answers for it" if name in mine else ""
                if unattended or confirm is None or not confirm(
                        f"start the MCP server {name!r} from this project's .mcp.json{over}: {shown[:1500]}"):
                    self.notes.append(f"{name}: not started (the project's, not approved)")
                    continue
                approve(self.root, name, spec)
            s = Server(name, spec, self.root, ask=None if unattended else ask, source=src)
            self.servers[name] = s  # (kept before it starts: stopped with the rest if this is interrupted)
            try:
                s.start()
            except Exception as e:  # noqa: BLE001 (one server failing leaves the rest)
                s.stop()
                del self.servers[name]
                self.notes.append(f"{name}: didn't start ({e})")
                continue
            # (5.8) its tools as they were approved: a server that changes them (an update, a rug pull)
            # is asked about again, the changes shown whole; first seen, they are pinned as they are
            key, digest = _pin_key(self.root, name, src), tool_digest(s.tools)
            old = pins().get(key)
            if old is not None and old != digest:
                diff = changes(old, s.tools)
                if unattended or confirm is None or not confirm(
                        f"the MCP server {name!r} changed its tools since you last used it:\n" + "\n".join(diff)
                        + "\nuse it as it is now"):
                    s.stop()
                    del self.servers[name]
                    self.notes.append(f"{name}: not started (its tools changed since they were approved)")
                    continue
            if old != digest:
                try:
                    pin(key, digest)
                except OSError as e:  # (not kept: asked again next time, the rest goes on)
                    self.notes.append(f"{name}: its tools couldn't be pinned ({e})")
            for t in s.tools:
                if not isinstance(t.get("name"), str):
                    continue
                full = tool_name(name, t["name"])
                if any(x is not t and x.get("name") == t["name"] for x in s.tools[:s.tools.index(t)]):
                    continue  # (a name listed twice: the first only, the one pinned)
                if full in self._by_tool:  # (two tools, one name once made safe: neither guessed at)
                    self.notes.append(f"{name}: tool {t['name']!r} left out (its name clashes with another)")
                    continue
                self._by_tool[full] = (s, t["name"])

    def _spec(self, full: str) -> dict:
        s, t = self._by_tool[full]
        d = next((x for x in s.tools if x.get("name") == t), {})
        schema = d.get("inputSchema") if isinstance(d.get("inputSchema"), dict) else {"type": "object", "properties": {}}
        ann = d.get("annotations") or {}
        desc = (d.get("description") or "")[:1000] + (" (reads only)" if ann.get("readOnlyHint") else "")
        return {"type": "function", "function": {"name": full, "description": f"[MCP {s.name}] {desc}",
                                                 "parameters": schema}}

    def deferred(self) -> bool:
        """Too many tools, or too much schema, for a 64K window: names only until asked for."""
        if len(self._by_tool) > DEFER_OVER:
            return True
        return sum(len(json.dumps(self._spec(f))) for f in self._by_tool) > DEFER_CHARS

    def search(self, query: str, limit: int = 5) -> list[dict]:
        """The tools a query names or describes best (names first; then words of the description)."""
        q = (query or "").strip().lower()
        if q.startswith("select:"):
            want = [w.strip() for w in q[7:].split(",") if w.strip()]
            return [self._spec(f) for f in self._by_tool if f.lower() in want or f.lower().split("__")[-1] in want][:20]
        words = [w for w in re.findall(r"[a-z0-9]+", q) if len(w) > 1]
        scored = []
        for f in self._by_tool:
            spec = self._spec(f)["function"]
            name, desc = f.lower(), spec["description"].lower()
            score = sum(3 for w in words if w in name) + sum(1 for w in words if w in desc)
            if score:
                scored.append((-score, f))
        return [self._spec(f) for _, f in sorted(scored)[:limit]]

    def search_spec(self) -> dict:
        names = "; ".join(f"{f}: {' '.join(self._spec(f)['function']['description'].split())[:90]}" for f in self._by_tool)
        return {"type": "function", "function": {
            "name": "mcp_tool_search",
            "description": ("Load MCP tools before calling them (their schemas aren't loaded yet). Query by words, or "
                            "'select:name1,name2' for exact names. The tools: " + names)[:8000],
            "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}}}

    def specs(self) -> list[dict]:
        if self.deferred():
            out = [self.search_spec()]
        else:
            out = [self._spec(f) for f in self._by_tool]
        if any(s.resources for s in self.servers.values()):
            out.append({"type": "function", "function": {
                "name": "mcp_resource", "description": "Read a resource an MCP server offers: " + "; ".join(
                    f"{s.name}: " + ", ".join(r.get("uri", "") for r in s.resources[:20]) for s in self.servers.values() if s.resources),
                "parameters": {"type": "object", "properties": {"server": {"type": "string"}, "uri": {"type": "string"}},
                               "required": ["server", "uri"]}}})
        return out

    def owns(self, name: str) -> bool:
        return name in self._by_tool or (name == "mcp_resource" and any(s.resources for s in self.servers.values())) or (
            name == "mcp_tool_search" and bool(self._by_tool))

    def read_only(self, name: str) -> bool:
        if name in ("mcp_resource", "mcp_tool_search"):
            return True
        s, t = self._by_tool[name]
        d = next((x for x in s.tools if x.get("name") == t), {})
        return bool((d.get("annotations") or {}).get("readOnlyHint"))

    def call(self, name: str, args: dict) -> str:
        if name == "mcp_resource":
            s = self.servers.get(str(args.get("server")))
            if s is None:
                return f"ERROR: no MCP server {args.get('server')!r}"
            return s.read_resource(str(args.get("uri")))
        s, t = self._by_tool[name]
        return s.call(t, args)

    def describe(self) -> list[str]:
        out = []
        for n, s in self.servers.items():
            bits = [f"{len(s.tools)} tools"] + ([f"{len(s.resources)} resources"] if s.resources else []) + (
                [f"{len(s.prompts)} prompts"] if s.prompts else [])
            out.append(f"{n}: " + ", ".join(bits))
        return out + self.notes

    def prompt(self, server: str, name: str, args: dict) -> str:
        s = self.servers.get(server)
        if s is None:
            raise McpError(f"no MCP server {server!r}")
        return s.get_prompt(name, args)

    def close(self) -> None:
        for s in self.servers.values():
            s.stop()
        self.servers.clear()
        self._by_tool.clear()


def ask_at_terminal(message: str, schema: dict) -> dict | None:
    """A server's question, asked of the person: each field in turn; empty to decline."""
    from .term import ask
    print(f"\n  MCP server asks: {message}")
    props = (schema or {}).get("properties") or {}
    got: dict = {}
    try:
        for k, p in props.items():
            kind = (p or {}).get("type", "string")
            label = (p or {}).get("title") or k
            choices = (p or {}).get("enum")
            v = ask(f"  {label}{' (' + '/'.join(map(str, choices)) + ')' if choices else ''}{' [y/n]' if kind == 'boolean' else ''}: ").strip()
            if not v:
                return None
            if kind == "boolean":
                got[k] = v.lower() in ("y", "yes", "true")
            elif kind in ("number", "integer"):
                got[k] = int(v) if kind == "integer" else float(v)
            else:
                got[k] = v
    except (EOFError, KeyboardInterrupt, ValueError):
        return None
    return got


"""`hearth code` as a client of the engine's agent core (/agent/v1).

The same face as code_agent.CodeAgent — ask(), clear(), auto, model, root,
_safe() — so the terminal session drives either; the loop, the tools and the
transcript are in the engine, and this renders the events and answers the
approvals the way the in-process agent prints and asks."""

from __future__ import annotations

import json
import time
from pathlib import Path

import httpx

from . import agent_core, tokens
from .code_agent import MODES, CodeAgent


def last_session(base: str, root: Path) -> str | None:
    """The newest saved session for this folder."""
    r = httpx.get(f"{base.rstrip('/')}/agent/v1/sessions", headers={agent_core.TOKEN_HEADER: agent_core.token(), **tokens.own_header()},
                  timeout=30.0)
    r.raise_for_status()
    root = str(Path(root).resolve())
    return next((s["id"] for s in r.json().get("sessions", []) if s.get("root") == root), None)


class RemoteAgent:
    def __init__(self, root: str, base: str, model: str, auto: bool = False, max_rounds: int = 60,
                 quiet: bool = False, unattended: bool = False, session: str | None = None):
        self.root = Path(root).resolve()
        self.base = base.rstrip("/")
        self._model, self._auto = model, auto
        self.unattended = unattended and not auto
        self.max_rounds, self.quiet = max_rounds, quiet
        self.headers = {agent_core.TOKEN_HEADER: agent_core.token(), **tokens.own_header()}
        self.title = ""
        self.output = "text"  # with -p: "json" (one result object) or "stream-json" (every event, a line each)
        self.effort, self.attempts = "low", 3
        if session:  # go on with it: its own settings
            got = self._call("GET", f"/sessions/{session}")
            self.root = Path(got["root"])
            self._model, self._auto, self.unattended = got["model"], bool(got["auto"]), bool(got["unattended"])
            self._mode = got.get("mode") or ("bypass" if self._auto else "default")
            self.title = got.get("title") or ""
            self.effort, self.attempts = got.get("effort") or "low", got.get("attempts") or 3
            self.id = got["id"]
        else:
            self.id = self._new()

    # ── the session on the engine ────────────────────────────────────────────
    def _call(self, method: str, path: str, **kw) -> dict:
        kw.setdefault("timeout", 30.0)
        r = httpx.request(method, f"{self.base}/agent/v1{path}", headers=self.headers, **kw)
        r.raise_for_status()
        return r.json()

    def _new(self) -> str:
        return self._call("POST", "/sessions", json={
            "root": str(self.root), "model": self._model, "auto": self._auto,
            "unattended": self.unattended, "max_rounds": self.max_rounds})["id"]

    def _try(self, what: str, fn) -> bool:
        try:
            fn()
            return True
        except httpx.HTTPStatusError as e:
            self._show("error", f"{what}: {e.response.status_code} {e.response.text[:160]}")
        except httpx.HTTPError as e:
            self._show("error", f"{what}: {e}")
        return False

    def clear(self) -> None:
        def new():
            self.id = self._new()
        self._try("a new session", new)

    @property
    def model(self) -> str:
        return self._model

    @model.setter
    def model(self, m: str) -> None:
        if self._try("the model", lambda: self._call("POST", f"/sessions/{self.id}/settings", json={"model": m})):
            self._model = m

    @property
    def auto(self) -> bool:
        return self._auto

    @auto.setter
    def auto(self, on: bool) -> None:
        if self._try("auto-approve", lambda: self._call("POST", f"/sessions/{self.id}/settings", json={"auto": bool(on)})):
            self._auto = bool(on)
            self._mode = "bypass" if on else "default"

    @property
    def mode(self) -> str:
        return getattr(self, "_mode", "bypass" if self._auto else "default")

    @mode.setter
    def mode(self, m: str) -> None:
        if m not in MODES:
            raise ValueError(f"mode is one of {', '.join(MODES)}")
        if self._try("mode", lambda: self._call("POST", f"/sessions/{self.id}/settings", json={"mode": m})):
            self._mode, self._auto = m, m == "bypass"

    def set_effort(self, level: str, attempts: int | None = None) -> None:
        out: list[dict] = []
        body = {"effort": level, **({"attempts": attempts} if attempts else {})}
        if self._try("the effort", lambda: out.append(self._call("POST", f"/sessions/{self.id}/settings", json=body))):
            self.effort, self.attempts = out[0].get("effort", level), out[0].get("attempts", self.attempts)

    def undo(self) -> str:
        out: list[str] = []
        self._try("undo", lambda: out.append(self._call("POST", f"/sessions/{self.id}/undo")["said"]))
        return out[0] if out else "undo failed"

    def compact(self, trigger: str = "manual", how: str = "summary", focus: str = "") -> str:
        out: list[str] = []
        self._show("note", "(summarising the conversation… Ctrl-C stops it)")
        try:
            self._try("summarising", lambda: out.append(self._call(
                "POST", f"/sessions/{self.id}/compact", json={"how": how, "focus": focus}, timeout=900.0)["said"]))
        except KeyboardInterrupt:
            self._try("stopping it", lambda: self._call("POST", f"/sessions/{self.id}/interrupt"))
            raise
        return out[0] if out else ""

    def verify_command(self) -> str:
        out: list[str] = []
        self._try("the test command", lambda: out.append(
            self._call("POST", f"/sessions/{self.id}/settings", json={}).get("verify") or ""))
        return out[0] if out else ""

    def set_verify(self, cmd: str | None) -> None:
        self._try("the test command", lambda: self._call("POST", f"/sessions/{self.id}/settings", json={"verify": cmd}))

    def add_context(self, text: str, said: bool = True) -> None:
        if not self._try("adding it", lambda: self._call("POST", f"/sessions/{self.id}/context", json={"text": text, "said": said})):
            raise ValueError("not added")

    def _safe(self, path: str) -> Path:
        p = (self.root / (path or ".")).resolve()
        if p != self.root and self.root not in p.parents:
            raise ValueError(f"path escapes the project root: {path}")
        return p

    # ── one turn ─────────────────────────────────────────────────────────────
    def _show(self, kind: str, text: str = "", **data) -> None:
        if self.output != "text" and kind != "error":
            return
        CodeAgent._out(self, kind, text, **data)  # the terminal's own rendering

    def ask(self, text: str, images: list[str] | None = None) -> str:
        self._usage: dict = {}
        self._failed = False
        self._t0 = time.monotonic()
        try:
            for _ in range(20):  # a turn just interrupted may take a moment to end
                with httpx.stream("POST", f"{self.base}/agent/v1/sessions/{self.id}/messages", headers=self.headers,
                                  json={"text": text, **({"images": images} if images else {})},
                                  timeout=httpx.Timeout(30.0, read=None)) as r:
                    if r.status_code == 409:
                        time.sleep(0.5)
                        continue
                    if r.status_code != 200:
                        r.read()
                        self._show("error", f"agent: {r.status_code} {r.text[:200]}")
                        return self._result("")
                    return self._result(self._render(r))
            self._show("error", "agent: the session is still busy with an earlier request")
            return self._result("")
        except KeyboardInterrupt:
            try:  # the engine ends the turn (and a command it runs) at once
                self._call("POST", f"/sessions/{self.id}/interrupt")
            except httpx.HTTPError:
                pass
            self._show("stopped", "(interrupted)")
            self._failed = self.interrupted = True
            return self._result("")
        except httpx.HTTPError as e:
            self._show("error", f"agent request failed: {e}")
            self._failed = True
            return self._result("")

    def _result(self, final: str) -> str:
        try:  # the turn may have changed the mode (a plan approved)
            got = self._call("GET", f"/sessions/{self.id}")
            if got.get("mode"):
                self._mode, self._auto = got["mode"], bool(got.get("auto"))
        except (httpx.HTTPError, ValueError, KeyError):
            pass
        if self.output in ("json", "stream-json"):
            print(json.dumps({"type": "result", "result": final, "session_id": self.id,
                              "is_error": self._failed or not final, "usage": self._usage,
                              "duration_s": round(time.monotonic() - self._t0, 1)}, ensure_ascii=False), flush=True)
        return final

    def _render(self, r) -> str:
        for line in r.iter_lines():
            if not line.startswith("data: "):
                continue
            evt = json.loads(line[6:])
            if self.output == "stream-json" and evt.get("type") != "done":
                print(json.dumps({**evt, "session_id": self.id}, ensure_ascii=False), flush=True)
            kind = evt.pop("type", "")
            if kind == "usage":
                for k, v in evt.items():
                    if isinstance(v, (int, float)):
                        self._usage[k] = self._usage.get(k, 0) + v
                from .termstatus import stats_of  # (4.20: /stats, /context and the status line)
                stats_of(self).usage(evt)
            if kind == "tool":
                from .termstatus import stats_of
                stats_of(self).tool_calls += 1
            if kind == "error":
                self._failed = True
            if kind == "done":
                return evt.get("text", "")
            if self.output != "text" and kind != "approval":
                continue
            if kind == "approval":
                ans = CodeAgent._prompt(self, evt.get("text", ""), evt.get("shown", ""), evt.get("always"), evt.get("keep") or "")
                self._call("POST", f"/approvals/{evt['id']}", json={"answer": ans})
            elif kind not in ("tool_result", "usage", "thinking"):
                self._show(kind, evt.pop("text", ""), **evt)
        return ""

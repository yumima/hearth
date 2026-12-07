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

from . import agent_core
from .code_agent import CodeAgent


class RemoteAgent:
    def __init__(self, root: str, base: str, model: str, auto: bool = False, max_rounds: int = 60,
                 quiet: bool = False, unattended: bool = False, session: str | None = None):
        self.root = Path(root).resolve()
        self.base = base.rstrip("/")
        self._model, self._auto = model, auto
        self.unattended = unattended and not auto
        self.max_rounds, self.quiet = max_rounds, quiet
        self.headers = {agent_core.TOKEN_HEADER: agent_core.token()}
        self.id = session or self._new()

    # ── the session on the engine ────────────────────────────────────────────
    def _call(self, method: str, path: str, **kw) -> dict:
        r = httpx.request(method, f"{self.base}/agent/v1{path}", headers=self.headers, timeout=30.0, **kw)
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

    def add_context(self, text: str) -> None:
        if not self._try("adding it", lambda: self._call("POST", f"/sessions/{self.id}/context", json={"text": text})):
            raise ValueError("not added")

    def _safe(self, path: str) -> Path:
        p = (self.root / (path or ".")).resolve()
        if p != self.root and self.root not in p.parents:
            raise ValueError(f"path escapes the project root: {path}")
        return p

    # ── one turn ─────────────────────────────────────────────────────────────
    def _show(self, kind: str, text: str = "", **data) -> None:
        CodeAgent._out(self, kind, text, **data)  # the terminal's own rendering

    def ask(self, text: str) -> str:
        try:
            for _ in range(20):  # a turn just interrupted may take a moment to end
                with httpx.stream("POST", f"{self.base}/agent/v1/sessions/{self.id}/messages", headers=self.headers,
                                  json={"text": text}, timeout=httpx.Timeout(30.0, read=None)) as r:
                    if r.status_code == 409:
                        time.sleep(0.5)
                        continue
                    if r.status_code != 200:
                        r.read()
                        self._show("error", f"agent: {r.status_code} {r.text[:200]}")
                        return ""
                    return self._render(r)
            self._show("error", "agent: the session is still busy with an earlier request")
            return ""
        except KeyboardInterrupt:
            try:  # the engine ends the turn (and a command it runs) at once
                self._call("POST", f"/sessions/{self.id}/interrupt")
            except httpx.HTTPError:
                pass
            self._show("stopped", "(interrupted)")
            return ""
        except httpx.HTTPError as e:
            self._show("error", f"agent request failed: {e}")
            return ""

    def _render(self, r) -> str:
        for line in r.iter_lines():
            if not line.startswith("data: "):
                continue
            evt = json.loads(line[6:])
            kind = evt.pop("type", "")
            if kind == "done":
                return evt.get("text", "")
            if kind == "approval":
                ans = CodeAgent._prompt(self, evt.get("text", ""), evt.get("shown", ""), evt.get("always"))
                self._call("POST", f"/approvals/{evt['id']}", json={"answer": ans})
            elif kind not in ("tool_result", "usage", "thinking"):
                self._show(kind, evt.pop("text", ""), **evt)
        return ""

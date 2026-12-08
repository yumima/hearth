"""The agent core: coding sessions that live in the engine (DESIGN.md 2.1).

A session is the coding agent's loop (code_agent.CodeAgent: its tools, its
approvals, its compaction) run in a worker thread of the engine, with what it
would print turned into typed events and what it would ask turned into an
approval request a client answers. Clients — `hearth code`, later `hearth
chat` and the window — render the events; `/agent/v1` (routes/agent.py) serves
them as Server-Sent Events.

Events: text, thinking, text_end, tool (a call), tool_result, approval (an id
to answer), approved (went ahead unasked), note, error, usage, done (the final
answer). Each is a dict with "type".

Sessions are kept as append-only JSONL transcripts (one message a line) under
~/.hearth/agent/sessions, readable only by their owner, with a small header
line; resume reads the transcript back, fork copies it.

The API runs commands on this computer, so it needs more than the engine's
Host and Origin checks: a token in ~/.hearth/agent/token (0600), sent as
X-Hearth-Agent-Token. A web page can't read it, nor can another account.
"""

from __future__ import annotations

import json
import os
import queue
import secrets
import threading
import time
import uuid
from pathlib import Path

from . import paths, taint
from .code_agent import MODES, CodeAgent

TOKEN_HEADER = "x-hearth-agent-token"
_ANSWERS = {"y": "y", "yes": "y", "a": "a", "always": "a", "p": "p", "project": "p", "n": "n", "no": "n"}


def folder() -> Path:
    d = paths.home() / "agent"
    (d / "sessions").mkdir(parents=True, exist_ok=True, mode=0o700)
    try:
        d.chmod(0o700)
        (d / "sessions").chmod(0o700)
    except OSError:
        pass
    return d


def token() -> str:
    """The agent API's token, made once, readable only by this account."""
    p = folder() / "token"
    try:
        t = p.read_text(encoding="utf-8").strip()
        if len(t) >= 32:
            return t
    except OSError:
        pass
    t = secrets.token_urlsafe(32)
    paths.write_private(p, t + "\n")
    return t


class Interrupted(KeyboardInterrupt):
    """A stop asked for by a client: ends the turn as a Ctrl-C does."""


class Session(CodeAgent):
    """A CodeAgent whose output is events and whose questions are approval requests."""

    def __init__(self, sid: str, root: str, base: str, model: str, *, auto: bool = False,
                 unattended: bool = False, max_rounds: int = 60, headers: dict | None = None,
                 title: str = ""):
        super().__init__(root, base, model, auto=auto, max_rounds=max_rounds, quiet=False, unattended=unattended)
        self.id = sid
        self.title = title
        self.headers = headers or {}
        self.created = time.time()
        self._events: queue.Queue | None = None
        self._pending: dict[str, tuple[threading.Event, list]] = {}
        self._stop = threading.Event()
        self._lock = threading.Lock()  # one turn at a time
        self._saved = 0                # messages already in the transcript
        self.deleted = False
        self._cut: int | None = None       # messages kept by an undo not yet in the transcript
        self._saved_checkpoints = 0
        self._compacted = False            # the conversation was summarised: the transcript starts again

    # ── where CodeAgent prints and asks ──────────────────────────────────────
    def _out(self, kind: str, text: str = "", **data) -> None:
        q = self._events
        if q is not None:
            q.put({"type": kind, **({"text": text} if text else {}), **data})

    def _prompt(self, what: str, shown: str, always_is: str | None, keep: str = "") -> str:
        aid = uuid.uuid4().hex[:12]
        done, answer = threading.Event(), []
        self._pending[aid] = (done, answer)
        self._out("approval", what, id=aid, shown=shown, always=always_is, keep=keep)
        try:
            while not done.wait(0.25):
                if self._stop.is_set():
                    raise Interrupted()
        finally:
            self._pending.pop(aid, None)
        return answer[0] if answer else "n"

    def _checkpoint_stop(self) -> None:
        if self._stop.is_set():
            raise Interrupted()

    def _exec_tool(self, name: str, args: dict) -> str:
        self._checkpoint_stop()
        return super()._exec_tool(name, args)

    # ── what clients do ──────────────────────────────────────────────────────
    def answer(self, aid: str, ans: str) -> bool:
        p = self._pending.get(aid)
        if p is None:
            return False
        p[1].append(_ANSWERS.get(str(ans).strip().lower(), "n"))
        p[0].set()
        return True

    def interrupt(self) -> None:
        self._stop.set()
        p = self._running
        if p is not None and p.poll() is None:  # a command it is waiting on ends now, not at its timeout
            self._killed = True
            self._end(p.pid)

    @property
    def busy(self) -> bool:
        return self._lock.locked()

    def run_turn(self, text: str, events: queue.Queue, images: list[str] | None = None) -> None:
        """One user message to its answer, events into `events`, ending with
        "done". Runs in a worker thread; call only while holding the lock."""
        self._events = events  # (_stop is cleared by whoever starts the turn, before the thread)
        final = ""
        try:
            final = self.ask(text, images)
        except Exception as e:  # noqa: BLE001 - reported to the client, the session lives on
            self._out("error", f"{type(e).__name__}: {e}")
        finally:
            for done, answer in list(self._pending.values()):
                answer.append("n")
                done.set()
            try:
                if not self.deleted:
                    save(self)
            except OSError as e:
                self._out("error", f"transcript not saved: {e}")
            events.put({"type": "done", "text": final})
            self._events = None

    def ask(self, user_text: str, images: list[str] | None = None) -> str:
        if not self.title:
            self.title = " ".join(user_text.split())[:80]
        return super().ask(user_text, images)

    def settings(self) -> dict:
        return {"model": self.model, "auto": self.auto, "mode": self.mode, "unattended": self.unattended,
                "max_rounds": self.max_rounds, "effort": self.effort, "attempts": self.attempts}

    def _replaced(self) -> None:
        self._compacted = True  # the transcript is written again from the start

    def compact(self, trigger: str = "manual", how: str = "summary", focus: str = "") -> str:
        if trigger != "manual":
            said = super().compact(trigger, how, focus)  # in a turn: a stop ends the turn
        else:
            try:
                said = super().compact(trigger, how, focus)
            except Interrupted:
                return "stopped: not summarised"
        if said.startswith("summarised"):
            self._compacted = True
            if trigger == "manual" and not self.deleted:  # (a compaction in a turn is saved at its end)
                save(self)
        return said

    def undo(self) -> str:
        n = len(self.checkpoints)
        before_summary = bool(self.checkpoints) and self.checkpoints[-1][1] < 0
        said = super().undo()
        if len(self.checkpoints) < n and before_summary:  # its mark can't be cut out by length: written anew
            self._compacted = True
            save(self)
            return said
        if len(self.checkpoints) < n:  # it took effect: the transcript follows
            self._cut = len(self.messages)
            self._saved = min(self._saved, len(self.messages))
            self._saved_checkpoints = min(self._saved_checkpoints, len(self.checkpoints))
            save(self)
        return said

    def summary(self) -> dict:
        return {"id": self.id, "root": str(self.root), "model": self.model, "title": self.title,
                "auto": self.auto, "mode": self.mode, "unattended": self.unattended, "created": self.created,
                "messages": len(self.messages) - 1, "busy": self.busy,
                "effort": self.effort, "attempts": self.attempts}


# ── transcripts ─────────────────────────────────────────────────────────────

def _path(sid: str) -> Path:
    if not sid or not all(c.isalnum() or c in "-_" for c in sid):
        raise ValueError(f"not a session id: {sid!r}")
    return folder() / "sessions" / f"{sid}.jsonl"


def save(s: Session) -> None:
    """Append what is new; the first line is the session's header."""
    p = _path(s.id)
    new = not p.exists()
    fd = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    with open(fd, "a", encoding="utf-8") as f:
        if new:
            f.write(json.dumps({"session": s.id, "root": str(s.root), "model": s.model, "title": s.title,
                                "created": s.created}) + "\n")
            s._saved = max(s._saved, 1)  # the system prompt is made again on resume, not kept
        f.write(json.dumps({"settings": s.settings()}) + "\n")
        if s._compacted:  # summarised: what follows replaces the whole conversation
            f.write(json.dumps({"compacted": s.compactions}) + "\n")
            s._compacted, s._cut, s._saved, s._saved_checkpoints = False, None, 1, 0
        if s._cut is not None:  # an undo took messages back: the transcript is cut there first
            f.write(json.dumps({"truncate": s._cut - 1}) + "\n")
            s._cut = None
        for c, at in s.checkpoints[s._saved_checkpoints:]:
            f.write(json.dumps({"checkpoint": c, "at": at - 1}) + "\n")
        s._saved_checkpoints = len(s.checkpoints)
        for m in s.messages[s._saved:]:
            f.write(json.dumps({"message": m}, ensure_ascii=False) + "\n")
        if s.title:
            f.write(json.dumps({"title": s.title}) + "\n")
    s._saved = len(s.messages)


def read(sid: str) -> tuple[dict, list[dict]]:
    head: dict = {}
    msgs: list[dict] = []
    marks: list[tuple[str, int]] = []
    for line in _path(sid).read_text(encoding="utf-8").splitlines():
        try:
            d = json.loads(line)
        except ValueError:
            continue  # a line cut by a crash
        if "session" in d:
            head = d
        elif "message" in d:
            msgs.append(d["message"])
        elif "title" in d:
            head["title"] = d["title"]
        elif "settings" in d:  # the latest wins
            head.update(d["settings"])
        elif "compacted" in d:
            msgs, marks = [], []
        elif "truncate" in d:
            msgs = msgs[:d["truncate"]]
            marks = [(c, at) for c, at in marks if at < d["truncate"]]
        elif "checkpoint" in d:
            marks.append((d["checkpoint"], d["at"]))
    head["checkpoints"] = marks
    return head, msgs


def listing() -> list[dict]:
    out = []
    for p in (folder() / "sessions").glob("*.jsonl"):
        try:
            updated = p.stat().st_mtime
            head, msgs = read(p.stem)
        except (OSError, ValueError):
            continue  # gone meanwhile, or not one
        out.append({"id": p.stem, "root": head.get("root"), "model": head.get("model"), "title": head.get("title", ""),
                    "created": head.get("created"), "updated": updated, "messages": len(msgs)})
    return sorted(out, key=lambda d: d["updated"], reverse=True)


class Sessions:
    """The engine's live sessions, by id."""

    def __init__(self):
        self._live: dict[str, Session] = {}
        self._lock = threading.Lock()

    def create(self, root: str, base: str, model: str, **kw) -> Session:
        s = Session(uuid.uuid4().hex[:16], root, base, model, **kw)
        with self._lock:
            self._live[s.id] = s
        return s

    def get(self, sid: str, base: str, headers: dict | None = None) -> Session | None:
        """A live session, else one resumed from its transcript; None if there is none."""
        with self._lock:
            s = self._live.get(sid)
        if s is not None:
            return s
        try:
            head, msgs = read(sid)
        except (OSError, ValueError):
            return None
        if not head.get("root") or not Path(head["root"]).is_dir():
            return None
        s = Session(sid, head["root"], base, head.get("model") or "coding", headers=headers, title=head.get("title", ""),
                    auto=bool(head.get("auto")), unattended=bool(head.get("unattended")),
                    max_rounds=int(head.get("max_rounds") or 60))
        s.created = head.get("created") or s.created
        if head.get("mode") in MODES:
            s._mode = head["mode"]  # as it was, no note: the conversation already says so
        try:
            s.set_effort(head.get("effort") or "low", head.get("attempts"))
        except (ValueError, TypeError):
            pass
        s.messages += msgs
        s._taint = taint.Taint.from_messages(s.messages, lambda n: n in taint.WEB_TOOLS)  # as it was (3.12)
        s._saved = len(s.messages)
        s.checkpoints = [(c, at + 1) for c, at in head.get("checkpoints", [])]
        s._saved_checkpoints = len(s.checkpoints)
        with self._lock:
            self._live.setdefault(sid, s)
            return self._live[sid]

    def fork(self, sid: str, base: str, headers: dict | None = None) -> Session | None:
        src = self.get(sid, base, headers)
        if src is None:
            return None
        s = self.create(str(src.root), base, src.model, headers=headers, title=f"{src.title} (fork)".strip())
        s.messages = [s.messages[0]] + [json.loads(json.dumps(m)) for m in src.messages[1:]]
        s._taint = taint.Taint.from_messages(s.messages, lambda n: n in taint.WEB_TOOLS)  # (3.12)
        save(s)
        return s

    def delete(self, sid: str) -> bool:
        with self._lock:
            s = self._live.pop(sid, None)
        if s is not None:
            s.deleted = True  # a turn still running doesn't write it back
            s.interrupt()
            s.end_jobs(closing=True)
        try:
            _path(sid).unlink()
            return True
        except (OSError, ValueError):
            return s is not None

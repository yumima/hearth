"""/agent/v1 — the agent core's API (agent_core.py).

  POST   /agent/v1/sessions                 {root, model?, auto?, unattended?, max_rounds?} → a session
  GET    /agent/v1/sessions                 the saved sessions, newest first
  GET    /agent/v1/sessions/{id}            one, with its messages (resumed from its transcript)
  POST   /agent/v1/sessions/{id}/fork       a copy to go on from
  DELETE /agent/v1/sessions/{id}
  POST   /agent/v1/sessions/{id}/messages   {text} → Server-Sent Events of the turn, ending with "done"
  POST   /agent/v1/sessions/{id}/interrupt
  POST   /agent/v1/approvals/{id}           {answer: y | a | n}

Every request needs the X-Hearth-Agent-Token header (agent_core.token()): this
API edits files and runs commands. A client that goes away mid-turn stops the
turn, and what it was asked is answered no."""

from __future__ import annotations

import asyncio
import hmac
import json
import queue
import threading
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import StreamingResponse

from .. import agent_core

router = APIRouter()
_sessions = agent_core.Sessions()


def _authorized(request: Request) -> None:
    sent = request.headers.get(agent_core.TOKEN_HEADER, "")
    if not sent or not hmac.compare_digest(sent.encode(), agent_core.token().encode()):
        raise HTTPException(401, f"the agent API needs the {agent_core.TOKEN_HEADER} header (see ~/.hearth/agent/token)")


router.dependencies.append(Depends(_authorized))


def _base(request: Request) -> tuple[str, dict]:
    """Where the sessions reach the model: this engine, as the client reached it."""
    auth = request.headers.get("authorization")
    return str(request.base_url).rstrip("/"), ({"Authorization": auth} if auth else {})


async def _body(request: Request) -> dict:
    try:
        d = await request.json()
    except ValueError:
        raise HTTPException(400, "the body must be JSON") from None
    if not isinstance(d, dict):
        raise HTTPException(400, "the body must be a JSON object")
    return d


def _session(request: Request, sid: str) -> agent_core.Session:
    base, headers = _base(request)
    s = _sessions.get(sid, base, headers)
    if s is None:
        raise HTTPException(404, f"no session {sid}")
    return s


@router.post("/sessions")
async def create(request: Request):
    d = await _body(request)
    root = Path(str(d.get("root") or "")).expanduser()
    if not root.is_absolute() or not root.is_dir():
        raise HTTPException(400, "root must be the absolute path of a folder")
    try:
        rounds = 60 if d.get("max_rounds") is None else int(d["max_rounds"])
    except (TypeError, ValueError):
        raise HTTPException(400, "max_rounds must be a number") from None
    if not 1 <= rounds <= 1000:
        raise HTTPException(400, "max_rounds must be from 1 to 1000")
    base, headers = _base(request)
    s = _sessions.create(str(root), base, str(d.get("model") or "coding"), auto=bool(d.get("auto")),
                         unattended=bool(d.get("unattended")), max_rounds=rounds, headers=headers)
    return s.summary()


@router.get("/sessions")
async def listing():
    return {"sessions": agent_core.listing()}


@router.get("/sessions/{sid}")
async def get(request: Request, sid: str):
    s = _session(request, sid)
    return {**s.summary(), "transcript": s.messages[1:]}


@router.post("/sessions/{sid}/fork")
async def fork(request: Request, sid: str):
    base, headers = _base(request)
    s = _sessions.fork(sid, base, headers)
    if s is None:
        raise HTTPException(404, f"no session {sid}")
    return s.summary()


@router.delete("/sessions/{sid}")
async def delete(sid: str):
    if not await asyncio.to_thread(_sessions.delete, sid):  # (ending its jobs may take seconds)
        raise HTTPException(404, f"no session {sid}")
    return {"deleted": sid}


@router.post("/sessions/{sid}/interrupt")
async def interrupt(request: Request, sid: str):
    _session(request, sid).interrupt()
    return {"interrupted": sid}


@router.post("/sessions/{sid}/settings")
async def settings(request: Request, sid: str):
    s = _session(request, sid)
    d = await _body(request)
    if "auto" in d:
        s.auto = bool(d["auto"])
    if "mode" in d:
        try:
            s.mode = str(d["mode"])
        except ValueError as e:
            raise HTTPException(400, str(e)) from None
    if d.get("model"):
        s.model = str(d["model"])
    if "effort" in d or "attempts" in d:  # low · high · deep (best of attempts, 2-4)
        if s.busy:
            raise HTTPException(409, "this session is answering: change the effort when it is done")
        try:
            s.set_effort(str(d.get("effort") or s.effort), d.get("attempts"))
        except (ValueError, TypeError) as e:
            raise HTTPException(400, str(e)) from None
    if "verify" in d:  # the project's test command; "" off; null: the one found from its files
        s.set_verify(None if d["verify"] is None else str(d["verify"]).strip())
    verify = s.verify_command()
    if not s.busy and d:
        agent_core.save(s)  # kept for a resume (a turn running saves it as it ends)
    return {**s.summary(), "verify": verify}


@router.post("/sessions/{sid}/undo")
async def undo(request: Request, sid: str):
    """The project's files and the conversation as they were before the last prompt."""
    s = _session(request, sid)
    if not s._lock.acquire(blocking=False):
        raise HTTPException(409, "this session is answering")
    try:
        said = await asyncio.get_running_loop().run_in_executor(None, s.undo)
    finally:
        s._lock.release()
    return {**s.summary(), "said": said}


@router.post("/sessions/{sid}/compact")
async def compact(request: Request, sid: str):
    """The conversation summarised, to go on from the summary: {"how": "summary" | "reset", "focus": "..."}."""
    s = _session(request, sid)
    d = await _body(request)
    how = str(d.get("how") or "summary")
    if how not in ("summary", "reset"):
        raise HTTPException(400, "how: summary or reset")
    if not s._lock.acquire(blocking=False):
        raise HTTPException(409, "this session is answering")
    s._stop.clear()  # (an interrupt ends the summary: POST .../interrupt)
    try:
        said = await asyncio.get_running_loop().run_in_executor(
            None, lambda: s.compact("manual", how, str(d.get("focus") or "")))
    finally:
        s._lock.release()
    if not said and len(s.messages) >= 3:
        raise HTTPException(502, "the conversation could not be summarised (is the model answering?)")
    return {**s.summary(), "said": said or "nothing to summarise yet"}


@router.post("/sessions/{sid}/context")
async def context(request: Request, sid: str):
    """Something the person added for reference (/add), before their next message."""
    s = _session(request, sid)
    d = await _body(request)
    if s.busy:
        raise HTTPException(409, "this session is answering")
    s.add_context(str(d.get("text") or ""), said=d.get("said") is not False)
    return s.summary()


@router.post("/approvals/{aid}")
async def approve(request: Request, aid: str):
    d = await _body(request)
    for s in list(_sessions._live.values()):
        if s.answer(aid, str(d.get("answer", "n"))):
            return {"answered": aid}
    raise HTTPException(404, f"no question {aid} is waiting")


@router.post("/sessions/{sid}/messages")
async def message(request: Request, sid: str):
    s = _session(request, sid)
    d = await _body(request)
    text = str(d.get("text") or "").strip()
    if not text:
        raise HTTPException(400, "text is empty")
    images = d.get("images") or []
    if not isinstance(images, list) or not all(isinstance(u, str) and u.startswith("data:image/") for u in images):
        raise HTTPException(400, "images must be a list of data:image/... URLs")
    if not s._lock.acquire(blocking=False):
        raise HTTPException(409, "this session is already answering")
    s._stop.clear()  # before the thread: an interrupt from here on counts
    events: queue.Queue = queue.Queue()

    def work():
        try:
            s.run_turn(text, events, images)
        finally:
            s._lock.release()

    threading.Thread(target=work, name=f"agent-{sid}", daemon=True).start()

    async def stream():
        loop = asyncio.get_running_loop()
        try:
            while True:
                try:
                    evt = await loop.run_in_executor(None, events.get, True, 0.5)
                except queue.Empty:
                    if await request.is_disconnected():
                        s.interrupt()
                        return
                    yield ": keep-alive\n\n"
                    continue
                yield f"data: {json.dumps(evt, ensure_ascii=False)}\n\n"
                if evt.get("type") == "done":
                    return
        except asyncio.CancelledError:
            s.interrupt()
            raise

    return StreamingResponse(stream(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

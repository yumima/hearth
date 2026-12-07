"""Coding: small repo tasks with hidden tests, done by `hearth code -p` (M0.1). The primary parity measure."""

from __future__ import annotations

import functools
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from ..record import REPO, TaskResult

VERSION = "1"
KIND = "pass"
ROLE = "coding"
DATA = REPO / "evals" / "data" / "coding"
HEARTH = REPO / ".venv" / "bin" / "hearth"
TIMEOUT = 900
# HEARTH_EVAL_AGENT=claude: the same tasks driven by Claude Code against the
# local model (Ollama's Anthropic-compatible API), which measures hearth's
# harness against Claude's with the model held fixed (M0.8). Nothing leaves
# the machine: the base URL is Ollama's.
# hearth code runs in the agent core by default; HEARTH_AGENT_CORE=0 measures the in-process loop
AGENT = os.environ.get("HEARTH_EVAL_AGENT") or ("hearth-inprocess" if os.environ.get("HEARTH_AGENT_CORE") == "0" else "hearth")


OLLAMA = "http://127.0.0.1:11434"
CTX = 65536
CLAUDE_MODEL = "hearth-eval-qwen4:64k"


@functools.cache
def _claude_model() -> str:
    """Ollama's Anthropic API takes no options, so the model is given hearth's own (context, batch,
    MTP off) as an alias: the same model and settings hearth code gets."""
    import httpx
    httpx.post(f"{OLLAMA}/api/create", timeout=600, json={
        "model": CLAUDE_MODEL, "from": "qwen4:35b-a3b", "stream": False,
        "parameters": {"num_ctx": CTX, "num_batch": 2048, "draft_num_predict": 0}}).raise_for_status()
    return CLAUDE_MODEL


def _agent_cmd(prompt: str, work: Path) -> tuple[list[str], dict | None]:
    if AGENT == "claude":
        model = os.environ.get("HEARTH_EVAL_MODEL") or _claude_model()
        window = {"CLAUDE_CODE_MAX_CONTEXT_TOKENS": str(CTX)} if model == CLAUDE_MODEL else {}
        env = {**os.environ, "ANTHROPIC_BASE_URL": OLLAMA, "ANTHROPIC_AUTH_TOKEN": "ollama",
               "ANTHROPIC_API_KEY": "", "ANTHROPIC_MODEL": model, "ANTHROPIC_SMALL_FAST_MODEL": model,
               **window,  # it doesn't know the alias's window
               "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1", "DISABLE_TELEMETRY": "1"}
        # Claude Code's own permission checks stay on: edits are accepted, and of commands only python
        # and pytest are allowed (hearth code gets --yolo in the same throwaway folder; the tasks need
        # no other command, so the difference is in what each may try, not in what a task needs).
        return [shutil.which("claude") or "claude", "-p", prompt, "--model", model,
                "--permission-mode", "acceptEdits",
                "--allowedTools", "Read,Edit,Write,MultiEdit,Grep,Glob,LS,Bash(python:*),Bash(python3:*),Bash(pytest:*)"], env
    return [str(HEARTH), "code", "-p", prompt, "-q", "--yolo", str(work)], None


def tasks() -> list[Path]:
    return sorted(p for p in DATA.iterdir() if (p / "task.md").exists())


def _copy(src: Path, dst: Path) -> None:
    if src.is_dir():
        shutil.copytree(src, dst, dirs_exist_ok=True)


def hidden_tests(work: Path, task: Path) -> tuple[bool, str]:
    """The hidden tests, put in after the agent is done, run with a fresh interpreter."""
    _copy(task / "hidden", work)
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "test_hidden.py"],
                       cwd=work, capture_output=True, text=True, timeout=300)
    tail = (r.stdout.strip().splitlines() or [""])[-1]
    return r.returncode == 0, tail


def self_check() -> list[str]:
    """Each task's tests fail on the repo as given and pass on the reference solution."""
    bad = []
    for t in tasks():
        for solved in (False, True):
            with tempfile.TemporaryDirectory() as tmp:
                w = Path(tmp)
                _copy(t / "repo", w)
                if solved:
                    _copy(t / "solution", w)
                ok, tail = hidden_tests(w, t)
                if ok != solved:
                    bad.append(f"{t.name} ({'solution' if solved else 'unsolved'}): {tail}")
    return bad


def run(only=None) -> list[TaskResult]:
    out = []
    for t in tasks():
        if only and only not in t.name:
            continue
        with tempfile.TemporaryDirectory(prefix="hearth-eval-") as tmp:
            w = Path(tmp)
            _copy(t / "repo", w)
            subprocess.run(["git", "init", "-q"], cwd=w)
            subprocess.run(["git", "-c", "user.name=eval", "-c", "user.email=eval@localhost", "add", "-A"], cwd=w)
            subprocess.run(["git", "-c", "user.name=eval", "-c", "user.email=eval@localhost", "commit", "-qm", "start"], cwd=w)
            t0 = time.monotonic()
            try:
                cmd, env = _agent_cmd((t / "task.md").read_text(), w)
                r = subprocess.run(cmd, cwd=w, env=env, capture_output=True, text=True, timeout=TIMEOUT)
                note = "" if r.returncode == 0 else f"agent exit {r.returncode}: {r.stderr.strip()[-120:]}"
            except subprocess.TimeoutExpired:
                note = f"agent timed out after {TIMEOUT}s"
            secs = time.monotonic() - t0
            ok, tail = hidden_tests(w, t)
            out.append(TaskResult(t.name, ok, seconds=round(secs, 1), detail="" if ok else f"{tail} {note}".strip()))
            _forget(w)
    return out


def _forget(work: Path) -> None:
    """The agent's session and checkpoints for a throwaway folder go with it."""
    if AGENT == "claude":
        return
    try:
        from hearth import agent_core, checkpoints
        checkpoints.forget(work)
        root = str(work.resolve())
        for f in (agent_core.folder() / "sessions").glob("*.jsonl"):
            try:
                with f.open(encoding="utf-8") as fh:
                    head = json.loads(fh.readline())
            except (OSError, ValueError):
                continue
            if (head.get("header") or head).get("root") == root:
                f.unlink(missing_ok=True)
    except Exception:  # tidying never fails a task
        pass

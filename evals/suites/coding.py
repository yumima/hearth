"""Coding: small repo tasks with hidden tests, done by `hearth code -p` (M0.1). The primary parity measure."""

from __future__ import annotations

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


def _agent_cmd(prompt: str, work: Path) -> tuple[list[str], dict | None]:
    if AGENT == "claude":
        model = os.environ.get("HEARTH_EVAL_MODEL", "qwen4:35b-a3b")
        env = {**os.environ, "ANTHROPIC_BASE_URL": "http://127.0.0.1:11434", "ANTHROPIC_AUTH_TOKEN": "ollama",
               "ANTHROPIC_API_KEY": "", "ANTHROPIC_MODEL": model, "ANTHROPIC_SMALL_FAST_MODEL": model,
               "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1", "DISABLE_TELEMETRY": "1"}
        return [shutil.which("claude") or "claude", "-p", prompt, "--model", model,
                "--dangerously-skip-permissions"], env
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
    return out

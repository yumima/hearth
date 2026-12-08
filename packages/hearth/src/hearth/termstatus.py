"""The terminal's status (4.20): a status line after each turn, /context and
/stats, and /init's request for an AGENTS.md.

Counts come from the engine's usage frames where it sends them (prompt and
completion tokens, as the model counted), else from the text (~4 characters a
token), and say which.
"""

from __future__ import annotations

import time
from pathlib import Path

CHARS_PER_TOKEN = 4


class Stats:
    """A session's tally: turns, tokens, tool calls, time."""

    def __init__(self) -> None:
        self.started = time.monotonic()
        self.turns = 0
        self.prompt_tokens = 0       # summed over requests
        self.completion_tokens = 0
        self.last_prompt = 0         # the last request's prompt: how full the window was
        self.tool_calls = 0
        self.busy_s = 0.0
        self._t0: float | None = None

    def usage(self, data: dict) -> None:
        p, c = data.get("prompt_tokens"), data.get("completion_tokens")
        if isinstance(p, int):
            self.prompt_tokens += p
            self.last_prompt = p
        if isinstance(c, int):
            self.completion_tokens += c

    def begin(self) -> None:
        self._t0 = time.monotonic()

    def end(self) -> None:
        if self._t0 is not None:
            self.busy_s += time.monotonic() - self._t0
            self._t0 = None
            self.turns += 1

    def lines(self) -> list[str]:
        up = time.monotonic() - self.started
        rate = f" · {self.completion_tokens / self.busy_s:.1f} tokens/s out" if self.busy_s and self.completion_tokens else ""
        return [f"turns {self.turns} · tool calls {self.tool_calls}",
                f"tokens: {self.prompt_tokens:,} in (prompts, summed) · {self.completion_tokens:,} out{rate}",
                f"time: {_dur(self.busy_s)} working, of {_dur(up)} in this session"]


def stats_of(obj) -> Stats:
    """The Stats an agent (or anything) carries, made on first use."""
    st = getattr(obj, "_stats", None)
    if st is None:
        st = Stats()
        try:
            obj._stats = st
        except AttributeError:
            pass
    return st


def _dur(s: float) -> str:
    s = int(s)
    return f"{s // 3600}h{s % 3600 // 60:02d}m" if s >= 3600 else f"{s // 60}m{s % 60:02d}s" if s >= 60 else f"{s}s"


def git_branch(root: str | Path) -> str | None:
    """The branch checked out at `root` (or above it), read from .git/HEAD; a
    short hash when detached. None outside a repository."""
    p = Path(root).resolve()
    for d in (p, *p.parents):
        g = d / ".git"
        if g.is_file():  # (a worktree or submodule: "gitdir: <path>")
            try:
                ref = g.read_text().strip()
                g = (d / ref.split(":", 1)[1].strip()).resolve() if ref.startswith("gitdir:") else g
            except OSError:
                return None
        if g.is_dir():
            try:
                head = (g / "HEAD").read_text().strip()
            except OSError:
                return None
            return head[len("ref: refs/heads/"):] if head.startswith("ref: refs/heads/") else head[:8]
    return None


def context(messages: list[dict] | None, window_tokens: int, last_prompt: int = 0) -> dict:
    """How full the window is: {"used", "window", "share", "counted", "parts"}.
    From the messages when they are here (parts by role), else from the last
    request's prompt size."""
    from .code_agent import _size
    parts: dict[str, int] = {}
    if messages:
        for m in messages:
            role = m.get("role") or "?"
            key = {"system": "instructions", "tool": "tool results"}.get(role, "conversation")
            parts[key] = parts.get(key, 0) + _size(m) // CHARS_PER_TOKEN
        used, counted = sum(parts.values()), "estimated from the text"
    else:
        used, counted = last_prompt, "as the model counted the last request"
    share = used / window_tokens if window_tokens else 0.0
    return {"used": used, "window": window_tokens, "share": share, "counted": counted, "parts": parts}


def context_lines(c: dict, bar_cols: int = 30) -> list[str]:
    if not c["window"]:
        return [f"about {c['used']:,} tokens ({c['counted']}); the window's size isn't known"]
    full = min(bar_cols, round(c["share"] * bar_cols))
    out = [f"[{'█' * full}{'░' * (bar_cols - full)}] {c['share']:.0%} of {c['window']:,} tokens "
           f"(about {c['used']:,}, {c['counted']})"]
    for k, v in sorted(c["parts"].items(), key=lambda kv: -kv[1]):
        out.append(f"  {k:<14} {v:>8,}")
    if c["share"] > 0.7:
        out.append("  nearly full: /compact summarises the conversation so far")
    return out


def status_line(model: str, share: float | None, mode: str | None, root: str | Path) -> str:
    """model · context % · mode · folder · branch."""
    bits = [model]
    if share is not None:
        bits.append(f"ctx {share:.0%}")
    if mode and mode != "default":
        bits.append(mode.replace("_", " "))
    p = Path(root).resolve()
    home = Path.home()
    bits.append("~/" + str(p.relative_to(home)) if p == home or home in p.parents else str(p))
    if (b := git_branch(p)):
        bits.append(f"⎇ {b}")
    return " · ".join(bits)


INIT_PROMPT = """Write an AGENTS.md for this project, at its root: the file that tells a coding agent (you, next time, or another) what it needs to know to work here. {have}

Look first: the README, the build and package files, the test setup, the CI config, the folder layout, a few central source files. Then write, briefly and only what is true of this project:
- what it is, in two or three sentences
- how to build, run, test (a single test too) and lint, as exact commands
- the layout: which folder holds what
- conventions a newcomer would get wrong (style, naming, error handling, where tests go, commit rules)
- anything surprising: generated files not to edit, required services, environment variables

No generic advice ("write clean code"), nothing you didn't see in the files, at most about 100 lines."""


def init_prompt(root: str | Path) -> str:
    p = Path(root) / "AGENTS.md"
    have = ("There is one already: read it, keep what is right, fix what is out of date, add what is missing."
            if p.is_file() else "There is none yet.")
    return INIT_PROMPT.format(have=have)

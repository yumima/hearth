"""Hooks (DESIGN.md 2.13): the person's own commands, run at points in the agent's work.

The contract is Claude Code's, for the core events: SessionStart, UserPromptSubmit,
PreToolUse, PostToolUse, PreCompact, Stop. Each hook gets the event as JSON on its
stdin and runs in the project folder (not sandboxed: it is the person's own code).
Exit 0 goes on (its stdout, for SessionStart and UserPromptSubmit, is added as
context); exit 2 blocks, with its stderr as the reason; any other exit is an error
that is said and doesn't block. A JSON stdout may say {"decision": "block"|"deny"|
"ask", "reason": ...} (or Claude Code's hookSpecificOutput.permissionDecision),
{"continue": false} (stop: for Stop, let it finish; elsewhere, refuse), and
additionalContext (SessionStart, UserPromptSubmit, PostToolUse). A matcher is a
regular expression on the tool's name (PreToolUse, PostToolUse), the source
(SessionStart: startup|resume) or the trigger (PreCompact: manual|auto); "" or
"*" matches all.

Hooks can refuse or ask, never allow past an approval. They come from
~/.hearth/agent/hooks.json, and from a project's .hearth/hooks.json only once the
person has approved that file as it is (by its hash; asked again when it changes,
never run unattended before that).

  {"hooks": {"PreToolUse": [{"matcher": "run_shell|edit_file",
                             "hooks": [{"type": "command", "command": "~/bin/check", "timeout": 60}]}]}}
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

from . import paths, procs

EVENTS = ("SessionStart", "UserPromptSubmit", "PreToolUse", "PostToolUse", "PreCompact", "Stop")
_MAX_OUT = 10000
MAX_PROJECT_FILE = 20000  # a project's hooks file is shown whole before it is approved: no bigger than this
_PLAIN_CONTEXT = ("SessionStart", "UserPromptSubmit")  # where plain stdout is context


@dataclass
class Result:
    block: bool = False     # exit 2, or a decision of block/deny
    ask: bool = False       # PreToolUse: ask the person, whatever else says
    reason: str = ""        # why it blocked (stderr or the JSON's reason)
    context: str = ""       # what to add (stdout of SessionStart / UserPromptSubmit)
    errors: str = ""        # hooks that failed, said to the person
    stop: bool = False      # Stop: {"continue": false} — let it finish


def user_file() -> Path:
    return paths.home() / "agent" / "hooks.json"


def _trusted_file() -> Path:
    return paths.home() / "agent" / "hooks-trusted.json"


def _parse(text: str, where: str) -> tuple[dict, list[str]]:
    """{event: [(matcher, [command dicts])]} and the problems found."""
    out, problems = {}, []
    try:
        d = json.loads(text)
    except ValueError as e:
        return {}, [f"{where}: not JSON ({e})"]
    hooks = d.get("hooks") if isinstance(d, dict) else None
    if not isinstance(hooks, dict):
        return {}, [f"{where}: no \"hooks\" object"]
    for event, groups in hooks.items():
        if event not in EVENTS:
            problems.append(f"{where}: {event} isn't an event hearth has ({', '.join(EVENTS)})")
            continue
        for g in groups if isinstance(groups, list) else []:
            if not isinstance(g, dict) or not isinstance(g.get("hooks", []), list):
                problems.append(f"{where}: {event}: each entry is {{\"matcher\": …, \"hooks\": [ … ]}}")
                continue
            cmds = []
            for h in g.get("hooks", []):
                if not (isinstance(h, dict) and h.get("type", "command") == "command"
                        and isinstance(h.get("command"), str) and h["command"].strip()):
                    continue
                t = h.get("timeout", 60)
                if isinstance(t, bool) or not isinstance(t, (int, float)) or t <= 0:
                    problems.append(f"{where}: {event}: timeout {t!r} isn't a number of seconds")
                    continue
                cmds.append(h)
            matcher = str(g.get("matcher") or "")
            matcher = "" if matcher == "*" else matcher
            try:
                re.compile(matcher)
            except re.error:
                problems.append(f"{where}: bad matcher {matcher!r}")
                continue
            if cmds:
                out.setdefault(event, []).append((matcher, cmds))
    return out, problems


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def project_file(root: Path) -> tuple[str, bool] | None:
    """A project's hooks file, whole: (its text, whether it was approved as it is), or None."""
    try:
        text = (root / ".hearth" / "hooks.json").read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return None
    try:
        ok = json.loads(_trusted_file().read_text(encoding="utf-8")).get(str(root)) == _sha(text)
    except (OSError, ValueError, AttributeError):
        ok = False
    return text, ok


def project_pending(root: Path) -> tuple[str, str] | None:
    """A project's hooks file not yet approved as it is: (its text, its hash), else None."""
    f = project_file(root)
    return None if f is None or f[1] else (f[0], _sha(f[0]))


def trust_project(root: Path, sha: str) -> None:
    p = _trusted_file()
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
        d = d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        d = {}
    d[str(root)] = sha
    p.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    fd = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with open(fd, "w", encoding="utf-8") as f:
        json.dump(d, f, indent=1)


class Hooks:
    def __init__(self, root: Path, project_text: str | None = None):
        """project_text: the project's hooks file as it was approved (exactly that text is used)."""
        self.root = root
        self.table: dict[str, list] = {}
        self.problems: list[str] = []
        texts = []
        try:
            texts.append((user_file().read_text(encoding="utf-8"), "~/.hearth/agent/hooks.json"))
        except FileNotFoundError:
            pass
        except (OSError, UnicodeDecodeError) as e:
            self.problems.append(f"~/.hearth/agent/hooks.json: {e}")
        if project_text is not None:
            texts.append((project_text, ".hearth/hooks.json"))
        for text, where in texts:
            table, problems = _parse(text, where)
            self.problems += problems
            for k, v in table.items():
                self.table.setdefault(k, []).extend(v)

    def __bool__(self) -> bool:
        return bool(self.table)

    def has(self, event: str) -> bool:
        return event in self.table

    def run(self, event: str, data: dict, tool: str = "") -> Result:
        r = Result()
        on = tool or str(data.get("source") or data.get("trigger") or "")
        for matcher, cmds in self.table.get(event, []):
            if matcher and on and not re.fullmatch(matcher, on):
                continue
            for h in cmds:
                self._one(h, event, {"hook_event_name": event, "cwd": str(self.root), **data}, r)
                if r.block or r.stop:
                    return r
        return r

    def _one(self, h: dict, event: str, data: dict, r: Result) -> None:
        cmd = h["command"]
        timeout = max(1, min(600, int(h.get("timeout") or 60)))
        env = {**os.environ, "HEARTH_PROJECT_DIR": str(self.root), "CLAUDE_PROJECT_DIR": str(self.root)}
        try:
            p = subprocess.Popen(cmd, shell=True, cwd=self.root, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                 stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace", env=env,
                                 **procs.own_group())
            try:
                out, err = p.communicate(json.dumps(data), timeout=timeout)
            except subprocess.TimeoutExpired:
                procs.end_tree(p.pid)
                p.communicate()
                r.errors += f"(hook `{cmd[:80]}` took over {timeout}s: ended)\n"
                return
            except BaseException:  # a Ctrl-C: it ends with the request (it is in a group of its own)
                procs.end_tree(p.pid)
                raise
        except OSError as e:
            r.errors += f"(hook `{cmd[:80]}` couldn't run: {e})\n"
            return
        out, err = out[:_MAX_OUT].strip(), err[:_MAX_OUT].strip()
        if p.returncode == 2:
            r.block, r.reason = True, err or out or "a hook said no"
            return
        if p.returncode != 0:
            r.errors += f"(hook `{cmd[:80]}` failed, exit {p.returncode}: {err[:300]})\n"
            return
        decision, reason, context, cont = _decision(out, event in _PLAIN_CONTEXT)
        if cont is False:
            if event == "Stop":
                r.stop = True
            else:
                r.block, r.reason = True, reason or "a hook said to stop"
            return
        if decision in ("block", "deny"):
            r.block, r.reason = True, reason or "a hook said no"
        elif decision == "ask":
            r.ask, r.reason = True, reason
        if context:
            r.context = f"{r.context}\n{context}".strip()


def _decision(out: str, plain_is_context: bool) -> tuple[str, str, str, bool | None]:
    """(decision, reason, context to add, continue) from a hook's stdout: JSON, or plain
    text (context where plain_is_context, else nothing)."""
    plain = ("", "", out if plain_is_context else "", None)
    if not out.startswith("{"):
        return plain
    try:
        d = json.loads(out)
    except ValueError:
        return plain
    if not isinstance(d, dict):
        return "", "", "", None
    spec = d.get("hookSpecificOutput") if isinstance(d.get("hookSpecificOutput"), dict) else {}
    decision = str(d.get("decision") or spec.get("permissionDecision") or spec.get("decision") or "").lower()
    reason = str(d.get("reason") or spec.get("permissionDecisionReason") or d.get("stopReason") or "")
    context = str(spec.get("additionalContext") or d.get("additionalContext") or "")
    return decision, reason, context, (False if d.get("continue") is False else None)

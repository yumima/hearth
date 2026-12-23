"""The terminal's built-in /commands, in one table (4.23): the chat and the coding
agent list, complete and explain the same names, and they are Claude Code's
names where hearth has the same thing (/rewind, /permissions, /cost, /export,
/resume); what hearth called them before still works.

    name      what is typed, and shown in the menu and in /help
    to        the name the session's loop handles it under (its own, unless given)
    aliases   other names for it
    arg       what may follow it, as /help shows it
    modes     where it is: "chat", "code" or both
"""

from __future__ import annotations

from dataclasses import dataclass

BOTH = ("chat", "code")


@dataclass(frozen=True)
class Cmd:
    name: str
    desc: str
    arg: str = ""
    modes: tuple[str, ...] = BOTH
    aliases: tuple[str, ...] = ()
    to: str = ""


BUILTIN: list[Cmd] = [
    Cmd("add", "pin a file into the conversation", "<file>", ("code",)),
    Cmd("auto", "approve edits, commands and the web without asking (off by default)", "", ("code",)),
    Cmd("chat", "talk without files (/code comes back)", "", ("code",)),
    Cmd("clear", "forget the conversation and start again", "", BOTH, ("new",)),
    Cmd("code", "the coding agent, in this folder (/chat comes back)", "", ("chat",)),
    Cmd("compact", "summarise the conversation to make room (reset: the summary alone)", "[reset] [focus]", ("code",)),
    Cmd("context", "how full the context is, and with what"),
    Cmd("copy", "the last answer, to the clipboard"),
    Cmd("cost", "tokens, time and tool calls so far (no money: it runs here)", "", BOTH, ("usage", "stats"), "stats"),
    Cmd("diff", "what is changed and not committed in this folder", "", ("code",)),
    Cmd("effort", "thinking: low, high, or deep (n tries, the tests choose)", "[low|high|deep [n]]", ("code",)),
    Cmd("exit", "leave", "", BOTH, ("quit",)),
    Cmd("export", "save the conversation to a file", "[file]", BOTH, ("save",)),
    Cmd("help", "what can be typed here", "", BOTH, ("?", "commands")),
    Cmd("hooks", "the hooks set (~/.hearth/agent/hooks.json; a project's, once approved)", "", ("code",)),
    Cmd("image", "a picture, with your next request", "<file>", ("code",)),
    Cmd("init", "write (or bring up to date) the project's AGENTS.md", "", ("code",)),
    Cmd("memory", "the agent's notes for this project, kept between sessions", "[edit|clear]", ("code",)),
    Cmd("mode", "what the agent may do unasked: default · accept_edits · plan · bypass (Shift+Tab: the next)",
        "[mode]", ("code",)),
    Cmd("model", "choose the model from a list, or name it", "[name]"),
    Cmd("models", "the models and roles that can be served", "", ("chat",)),
    Cmd("paste", "a picture from the clipboard, with your next message"),
    Cmd("permissions", "the deny / ask / allow rules in force", "", ("code",), ("rules", "allowed-tools"), "rules"),
    Cmd("plan", "plan mode: read and plan only, then approve the plan", "", ("code",)),
    Cmd("research", "research mode: plan, look into each angle, check quotes, write", "[heavy|off]", ("chat",)),
    Cmd("reset", "forget the conversation, keep the screen", "", ("chat",)),
    Cmd("resume", "go on with an earlier session in this folder", "[id]", ("code",)),
    Cmd("retry", "answer the last message again", "", ("chat",)),
    Cmd("review", "review the changes not yet committed", "[what to look at]", ("code",)),
    Cmd("rewind", "put the files and the conversation back as they were before the last request", "", ("code",),
        ("undo", "checkpoint"), "undo"),
    Cmd("sandbox", "where the agent's commands run: confined (no network, writes in the project)", "[on|off]", ("code",)),
    Cmd("show", "the reasoning in full, or the compact indicator", "", ("chat",)),
    Cmd("skills", "the skills the agent can load when a task fits", "", ("code",)),
    Cmd("status", "version, model, mode, engine, folder"),
    Cmd("system", "show, or set, the system prompt", "[text]", ("chat",)),
    Cmd("think", "deep-think on or off (off: the fast lane)", "[on|off]", ("chat",)),
    Cmd("thinking", "read the last answer's thinking", "", ("chat",), ("thoughts",)),
    Cmd("verify", "the tests run after the agent's changes", "[command|off|auto]", ("code",)),
]

KEYS = {
    "code": ["@path  a file, folder or picture in the request", "!command  run a shell line here",
             "Shift+Tab  the next mode", "Esc  stop the task (Ctrl-C too: the session goes on)",
             "\\+Enter, Alt+Enter  a new line", "Ctrl-R  search what you typed before", "Ctrl-D  leave"],
    "chat": ["@path  a file, folder or picture in the message", "!command  run a shell line here",
             "Esc  stop the answer", "\\+Enter, Alt+Enter  a new line", "Ctrl-R  search what you typed before",
             "Ctrl-D  leave"],
}


# What each loop answered to before 4.23. A command of the person's own under any
# other name (a /review of theirs, a /diff) was theirs first, and stays theirs.
_BEFORE = {
    "code": {"?", "add", "auto", "chat", "clear", "compact", "context", "effort", "exit", "help", "hooks", "image",
             "init", "memory", "mode", "model", "paste", "plan", "quit", "rules", "sandbox", "stats", "undo", "verify"},
    "chat": {"?", "clear", "code", "commands", "context", "exit", "help", "model", "models", "paste", "quit",
             "research", "reset", "retry", "run", "save", "show", "stats", "status", "system", "think", "thinking",
             "thoughts"},
}


def gives_way(line: str, mode: str, custom: dict[str, dict] | None) -> bool:
    """Whether the line names a command of the person's own that a built-in of
    4.23 (or one of its other names) would otherwise take."""
    word = line.split(None, 1)[0][1:] if line.startswith("/") else ""
    return bool(word) and word in (custom or {}) and word not in _BEFORE.get(mode, ())


def table(mode: str) -> list[Cmd]:
    return [c for c in BUILTIN if mode in c.modes]


def names(mode: str | None = None) -> list[str]:
    """Every name that can be typed (aliases too), with its slash."""
    return sorted({f"/{n}" for c in BUILTIN if mode is None or mode in c.modes for n in (c.name, *c.aliases)})


def canonical(line: str, mode: str) -> str:
    """The line with its command's name as the loop knows it: /rewind → /undo.
    A line that names none of them is as it was."""
    if not line.startswith("/"):
        return line
    head, sep, rest = line.partition(" ")
    word = head[1:].lower()
    for c in BUILTIN:
        if mode in c.modes and word in (c.name, *c.aliases):
            return f"/{c.to or c.name}{sep}{rest}"
    return line


def menu(mode: str, custom: dict[str, dict] | None = None) -> dict[str, tuple[str, str]]:
    """/name → (what it does, what may follow): what the menu under the line shows."""
    out = {f"/{c.name}": (c.desc, c.arg) for c in table(mode)}
    for n, c in sorted((custom or {}).items()):
        if f"/{n}" not in out or n not in _BEFORE.get(mode, ()):  # (yours, where it was yours first)
            out[f"/{n}"] = (f"{c.get('description', '')} ({c.get('source', 'yours')})", c.get("hint", "") or "…")
    return out


def help_text(mode: str) -> str:
    rows = [(f"/{c.name}{' ' + c.arg if c.arg else ''}", c.desc + (
        f"  (also /{', /'.join(c.aliases)})" if c.aliases else "")) for c in table(mode)]
    pad = max(len(r[0]) for r in rows) + 2
    out = ["commands:"] + [f"  {a:<{pad}}{b}" for a, b in rows]
    out += ["keys:"] + [f"  {k}" for k in KEYS[mode]]
    if mode == "code":
        out += ["just type a request: the agent greps, reads, edits, runs commands and searches the web to do it.",
                'one task and out:  hearth -p "fix the failing test"   ·   the last session here:  hearth --resume']
    return "\n".join(out)

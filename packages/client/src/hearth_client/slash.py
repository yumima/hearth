"""Custom slash commands (4.21): a Markdown file is a command.

    ~/.hearth/commands/review.md          → /review       (yours, everywhere)
    <project>/.hearth/commands/fix.md     → /fix          (the project's; wins over yours)
    <project>/.hearth/commands/db/seed.md → /db:seed

The file's text is the request, with $ARGUMENTS (everything typed after the
name) and $1 … $9 (its words; "quoted words" count as one) put in. An optional
front matter gives a description and an argument hint:

    ---
    description: Review the staged changes
    argument-hint: [focus]
    ---
    Review `git diff --cached`. Focus on $ARGUMENTS.

The window reads only the folder in your home (it has no project folder).
This file is kept the same as the engine's hearth/slash.py (separate packages).
"""

from __future__ import annotations

import re
import shlex
from pathlib import Path

MAX_BYTES = 64_000
_NAME = re.compile(r"^[a-z0-9][a-z0-9_-]{0,47}$")


def _dirs(root: str | Path | None) -> list[tuple[str, Path]]:
    out = [("user", Path.home() / ".hearth" / "commands")]
    if root is not None:
        out.append(("project", Path(root) / ".hearth" / "commands"))
    return out  # (later wins: the project's over yours)


def parse(text: str) -> tuple[dict, str]:
    """(front matter, body)."""
    meta: dict = {}
    if text.startswith("---\n"):
        end = text.find("\n---", 4)
        if end != -1:
            for line in text[4:end].splitlines():
                k, sep, v = line.partition(":")
                if sep and k.strip():
                    meta[k.strip().lower()] = v.strip().strip('"\'')
            text = text[end + 4:].lstrip("\n")
    return meta, text


def load(root: str | Path | None = None) -> dict[str, dict]:
    """name → {"body", "description", "hint", "source", "path"}."""
    got: dict[str, dict] = {}
    for source, d in _dirs(root):
        if not d.is_dir():
            continue
        for f in sorted(d.rglob("*.md")):
            rel = f.relative_to(d).with_suffix("")
            parts = [p.lower() for p in rel.parts]
            if not all(_NAME.match(p) for p in parts) or len(parts) > 3:
                continue
            try:
                if f.stat().st_size > MAX_BYTES:
                    continue
                meta, body = parse(f.read_text(encoding="utf-8", errors="replace"))
            except OSError:
                continue
            name = ":".join(parts)
            got[name] = {"body": body, "description": meta.get("description") or body.strip().split("\n", 1)[0][:80],
                         "hint": meta.get("argument-hint", ""), "source": source, "path": str(f)}
    return got


def render(body: str, args: str) -> str:
    """The command's text with its arguments put in. With no $ARGUMENTS or $n in
    it, what was typed after the name goes after the text."""
    try:
        words = shlex.split(args)
    except ValueError:
        words = args.split()
    used = False

    def num(m: re.Match) -> str:
        nonlocal used
        used = True
        k = int(m.group(1)) - 1
        return words[k] if k < len(words) else ""
    out = re.sub(r"\$([1-9])(?!\d)", num, body)
    if "$ARGUMENTS" in out:
        out, used = out.replace("$ARGUMENTS", args.strip()), True
    if not used and args.strip():
        out = out.rstrip() + "\n\n" + args.strip()
    return out


def expand(line: str, commands: dict[str, dict]) -> str | None:
    """A typed line that names a custom command, as the request it stands for;
    None if it names none."""
    m = re.match(r"^/([a-z0-9][a-z0-9_:-]*)(?:\s+(.*))?$", line.strip(), re.S)
    if not m or m.group(1) not in commands:
        return None
    return render(commands[m.group(1)]["body"], m.group(2) or "")


def help_lines(commands: dict[str, dict]) -> list[str]:
    return [f"  /{n:<16}{(c['hint'] + ' ') if c['hint'] else ''}{c['description']}  ({c['source']})"
            for n, c in sorted(commands.items())]

"""Skills (5.8): know-how the agent loads when a task calls for it.

    ~/.hearth/skills/<name>/SKILL.md          yours, everywhere
    <project>/.hearth/skills/<name>/SKILL.md  the project's: in a folder you trust; a name you have stays yours

A skill's front matter gives its description; only the names and descriptions
sit in the system prompt (a 64K window has no room for every body). The model
loads one with the `skill` tool when a task fits it; the body comes back with
the skill's folder, so it can read the files the skill points at.

    ---
    name: release
    description: Cut a release: version bump, changelog, tag. Use when asked to release.
    ---
    1. …
"""

from __future__ import annotations

import re
from pathlib import Path

from .slash import parse

MAX_BYTES = 64_000
LIST_MAX = 40
_NAME = re.compile(r"^[a-z0-9][a-z0-9_-]{0,47}\Z")


def _dirs(root: str | Path | None) -> list[tuple[str, Path]]:
    out = [("user", Path.home() / ".hearth" / "skills")]
    if root is not None:
        out.append(("project", Path(root) / ".hearth" / "skills"))
    return out


def load(root: str | Path | None = None, project: bool = True) -> dict[str, dict]:
    """name → {"description", "source", "dir", "path"} (bodies are read when used). A project's
    only where the person trusts it (`project`); a name both have stays yours."""
    import stat
    got: dict[str, dict] = {}
    for source, d in _dirs(root if project else None):
        if not d.is_dir():
            continue
        top = d.resolve()
        if source == "project" and Path(root).resolve() not in top.parents:  # (.hearth or its skills: a link away)
            continue
        for f in sorted(d.glob("*/SKILL.md")):
            name = f.parent.name.lower()
            if not _NAME.match(name) or (source == "project" and name in got):
                continue
            try:  # (no links out of the folder, nothing but a plain file)
                if f.parent.resolve().parent != top or not stat.S_ISREG(f.lstat().st_mode) or f.stat().st_size > MAX_BYTES:
                    continue
                meta, body = parse(f.read_text(encoding="utf-8", errors="replace"))
            except OSError:
                continue
            desc = " ".join((meta.get("description") or body.strip().split("\n", 1)[0]).split())[:300]
            got[name] = {"description": desc, "source": source, "dir": str(f.parent), "path": str(f)}
    return got


def listing(skills: dict[str, dict]) -> str:
    """The lines for the system prompt."""
    if not skills:
        return ""
    lines = [f"- {n}: {s['description']}" for n, s in sorted(skills.items())[:LIST_MAX]]
    return ("\n\n# Skills\nKnow-how for particular tasks. When a task fits one, load it with the `skill` tool "
            "first and follow it:\n" + "\n".join(lines))


def body(skills: dict[str, dict], name: str) -> str:
    s = skills.get((name or "").strip().lower().lstrip("/"))
    if s is None:
        return "ERROR: no skill of that name. There are: " + (", ".join(sorted(skills)) or "none")
    try:
        _, text = parse(Path(s["path"]).read_text(encoding="utf-8", errors="replace"))
    except OSError as e:
        return f"ERROR: can't read the skill: {e}"
    return f"# Skill: {name} (its folder: {s['dir']})\n\n{text.strip()}"


SPEC = {"type": "function", "function": {
    "name": "skill",
    "description": "Load a skill (listed in the system prompt under Skills) by name: its instructions, "
                   "to follow for the task at hand.",
    "parameters": {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]}}}

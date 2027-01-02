#!/usr/bin/env python3
"""The text of a GitHub release, from docs/release-notes-<version>.md.

    python3 tools/release_notes.py VERSION

Under its title, the file starts with "New: " and one short sentence: the website
shows that line under the version. Without it there is no release. The title is
left out (the release has its own), and links to files beside it are made whole.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LONGEST = 160


def notes(version: str, root: Path = ROOT) -> str:
    name = f"docs/release-notes-{version}.md"
    path = root / name
    if not path.is_file():
        raise SystemExit(f"::error::no {name}: write what is new in {version}")
    text = re.sub(r"\A# .*\n", "", path.read_text(encoding="utf-8").strip()).strip()
    line = text.split("\n", 1)[0].strip()
    if not re.fullmatch(r"New: \S.*", line) or len(line) > LONGEST:
        raise SystemExit(f'::error::under its title, {name} must start with "New: " and one sentence, {LONGEST} characters at most')
    return re.sub(r"\]\((?!https?:|#|/)", "](https://github.com/hanlexon/hearth/blob/main/docs/", text) + "\n"


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stdout.write(notes(sys.argv[1]))

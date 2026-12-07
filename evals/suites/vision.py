"""Vision: reading receipts, tables, forms and signs, and charts, from frozen images (M0.9)."""

from __future__ import annotations

import base64
import json
import time

from ..record import REPO, TaskResult
from ._engine import chat, message

VERSION = "1"
KIND = "pass"
ROLE = "vision"
DATA = REPO / "evals" / "data" / "vision"


def run(only=None) -> list[TaskResult]:
    out = []
    for q in json.loads((DATA / "questions.json").read_text()):
        if only and only not in q["id"]:
            continue
        url = "data:image/png;base64," + base64.b64encode((DATA / q["image"]).read_bytes()).decode()
        t0 = time.monotonic()
        resp, _ = chat([{"role": "user", "content": [{"type": "text", "text": q["q"] + " Answer briefly."},
                                                      {"type": "image_url", "image_url": {"url": url}}]}],
                       ROLE, max_tokens=3000, think="low")
        text = (message(resp).get("content") or "")
        missing = [a for a in q["answers"] if a.lower() not in text.lower()]
        out.append(TaskResult(q["id"], not missing, seconds=round(time.monotonic() - t0, 1),
                              detail="" if not missing else f"answered {text.strip()[:100]!r}"))
    return out

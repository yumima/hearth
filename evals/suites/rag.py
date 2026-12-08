"""Retrieval: the chunk that answers each question is in the top 5, over a frozen corpus, through the window's own RAG index (M0.2)."""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
import time

from ..record import REPO, TaskResult

VERSION = "1"
KIND = "pass"
ROLE = "embedding"
DATA = REPO / "evals" / "data" / "rag"
CLIENT_PY = REPO / ".venv-client" / "bin" / "python"

_SCRIPT = r"""
import json, os, sys
from hearth_client.mcp_servers import rag
qs = json.load(open(sys.argv[1]))
idx = rag._do_index(sys.argv[2])
if os.environ.get("HEARTH_EVAL_RAG_NOTES") == "1":  # 3.11: contextual notes, then searched
    idx["notes"] = got = rag._do_notes()
    if got.get("error") or got.get("failed") or got.get("left"):  # (a run without its notes measures nothing)
        sys.exit("notes: " + json.dumps(got))
print(json.dumps({"index": idx,
                  "hits": {q["id"]: [[h["source"], h["text"]] for h in rag._do_search(q["q"], 5)] for q in qs}}))
"""


def run(only=None) -> list[TaskResult]:
    qs = [q for q in json.loads((DATA / "questions.json").read_text()) if not only or only in q["id"]]
    with tempfile.TemporaryDirectory() as tmp:
        corpus = DATA / "corpus"
        t0 = time.monotonic()
        r = subprocess.run([str(CLIENT_PY), "-c", _SCRIPT, str(DATA / "questions.json"), str(corpus)],
                           capture_output=True, text=True, timeout=1800,
                           env={"PATH": "/usr/bin:/bin", "HOME": tmp, "XDG_DATA_HOME": tmp,
                                "HEARTH_RAG_ROOTS": str(corpus),
                                # 3.11: another embedder (its prefixes by its family), contextual notes
                                **{k: v for k in ("HEARTH_CLIENT_EMBED_MODEL", "HEARTH_CLIENT_EMBED_URL",
                                                       "HEARTH_CLIENT_CHAT_URL", "HEARTH_CLIENT_NOTE_MODEL",
                                                       "HEARTH_EVAL_RAG_NOTES")
                                   if (v := os.environ.get(k))}})
        if r.returncode != 0:
            return [TaskResult("index", False, detail=r.stderr[-300:])]
        got = json.loads(r.stdout.strip().splitlines()[-1])
        per = (time.monotonic() - t0) / max(1, len(qs))
    out = []
    for q in qs:
        hits = got["hits"].get(q["id"], [])
        rank = next((i + 1 for i, (src, text) in enumerate(hits)
                     if src.endswith("/" + q["file"]) and q["phrase"].lower() in text.lower()), None)
        where = f"rank {rank}" if rank else "top 5: " + ", ".join(s.rsplit('/', 1)[-1] for s, _ in hits)
        # in the top 5 (what the model gets to read), and first (what a reranker is for)
        out.append(TaskResult(f"top5:{q['id']}", rank is not None, seconds=round(per, 2), detail=where))
        out.append(TaskResult(f"top1:{q['id']}", rank == 1, seconds=0.0, detail=where))
    return out

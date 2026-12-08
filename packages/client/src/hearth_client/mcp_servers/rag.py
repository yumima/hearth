"""RAG over the user's own files — a local MCP server.

Embeds documents with the backend's OpenAI-compatible ``/v1/embeddings`` (hearth's
``embedding`` role → nomic-embed-text by default), stores normalized vectors in a
small SQLite file, and exposes agentic retrieval tools so the chat model can ground
answers in the user's notes/docs:

  index(path)        — chunk + embed a file or directory into the store
  search(query, k)   — return the top-k most relevant chunks
  stats()            — how much is indexed
  forget(source)     — drop a file (or everything under a dir) from the store

Run standalone over stdio:  python -m hearth_client.mcp_servers.rag
Everything is local: the only network call is to the loopback embeddings endpoint.
"""

from __future__ import annotations

import math
import os
import re
import sqlite3
import sys
import time
from array import array
from pathlib import Path

import anyio
import httpx

from hearth_client.config import own_token_header
from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations

# ── config (env-overridable; loopback defaults match hearth) ──────────────────
EMBED_URL = os.environ.get("HEARTH_CLIENT_EMBED_URL", "http://127.0.0.1:11435/v1/embeddings")
EMBED_MODEL = os.environ.get("HEARTH_CLIENT_EMBED_MODEL", "embedding")
# The engine's CPU reranker (3.5); "" or "none" for none. Without one installed
# it answers 503 and the fused order stands.
RERANK_URL = os.environ.get("HEARTH_CLIENT_RERANK_URL",
                            EMBED_URL[: -len("/embeddings")] + "/rerank" if EMBED_URL.endswith("/embeddings") else "none")
RERANK_POOL = 30
RERANK_SECONDS = 15.0
MAX_FILE_BYTES = 20 * 1024 * 1024
CHUNK_CHARS = 1000
CHUNK_OVERLAP = 150
EMBED_BATCH = 64
# nomic-embed-text (hearth's `embedding` role) was trained with a task prefix on
# every text, and retrieves worse without one: "search_document: " on what is
# stored, "search_query: " on what is asked. Another model gets none
# (HEARTH_CLIENT_EMBED_PREFIXES=none, or =nomic for a nomic model by another name).
_NOMIC = {"document": "search_document: ", "query": "search_query: "}
# 3.11's candidates, each with the prefixes its makers give for retrieval:
# Qwen3-Embedding instructs the query only; EmbeddingGemma marks both; Granite none.
_FAMILIES = {
    "qwen3-embedding": {"document": "", "query": "Instruct: Given a question, retrieve passages that answer it\nQuery: "},
    "embeddinggemma": {"document": "title: none | text: ", "query": "task: search result | query: "},
    "granite-embedding": {},
}


def _prefixes() -> dict[str, str]:
    how = os.environ.get("HEARTH_CLIENT_EMBED_PREFIXES", "").strip().lower()
    if how not in ("", "none", "nomic"):
        print(f"rag: HEARTH_CLIENT_EMBED_PREFIXES={how!r} is not none or nomic; using none", file=sys.stderr)
        return {}
    if how == "none":
        return {}
    if how == "nomic" or EMBED_MODEL == "embedding" or EMBED_MODEL.startswith("nomic-embed-text"):
        return _NOMIC
    base = EMBED_MODEL.lower().rsplit("/", 1)[-1]
    return next((p for fam, p in _FAMILIES.items() if base.startswith(fam)), {})


def _scheme() -> str:
    """What a stored vector was made with (kept per chunk): one made another way
    can't be compared with a query made this way, and is made again. A model
    swapped behind the same name shows as a change of length (see _do_search)."""
    return f"{EMBED_MODEL}|{_prefixes().get('document', '')}"


_TEXT_EXTS = {
    ".txt", ".md", ".markdown", ".csv", ".tsv", ".json", ".yaml", ".yml", ".log",
    ".py", ".js", ".ts", ".tsx", ".html", ".css", ".scss", ".sh", ".c", ".cpp",
    ".h", ".hpp", ".rs", ".go", ".java", ".rb", ".php", ".toml", ".ini", ".cfg",
    ".xml", ".sql", ".r", ".lua", ".pl", ".kt", ".swift", ".rst", ".tex",
}
_INDEXABLE = _TEXT_EXTS | {".pdf", ".docx"}



_STORE = re.compile(r"[a-z0-9][a-z0-9-]{0,39}")


def _db_path(store: str | None = None) -> Path:
    """The index: the user's files (rag.db), or a project's own (3.7: rag-<id>.db)."""
    base = os.environ.get("XDG_DATA_HOME") or str(Path.home() / ".local" / "share")
    d = Path(base) / "hearth-client"
    d.mkdir(parents=True, exist_ok=True)
    if store is None:
        return d / "rag.db"
    if not _STORE.fullmatch(store):
        raise ValueError(f"not a store name: {store!r}")
    return d / f"rag-{store}.db"


def _db(store: str | None = None) -> sqlite3.Connection:
    con = sqlite3.connect(_db_path(store), timeout=10.0)
    con.execute("PRAGMA busy_timeout=5000")  # wait, don't error, on concurrent writes
    con.execute("PRAGMA journal_mode=WAL")    # concurrent readers + one writer
    con.execute(
        "CREATE TABLE IF NOT EXISTS chunks("
        "id INTEGER PRIMARY KEY, source TEXT, chunk_idx INTEGER, text TEXT, "
        "dim INTEGER, vec BLOB, mtime REAL)"
    )
    con.execute("CREATE INDEX IF NOT EXISTS idx_chunks_source ON chunks(source)")
    if "scheme" not in {r[1] for r in con.execute("PRAGMA table_info(chunks)")}:
        con.execute("ALTER TABLE chunks ADD COLUMN scheme TEXT")
        if not _prefixes():  # made before schemes were kept, the way they are made now
            con.execute("UPDATE chunks SET scheme=?", (_scheme(),))
        con.commit()
    if "note" not in {r[1] for r in con.execute("PRAGMA table_info(chunks)")}:  # 3.11: contextual notes
        con.execute("ALTER TABLE chunks ADD COLUMN note TEXT")
        con.commit()
    # words, for the keyword half of hybrid search (3.5): rowid = chunks.id, kept
    # in step by the database itself (whatever writes chunks, an older hearth too)
    if con.execute("PRAGMA user_version").fetchone()[0] < 1:
        _build_words(con)
    return con


# What is embedded and indexed for a chunk: its contextual note (3.11) before it, if it has one.
# ('' marks a chunk no note could be written for: tried, not tried again)
_AS_INDEXED = "COALESCE(NULLIF(note, '') || char(10) || char(10), '') || text"

_fts_ok = True  # SQLite built without FTS5: the keyword half is left out, the rest works


def _build_words(con: sqlite3.Connection) -> None:
    """The keyword table and its triggers, made once (in one transaction: the
    window and the rag server may open the index at the same moment)."""
    global _fts_ok
    try:
        con.execute("BEGIN IMMEDIATE")
        if con.execute("PRAGMA user_version").fetchone()[0] >= 1:  # the other one made it meanwhile
            con.execute("COMMIT")
            return
        for stmt in ("""DROP TRIGGER IF EXISTS chunks_ai""", """DROP TRIGGER IF EXISTS chunks_ad""",
                     """DROP TRIGGER IF EXISTS chunks_au""", """DROP TABLE IF EXISTS chunks_fts""",
                     """CREATE VIRTUAL TABLE chunks_fts USING fts5(text, tokenize='unicode61 remove_diacritics 2')""",
                     """CREATE TRIGGER chunks_ai AFTER INSERT ON chunks BEGIN
                        INSERT INTO chunks_fts(rowid, text) VALUES (new.id, new.text); END""",
                     """CREATE TRIGGER chunks_ad AFTER DELETE ON chunks BEGIN
                        DELETE FROM chunks_fts WHERE rowid = old.id; END""",
                     """CREATE TRIGGER chunks_au AFTER UPDATE OF text ON chunks BEGIN
                        DELETE FROM chunks_fts WHERE rowid = old.id;
                        INSERT INTO chunks_fts(rowid, text) VALUES (new.id, new.text); END""",
                     """INSERT INTO chunks_fts(rowid, text) SELECT id, """ + _AS_INDEXED + """ FROM chunks""",
                     """PRAGMA user_version = 1"""):
            con.execute(stmt)
        con.execute("COMMIT")
    except sqlite3.OperationalError as e:
        if con.in_transaction:
            con.execute("ROLLBACK")
        if "fts5" in str(e).lower():
            _fts_ok = False
            print("rag: this SQLite has no FTS5: searching by meaning only", file=sys.stderr)
        else:
            raise


# How many stale chunks one search makes again: the rest wait for later searches
# or the next index, so a question isn't held up for minutes after an upgrade.
REEMBED_PER_SEARCH = 256


def _reembed(con: sqlite3.Connection, limit: int | None = None, dim: int | None = None,
             roots: list[Path] | None = None) -> int:
    """Make again the vectors made another way (another scheme, or a length
    other than `dim`), from the stored text: no file is read. Rows the index may
    no longer show are deleted, not sent to the embedder again. One batch at a
    time, each committed, so a failure costs that batch only (it is tried again
    later) and the database isn't held. Returns how many were made again."""
    roots = roots if roots is not None else _roots()
    gone = [(cid,) for cid, src in con.execute("SELECT id, source FROM chunks") if not _allowed(Path(src), roots)]
    if gone:
        con.executemany("DELETE FROM chunks WHERE id=?", gone)
        con.commit()
    q = f"SELECT id, {_AS_INDEXED}, note FROM chunks WHERE scheme IS NOT ?" + (" OR dim != ?" if dim else "")
    rows = con.execute(q + (f" LIMIT {int(limit)}" if limit else ""),
                       (_scheme(), dim) if dim else (_scheme(),)).fetchall()
    done = 0
    for i in range(0, len(rows), EMBED_BATCH):
        part = rows[i:i + EMBED_BATCH]
        try:
            vecs = _embed([t for _, t, _n in part], "document")
        except (httpx.HTTPError, ValueError, KeyError) as e:
            print(f"rag: re-embedding skipped a batch ({e}); it is tried again later", file=sys.stderr)
            continue
        if len(vecs) != len(part):
            continue
        # (not over a note written meanwhile: its vector, made with the note, stands)
        con.executemany("UPDATE chunks SET vec=?, dim=?, scheme=? WHERE id=? AND note IS ?",
                        [(_pack(_normalize(v)), len(v), _scheme(), cid, note)
                         for (cid, _, note), v in zip(part, vecs)])
        con.commit()
        done += len(part)
    return done


# ── embeddings + vector math (pure-Python; numpy not required) ────────────────
def _embed(texts: list[str], kind: str = "document", timeout: float = 120.0) -> list[list[float]]:
    """Vectors for texts that are stored ("document") or asked ("query")."""
    pre = _prefixes().get(kind, "")
    texts = [pre + t for t in texts]
    out: list[list[float]] = []
    with httpx.Client(timeout=timeout, headers=own_token_header(EMBED_URL)) as client:
        for i in range(0, len(texts), EMBED_BATCH):
            grp = texts[i : i + EMBED_BATCH]
            r = client.post(EMBED_URL, json={"model": EMBED_MODEL, "input": grp})
            r.raise_for_status()
            data = r.json().get("data", [])
            # Reorder by 'index' only when every item carries one; otherwise trust
            # arrival order (Ollama's OpenAI-compat omits 'index') — a partial sort
            # would scramble the chunk↔vector alignment.
            if data and all("index" in d for d in data):
                data.sort(key=lambda d: d["index"])
            out.extend(d["embedding"] for d in data)
    return out


def _normalize(v: list[float]) -> list[float]:
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]


def _pack(v: list[float]) -> bytes:
    return array("f", v).tobytes()


def _unpack(b: bytes) -> array:
    a = array("f")
    a.frombytes(b)
    return a


def _chunk(text: str) -> list[str]:
    text = text.strip()
    if not text:
        return []
    chunks, i, n = [], 0, len(text)
    while i < n:
        end = min(i + CHUNK_CHARS, n)
        if end < n:  # prefer breaking at a newline/space near the window edge
            brk = text.rfind("\n", i + CHUNK_CHARS - 200, end)
            if brk <= i:
                brk = text.rfind(" ", i + CHUNK_CHARS - 100, end)
            if brk > i:
                end = brk
        piece = text[i:end].strip()
        if piece:
            chunks.append(piece)
        if end >= n:
            break
        i = max(end - CHUNK_OVERLAP, i + 1)
    return chunks


def _read_text(p: Path) -> str | None:
    ext = p.suffix.lower()
    try:
        if ext == ".pdf":
            from pypdf import PdfReader
            return "\n\n".join((pg.extract_text() or "") for pg in PdfReader(str(p)).pages)
        if ext == ".docx":
            import docx
            return "\n".join(par.text for par in docx.Document(str(p)).paragraphs)
        if ext in _TEXT_EXTS or ext == "":
            return p.read_text("utf-8", errors="replace")
    except Exception:
        return None
    return None


# ── core operations (importable for tests; tools below just format these) ─────
def _roots(raw: str | None = None) -> list[Path]:
    """The folders the model may have indexed: HEARTH_RAG_ROOTS (separated by
    the system's path separator), else ~/Documents. The model chooses what to
    index, and what it reads may tell it to index ~/.ssh: it can't."""
    raw = raw if raw is not None else os.environ.get("HEARTH_RAG_ROOTS")
    roots = [Path(r).expanduser() for r in raw.split(os.pathsep) if r.strip()] if raw else [Path.home() / "Documents"]
    return [r.resolve() for r in roots]


def _allowed(p: Path, roots: list[Path]) -> bool:
    """Inside one of the roots (links followed), and not in a hidden folder or a
    hidden file there (.ssh, .gnupg, .env, a project's .git)."""
    rp = p.resolve()
    for r in roots:
        if rp == r or r in rp.parents:
            return not any(part.startswith(".") for part in rp.relative_to(r).parts)
    return False


def _do_index(path: str, store: str | None = None, roots: list[Path] | None = None) -> dict:
    roots = roots if roots is not None else _roots()
    root = Path(path).expanduser()
    if not root.is_absolute() and roots:
        root = roots[0] / root
    if not _allowed(root, roots):
        return {"error": f"refused: {path} is not in a folder the index may read ("
                         + ", ".join(str(r) for r in roots) + "; hidden files and folders never)"}
    if root.is_file():
        files = [root]
    elif root.is_dir():
        files = [p for p in root.rglob("*")
                 if p.is_file() and p.suffix.lower() in _INDEXABLE and _allowed(p, roots)]
    else:
        return {"error": f"no such path: {path}"}

    con = _db(store)
    indexed = skipped = total_chunks = 0
    try:
        for p in files:
            p = p.resolve()  # read what was checked, not where a link points by then
            if not _allowed(p, roots):
                continue
            try:
                st = p.stat()
            except OSError:
                continue
            if st.st_size > MAX_FILE_BYTES:
                skipped += 1
                continue
            src = str(p.resolve())
            row = con.execute("SELECT mtime FROM chunks WHERE source=? LIMIT 1", (src,)).fetchone()
            if row and abs((row[0] or 0) - st.st_mtime) < 1e-6:
                skipped += 1
                continue  # unchanged since last index
            text = _read_text(p)
            if not text:
                skipped += 1
                continue
            chunks = _chunk(text)
            if not chunks:
                skipped += 1
                continue
            vecs = _embed(chunks, "document")
            if len(vecs) != len(chunks):  # never store misaligned text↔vector pairs
                skipped += 1
                continue
            _drop(con, "source=?", (src,))
            con.executemany(
                "INSERT INTO chunks(source,chunk_idx,text,dim,vec,mtime,scheme) VALUES(?,?,?,?,?,?,?)",
                [(src, idx, c, len(v), _pack(_normalize(v)), st.st_mtime, _scheme())
                 for idx, (c, v) in enumerate(zip(chunks, vecs))],
            )
            con.commit()  # each file on its own: the index isn't held while the next is embedded
            indexed += 1
            total_chunks += len(chunks)
        con.commit()
        remade = _reembed(con, roots=roots)  # after the files: what they didn't replace, made the new way
    finally:
        con.close()
    out = {"files": indexed, "chunks": total_chunks, "skipped": skipped, "candidates": len(files)}
    return {**out, "remade": remade} if remade else out


def _drop(con: sqlite3.Connection, where: str, args: tuple) -> int:
    """Delete chunks (their words go with them: a trigger)."""
    return con.execute(f"DELETE FROM chunks WHERE {where}", args).rowcount


# How many each half of hybrid search brings to the fusion, and its constant.
POOL = 50
RRF_K = 60
_STOP = set("""a an and are as at be by did do does for from had has have how i if in is it its me my of on or
should so than that the their them then there these they this to was were what when where which who why will
with would you your""".split())


def _fts_query(query: str) -> str:
    """The question's words for FTS5, any of them (BM25 ranks those with more,
    and rarer, first); each quoted, so nothing in it is read as syntax."""
    words = [w for w in re.findall(r"\w+", query.lower()) if w not in _STOP]
    return " OR ".join(f'"{w}"' for w in dict.fromkeys(words))


def _covers(text: str, terms: list[str]) -> float:
    """The share of the question's words in a chunk (a word's longer forms count: take, takes)."""
    if not terms:
        return 0.0
    have = set(re.findall(r"\w+", text.lower()))
    return sum(any(h == t or (len(t) >= 3 and h.startswith(t)) for h in have) for t in terms) / len(terms)


def _do_search(query: str, k: int = 5, roots: list[Path] | None = None, store: str | None = None,
               look_only: bool = False) -> list[dict]:
    """Hybrid (3.5): the chunks nearest in meaning and those with the question's
    words (BM25), fused by reciprocal rank: a chunk high in both comes first, and
    an exact name or number the embedding blurs (K7, a model number) still counts."""
    if look_only:  # read only: nothing made, migrated or waited on (the server's own search does that)
        try:
            con = sqlite3.connect(f"file:{_db_path(store)}?mode=ro", uri=True, timeout=1.0)
            if con.execute("PRAGMA user_version").fetchone()[0] < 1:
                con.close()
                return []
        except sqlite3.Error:
            return []
        con.close()
    q = _normalize(_embed([query], "query", **({"timeout": 3.0} if look_only else {}))[0])
    con = (sqlite3.connect(f"file:{_db_path(store)}?mode=ro", uri=True, timeout=1.0) if look_only
           else _db(store))
    try:
        roots = roots if roots is not None else _roots()
        if not look_only:  # (a look only reads: what is stale or outside waits for the server's own search)
            _reembed(con, REEMBED_PER_SEARCH, len(q), roots)
        # only vectors made the way the query was: another way can't be compared
        rows = con.execute("SELECT id, source, chunk_idx, text, vec FROM chunks WHERE scheme IS ? AND dim = ?",
                           (_scheme(), len(q))).fetchall()
        fq = _fts_query(query) if _fts_ok else ""
        words = [i for (i,) in con.execute(
            "SELECT rowid FROM chunks_fts WHERE chunks_fts MATCH ? ORDER BY bm25(chunks_fts) LIMIT ?",
            (fq, POOL))] if fq else []
        by_id = {r[0]: r for r in rows}
        missing = [i for i in words if i not in by_id]
        if missing:  # a word hit whose vector is stale: still a hit
            marks = ",".join("?" * len(missing))
            for r in con.execute(f"SELECT id, source, chunk_idx, text, NULL FROM chunks WHERE id IN ({marks})", missing):
                by_id[r[0]] = r
    finally:
        con.close()
    near = []
    for cid, src, idx, text, blob in rows:
        try:
            v = _unpack(blob)
        except (ValueError, TypeError):
            continue  # corrupt/partial blob — skip this row, don't kill the search
        if len(v) == len(q):
            near.append((sum(a * b for a, b in zip(q, v)), cid))  # cosine (both normalized)
    near.sort(reverse=True)
    fused: dict[int, float] = {}
    cosine = dict((cid, s) for s, cid in near)
    for ranked in ([cid for _, cid in near[:POOL]], words):
        for rank, cid in enumerate(ranked):
            fused[cid] = fused.get(cid, 0.0) + 1.0 / (RRF_K + rank + 1)
    near_top = {cid for _, cid in near[:AGREE_TOP]}
    terms = [w for w in dict.fromkeys(re.findall(r"\w+", query.lower())) if w not in _STOP]
    pool = []
    for cid in sorted(fused, key=lambda c: (-fused[c], -cosine.get(c, 0.0))):
        if cid not in by_id:
            continue
        _, src, idx, text, _ = by_id[cid]
        if not _allowed(Path(src), roots):
            continue  # indexed before the index had bounds, or the bounds were narrowed: not shown
        # score: what the order is by (fused ranks, ×100 to read); cosine: nearness in meaning
        pool.append({"score": round(fused[cid] * 100, 2), "cosine": round(cosine.get(cid, 0.0), 4), "source": src,
                     "chunk": idx, "text": text, "both": cid in near_top and _covers(text, terms) >= AGREE_COVER})
        if len(pool) >= min(max(k, RERANK_POOL), 200):
            break
    ranked = _rerank(query, pool, 4.0, backoff=60) if look_only else _rerank(query, pool)
    return (ranked if ranked is not None else pool)[: max(1, k)]


_rerank_off_until = 0.0
AGREE_TOP = 10      # "both searches agree": among the nearest this many in meaning,
AGREE_COVER = 0.5   # and holding this share of the question's words
AUTO_K = 3          # what auto-retrieval adds at most
AUTO_RELEVANCE = 0.5


def auto(query: str, roots_raw: str | list[Path] | None = None, store: str | None = None) -> list[dict]:
    """What the user's files say about a question, for a chat that didn't ask
    (3.6): only chunks that clearly bear on it, so most questions get nothing.
    Clearly: the reranker scores it relevant, or (without one) it is near in
    meaning and has the question's words, both. [] when nothing is indexed."""
    query = query.strip()
    if len(query) < 8 or len(_fts_query(query).split(" OR ")) < 2:
        return []  # "thanks", "ok go on": nothing to look up
    roots = (_roots(roots_raw) if isinstance(roots_raw, str) else [Path(r).resolve() for r in roots_raw]
             if roots_raw is not None else None)
    hits = _do_search(query, AUTO_K * 3, roots, store, look_only=True)
    keep = ([h for h in hits if (h.get("relevance") or 0) >= AUTO_RELEVANCE] if any("relevance" in h for h in hits)
            else [h for h in hits if h.get("both")])
    return keep[:AUTO_K]


def _rerank(query: str, hits: list[dict], timeout: float = RERANK_SECONDS, backoff: int = 600) -> list[dict] | None:
    """The hits, best first by the engine's cross-encoder; None when there is
    none (not installed, not reachable): then the fused order stands. A miss is
    remembered for a minute, so a search doesn't wait on it every time."""
    global _rerank_off_until
    if len(hits) < 2 or RERANK_URL.lower() in ("", "none") or time.monotonic() < _rerank_off_until:
        return None
    try:
        r = httpx.post(RERANK_URL, headers=own_token_header(RERANK_URL), json={"query": query, "documents": [h["text"] for h in hits]},
                       timeout=timeout)
        r.raise_for_status()
        results = r.json()["results"]
        order = [x["index"] for x in results if isinstance(x.get("index"), int) and 0 <= x["index"] < len(hits)]
        if sorted(order) != list(range(len(hits))):
            raise ValueError("not every hit came back once")
        if not all(isinstance(x.get("relevance_score"), (int, float)) for x in results):
            raise ValueError("a result without a relevance score")
    except (httpx.HTTPError, ValueError, KeyError, TypeError) as e:
        # none installed: asked again in a minute; too slow on this machine: in ten
        _rerank_off_until = time.monotonic() + (backoff if isinstance(e, httpx.TimeoutException) else 60)
        print(f"rag: no reranking ({str(e)[:120]})", file=sys.stderr)
        return None
    rel = {x["index"]: x.get("relevance_score") for x in results}
    return [{**hits[i], "relevance": rel[i], "score": round(float(rel[i] or 0), 4)} for i in order]


def _do_stats(store: str | None = None) -> dict:
    if store is not None and not _db_path(store).exists():
        return {"sources": 0, "chunks": 0}
    con = _db(store)
    try:
        chunks = con.execute("SELECT count(*) FROM chunks").fetchone()[0]
        sources = con.execute("SELECT count(DISTINCT source) FROM chunks").fetchone()[0]
    finally:
        con.close()
    return {"sources": sources, "chunks": chunks}


def _do_forget(source: str, store: str | None = None) -> dict:
    target = str(Path(source).expanduser().resolve())
    con = _db(store)
    try:
        n = _drop(con, "source=? OR source LIKE ?", (target, target.rstrip("/") + "/%"))
        con.commit()
        return {"removed_chunks": n}
    finally:
        con.close()


# ── contextual notes (3.11) ──────────────────────────────────────────────────
# A sentence the chat model writes for each chunk, saying where it sits in its
# document ("This is from the K7 valve's spec, on its spring"). Embedded and
# indexed with the chunk (its text is unchanged: quotes stay exact). The recipe
# measured in Anthropic's contextual retrieval; about a second a chunk here, so
# an idle-time job, asked for, never on its own.
CHAT_URL = os.environ.get("HEARTH_CLIENT_CHAT_URL",
                          EMBED_URL[: -len("/embeddings")] + "/chat/completions" if EMBED_URL.endswith("/embeddings")
                          else "")
NOTE_MODEL = os.environ.get("HEARTH_CLIENT_NOTE_MODEL", "fast_chat")
NOTE_HEAD_CHARS = 3000   # the document's opening (title, what it is)
NOTE_NEAR_CHUNKS = 3     # and the chunks either side of this one
_NOTE_PROMPT = ("<document>\n{doc}\n</document>\nHere is the chunk we want to situate within the whole document:\n"
                "<chunk>\n{chunk}\n</chunk>\nGive a short, succinct context (one sentence) to situate this chunk "
                "within the overall document, to improve search retrieval of the chunk. Answer with the context only.")


def _note_for(doc: str, chunk: str) -> str:
    r = httpx.post(CHAT_URL, timeout=120.0, headers=own_token_header(CHAT_URL), json={
        "model": NOTE_MODEL, "think": False, "max_tokens": 120, "temperature": 0,
        "messages": [{"role": "user", "content": _NOTE_PROMPT.format(doc=doc, chunk=chunk)}]})
    r.raise_for_status()
    got = r.json()
    msg = ((got.get("choices") or [{}])[0].get("message") or {}) if isinstance(got, dict) else {}
    text = msg.get("content") if isinstance(msg, dict) and isinstance(msg.get("content"), str) else ""
    text = re.sub(r"<think>.*?(?:</think>|\Z)", "", text, flags=re.S)  # (closed, or cut off unclosed)
    return re.sub(r"\s+", " ", text).strip()[:400]


def _notes_local() -> str | None:
    """Why notes can't be written here, or None: they send the user's files to
    the model, so only to hearth on this machine, with the note model not bound
    to a remote provider."""
    host = httpx.URL(CHAT_URL).host if CHAT_URL else ""
    if host not in ("127.0.0.1", "localhost", "::1"):
        return f"notes are written only by a model on this machine (chat endpoint: {host or 'none'})"
    try:
        r = httpx.get(CHAT_URL.rsplit("/v1/", 1)[0] + "/admin/roles", timeout=5.0, headers=own_token_header(CHAT_URL))
        roles = r.json().get("roles") if r.status_code == 200 else None
    except (httpx.HTTPError, ValueError, AttributeError):
        roles = None
    if not isinstance(roles, dict):  # (no answer is no: closed, not open)
        return "couldn't ask the engine which models are local"
    if (roles.get(NOTE_MODEL) or {}).get("remote"):
        return f"{NOTE_MODEL} is bound to a remote provider: notes would send your files there"
    return None


def _context_for(chunks: list[str], i: int) -> str:
    """What the model sees of the document: its opening, then the chunks near
    this one (the whole of a long document wouldn't fit; its first pages alone
    say little about a chunk on page 40)."""
    head = "\n".join(chunks)[:NOTE_HEAD_CHARS]
    lo, hi = max(0, i - NOTE_NEAR_CHUNKS), min(len(chunks), i + NOTE_NEAR_CHUNKS + 1)
    near = "\n".join(chunks[lo:hi])
    return head if len(head) < NOTE_HEAD_CHARS and lo == 0 else head + "\n[…]\n" + near


def _do_notes(store: str | None = None, limit: int | None = None) -> dict:
    """Write the notes the chunks don't have yet (at most `limit`), embedding
    and indexing each chunk again with its note. Each one committed, so it can
    be stopped and taken up again."""
    if not CHAT_URL:
        return {"error": "no chat endpoint to write notes with (HEARTH_CLIENT_CHAT_URL)"}
    if why := _notes_local():
        return {"error": why}
    con = _db(store)
    done = failed = 0
    roots = _roots() if store is None else None  # (a project's store holds its own files only)
    try:
        todo = con.execute("SELECT id, source, chunk_idx, text FROM chunks WHERE note IS NULL "
                           "ORDER BY source, chunk_idx" + (f" LIMIT {int(limit)}" if limit else "")).fetchall()
        docs: dict[str, list[str]] = {}
        for cid, src, idx, text in todo:
            if roots is not None and not _allowed(Path(src), roots):
                continue  # out of the index's folders now: not sent anywhere (the next index drops it)
            if src not in docs:
                docs[src] = [t for (t,) in con.execute(
                    "SELECT text FROM chunks WHERE source=? ORDER BY chunk_idx", (src,))]
            try:
                note = _note_for(_context_for(docs[src], min(idx, len(docs[src]) - 1)), text)
            except httpx.HTTPStatusError as e:
                if e.response.status_code >= 500:  # the model's trouble, not this chunk's: stop, go on later
                    print(f"rag: notes stopped ({e.response.status_code})", file=sys.stderr)
                    break
                note = ""  # refused for this chunk: marked, so it doesn't block the rest every run
            except (httpx.HTTPError, ValueError) as e:  # can't reach it: stop, go on later
                print(f"rag: notes stopped ({str(e)[:100]})", file=sys.stderr)
                break
            vec = None
            if note:
                try:
                    vec = _embed([note + "\n\n" + text], "document")[0]
                except (httpx.HTTPError, ValueError, KeyError, IndexError) as e:
                    print(f"rag: notes stopped: embedding failed ({str(e)[:100]})", file=sys.stderr)
                    break
            # (only on the chunk it was written for: re-indexed meanwhile, its id may hold other text)
            if vec is not None:
                cur = con.execute("UPDATE chunks SET note=?, vec=?, dim=?, scheme=? "
                                  "WHERE id=? AND text=? AND note IS NULL",
                                  (note, _pack(_normalize(vec)), len(vec), _scheme(), cid, text))
            else:
                cur = con.execute("UPDATE chunks SET note='' WHERE id=? AND text=? AND note IS NULL", (cid, text))
            if cur.rowcount == 1 and vec is not None and _fts_ok:
                con.execute("DELETE FROM chunks_fts WHERE rowid=?", (cid,))
                con.execute("INSERT INTO chunks_fts(rowid, text) VALUES(?,?)", (cid, note + "\n\n" + text))
            con.commit()
            if cur.rowcount == 1:
                done, failed = (done + 1, failed) if vec is not None else (done, failed + 1)
        left = con.execute("SELECT count(*) FROM chunks WHERE note IS NULL").fetchone()[0]
    finally:
        con.close()
    return {"noted": done, "failed": failed, "left": left}


# ── MCP tools ─────────────────────────────────────────────────────────────────
mcp = FastMCP("rag")


@mcp.tool(annotations=ToolAnnotations(readOnlyHint=True))
async def search(query: str, k: int = 5) -> str:
    """Search the user's indexed documents/notes for passages relevant to QUERY.
    Returns the top-k matching chunks with their source file and a relevance score.
    Use this to ground answers in the user's own files before answering."""
    # (async, its work in a thread: several searches in a round run side by side, 3.8)
    try:
        hits = await anyio.to_thread.run_sync(_do_search, query, k)
    except Exception as e:
        return f"search failed: {e}"
    if not hits:
        return "No indexed content yet (or no matches). Use `index` to add files first."
    return "\n\n".join(
        f"[{i+1}] {h['source']} (chunk {h['chunk']}, " + (f"relevance {h['relevance']}" if "relevance" in h
                                                           else f"score {h['score']}") + f")\n{h['text']}"
        for i, h in enumerate(hits)
    )


@mcp.tool()
def index(path: str) -> str:
    """Index a file or directory into the RAG store (chunk + embed) so `search`
    can retrieve from it. PATH is a filesystem path (~ and absolute ok) inside the
    folders the user allowed (by default ~/Documents); hidden ones never. Re-indexing
    skips files unchanged since last time. Supports text files, PDF, and DOCX."""
    r = _do_index(path)
    if "error" in r:
        return r["error"]
    return (f"Indexed {r['files']} file(s) ({r['chunks']} chunks); "
            f"skipped {r['skipped']} of {r['candidates']} candidates (unchanged/empty/too-large).")


@mcp.tool(annotations=ToolAnnotations(readOnlyHint=True))
async def stats() -> str:
    """Report how many sources and chunks are currently in the RAG store."""
    r = await anyio.to_thread.run_sync(_do_stats)
    return f"{r['sources']} source(s), {r['chunks']} chunk(s) indexed."


@mcp.tool()
def forget(source: str) -> str:
    """Remove a previously-indexed file (or everything under a directory) from the
    RAG store. Does NOT delete the file on disk — only its index entries."""
    r = _do_forget(source)
    return f"Removed {r['removed_chunks']} chunk(s) for {source}."


if __name__ == "__main__":
    mcp.run()

"""Putting models and voices on this computer, checking them, and taking them off.

One job at a time, in a thread, whoever asked (the setup page, the command line):
download → is it the build that was tested → does it work here → only then do the
roles get it. A job that fails leaves what was assigned before as it was, and the
others go on.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import os
import re
import shutil
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import httpx

from . import catalog, filelock, hardware, orders, paths, source
from . import config as cfgmod
from .model_check import SLOW_CPU, SLOW_GPU, Checker, Stopped
from .source import Problem

log = logging.getLogger("hearth.provision")

CHAT_ROLES = ("primary_chat", "fast_chat", "coding")
WHISPER_SIZE = "small"
_WHOSE = "model.name"  # in a build's folder: which model's it is
_LAYERS = "ollama.layers"  # … and what Ollama was getting of it
HF = source.HF
REGISTRY = "https://registry.ollama.ai"
RETRY_AFTER = (2, 5, 15)  # seconds
SMALL = 4 << 20  # bytes: a file that Hugging Face may answer with itself
_WHISPER = "https://huggingface.co/Systran/faster-whisper-small/resolve/536b0662742c02347bc0e980a01041f333bce120/"
_WHISPER_FILES = {
    "config.json": "b55496ac7940a7ae47d2c01eab40edfd8701feec1229d9cce3b40014383fb828",
    "tokenizer.json": "fb7b63191e9bb045082c79fd742a3106a12c99513ab30df4a0d47fa6cb6fd0ab",
    "vocabulary.txt": "34ce3fe1c5041027b3f8d42912270993f986dbc4bb34cf27f951e34a1e453913",
    "model.bin": "3e305921506d8872816023e4c273e75d2419fb89b24da97b4fe7bce14170d671",  # last: it makes it present
}


@dataclass
class Job:
    id: int
    kind: str              # "model" | "update" (of a model) | "kokoro" | "stt"
    what: str              # the model's name, or its web address; "" for the others
    overrule: set = field(default_factory=set)  # what the person said to go on in spite of: "changed", "checks", "orders"
    reason: str = ""       # why it failed, if that is one of those
    stage: str = "waiting"  # waiting | download | check | assign | done | failed | stopped
    message: str = ""
    done: int = 0          # bytes
    total: int = 0
    result: dict | None = None
    vision: bool = False   # with its image reader, whether or not there is room for it
    only_get: bool = False  # neither checked nor used
    model: str = ""        # the name of the one an address turned out to be
    orders: str = ""       # what to tell of its template: used in spite of it, or not seen
    stop: threading.Event = field(default_factory=threading.Event)

    def as_dict(self) -> dict:
        return {**{k: getattr(self, k) for k in ("id", "kind", "what", "stage", "message", "done", "total", "result", "model")},
                "can_anyway": bool(self.reason)}

    @property
    def finished(self) -> bool:
        return self.stage in ("done", "failed", "stopped")


# ── files ─────────────────────────────────────────────────────────────────────

def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fetch(url: str, dest: Path, digest: str, job: Job | None = None, headers: dict | None = None) -> None:
    """Download to dest, whole and checked, or not at all; an interrupted one
    goes on where it was. Nothing is at `dest` until it is the file it should be."""
    if dest.is_file() and sha256(dest) == digest:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    have = part.stat().st_size if part.exists() else 0
    headers = {**(headers or {}), **({"Range": f"bytes={have}-"} if have else {})}
    with httpx.stream("GET", url, follow_redirects=True, headers=headers,
                      timeout=httpx.Timeout(60.0, connect=15.0)) as r:
        if r.status_code == 416:  # nothing after what we have: whole, or not this file
            pass
        elif r.status_code not in (200, 206):
            raise Problem(f"{dest.name}: the download answered HTTP {r.status_code}")
        else:
            if r.status_code == 200:
                have = 0
            size = int(r.headers.get("content-length") or 0) + have
            base = job.done if job else 0
            with open(part, "ab" if have else "wb") as f:
                for chunk in r.iter_bytes(1 << 18):
                    if job and job.stop.is_set():
                        raise Stopped
                    f.write(chunk)
                    have += len(chunk)
                    if job:
                        job.done = base + have
                        job.total = max(job.total, base + size)
    if sha256(part) != digest:
        part.unlink(missing_ok=True)
        raise Problem(f"{dest.name} is not the published file — removed")
    part.replace(dest)


# ── Ollama ────────────────────────────────────────────────────────────────────

def _models(base_url: str) -> dict[str, dict]:
    r = httpx.get(f"{base_url}/api/tags", timeout=10.0)
    return {m["name"]: m for m in r.json().get("models", [])}


def _named(models: dict[str, dict], model: str) -> dict | None:
    return models.get(model) or models.get(model + ":latest")


def same_model(a: str, b: str) -> bool:
    return a.removesuffix(":latest") == b.removesuffix(":latest")


def small_files(base_url: str, model: str, job: Job) -> None:
    """Hands Ollama the small files of a Hugging Face model (its licence, its chat
    format). Hugging Face answers with these itself, and Ollama fails ("no Location
    header in response") when that answer does not also say where the file is, which
    some cached ones do not. One that Ollama has, it does not ask for. Best effort:
    what goes wrong here, Ollama's own download says."""
    m = re.fullmatch(r"(?:hf\.co|huggingface\.co)/([^/:]+/[^/:]+)(?::(.+))?", model)
    if not m:
        return
    where = f"{HF}/v2/{m[1]}"
    with httpx.Client(timeout=5.0, follow_redirects=True) as client:
        try:
            r = client.get(f"{where}/manifests/{m[2] or 'latest'}")
            r.raise_for_status()
            manifest = r.json()
            files = [(str(f["digest"]), int(f["size"])) for f in (manifest.get("config"), *manifest["layers"]) if f]
        except (httpx.HTTPError, ValueError, KeyError, TypeError, AttributeError) as e:
            log.info("the small files of %s: %s", model, e)
            return
        for digest, size in files:
            if job.stop.is_set():
                raise Stopped
            if size > SMALL or not re.fullmatch(r"sha256:[0-9a-f]{64}", digest):
                continue
            blob = f"{base_url}/api/blobs/{digest}"
            try:
                if client.head(blob).status_code == 200:
                    continue
                got = client.get(f"{where}/blobs/{digest}")
                got.raise_for_status()
                if "sha256:" + hashlib.sha256(got.content).hexdigest() == digest:
                    begun(model, digest)
                    client.post(blob, content=got.content).raise_for_status()
            except httpx.HTTPError as e:  # the others may do
                log.info("a small file of %s: %s", model, e)


def pull(base_url: str, model: str, job: Job) -> None:
    """Ollama keeps what it has of an interrupted download and goes on from it."""
    begun(model)
    for wait in (*RETRY_AFTER, None):
        small_files(base_url, model, job)
        try:
            _pull(base_url, model, job)
            _downloaded((_named(_models(base_url), model) or {}).get("digest", ""))
            return
        except Problem as e:  # an answer without the file's address: another may have it
            if wait is None or "no Location header" not in str(e):
                raise
            log.info("%s: %s; again in %s s", model, e, wait)
            if job.stop.wait(wait):
                raise Stopped from None


def _downloaded(digest: str = "") -> set[str]:
    """The builds hearth had Ollama download; `digest` is one more."""
    f = paths.home() / "downloaded-models"
    try:
        if digest:
            f.parent.mkdir(parents=True, exist_ok=True)
            with open(f, "a", encoding="utf-8") as out:
                out.write(digest + "\n")
        return set(f.read_text(encoding="utf-8").split())
    except OSError:
        return set()


def _refused(model: str, why: str) -> str:
    """Why Ollama would not download it, and what to do about it."""
    if "file does not exist" in why or "manifest unknown" in why:
        return f"There is no model {model} to download. `hearth model suggest` lists what suits this computer."
    if "newer version of Ollama" in why:
        return f"{model} needs a newer Ollama: `hearth update ollama`, then this again."
    return why


def _pull(base_url: str, model: str, job: Job) -> None:
    layers: dict[str, tuple[int, int]] = {}
    finished = threading.Event()
    with httpx.Client(timeout=httpx.Timeout(None, connect=10.0)) as client, \
            client.stream("POST", f"{base_url}/api/pull", json={"model": model, "stream": True}) as r:
        if r.status_code >= 400:
            r.read()
            raise Problem(_refused(model, _error(r) or f"the download answered HTTP {r.status_code}"))

        def watch() -> None:  # a stalled download says nothing: stopping cannot wait for its next line
            while not finished.wait(0.3):
                if job.stop.is_set():
                    sock = r.extensions["network_stream"].get_extra_info("socket")
                    # What ends a read that waits: the first on Linux and macOS,
                    # the second on Windows.
                    for end in (lambda: sock.shutdown(2), sock.close):
                        try:
                            end()
                        except OSError:
                            pass
                    return

        threading.Thread(target=watch, daemon=True).start()
        try:
            for line in r.iter_lines():
                if job.stop.is_set():
                    raise Stopped
                try:
                    o = json.loads(line) if line else {}
                except ValueError:
                    continue
                if o.get("error"):
                    raise Problem(_refused(model, str(o["error"])))
                if o.get("digest") and o.get("total"):
                    if o["digest"] not in layers:
                        begun(model, o["digest"])
                    layers[o["digest"]] = (int(o.get("completed") or 0), int(o["total"]))
                    job.done = sum(d for d, _ in layers.values())
                    job.total = sum(t for _, t in layers.values())
        except (httpx.HTTPError, OSError):
            if job.stop.is_set():
                raise Stopped from None
            raise
        finally:
            finished.set()
    if job.stop.is_set():
        raise Stopped
    finished_with(build_dir(model))


def build_dir(model: str) -> Path:
    """Where a built model's files wait until Ollama has them."""
    return paths.data_dir() / "model-files" / model.replace("/", "_").replace(":", "_")


def begun(model: str, layer: str = "") -> None:
    """Written down until the model is whole, so that what is left of a stopped
    download can be removed by its name; `layer`: one that Ollama is getting."""
    where = build_dir(model)
    try:
        where.mkdir(parents=True, exist_ok=True)
        (where / _WHOSE).write_text(model, encoding="utf-8")
        if re.fullmatch(r"sha256:[0-9a-f]{64}", layer):
            with open(where / _LAYERS, "a", encoding="utf-8") as f:
                f.write(layer.replace(":", "-") + "\n")
    except OSError:
        pass  # (no reason not to download it)


def finished_with(where: Path) -> None:
    shutil.rmtree(where, ignore_errors=True)
    try:
        where.parent.rmdir()  # model-files itself, once nothing is unfinished
    except OSError:
        pass


def _knows(base_url: str, renderer: str) -> None:
    """Raises Problem if this Ollama is older than the chat format a model needs."""
    since = source.SINCE.get(renderer)
    if not since:
        return
    try:
        have = str(httpx.get(f"{base_url}/api/version", timeout=10.0).json().get("version") or "")
    except (httpx.HTTPError, ValueError, AttributeError):
        return  # (what comes next says what is wrong with it)
    if (got := paths.version_tuple(have)) and got < paths.version_tuple(since):  # (() for one such as 0.40.25-rc1)
        raise Problem(f"This model needs Ollama {since} or newer, and this is {have}. Get it with "
                      "`hearth update ollama`, then try again.")


def reformat(base_url: str, model: str) -> bool:
    """Gives a Glimmer 1.5 that is here the chat format of its version: hearth up to 0.5.6
    built it with the one before. Nothing is downloaded. False if there is nothing to do."""
    known = about(base_url, model)
    want = source.format_of((known.get("model_info") or {}).get("general.architecture", ""), model,
                            str(known.get("template") or ""))
    if known.get("renderer") != "glimmer" or want.get("renderer") != "glimmer-1.5":
        return False
    _knows(base_url, want["renderer"])
    r = httpx.post(f"{base_url}/api/create", timeout=600.0, json={"model": model, "from": model, "stream": False, **want})
    if r.status_code >= 400:
        raise Problem(f"Ollama could not give {model} its chat format: {_error(r) or r.status_code}")
    return True


class Orders(Problem):
    """A text that comes with the model has orders to an agent in it, or can't be read.
    `marks`: the SHA-256 of each such text, by which it is known when it comes again."""

    def __init__(self, message: str, marks: list[str]):
        super().__init__(message)
        self.marks = marks


def _mark(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", "surrogatepass")).hexdigest()


def _said() -> dict[str, list[str]]:
    """Of which texts the person was told, and which they use in spite of it."""
    d = _kept_in(_orders_path())
    return {k: [m for m in v if isinstance(m, str)] if isinstance(v := d.get(k), list) else [] for k in ("told", "accepted")}


def _overruled(e: Orders, asked: bool) -> bool:
    """Is it to be used all the same? Only what the person was told of before they asked."""
    said = _said()
    to = "accepted" if asked and e.marks and set(e.marks) <= set(said["told"]) else "told"
    _write(_orders_path(), {**said, to: sorted({*said[to], *e.marks})})
    return to == "accepted"


def _no_orders(model: str, texts: dict[str, str]) -> None:
    """Raises Orders if a text that comes with the model has orders to an agent in it."""
    accepted = _said()["accepted"]
    bad = [(name, what, mark) for name, text in texts.items()
           if (what := orders.found(text, "template" in name)) and (mark := _mark(text)) not in accepted]
    if bad:
        raise Orders(f"{model} is refused: " + "; ".join(f"its {name} has in it what none needs, {what}" for name, what, _ in bad)
                     + ". Such text can make an agent run a stranger's program. Nothing of it was run. Look for another "
                     "publisher's copy.", [mark for *_, mark in bad])


def _templates(model: str, read: Callable[[int], bytes], sha256: str) -> dict[str, str]:
    """(`sha256`: the file's. One that can't be read is accepted as that file, and no other.)"""
    try:
        return {"chat template": "\n".join(orders.templates(read).values())}
    except orders.Unreadable as e:
        if (mark := _mark(f"file {sha256}")) in _said()["accepted"]:
            return {}
        raise Orders(f"{model} is refused: what its file says of itself could not be read ({e}).", [mark]) from None


def _look_ahead(model: str, url: str, headers: dict, sha256: str, job: Job) -> None:
    """The template of a file that is still to be downloaded: some megabytes, not all of them."""
    def pieces(r: httpx.Response):
        for piece in r.iter_bytes():
            if job.stop.is_set():
                raise Stopped
            yield piece

    if job.stop.is_set():
        raise Stopped
    with httpx.stream("GET", url, headers=headers, follow_redirects=True, timeout=httpx.Timeout(20.0, connect=15.0)) as r:
        if r.status_code != 200:
            raise Problem(f"{model}: the download answered HTTP {r.status_code}")
        _no_orders(model, _templates(model, orders.reader(pieces(r)), sha256))


def _files_of(modelfile: str) -> list[str]:
    """The model's files, as Ollama says them: the FROM lines at the top, which Ollama writes.
    What follows is the publisher's text: a path in it is a stranger's, and not to be opened
    (on Windows, one of another computer would send it the person's password hash)."""
    out = []
    for line in modelfile.split("\n"):
        if not line.strip() or line.startswith("#"):
            continue
        m = re.fullmatch(r"FROM (.*[\\/]sha256-[0-9a-f]{64})\s*", line)
        if not m or re.match(r"[\\/]{2}", m[1]):
            break
        out.append(m[1])
    return out


def look_at(base_url: str, model: str) -> str:
    """The same of one that Ollama has: its template and system prompt, and the
    template in its file. What to tell the person if the file may not be read (a
    system service's may not); "" if it was."""
    for wait in (0, 1, 3):
        time.sleep(wait)
        if known := about(base_url, model):
            break
    else:
        raise Problem(f"Ollama does not say what is in {model}, so its chat template could not be looked at. Try again.")
    said, files, unseen = known.get("messages"), _files_of(str(known.get("modelfile") or "")), not known.get("modelfile")
    texts = {"template": str(known.get("template") or ""), "system prompt": str(known.get("system") or ""),
             "example conversation": "\n".join(str(m.get("content") or "") for m in said if isinstance(m, dict))
             if isinstance(said, list) else ""}
    for n, path in enumerate(files):
        try:
            with open(path, "rb") as f:
                texts.update({f"{name} (in file {n + 1})": text for name, text in _templates(model, f.read, path.rsplit("sha256-", 1)[1]).items()})
        except OSError as e:
            log.warning("%s: its chat template could not be looked at: %s", model, e)
            unseen = True
    _no_orders(model, texts)
    return "The chat template inside its file could not be looked at." if unseen or not files else ""


UNSEEN = "Ollama does not answer: the model's chat template could not be looked at."


def may_use(base_url: str, model: str, anyway: bool = False) -> str:
    """Before a role gets a model that is here: raises Orders if it is refused, else what
    to tell the person, or "". (`anyway`: they say so; it counts if they were told.)"""
    try:
        have = _named(_models(base_url), model)
    except httpx.TransportError:
        return UNSEEN  # it is off: a name may be chosen all the same
    if have is None and not about(base_url, model):  # (Ollama knows one by other spellings, too)
        return ""
    if have is not None and Provisioner._tested(model, have):
        return ""
    try:
        return look_at(base_url, model)
    except Orders as e:
        if not _overruled(e, anyway):
            raise
        more = may_use(base_url, model)  # (there may be another that they were not told of)
        return f"In use although: {e}" + (f" {more}" if more else "")


def build(base_url: str, model: str, recipe: dict, where: Path, job: Job) -> None:
    """A model built here from its published files: each downloaded whole and
    checked (an interrupted one goes on where it was), handed to Ollama, and
    put together with the chat format and parser it needs. The files are
    removed once Ollama has its own copy."""
    _knows(base_url, recipe.get("renderer", ""))
    files = recipe["files"]
    for f in files if "url" not in recipe else ():  # (the catalog's are known by their SHA-256)
        _look_ahead(model, *source.link(recipe["repo"], f), f["sha256"], job)
    job.done, job.total = 0, sum(f["size"] for f in files)
    begun(model)
    where.mkdir(parents=True, exist_ok=True)
    with httpx.Client(timeout=httpx.Timeout(None, connect=10.0)) as client:
        def blob(f: dict) -> str:
            return f"{base_url}/api/blobs/sha256:{f['sha256']}"

        for f in files:
            if client.head(blob(f)).status_code != 200:  # (another model may have the same file)
                url, headers = (recipe["url"] + f["name"], {}) if "url" in recipe else source.link(recipe["repo"], f)
                of = where / (f["name"] + ".sha256")
                if of.is_file() and of.read_text() != f["sha256"]:  # another file by now: not to be gone on with
                    (where / (f["name"] + ".part")).unlink(missing_ok=True)
                of.write_text(f["sha256"])
                fetch(url, where / f["name"], f["sha256"], job, headers)
                try:
                    with open(where / f["name"], "rb") as got:  # what came, whatever was shown before
                        _no_orders(model, _templates(model, got.read, f["sha256"]))
                except Orders:
                    finished_with(where)
                    raise
            job.done = sum(g["size"] for g in files[:files.index(f) + 1])
        job.message = f"Adding {model} to Ollama…"
        for f in files:
            if client.head(blob(f)).status_code == 200:
                continue

            def chunks(path=where / f["name"]):
                with open(path, "rb") as fh:
                    for block in iter(lambda: fh.read(1 << 22), b""):
                        if job.stop.is_set():
                            raise Stopped
                        yield block

            r = client.post(blob(f), content=chunks())
            if r.status_code >= 400:
                raise Problem(f"Ollama would not take {f['name']}: {_error(r) or r.status_code}")
        body = {"model": model, "files": {f["name"]: f"sha256:{f['sha256']}" for f in files}, "stream": False,
                **{k: recipe[k] for k in ("renderer", "parser", "parameters") if recipe.get(k)}}
        r = client.post(f"{base_url}/api/create", json=body)
        if r.status_code >= 400:
            raise Problem(f"Ollama could not build {model}: {_error(r) or r.status_code}")
    finished_with(where)


def partial() -> dict[str, Path]:
    """Models whose download was begun and not finished: name → its folder."""
    out = {}
    for p in (paths.data_dir() / "model-files").glob(f"*/{_WHOSE}"):
        try:
            out[p.read_text(encoding="utf-8").strip()] = p.parent
        except OSError:
            pass
    return out


def about(base_url: str, model: str) -> dict:
    """What Ollama knows of a model that is here; {} if nothing."""
    try:
        r = httpx.post(f"{base_url}/api/show", json={"model": model}, timeout=30.0)
        d = r.json() if r.status_code == 200 else {}
        return d if isinstance(d, dict) else {}
    except (httpx.HTTPError, ValueError):
        return {}


def newer(base_url: str, model: str, have: dict, hw: hardware.Hardware) -> tuple[bool, dict]:
    """(is there another build of a model that is here, how to build it if Ollama can't
    just download it). Raises Problem where that can't be told."""
    if want := catalog.digest_of(model):  # the one hearth was tested with; a later hearth may come with another
        return have.get("digest") != want, catalog.build_of(model)
    if src := source.parse(model):
        recipe = source.resolve(src, hw)
        return f"sha256-{recipe['files'][0]['sha256']}" not in str(about(base_url, model).get("modelfile")), recipe
    name, _, tag = model.partition(":")
    r = httpx.get(f"{REGISTRY}/v2/{name if '/' in name else 'library/' + name}/manifests/{tag or 'latest'}",
                  timeout=15.0, follow_redirects=True)
    if r.status_code == 404:
        raise Problem("not published at ollama.com")
    if r.status_code != 200:
        raise Problem(f"ollama.com answered HTTP {r.status_code}")
    if hashlib.sha256(r.content).hexdigest() == have.get("digest"):
        return False, {}
    # Not the published one: an older one, or the person's own under a name that is published, too.
    # Ollama does not say which, but one that was made of another says so (as do some published ones).
    if have.get("digest") not in _downloaded() and (about(base_url, model).get("details") or {}).get("parent_model"):
        raise Problem("not the published one, and maybe your own. For the published one, remove it and install it")
    return True, {}


_KEPT = "-before-update"


@contextlib.contextmanager
def updating():
    """One update of models at a time: what another has put aside is not left over."""
    paths.home().mkdir(parents=True, exist_ok=True)
    with contextlib.ExitStack() as held:
        try:
            held.enter_context(filelock.exclusive(paths.home() / ".model-update.lock", wait=False))
        except BlockingIOError:
            raise Problem("Another `hearth model update` is running. Try again when it is done.") from None
        yield


def put_back(base_url: str) -> None:
    """What an update that was cut off (the computer went down) had put aside is itself again.
    Only while updating()."""
    for kept in [n for n in _models(base_url) if n.endswith(_KEPT)]:
        _copy(base_url, kept, kept.removesuffix(_KEPT))
        httpx.request("DELETE", f"{base_url}/api/delete", json={"model": kept}, timeout=60.0)


def without_reader(base_url: str, model: str) -> bool:
    """Makes a model that is here one without its image reader, of the file that
    Ollama has, all else as it was: nothing is downloaded. False if it has none."""
    known = about(base_url, model)
    files = re.findall(r"^FROM .*sha256-([0-9a-f]{64})\s*$", str(known.get("modelfile") or ""), re.M)
    if len(files) < 2:  # the model, then its reader
        return False
    keep = {k: known[k] for k in ("renderer", "parser", "template", "system") if known.get(k)}
    if re.search(r"^TEMPLATE \{\{ \.Prompt \}\}$", known["modelfile"], re.M):  # none of its own: what is told is the file's
        keep.pop("template", None)
    if fmt := source.format_of((known.get("model_info") or {}).get("general.architecture", ""), model,
                               str(known.get("template") or "")):
        keep = {**fmt, **keep}
        _knows(base_url, keep["renderer"])
    params: dict = {}
    for name, value in re.findall(r"^(\w+)[ \t]+(.+?)[ \t]*$", str(known.get("parameters") or ""), re.M):
        try:
            value = json.loads(value)
        except ValueError:
            pass  # (a word without quotes)
        if name == "stop":
            params.setdefault(name, []).append(value)
        else:
            params[name] = value
    r = httpx.post(f"{base_url}/api/create", timeout=600.0, json={
        "model": model, "files": {"model.gguf": f"sha256:{files[0]}"}, "stream": False,
        **keep, **({"parameters": params} if params else {})})
    if r.status_code >= 400:
        raise Problem(f"{model}: this Ollama does not know its image reader, and would not leave it out: "
                      f"{_error(r) or r.status_code}")
    return True


def _copy(base_url: str, model: str, to: str) -> None:
    """Another name for the same files."""
    r = httpx.post(f"{base_url}/api/copy", json={"source": model, "destination": to}, timeout=30.0)
    if r.status_code >= 400:
        raise Problem(f"Ollama could not copy {model} to {to}: {_error(r) or r.status_code}")


def _error(r: httpx.Response) -> str:
    try:
        return str(r.json().get("error") or "")
    except ValueError:
        return r.text.strip()[:200]


# ── the provisioner ───────────────────────────────────────────────────────────

class Provisioner:
    """`cfg` is the gateway's own, so what is assigned is used at once."""

    def __init__(self, cfg: cfgmod.Config, probe: Callable[[], hardware.Hardware] = hardware.probe):
        self.cfg = cfg
        self._find = probe
        self._found: tuple[float, hardware.Hardware] | None = None
        self._jobs: list[Job] = []
        self._lock = threading.Lock()
        self._wake = threading.Condition(self._lock)
        self._thread: threading.Thread | None = None
        self._next = 1
        self._closed = False

    # ── what there is ────────────────────────────────────────────────────────
    def _probe(self) -> hardware.Hardware:
        """Kept for a while: the page asks every second, and it runs programs."""
        if self._found is None or time.monotonic() - self._found[0] > 15:
            hw = self._find()
            hw.disk_free_mib = hardware._disk_free(self.models_dir())
            self._found = (time.monotonic(), hw)
        return self._found[1]

    def models_dir(self) -> Path:
        """Where Ollama puts models: hearth's own folder for it, or Ollama's."""
        try:
            own = self.ollama().models_dir
        except Problem:
            own = ""
        if own or os.environ.get("OLLAMA_MODELS"):
            return Path(own or os.environ["OLLAMA_MODELS"])
        shared = Path("/usr/share/ollama/.ollama/models")  # a system service's, on Linux
        return shared if shared.is_dir() else Path.home() / ".ollama" / "models"

    def build_dir(self, model: str) -> Path:
        return build_dir(model)

    def ollama(self) -> cfgmod.Backend:
        for b in self.cfg.backends.values():
            if b.type == "ollama":
                return b
        raise Problem("no Ollama is configured")

    def roles_of(self, model: str) -> list[str]:
        return sorted(n for n, r in self.cfg.roles.items() if same_model(r.model, model))

    def installed(self) -> list[dict]:
        try:
            models = _models(self.ollama().base_url)
        except (Problem, httpx.HTTPError, ValueError):
            return []
        measured = _measured()
        out = []
        for name, m in sorted(models.items()):
            shown = name.removesuffix(":latest")
            c = catalog.find(shown)
            out.append({"model": shown, "title": c.title if c else shown, "size": m.get("size") or 0,
                        "roles": self.roles_of(shown), "measured": measured.get(m.get("digest", "")),
                        "offered": c is not None, "embedding": same_model(shown, catalog.embedding()["model"])})
        return out

    def voices(self) -> dict:
        from . import kokoro_tts

        return {"kokoro": kokoro_tts.installed(), "kokoro_possible": kokoro_tts.package_present(),
                "stt": whisper_present(WHISPER_SIZE), "stt_possible": stt_possible()}

    def state(self) -> dict:
        with self._lock:
            jobs = [j.as_dict() for j in self._jobs[-20:]]
        installed = self.installed()
        return {"plan": catalog.plan(self._probe(), [m["model"] for m in installed]), "installed": installed, "voices": self.voices(),
                "roles": {n: {"model": r.model, "backend": r.backend, "context": r.context}
                          for n, r in self.cfg.roles.items()},
                "partial": sorted(partial()), "jobs": jobs}

    # ── jobs ─────────────────────────────────────────────────────────────────
    def submit(self, kind: str, what: str = "", anyway: bool = False, vision: bool = False,
               only_get: bool = False) -> Job:
        if kind not in ("model", "update", "kokoro", "stt"):
            raise Problem(f"unknown kind {kind!r}")
        if kind == "model" and not (what and len(what) < 500 and all(c.isprintable() and not c.isspace() for c in what)):
            raise Problem("a model's name is needed")
        if kind == "model" and (catalog.find(what) or not source.parse(what)) and len(what) >= 200:
            raise Problem("a model's name is needed")
        with self._lock:
            before = next((j for j in reversed(self._jobs) if (j.kind, j.what, j.vision) == (kind, what, vision)), None)
            overrule: set = set()
            if anyway:  # in spite of what they were told, and of nothing else
                overrule = {*before.overrule, before.reason} - {""} if before and (before.reason or before.overrule) \
                    else {"changed", "checks", "orders"}
            if before is not None and not before.finished:
                before.overrule |= overrule
                return before  # asked for twice is asked for once
            job = Job(self._next, kind, what, overrule, vision=vision, only_get=only_get)
            self._next += 1
            self._jobs.append(job)
            if self._thread is None or not self._thread.is_alive():
                self._thread = threading.Thread(target=self._work, name="provision", daemon=True)
                self._thread.start()
            self._wake.notify_all()
            return job

    def busy(self) -> bool:
        with self._lock:
            return any(not j.finished for j in self._jobs)

    def stop_job(self, job_id: int) -> bool:
        with self._lock:
            for j in self._jobs:
                if j.id == job_id and not j.finished:
                    j.stop.set()
                    if j.stage == "waiting":
                        j.stage, j.message = "stopped", "Stopped."
                    return True
        return False

    def close(self) -> None:
        with self._lock:
            self._closed = True
            for j in self._jobs:
                j.stop.set()
            self._wake.notify_all()

    def wait(self, job: Job, poll: Callable[[Job], None] = lambda j: None) -> Job:
        while not job.finished:
            poll(job)
            time.sleep(0.2)
        poll(job)
        return job

    def _work(self) -> None:
        while True:
            with self._lock:
                job = next((j for j in self._jobs if j.stage == "waiting"), None)
                if job is None:
                    if self._closed or not self._wake.wait(timeout=60):
                        self._thread = None
                        return
                    continue
                job.stage = "download"
            try:
                {"model": self._model, "update": self._update, "kokoro": self._kokoro, "stt": self._stt}[job.kind](job)
                job.stage = "done"
            except Stopped:
                job.stage, job.message = "stopped", "Stopped. What was downloaded is kept, and used if it is started again."
            except Problem as e:
                job.stage, job.message = "failed", str(e)
            except httpx.HTTPError as e:
                job.stage, job.message = "failed", f"The connection failed ({e or type(e).__name__}). Start it again to go on."
            except Exception as e:  # one job's bug is not the gateway's end
                log.exception("job %s", job.id)
                job.stage, job.message = "failed", f"{type(e).__name__}: {e}"

    # ── a model ──────────────────────────────────────────────────────────────
    def _need_disk(self, bytes_wanted: int, where: Path) -> None:
        free = hardware._disk_free(where)
        if free is not None and free < bytes_wanted / (1 << 20) + catalog.DISK_SPARE_MIB:
            raise Problem(f"Not enough free disk space: it needs {bytes_wanted / 1e9:.1f} GB and some to spare, "
                          f"and {free * (1 << 20) / 1e9:.1f} GB are free.")

    def _from_address(self, base: str, src: source.Source, job: Job) -> tuple[str, dict]:
        """(name, recipe) of the model at a web address; no recipe if it is here."""
        job.message = f"Looking at {src.url}…"
        recipe = source.resolve(src, self._probe(), job.vision)
        name = recipe["model"]
        if catalog.find(name) or _named(_models(base), name):  # the catalog's are got as they were tested
            return name, {}
        return name, recipe

    def _get(self, base: str, model: str, job: Job, size: int, recipe: dict | None = None) -> dict:
        """The model, downloaded if it is not here. One that is here is never
        downloaded over: a role may be using it as it is. (`recipe`: of a web
        address, given only if it is to be built.)"""
        have = None if recipe else _named(_models(base), model)
        if have is None:
            recipe = recipe or catalog.build_of(model)
            job.message = f"Downloading {model}…"
            if recipe:
                where = self.build_dir(model)
                self._need_disk(2 * size, where)  # its files, and Ollama's copy of them
                build(base, model, recipe, where, job)
            else:
                self._need_disk(size, self.models_dir())
                pull(base, model, job)
            have = _named(_models(base), model)
            if have is None:
                raise Problem(f"{model} was downloaded, and Ollama does not list it")
            if not self._tested(model, have):
                try:
                    job.orders = look_at(base, model)
                except Orders:
                    try:
                        self._delete(model)
                    except (Problem, httpx.HTTPError) as e:  # (it is looked at again before it is used)
                        log.warning("%s is refused, and could not be removed: %s", model, e)
                    raise
            changed = f"{model} has changed since it was tested with hearth. Update hearth, or use it anyway."
        else:
            if not self._tested(model, have):  # got with Ollama itself, or by an earlier hearth
                try:
                    job.orders = may_use(base, model, "orders" in job.overrule)
                except Orders:
                    job.reason = "orders"
                    raise
            changed = (f"The {model} that is here is not the build that was tested with hearth. Use it anyway, or remove "
                       "it and install it again.")
        want = catalog.digest_of(model)
        if want and have.get("digest") != want and "changed" not in job.overrule:
            job.reason = "changed"
            raise Problem(changed)
        return have

    @staticmethod
    def _tested(model: str, have: dict) -> bool:
        """Is it, to the byte, what hearth was tested with?"""
        return bool(want := catalog.digest_of(model)) and have.get("digest") == want

    def _model(self, job: Job) -> None:
        base = self.ollama().base_url
        hw = self._probe()
        embed = catalog.embedding()
        if same_model(job.what, embed["model"]):
            if job.only_get:
                self._get(base, embed["model"], job, embed["download"])
            else:
                self._embedding(base, job)
            job.message = f"{embed['title']} is ready."
            return
        offer = next((o for o in catalog.offers(hw) if o.model == job.what), None)
        model, recipe = job.what, {}
        if offer is None and (src := source.parse(model)) and _named(_models(base), model) is None:
            model, recipe = self._from_address(base, src, job)
            offer = next((o for o in catalog.offers(hw) if o.model == model), None)
        job.model = model
        self._put_to_use(job, base, hw, model, offer, recipe, recipe.get("note", ""))

    def _put_to_use(self, job: Job, base: str, hw: hardware.Hardware, model: str, offer, recipe: dict,
                    note: str) -> None:
        """Got if it is not here, checked, and given the roles."""
        info = self._get(base, model, job, offer.download if offer else sum(f["size"] for f in recipe.get("files", [])), recipe)
        if job.only_get:
            job.message = f"{model} is here. To use it: hearth model use {model}" + "".join(f"\n{n}" for n in (note, job.orders) if n)
            return
        self._embedding(base, job)
        if offer is None and reformat(base, model):
            info = _named(_models(base), model) or info
        res, on_gpu, split, vision = self._measure(job, base, hw, model, offer, info)
        if "unknown projector type" in res.error and offer is None and not job.vision and without_reader(base, model):
            return self._put_to_use(job, base, hw, model, None, {}, (
                f"{note} It is text only: this Ollama does not know its image reader, which was left out.").strip())
        if res.error:
            raise Problem(f"{model} could not be run here: {res.error}")
        _remember(info.get("digest", ""), job.result)
        if res.failed and "checks" not in job.overrule:
            job.reason = "checks"
            raise Problem(f"{model} runs, but " + "; ".join(res.failed) + ". It was not chosen for chat.")

        job.stage = "assign"
        cfgmod.remember_roles(self.cfg)  # `hearth model rollback` goes back to what was before
        roles = [*CHAT_ROLES, *(["vision"] if vision else [])]
        for role in roles:
            self.cfg.roles[role] = cfgmod.RoleBinding(model=model, backend=self.ollama().name, context=res.context)
        cfgmod.save(self.cfg)
        job.message = self._outcome(res, on_gpu, hw, model, split)
        if res.failed:
            job.message += " In use although " + "; ".join(res.failed) + "."
        if job.orders:
            job.message += " " + job.orders
        if model != job.what:
            job.message += f" It is called {model}."
        if note:
            job.message += " " + note

    def _update(self, job: Job) -> None:
        """The newer build of a model that is here, under its name, for whatever uses it:
        checked, and the one it had put back if that fails."""
        with updating():
            self._update_alone(job)

    def _update_alone(self, job: Job) -> None:
        base, hw = self.ollama().base_url, self._probe()
        put_back(base)
        have = _named(_models(base), job.what)
        if have is None:
            raise Problem(f"{job.what} is not installed")
        model = job.model = have["name"]
        job.message = f"Looking for a newer {model}…"
        try:
            is_newer, recipe = newer(base, model, have, hw)
        except Problem as e:
            raise Problem(f"{model}: {e}") from None
        if not is_newer:
            job.message = f"{model} is up to date."
            return
        kept = model + _KEPT
        _copy(base, model, kept)
        try:
            job.message = f"Downloading {model}…"
            if recipe:
                self._need_disk(2 * sum(f["size"] for f in recipe["files"]), self.build_dir(model))
                build(base, model, recipe, self.build_dir(model), job)
            else:
                pull(base, model, job)
            info = _named(_models(base), model) or {}
            if not self._tested(model, info):
                job.orders = look_at(base, model)
            if (want := catalog.digest_of(model)) and info.get("digest") != want:
                raise Problem("what is published now is not what was tested with hearth. Update hearth")
            if "completion" in (about(base, model).get("capabilities") or []):
                offer = next((o for o in catalog.offers(hw) if o.model == model), None)
                res = self._measure(job, base, hw, model, offer, info)[0]
                if "unknown projector type" in res.error and offer is None and without_reader(base, model):
                    info = _named(_models(base), model) or {}
                    res = self._measure(job, base, hw, model, None, info)[0]
                if res.error or res.failed:
                    raise Problem(res.error or "; ".join(res.failed))
                _remember(info.get("digest", ""), job.result or {})
        except BaseException as e:
            _copy(base, kept, model)
            self._delete(kept)
            if isinstance(e, Problem):
                raise Problem(f"The newer {model} was not kept: {e}. The one that was here is back.") from e
            raise
        self._delete(kept)
        _forget(have.get("digest", ""))
        job.message = f"{model} is updated." + (f" {job.result['tokens_per_second']:.0f} tokens a second." if job.result else "") \
            + (" " + job.orders if job.orders else "")

    def _measure(self, job: Job, base: str, hw: hardware.Hardware, model: str, offer, info: dict):
        """(what the checks found, on the GPU?, its experts partly in memory?, reads images?)"""
        job.stage = "check"
        on_gpu = offer.fit != "cpu" and hw.best_gpu() is not None if offer else catalog.verdict(hw)[0] in ("recommended", "works")
        split, vision = bool(offer and offer.fit == "split"), bool(offer and offer.vision)
        bound = self.cfg.context_of_model(model)
        context = offer.context if offer and offer.context else 0
        if offer is None:  # one hearth has no figures for: from its own description
            known = about(base, model)
            can = known.get("capabilities") or []
            if can and "completion" not in can:
                raise Problem(f"{model} is here, but it is not a model to chat with ({', '.join(can)}). It was not chosen for chat.")
            vision = "vision" in can
            if can and job.vision and not vision:
                raise Problem(f"{model} is here without an image reader. To get it with one: hearth model remove it, then "
                              "install it with --vision.")
            m = source.shape(model, info.get("size") or 0, known.get("model_info") or {})
            g = hw.best_gpu()
            split = bool(on_gpu and g and m.experts_mib and not catalog.context_in(m, g.vram_mib) >= catalog.LEAST_CONTEXT
                         and catalog.split_context(m, g, hw.ram_total_mib or 0))
            context = bound or (source.room(m, hw) if known.get("model_info") else 0)
        context = context or bound or (16384 if on_gpu else 8192)

        def say(text: str) -> None:
            job.message = text

        checker = Checker(base, model, job.stop.is_set, say)
        try:
            res = checker.run(context, on_gpu, split)
        finally:
            checker.close()
        job.result = res.as_dict()
        return res, on_gpu, split, vision

    def _outcome(self, res, on_gpu: bool, hw: hardware.Hardware, model: str, split: bool = False) -> str:
        text = f"Ready: {res.tokens_per_second:.0f} tokens a second, {res.context} tokens of context."
        if split:
            text += (f" {res.gpu_share * 100:.0f}% of it is on the GPU; the rest is experts in system memory, "
                     "as a mixture of experts is meant to run.")
        elif on_gpu and res.gpu_share < 0.995:
            text += f" {res.gpu_share * 100:.0f}% of it is on the GPU; the rest runs on the processor."
        if res.tokens_per_second < (SLOW_GPU if on_gpu else SLOW_CPU):
            smaller = next((o for o in catalog.offers(hw) if o.fit in ("gpu", "split", "cpu") and (m := catalog.find(o.model))
                            and (c := catalog.find(model)) and m.weights_mib < c.weights_mib * 0.8), None)
            text += " That is slow" + (f"; {smaller.title} would be faster." if smaller else ".")
        return text

    def _embedding(self, base: str, job: Job) -> None:
        """Needed by every program that searches its memory. One that is bound, or
        here, is kept as it is: what it has embedded is of no use to another."""
        e = catalog.embedding()
        bound = self.cfg.roles.get("embedding")
        if bound is not None and not same_model(bound.model, e["model"]):
            return
        if _named(_models(base), e["model"]) is None:
            self._get(base, e["model"], job, e["download"])
        if bound is None:
            self.cfg.roles["embedding"] = cfgmod.RoleBinding(model=e["model"], backend=self.ollama().name)
            cfgmod.save(self.cfg)

    def remove(self, model: str) -> int:
        """All of it: out of memory, its files, what is left of a download that
        was stopped, what was measured. Returns the bytes it took. (A file that
        another model has too stays, for that one.)"""
        roles = self.roles_of(model)
        if roles:
            raise Problem(f"{model} is used for {', '.join(roles)}. Choose another model for it first: hearth model use OTHER"
                          + ("" if set(roles) & set(CHAT_ROLES) else "".join(f" --for {r}" for r in roles)))
        with self._lock:
            for j in self._jobs:
                # (one from an address has no name until it was looked at)
                if not j.finished and j.kind == "model" and (same_model(j.model or j.what, model) or (
                        not j.model and (src := source.parse(j.what)) and source.matching(src, [model]))):
                    raise Problem(f"{model} is being installed.")
        left = next((d for n, d in partial().items() if same_model(n, model)), None)
        if left is None and catalog.build_of(model) and self.build_dir(model).is_dir():
            left = self.build_dir(model)  # (begun by a hearth that did not write down whose it is)
        files = [p for p in left.iterdir() if p.is_file()] if left else []
        for layer in {ln for p in files if p.name == _LAYERS for ln in p.read_text(encoding="utf-8").split()}:
            files += (self.models_dir() / "blobs").glob(f"{layer}-partial*")  # (a whole one may be another model's, too)
        rest = sum(p.stat().st_size for p in files)
        have = _named(_models(self.ollama().base_url), model)
        if have is not None:
            self._delete(model)
            _forget(have.get("digest", ""))
        elif left is None:
            raise Problem(f"{model} is not installed")
        if left:
            for p in files:
                p.unlink(missing_ok=True)
            shutil.rmtree(left)  # (says so if it can't)
            finished_with(left)
        return rest + int((have or {}).get("size") or 0)

    def _delete(self, model: str) -> None:
        try:  # a file that is loaded keeps its place on the disk
            httpx.post(f"{self.ollama().base_url}/api/generate", json={"model": model, "keep_alive": 0}, timeout=30.0)
        except httpx.HTTPError:
            pass
        r = httpx.request("DELETE", f"{self.ollama().base_url}/api/delete", json={"model": model}, timeout=60.0)
        if r.status_code == 404:
            raise Problem(f"{model} is not installed")
        if r.status_code >= 400:
            raise Problem(_error(r) or f"HTTP {r.status_code}")

    # ── voices ───────────────────────────────────────────────────────────────
    def _kokoro(self, job: Job) -> None:
        from . import kokoro_tts

        if not kokoro_tts.package_present():
            raise Problem("This hearth was installed without natural voices — run its installer again.")
        d = kokoro_tts.override_dir() or paths.voices_dir("kokoro")
        self._need_disk(400_000_000, d)
        job.message = "Downloading the natural voices…"
        for name, digest in kokoro_tts.FILES.items():
            fetch(kokoro_tts.RELEASE + name, d / name, digest, job)
        job.message = "Natural voices are ready."

    def _stt(self, job: Job) -> None:
        if not stt_possible():
            raise Problem("This hearth was installed without speech recognition — run its installer again.")
        d = paths.voices_dir("whisper") / WHISPER_SIZE
        self._need_disk(500_000_000, d)
        job.message = "Downloading speech recognition…"
        for name, digest in _WHISPER_FILES.items():
            fetch(_WHISPER + name, d / name, digest, job)
        job.message = "Speech recognition is ready."


def stt_possible() -> bool:
    from importlib.util import find_spec

    return find_spec("faster_whisper") is not None


def whisper_model(size: str) -> str:
    """What to load: hearth's own copy, or the size's name (a copy in Hugging
    Face's cache, from an earlier version, or a download)."""
    d = paths.voices_dir("whisper") / size
    return str(d) if (d / "model.bin").is_file() else size


def whisper_present(size: str) -> bool:
    return whisper_model(size) != size


# ── what was measured here, by the model's digest ─────────────────────────────

def _measured_path() -> Path:
    return paths.home() / "measured.json"


def _orders_path() -> Path:
    return paths.home() / "orders.json"


def _kept_in(p: Path) -> dict:
    try:
        d = json.loads(p.read_text())
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def _measured() -> dict:
    return _kept_in(_measured_path())


def _remember(digest: str, result: dict) -> None:
    if digest:
        _write_measured({**_measured(), digest: result})


def _forget(digest: str) -> None:
    if digest in (kept := _measured()):
        _write_measured({k: v for k, v in kept.items() if k != digest})


def _write_measured(data: dict) -> None:
    _write(_measured_path(), data)


def _write(p: Path, data: dict) -> None:
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=1))
        tmp.replace(p)
    except OSError:
        pass

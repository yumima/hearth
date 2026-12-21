"""A model from a web address: a Hugging Face repository, or a git one anywhere
else that keeps GGUF files in Git LFS.

An address becomes a recipe such as catalog.json has (provision.build): the
files, at one commit, each with its size and SHA-256 as published. Which of a
repository's files: the one the address names, else the largest that fits this
computer. Nothing of a repository is run, and nothing but the files chosen is
downloaded.
"""

from __future__ import annotations

import json
import os
import re
import struct
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote, unquote, urlsplit

import httpx

from . import catalog
from .hardware import Hardware

HF = "https://huggingface.co"
_HF_HOSTS = ("huggingface.co", "www.huggingface.co", "hf.co")
_GIT_PROTOCOLS = "https"  # (what git may use: never a local path or a helper program)
_TIMEOUT = httpx.Timeout(30.0, connect=10.0)
# The chat format and parser Ollama has for an architecture but does not choose by
# itself for a file that comes without them: it would use the file's template, and
# leave the thinking in the answer.
FORMATS = {"muse-glimmer": "glimmer", "qwen4exp": "qwen4", "nemotron_h_moe": "nemotron-3-nano"}
# The Ollama that first has a format; an older one would build the model and then not run it right.
SINCE = {"glimmer-1.5": "0.40.25"}
_VISION = "-vision"  # ends the name of one built with an image reader there is no room for
_USUAL = "Q4_K_M"  # beyond this size there is little to gain, and context to lose
_QUANT = re.compile(r"(?:^|[-_.])((?:UD-)?(?:I?Q\d+(?:_[A-Z0-9]+)*|TQ\d(?:_\d)?|BF16|F16|F32|FP16|MXFP4))$", re.I)
_PART = re.compile(r"-\d{5}-of-\d{5}$")
_NOT_MODELS = re.compile(r"(?:^|[-_.])(?:lora|adapter|imatrix|draft|dflash|mtp)(?:[-_.]|$)", re.I)


class Problem(Exception):
    """Said to the person as it is."""


@dataclass(frozen=True)
class Source:
    host: str        # "hf.co", "github.com"
    repo: str        # "owner/name", of a git host any path
    rev: str = ""    # a branch, tag or commit; "" the default branch
    file: str = ""   # one file of it, by its path
    tag: str = ""    # one file of it, by its quantisation

    @property
    def base(self) -> str:
        """The model's name in Ollama, without its tag: what Ollama itself calls
        one from Hugging Face, and the same for other hosts."""
        *owner, name = self.repo.split("/")
        owner = re.sub(r"[^\w-]", "-", "-".join(owner)) or "git"
        return f"{self.host}/{owner[:80]}/{name[:80]}"

    @property
    def suffix(self) -> str:
        """What a revision adds to the name: another one is another model."""
        return "" if self.rev in ("", "main", "master", "HEAD") else "-" + _clean(self.rev)[:40]

    @property
    def url(self) -> str:
        return f"{HF if self.host == 'hf.co' else 'https://' + self.host}/{self.repo}"


@dataclass(frozen=True)
class File:
    path: str
    size: int
    sha256: str
    url: str = ""    # "": asked of the repository's LFS server when it is time (its links expire)

    @property
    def stem(self) -> str:
        return self.path.rsplit("/", 1)[-1].removesuffix(".gguf")


# ── the address ───────────────────────────────────────────────────────────────

def parse(text: str) -> Source | None:
    """What the address names, or None if it is not one (a model's name)."""
    text = text.strip().removeprefix("git+")
    if m := re.fullmatch(r"(?:ssh://)?git@([\w.-]+)[:/](.+)", text):
        text = f"https://{m[1]}/{m[2]}"
    elif text.split("/", 1)[0].lower() in _HF_HOSTS:
        text = "https://" + text
    if "://" not in text:
        return None
    try:
        u = urlsplit(text)
        host, port = (u.hostname or "").lower(), u.port
    except ValueError:
        raise Problem(f"not an address: {text}") from None
    if u.scheme != "https" or not host or u.username or u.password:
        raise Problem("a model's address starts with https:// and has no user name or password in it")
    if port:
        host += f":{port}"
    path, tag = u.path.strip("/"), ""
    if ":" in path:
        path, tag = path.rsplit(":", 1)
        tag = unquote(tag)
    parts = [unquote(p) for p in path.split("/") if p]  # (split first: a branch may have a %2F in its name)
    if any(p in (".", "..") or (p.startswith("-") and p != "-") or not p.isprintable() for p in parts):
        raise Problem(f"not a repository's address: {text}")
    rev = file = ""
    if host in _HF_HOSTS:
        host = "hf.co"
        if parts[:1] == ["models"]:
            parts = parts[1:]
        if len(parts) < 2 or parts[0] in ("datasets", "spaces", "collections", "docs", "api"):
            raise Problem(f"not a model's page on Hugging Face: {text} (one is {HF}/OWNER/MODEL)")
        repo, rest = parts[:2], parts[2:]
    else:
        # /-/tree/… (GitLab), /tree/… (GitHub), /src/branch/… (Gitea, Codeberg)
        cut = next((i for i, p in enumerate(parts) if i >= 2 and p in ("-", "tree", "blob", "raw", "src", "media", "releases")),
                   len(parts))
        repo, rest = parts[:cut], [p for p in parts[cut:] if p != "-"]
        if rest[:1] in (["src"], ["raw"], ["media"]) and rest[1:2] and rest[1] in ("branch", "tag", "commit"):
            rest = ["tree", *rest[2:]]
        if len(repo) < 2 or rest[:1] == ["releases"] or (not rest and repo[-1].endswith(".gguf")):
            raise Problem(f"not a git repository's address: {text} (one is https://github.com/OWNER/NAME)")
    if rest and rest[0] in ("tree", "blob", "resolve", "raw", "src"):
        rev, inside = (rest[1] if len(rest) > 1 else ""), "/".join(rest[2:])
        if inside.endswith(".gguf"):
            file = inside
    repo[-1] = repo[-1].removesuffix(".git")
    if not repo[-1] or any("/" in p for p in repo) or ".." in rev.split("/"):
        raise Problem(f"not a repository's address: {text}")
    return Source(host, "/".join(repo), rev, file, tag)


def matching(src: Source, names: list[str]) -> list[str]:
    """Of the models here, those that came from the address."""
    base, tags = src.base.lower(), set()
    if src.file:  # (called by more of its path where two files have the same quantisation)
        tags = {_tag(src.file), _clean(File(src.file, 0, "").stem), _whole(src.file)}
    elif src.tag:
        tags = {src.tag, _tag(src.tag)}
    tags = {(t + src.suffix + v).lower() for t in tags for v in ("", _VISION)}
    out = []
    for n in names:
        name, _, tag = (n if ":" in n.rsplit("/", 1)[-1] else n + ":latest").lower().rpartition(":")
        name = re.sub(r"^huggingface\.co/", "hf.co/", name)  # (Ollama takes both for its name)
        if name == base and (tag in tags if tags else tag.removesuffix(_VISION).endswith(src.suffix.lower())):
            out.append(n)
    return out


def _parts(name: str) -> tuple[str, str]:
    """(what it is called where it is from, its tag)"""
    last, _, tag = name.rsplit("/", 1)[-1].partition(":")
    return last, tag or "latest"


def short(name: str, names: list[str]) -> str:
    """The name of a model from a web host, without the host and owner. With its tag
    where one of `names` is another version of it; whole where the short one could be
    taken for another model."""
    if name.count("/") < 2:
        return name
    last, tag = _parts(name)
    alike = [n for n in names if n != name and _parts(n)[0].lower() == last.lower()]
    if any(n.rsplit("/", 1)[0].lower() != name.rsplit("/", 1)[0].lower() for n in alike):
        return name
    return f"{last}:{tag}" if alike else last


def called(text: str, names: list[str]) -> list[str]:
    """Of the models here, the one that is shown as `text`; all the versions of one, if that is all it says."""
    text = text.lower()
    shown = {n: short(n, names) for n in names if short(n, names) != n}
    return ([n for n, s in shown.items() if text in (s.lower(), ":".join(_parts(n)).lower())]
            or [n for n in shown if text == _parts(n)[0].lower()])


# ── what a repository has ─────────────────────────────────────────────────────

def _hugging_face(src: Source) -> tuple[str, list[File], list[str]]:
    """(commit, its GGUF files, all its paths)"""
    r = httpx.get(f"{HF}/api/models/{src.repo}/revision/{quote(src.rev or 'main', safe='')}", params={"blobs": "true"},
                  timeout=_TIMEOUT, follow_redirects=True)
    if r.status_code in (401, 403, 404):
        raise Problem(f"Hugging Face shows no {src.repo}" + (f" at {src.rev}" if src.rev else "")
                      + ": the address is wrong, or the model is private.")
    if r.status_code != 200:
        raise Problem(f"Hugging Face answered HTTP {r.status_code} for {src.repo}")
    d = r.json()
    if d.get("gated"):
        raise Problem(f"{src.repo} is gated: its owner gives it only to accounts that asked. hearth uses no account; "
                      "look for a copy that is open.")
    root = f"{HF}/{d.get('id') or src.repo}/resolve/{d['sha']}/"
    paths = [s["rfilename"] for s in d.get("siblings") or []]
    return d["sha"], [File(s["rfilename"], int(s["lfs"].get("size") or s.get("size") or 0), s["lfs"]["sha256"],
                           root + quote(s["rfilename"]))
                      for s in d.get("siblings") or []
                      if s["rfilename"].endswith(".gguf") and (s.get("lfs") or {}).get("sha256")], paths


def _git(src: Source) -> tuple[str, list[File], list[str]]:
    """As above, of any git host: only the list of files and the LFS pointers are
    fetched. No credentials are used, and nothing is checked out."""
    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0", "GCM_INTERACTIVE": "never", "GIT_ALLOW_PROTOCOL": _GIT_PROTOCOLS,
           "GIT_NO_LAZY_FETCH": "1"}

    with tempfile.TemporaryDirectory(prefix="hearth-git-", ignore_cleanup_errors=True) as d:
        def git(*args: str) -> bytes:
            try:
                p = subprocess.run(["git", "-c", "credential.helper=", "-c", "core.askPass=", "-C", d, *args], env=env,
                                   stdin=subprocess.DEVNULL, capture_output=True, timeout=180)
            except FileNotFoundError:
                raise Problem("git is not installed: it is needed for a model that is not on Hugging Face") from None
            except subprocess.TimeoutExpired:
                raise Problem(f"{src.url} did not answer in time") from None
            if p.returncode:
                said = p.stderr.decode(errors="replace").strip().splitlines()
                raise Problem(f"git could not read {src.url}: {said[-1] if said else p.returncode} "
                              "(the address is wrong, or the repository is private)")
            return p.stdout

        git("init", "-q", "--bare")
        git("remote", "add", "origin", src.url)
        git("fetch", "-q", "--depth", "1", "--filter=blob:limit=2k", "origin", src.rev or "HEAD")
        commit = git("rev-parse", "FETCH_HEAD").decode().strip()
        # What was not fetched is no pointer, and stays where it is (an older git would get it when it is looked at).
        git("remote", "set-url", "origin", "none:")
        paths = [p.decode(errors="replace") for p in git("ls-tree", "-r", "-z", "--name-only", commit).split(b"\0") if p]
        files = []
        for p in paths:
            if p.endswith(".gguf"):
                try:
                    pointer = git("cat-file", "blob", f"{commit}:{p}").decode(errors="replace")
                except Problem:
                    continue
                oid = re.search(r"^oid sha256:([0-9a-f]{64})$", pointer, re.M)
                size = re.search(r"^size (\d+)$", pointer, re.M)
                if oid and size:
                    files.append(File(p, int(size[1]), oid[1]))
    return commit, files, paths


def link(repo_url: str, file: dict) -> tuple[str, dict]:
    """(address, headers) to download a recipe's file from now."""
    if file.get("url"):
        return file["url"], {}
    r = httpx.post(f"{repo_url}.git/info/lfs/objects/batch", timeout=_TIMEOUT, follow_redirects=True,
                   headers={"Accept": "application/vnd.git-lfs+json", "Content-Type": "application/vnd.git-lfs+json"},
                   content=json.dumps({"operation": "download", "transfers": ["basic"],
                                       "objects": [{"oid": file["sha256"], "size": file["size"]}]}))
    try:
        o = r.json()["objects"][0]
        got = o["actions"]["download"]
        return got["href"], dict(got.get("header") or {})
    except (ValueError, KeyError, IndexError, TypeError):
        raise Problem(f"{repo_url} does not give out {file['name']} (HTTP {r.status_code}): its Git LFS storage may be "
                      "used up, or the file gone") from None


# ── which file ────────────────────────────────────────────────────────────────

def _clean(text: str) -> str:
    return re.sub(r"[^\w.-]", "_", text).strip(".-")


def _whole(path: str) -> str:
    return _clean(path.removesuffix(".gguf"))[-80:].strip(".-")


def _tag(path: str) -> str:
    """What a file is called among its repository's: its quantisation, else its name."""
    if not path:
        return ""
    stem = path.rsplit("/", 1)[-1].removesuffix(".gguf")
    m = _QUANT.search(stem)
    return m[1] if m else _clean(stem)[:80] or "gguf"


def _header(url: str, headers: dict) -> dict:
    """The model's own description, from the start of its file. Without it the
    model would be built wrong, and not be repaired by asking again: so a failure
    is one."""
    why = ""
    for wait in (0, 1, 3):
        time.sleep(wait)
        try:
            with httpx.stream("GET", url, headers={**headers, "Range": "bytes=0-65535"}, timeout=_TIMEOUT,
                              follow_redirects=True) as r:
                if r.status_code in (200, 206):
                    data = b""
                    for chunk in r.iter_bytes(1 << 14):
                        data += chunk
                        if len(data) >= 65536:
                            break
                    return read_header(data)
                why = f"HTTP {r.status_code}"
        except httpx.HTTPError as e:
            why = str(e) or type(e).__name__
    raise Problem(f"The model's file could not be read ({why}). Try again.")


def read_header(data: bytes) -> dict:
    """A GGUF file's key-values, as far as `data` goes: its sizes come first, its
    vocabulary (megabytes) after them."""
    simple = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
    out: dict = {}
    at = 4

    def number(fmt: str):
        nonlocal at
        v = struct.unpack_from("<" + fmt, data, at)[0]
        at += struct.calcsize("<" + fmt)
        return v

    def text() -> str:
        nonlocal at
        n = number("Q")
        if n > len(data) - at:
            raise ValueError
        at += n
        return data[at - n:at].decode(errors="replace")

    def value(kind: int):
        if kind == 8:
            return text()
        if kind == 9:
            of, n = number("I"), number("Q")
            if of == 9 or n > len(data):
                raise ValueError
            return [value(of) for _ in range(n)]
        return number(simple[kind])

    if data[:4] != b"GGUF":
        return {}
    try:
        number("I"), number("Q")
        for _ in range(number("Q")):
            key = text()
            out[key] = value(number("I"))
    except (struct.error, ValueError, KeyError):
        pass  # the end of what there is
    return out


def shape(model: str, size: int, info: dict, extra: int = 0) -> catalog.Model:
    """A model hearth knows nothing of, as the catalog would describe it, from its
    own key-values (a file's, or Ollama's /api/show). kv_kib is an upper bound: a
    sliding window needs less. `extra`: bytes on the GPU beside its weights."""
    arch = info.get("general.architecture", "")

    def get(key: str):
        return info.get(f"{arch}.{key}")

    def total(v, layers: int) -> int:  # one number for all the layers, or one each
        return sum(x for x in v if isinstance(x, int)) if isinstance(v, list) else int(v or 0) * layers

    layers, heads = int(get("block_count") or 0), get("attention.head_count")
    own = get("attention.head_count_kv")
    kv_heads = total(heads if own is None and f"{arch}.attention.head_count_kv" not in info else own, layers)
    most = max(heads) if isinstance(heads, list) and heads else heads
    each = int(get("embedding_length") or 0) // most if isinstance(most, int) and most else 0
    per_token = kv_heads * (int(get("attention.key_length") or each) + int(get("attention.value_length") or each))
    weights = (size + extra) >> 20
    return catalog.Model(
        model=model, title=model, quality=0, download=size + extra, weights_mib=weights,
        kv_kib=per_token * 1.0625 / 1024 or 40.0,  # (q8_0: 34 bytes for 32)
        max_context=int(get("context_length") or 0) or max(catalog.CONTEXT_STEPS), digest="", license="",
        # Of a mixture of experts nearly all is experts: 87% and 94% in the catalog's.
        experts_mib=int((size >> 20) * 0.85) if get("expert_count") else 0)


def format_of(arch: str, name: str, template: str = "") -> dict:
    """The chat format and parser a recipe gives a model of this architecture; {} if
    Ollama finds them itself. `name`: where it is from, as a file does not say which
    Glimmer it is (its chat template does, but comes after megabytes of vocabulary)."""
    fmt = FORMATS.get(arch, "")
    if fmt == "glimmer" and (re.search(r"glimmer[-_. ]?1[._]5", name, re.I) or "reasoning_effort_map" in template):
        return {"renderer": "glimmer-1.5", "parser": "glimmer"}
    return {"renderer": fmt, "parser": fmt} if fmt else {}


def room(m: catalog.Model, hw: Hardware) -> int:
    """The context it can have here at a usable speed, 0 for none."""
    g = hw.best_gpu()
    if g is not None:
        context = catalog.context_in(m, g.vram_mib)
        return context if context >= catalog.LEAST_CONTEXT else catalog.split_context(m, g, hw.ram_total_mib or 0)
    fits = m.weights_mib <= 5500 and m.weights_mib * 1.15 + catalog._CPU_SPARE_MIB <= (hw.ram_total_mib or 0)
    return min(8192, m.max_context) if fits else 0


def resolve(src: Source, hw: Hardware, vision: bool = False) -> dict:
    """The recipe for the model at the address: as catalog.json's, with its name
    ("model"), and what was chosen in a sentence or two ("note")."""
    commit, files, paths = (_hugging_face if src.host == "hf.co" else _git)(src)
    projectors = [f for f in files if "mmproj" in f.stem.lower()]
    models = [f for f in files if f not in projectors]
    named = [f for f in models if not _PART.search(f.stem)]  # what may be asked for by name
    whole = [f for f in named if not _NOT_MODELS.search(f.stem)] or named
    if not whole:
        if models:
            raise Problem(f"{src.url} has its model only in parts (…-00001-of-0000N.gguf), which hearth can't put together.")
        if any(p.endswith(".gguf") for p in paths):
            raise Problem(f"{src.url} has no GGUF model in it that hearth can use: only image readers, or files "
                          "that are not in Git LFS.")
        why = f"{src.url} has no GGUF files, which is what Ollama runs."
        if src.host == "hf.co" and any(p.endswith(".safetensors") for p in paths):
            why += f" Versions of it that are GGUF: {HF}/models?other=base_model:quantized:{src.repo}"
        raise Problem(why)

    quants, stems = [_tag(f.path) for f in named], [_clean(f.stem) for f in named]
    twice = {n for n in (_tag(f.path) for f in whole) if [_tag(f.path) for f in whole].count(n) > 1}
    tags = {f: q if quants.count(q) == 1 else s[:80] if stems.count(s) == 1 else _whole(f.path)
            for f, q, s in zip(named, quants, stems)}
    listed = ", ".join(tags[f] for f in sorted(whole, key=lambda f: -f.size))

    def reads_for(f: File) -> File | None:
        """The model's image reader: of several models' ones, its own or none.
        BF16 is the one for a GPU."""
        def whose(x: File) -> str:
            return re.sub(r"[-_.]+", "-", re.sub("mmproj", "", _QUANT.sub("", x.stem), flags=re.I)).strip("-").lower()
        of = projectors
        if len({whose(x) for x in of}) > 1:
            of = ([x for x in of if whose(x) == whose(f)]
                  or [x for x in of if x.path.rpartition("/")[0] == f.path.rpartition("/")[0]])
            if len({whose(x) for x in of}) > 1:
                return None
        return min(of, key=lambda x: next((i for i, q in enumerate(("bf16", "f16")) if x.stem.lower().endswith(q)), 2),
                   default=None)

    wanted = src.tag
    if wanted.lower().endswith(_VISION):
        wanted, vision = wanted[:-len(_VISION)], True
    if src.suffix and wanted.lower().endswith(src.suffix.lower()):
        wanted = wanted[:-len(src.suffix)]
    if src.file:
        chosen = next((f for f in named if f.path == src.file), None)
        if chosen is None:
            raise Problem(f"{src.file} is not a model hearth can install from {src.url}. There is: {listed}")
    elif wanted:
        chosen = next((f for f in named if wanted.lower() in (tags[f].lower(), f.stem.lower())), None)
        if chosen is None:
            raise Problem(f"{src.url} has no {wanted}. There is: {listed}")
    elif twice:
        raise Problem(f"{src.url} has more than one model. Say which, after a colon: {src.url}:NAME, NAME one of {listed}")
    else:
        chosen = None

    first = chosen or whole[0]
    info = _header(*link(src.url, {"name": first.path, "sha256": first.sha256, "size": first.size, "url": first.url}))
    if info.get("general.type", "model") != "model":
        raise Problem(f"{first.path} is not a model but {info['general.type']!r} for one: Ollama can't run it by itself.")

    def context(f: File, with_reader: bool) -> int:
        reader = reads_for(f)
        return room(shape("", f.size, info, reader.size if with_reader and reader else 0), hw)

    note = ""
    if chosen is None and len(whole) == 1:
        chosen = whole[0]
    elif chosen is None:
        usual = next((f.size for f in whole if tags[f].upper().removeprefix("UD-") == _USUAL), None)
        among = [f for f in sorted(whole, key=lambda f: (-f.size, tags[f].upper() != _USUAL))
                 if (f.size <= usual if usual else not re.search(r"F16|F32|FP16", tags[f], re.I))] or whole
        for least in (catalog.GOOD_CONTEXT, catalog.LEAST_CONTEXT):
            chosen = chosen or next((f for f in among if context(f, vision) >= least and (reads_for(f) or not vision)), None)
        if chosen is None:
            small = min(whole, key=lambda f: f.size)
            reader = reads_for(small)
            if vision and reader is None:
                raise Problem(f"{src.url} has no image reader (mmproj) for --vision.")
            raise Problem(f"Nothing in {src.url} fits this computer at a usable speed"
                          + (" together with its image reader" if vision else "") + f": the smallest, {tags[small]}, is "
                          f"{(small.size + (reader.size if vision and reader else 0)) / 1e9:.1f} GB. To install one all "
                          f"the same, name it: {src.url}:{tags[small]}. There is: {listed}")
        note = f"{tags[chosen]} was chosen of its {len(whole)} files, for this computer; another: {src.url}:NAME, NAME one of {listed}."
    reader = reads_for(chosen)
    if vision and reader is None:
        raise Problem(f"{src.url} has no image reader (mmproj) of {tags[chosen]}'s for --vision.")
    fits = reader is not None and context(chosen, True) >= min(catalog.GOOD_CONTEXT, context(chosen, False) or 1)
    with_reader = vision or fits
    if projectors and reader is None:
        note += " It is text only: which of the image readers there is its own can't be told."
    elif reader is not None and not with_reader:
        note += (f" It is text only: its image reader ({reader.size / 1e9:.1f} GB) would not leave it room here "
                 "(--vision installs it all the same).")

    def entry(f: File) -> dict:
        name = re.sub(r"[^\w.-]", "_", f.path.rsplit("/", 1)[-1]).lstrip(".-")
        return {"name": name, "sha256": f.sha256, "size": f.size, "url": f.url}

    return {"model": f"{src.base}:{tags[chosen]}{src.suffix}{_VISION if vision and not fits else ''}", "repo": src.url, "commit": commit, "note": note.strip(),
            "files": [entry(chosen), *([entry(reader)] if with_reader and reader else [])],
            **format_of(info.get("general.architecture", ""), f"{src.repo}/{chosen.path}")}

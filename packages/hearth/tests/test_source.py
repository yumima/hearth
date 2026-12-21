"""A model from a web address: what is an address, which file of a repository is
taken, and installing, using and purging it — against stand-ins for Hugging Face,
a Git LFS server and Ollama."""

from __future__ import annotations

import hashlib
import json
import struct
import subprocess

import httpx
import pytest

from hearth import catalog, provision, source
from hearth import config as cfgmod
from hearth.source import File, Problem, Source, matching, parse, resolve

from .test_provision import EMBED, GOOD_HW, SPLIT_HW, _do, _Files, files, ollama, prov  # noqa: F401 (fixtures)

MUSE = "https://huggingface.co/AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF"
NAME = "hf.co/AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF"
COMMIT = "8ef2a4b676103e8541a885c86f28203a9b0e49d4"
# The repository's own files and sizes (2026-12-20).
SIZES = {"IQ2_M": 9845178816, "IQ2_XXS": 7955190976, "Q2_K": 10686723520, "IQ4_XS": 15218454464,
         "Q4_K_M": 16935316192, "Q8_0": 29612982752, "LoRA": 8624800}


# ── the address ───────────────────────────────────────────────────────────────

@pytest.mark.parametrize("text, want", [
    (MUSE, Source("hf.co", "AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF")),
    (MUSE + "/", Source("hf.co", "AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF")),
    ("https://huggingface.co/a/b/tree/main", Source("hf.co", "a/b", "main")),
    ("https://huggingface.co/a/b/blob/main/x-Q4_K_M.gguf", Source("hf.co", "a/b", "main", "x-Q4_K_M.gguf")),
    ("https://huggingface.co/a/b/resolve/v1/d/x.gguf?download=true", Source("hf.co", "a/b", "v1", "d/x.gguf")),
    ("https://huggingface.co/a/b:Q5_K_M", Source("hf.co", "a/b", tag="Q5_K_M")),
    ("hf.co/a/b:Q5_K_M", Source("hf.co", "a/b", tag="Q5_K_M")),
    ("huggingface.co/a/b", Source("hf.co", "a/b")),
    ("git@hf.co:a/b.git", Source("hf.co", "a/b")),
    ("https://github.com/o/r.git", Source("github.com", "o/r")),
    ("git+https://github.com/o/r", Source("github.com", "o/r")),
    ("git@github.com:o/r.git", Source("github.com", "o/r")),
    ("https://github.com/o/r/blob/dev/m/x.gguf", Source("github.com", "o/r", "dev", "m/x.gguf")),
    ("https://gitlab.com/g/s/r/-/tree/main", Source("gitlab.com", "g/s/r", "main")),
    ("https://codeberg.org/o/r/raw/branch/main/x.gguf", Source("codeberg.org", "o/r", "main", "x.gguf")),
    ("https://codeberg.org/o/r/media/branch/main/x.gguf", Source("codeberg.org", "o/r", "main", "x.gguf")),
    ("https://huggingface.co/a/b/tree/refs%2Fpr%2F1", Source("hf.co", "a/b", "refs/pr/1")),
    ("https://codeberg.org/o/r/src/branch/main/x.gguf", Source("codeberg.org", "o/r", "main", "x.gguf")),
])
def test_what_an_address_names(text, want):
    assert parse(text) == want


@pytest.mark.parametrize("name", ["qwen3.5:9b", "somebody/elses:1b", "nomic-embed-text", "", "registry.example/a/b:c"])
def test_a_name_is_no_address(name):
    assert parse(name) is None


@pytest.mark.parametrize("text", [
    "http://huggingface.co/a/b", "file:///etc/passwd", "ext::sh -c x://y", "https://user:pw@github.com/o/r",
    "https://huggingface.co/datasets/a/b", "https://huggingface.co/a", "https://github.com/o",
    "https://github.com/--upload-pack=x/r", "https://github.com/o/r/tree/--output=x", "https://github.com/o/../r",
    "https://github.com/o/r/releases/download/v1/x.gguf", "https://example.com/models/x.gguf"])
def test_what_is_refused(text):
    with pytest.raises(Problem):
        parse(text)


def test_names_in_ollama_and_back():
    assert parse(MUSE).base == NAME
    assert parse("https://gitlab.com/g.x/s/r").base == "gitlab.com/g-x-s/r"  # Ollama takes three parts, no dot in the second
    here = [NAME + ":IQ2_M", NAME + ":Q4_K_M", "hf.co/AtomicChat/Muse:Q4_K_M", "qwen3.5:9b"]
    assert matching(parse(MUSE), here) == here[:2]
    assert matching(parse(MUSE.lower() + ":q4_k_m"), here) == [here[1]]
    assert matching(parse(MUSE + "/blob/main/Muse-Glimmer-1.5-30B-Uncensored-IQ2_M.gguf"), here) == [here[0]]
    assert matching(parse(MUSE + ":Q8_0"), here) == []
    assert matching(parse(MUSE + ":Muse-Glimmer-1.5-30B-Uncensored-IQ2_M"), here) == [here[0]]
    assert matching(parse(MUSE + "/tree/v2"), here) == []  # another revision is another model
    assert matching(parse(MUSE + "/tree/v2"), [NAME + ":IQ2_M-v2"]) == [NAME + ":IQ2_M-v2"]
    assert matching(parse("https://huggingface.co/a/b"), ["hf.co/a/b"]) == ["hf.co/a/b"]  # as the setup page lists :latest
    assert matching(parse("hf.co/a/b:latest"), ["hf.co/a/b:latest"]) == ["hf.co/a/b:latest"]
    assert matching(parse(MUSE), ["huggingface.co/AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF:latest"])  # Ollama takes both


def test_short_names():
    one, two, other = "hf.co/o/M-GGUF:Q4_K_M", "hf.co/o/M-GGUF:IQ2_M", "hf.co/p/m-gguf:Q4_K_M"
    assert source.short(one, [one, "qwen3.5:9b"]) == "M-GGUF" and source.short("x/m:1b", ["x/m:1b"]) == "x/m:1b"
    assert [source.short(n, [one, two]) for n in (one, two)] == ["M-GGUF:Q4_K_M", "M-GGUF:IQ2_M"]
    assert [source.short(n, [one, two, other]) for n in (one, other)] == [one, other]  # two owners': neither is short
    here = [one, two, "hf.co/o/N:latest", "qwen3.5:9b"]
    for n in here[:3]:  # what is shown is what can be said
        assert source.called(source.short(n, here), here) == [n]
    assert source.called("m-gguf", here) == [one, two] and source.called("M", here) == []
    assert source.called("m:latest", ["hf.co/o/M", "hf.co/o/M:Q4"]) == ["hf.co/o/M"]  # as the setup page lists :latest
    # never another model than the one that is meant
    for theirs in ("x/qwen3.5:4b", "hf.co/o/qwen3.5:4b"):
        for said in ("qwen3.5", "qwen3.5:4b"):
            assert source.called(said, ["qwen3.5:9b", theirs]) == []


# ── which file ────────────────────────────────────────────────────────────────

def _gguf(**kv) -> bytes:
    """The start of a GGUF file with these key-values, then a vocabulary cut short."""
    def text(s):
        return struct.pack("<Q", len(s.encode())) + s.encode()
    out = b"GGUF" + struct.pack("<IQQ", 3, 0, len(kv) + 1)
    for k, v in kv.items():
        out += text(k.replace("__", "."))
        if isinstance(v, str):
            out += struct.pack("<I", 8) + text(v)
        elif isinstance(v, list):
            out += struct.pack("<IIQ", 9, 4, len(v)) + b"".join(struct.pack("<I", x) for x in v)
        else:
            out += struct.pack("<II", 4, v)
    return out + text("tokenizer.ggml.tokens") + struct.pack("<IIQ", 9, 8, 200_000) + text("a")


def _dense(arch="muse-glimmer", **more):
    return {"general.architecture": arch, **{f"{arch}.{k}": v for k, v in {
        "block_count": 52, "context_length": 1048576, "embedding_length": 6656, "attention.head_count": 32,
        "attention.head_count_kv": 2, "attention.key_length": 128, "attention.value_length": 128, **more}.items()}}


def test_a_files_description_is_read_as_far_as_it_goes():
    info = source.read_header(_gguf(general__architecture="m", m__block_count=4, m__heads=[1, 2]))
    assert info == {"general.architecture": "m", "m.block_count": 4, "m.heads": [1, 2]}
    assert source.read_header(b"<html>") == {} and source.read_header(b"GGUF") == {}
    m = source.shape("m", 9845178816, _dense())
    assert m.weights_mib == 9389 and 27 < m.kv_kib < 28 and m.max_context == 1048576 and not m.experts_mib
    assert source.shape("m", 1 << 30, {}).kv_kib == 40.0  # nothing known: a middling one
    each = source.shape("m", 1 << 30, _dense(**{"attention.head_count_kv": [2, 0] * 26}))
    assert abs(each.kv_kib - m.kv_kib / 2) < 0.01


@pytest.fixture
def hub(monkeypatch):
    """Hugging Face with one repository: `hub.files` path → size, `hub.info` their header."""
    class Hub:
        files = {**{f"Muse-Glimmer-1.5-30B-Uncensored-{k}.gguf": v for k, v in SIZES.items()},
                 "mmproj-Muse-BF16.gguf": 3852786720, "mmproj-Muse-F16.gguf": 3849174048}
        others = ["README.md"]
        info = _dense()
        gated = False
        asked: list = []

    def get(url, **kw):
        Hub.asked.append(url)
        if "/AtomicChat/" not in url:
            return httpx.Response(401, json={"error": "Invalid username or password."})
        return httpx.Response(200, json={"sha": COMMIT, "id": NAME[6:], "gated": Hub.gated, "siblings": [
            *({"rfilename": p, "size": n, "lfs": {"sha256": hashlib.sha256(p.encode()).hexdigest(), "size": n}}
              for p, n in Hub.files.items()), *({"rfilename": p, "size": 9} for p in Hub.others)]})

    Hub.asked = []
    monkeypatch.setattr(source.httpx, "get", get)
    monkeypatch.setattr(source, "_header", lambda url, headers: Hub.info)
    return Hub


def test_the_largest_file_that_fits_is_taken_at_one_commit(hub):
    r = resolve(parse(MUSE), GOOD_HW)
    assert r["model"] == NAME + ":IQ2_M"  # 12 GB: Q2_K would leave less than 16K of context
    assert [f["name"] for f in r["files"]] == ["Muse-Glimmer-1.5-30B-Uncensored-IQ2_M.gguf"]
    assert f"/resolve/{COMMIT}/" in r["files"][0]["url"] and len(r["files"][0]["sha256"]) == 64
    assert (r["renderer"], r["parser"]) == ("glimmer-1.5", "glimmer")
    assert "Q8_0" in r["note"] and "LoRA" not in r["note"] and "text only" in r["note"] and "--vision" in r["note"]


def test_a_big_gpu_gets_the_usual_size_and_the_image_reader(hub):
    from dataclasses import replace
    big = replace(GOOD_HW, gpus=[replace(GOOD_HW.gpus[0], vram_mib=48000)])
    r = resolve(parse(MUSE), big)
    assert r["model"].endswith(":Q4_K_M") and [f["name"] for f in r["files"]][1] == "mmproj-Muse-BF16.gguf"
    hub.files = {"m-Q4_K_L.gguf": 100_000_000, "m-Q4_K_M.gguf": 100_000_000, "m-f16.gguf": 200_000_000}
    assert resolve(parse(MUSE), big)["model"].endswith(":Q4_K_M")


def test_one_that_was_named_is_taken_whether_it_fits_or_not(hub):
    assert resolve(parse(MUSE + ":q8_0"), GOOD_HW)["model"].endswith(":Q8_0")
    by_file = resolve(parse(MUSE + "/blob/main/Muse-Glimmer-1.5-30B-Uncensored-IQ4_XS.gguf"), GOOD_HW)
    assert by_file["model"].endswith(":IQ4_XS")
    forced = resolve(parse(MUSE + ":IQ2_XXS"), GOOD_HW, vision=True)  # a model of its own: the text one is not replaced
    assert len(forced["files"]) == 2 and forced["model"].endswith(":IQ2_XXS-vision")
    assert resolve(parse(forced["model"]), GOOD_HW)["files"] == forced["files"]
    assert resolve(parse(MUSE + "/tree/v2"), GOOD_HW)["model"].endswith(":IQ2_M-v2")
    with pytest.raises(Problem, match="has no Q9.*IQ2_M"):
        resolve(parse(MUSE + ":Q9"), GOOD_HW)
    with pytest.raises(Problem, match="image reader.*IQ2_XXS"):  # none fits with it: said, with the way to go on
        resolve(parse(MUSE), GOOD_HW, vision=True)


def test_a_mixture_of_experts_may_be_larger_than_the_gpu(hub):
    hub.info = _dense(expert_count=16)
    assert resolve(parse(MUSE), SPLIT_HW)["model"].endswith(":Q4_K_M")


def test_repositories_with_nothing_to_install(hub):
    hub.files, hub.others = {}, ["model.safetensors"]
    with pytest.raises(Problem, match="no GGUF files.*base_model:quantized:AtomicChat"):
        resolve(parse(MUSE), GOOD_HW)
    hub.files = {"m-Q8_0-00001-of-00002.gguf": 9, "m-Q8_0-00002-of-00002.gguf": 9}
    with pytest.raises(Problem, match="only in parts"):
        resolve(parse(MUSE), GOOD_HW)
    hub.files = {"a-Q4_K_M.gguf": 9, "b-Q4_K_M.gguf": 9}
    with pytest.raises(Problem, match="more than one model.*a-Q4_K_M"):
        resolve(parse(MUSE), GOOD_HW)
    assert resolve(parse(MUSE + ":b-Q4_K_M"), GOOD_HW)["model"].endswith(":b-Q4_K_M")
    hub.files = {"one/m-Q4_K_M.gguf": 9, "two/m-Q4_K_M.gguf": 9}
    second = resolve(parse(MUSE + "/blob/main/two/m-Q4_K_M.gguf"), GOOD_HW)["model"]
    assert second.endswith(":two_m-Q4_K_M") and matching(parse(MUSE + "/blob/main/one/m-Q4_K_M.gguf"), [second]) == []
    hub.files = {"Foo-MTP-Q4_K_M.gguf": 9}  # a word in its name does not make it none
    assert resolve(parse(MUSE), GOOD_HW)["model"].endswith(":Q4_K_M")
    hub.info = {"general.type": "adapter"}
    with pytest.raises(Problem, match="adapter"):
        resolve(parse(MUSE), GOOD_HW)
    hub.gated = "manual"
    with pytest.raises(Problem, match="gated"):
        resolve(parse(MUSE), GOOD_HW)
    with pytest.raises(Problem, match="private"):
        resolve(parse("https://huggingface.co/nobody/none"), GOOD_HW)


def test_the_image_reader_is_the_models_own(hub):
    hub.files = {"a-Q4_K_M.gguf": 9, "b-Q4_K_M.gguf": 9, "mmproj-a-F16.gguf": 9, "mmproj-b-F16.gguf": 9, "c-Q4_K_M.gguf": 9}
    assert [f["name"] for f in resolve(parse(MUSE + ":b-Q4_K_M"), GOOD_HW)["files"]] == ["b-Q4_K_M.gguf", "mmproj-b-F16.gguf"]
    other = resolve(parse(MUSE + ":c-Q4_K_M"), GOOD_HW)
    assert len(other["files"]) == 1 and "can't be told" in other["note"]


def test_a_header_that_cannot_be_read_is_an_error(monkeypatch):
    tried = []
    monkeypatch.setattr(source.time, "sleep", lambda s: None)
    monkeypatch.setattr(source.httpx, "stream", lambda *a, **k: tried.append(1) or (_ for _ in ()).throw(httpx.ReadTimeout("slow")))
    with pytest.raises(Problem, match="could not be read"):
        source._header("https://x/m.gguf", {})
    assert len(tried) == 3


def test_the_formats_of_the_catalogs_builds_are_known():
    assert {m.build["renderer"] for m in catalog.chat_models() if m.build} <= set(source.FORMATS.values())


# ── any git host ──────────────────────────────────────────────────────────────

def test_a_git_repository_by_its_lfs_pointers(tmp_path, monkeypatch):
    """A real git, on a repository of this computer in the place of a host's."""
    repo = tmp_path / "o" / "r"
    repo.mkdir(parents=True)

    def git(*a):
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.com", "-c", "core.hooksPath=/none", "-C", str(repo), *a],
                       check=True, capture_output=True)
    git("init", "-q", "-b", "main")
    git("config", "uploadpack.allowFilter", "true")
    (repo / "sub").mkdir()
    (repo / "sub" / "m-Q4_K_M.gguf").write_text(
        f"version https://git-lfs.github.com/spec/v1\noid sha256:{'a' * 64}\nsize 5000000\n")
    (repo / "not-in-lfs-Q8_0.gguf").write_bytes(b"GGUF" + b"\0" * 5000)
    (repo / "main.py").write_text("raise SystemExit('never run')")
    git("add", ".")
    git("commit", "-q", "-m", "x")
    monkeypatch.setattr(Source, "url", property(lambda self: tmp_path.as_uri() + "/" + self.repo))
    monkeypatch.setattr(source, "_GIT_PROTOCOLS", "file")
    for rev in ("", "main"):
        commit, found, paths = source._git(Source("git.example", "o/r", rev))
        assert found == [File("sub/m-Q4_K_M.gguf", 5000000, "a" * 64)] and len(commit) == 40 and "main.py" in paths
    with pytest.raises(Problem, match="could not read"):
        source._git(Source("git.example", "o/r", "no-such-branch"))
    monkeypatch.setattr(source, "_GIT_PROTOCOLS", "https")
    with pytest.raises(Problem, match="could not read"):  # only over https, whatever the address came to
        source._git(Source("git.example", "o/r"))


def test_the_lfs_server_is_asked_when_it_is_time(monkeypatch):
    asked = []

    def post(url, **kw):
        asked.append((url, json.loads(kw["content"])["objects"]))
        return httpx.Response(200, json={"objects": [{"actions": {"download": {"href": "https://cdn/x", "header": {"A": "b"}}}}]})
    monkeypatch.setattr(source.httpx, "post", post)
    f = {"name": "m.gguf", "sha256": "a" * 64, "size": 7, "url": ""}
    assert source.link("https://github.com/o/r", f) == ("https://cdn/x", {"A": "b"})
    assert asked == [("https://github.com/o/r.git/info/lfs/objects/batch", [{"oid": "a" * 64, "size": 7}])]
    assert source.link("", {**f, "url": "https://direct"}) == ("https://direct", {}) and len(asked) == 1
    monkeypatch.setattr(source.httpx, "post", lambda *a, **k: httpx.Response(
        200, json={"objects": [{"error": {"code": 404, "message": "gone"}}]}))
    with pytest.raises(Problem, match="m.gguf"):
        source.link("https://github.com/o/r", f)


# ── installed, used, purged ───────────────────────────────────────────────────

@pytest.fixture
def recipe(files, monkeypatch):  # noqa: F811
    r = {"model": NAME + ":IQ2_M", "repo": MUSE, "commit": COMMIT, "note": "IQ2_M was chosen.", "renderer": "glimmer-1.5", "parser": "glimmer",
         "files": [{"name": "m.gguf", "sha256": hashlib.sha256(_Files.data).hexdigest(), "size": len(_Files.data), "url": files}]}
    monkeypatch.setattr(source, "resolve", lambda src, hw, vision=False: r)
    return r


def test_installed_from_an_address_then_used_by_name_and_purged(prov, ollama, recipe):  # noqa: F811
    job = _do(prov, what=MUSE)
    name = NAME + ":IQ2_M"
    assert job.stage == "done", job.message
    assert name in job.message and "IQ2_M was chosen" in job.message and job.as_dict()["model"] == name
    assert ollama.pulled == [EMBED] and ollama.created[0]["renderer"] == "glimmer-1.5"
    assert prov.cfg.roles["primary_chat"].model == name
    with pytest.raises(Problem, match="hearth model use OTHER"):
        prov.remove(name)
    # another one is used, then this one again: by its name, and by its address, with nothing downloaded
    assert _do(prov, what="qwen3.5:9b").stage == "done"
    for what in (name, MUSE):
        assert _do(prov, what=what).stage == "done" and prov.cfg.roles["coding"].model == name
        assert _do(prov, what="qwen3.5:9b").stage == "done"
    assert len(ollama.created) == 1
    assert provision._measured().keys() == {ollama.models[name], ollama.models["qwen3.5:9b"]}
    digest = ollama.models[name]
    assert prov.remove(name) > 0
    assert name not in ollama.models and digest not in provision._measured() and provision._measured()
    assert not provision.build_dir(name).parent.exists()  # nothing unfinished: no folder for it


def test_an_image_reader_ollama_does_not_know_is_left_out(prov, ollama, monkeypatch):  # noqa: F811
    name, gguf, reader = "huggingface.co/o/M-GGUF:latest", "a" * 64, "b" * 64
    ollama.models[name], ollama.blobs = "d" * 64, {f"sha256:{gguf}": 1}
    ollama.chat_error = "load_hparams: unknown projector type: muse-glimmer-1.5"

    def about(base, model):
        whole = not ollama.created
        ollama.chat_error = ollama.chat_error if whole else ""
        return {"capabilities": ["completion", *(["vision"] if whole else [])], "model_info": {"general.architecture": "muse-glimmer"},
                "template": "{%- set tools = tools -%}", "system": "Be brief.", "parser": "own",
                "parameters": 'temperature    0.7\nstop           "<|a b|>"\nstop           "<|c|>"',
                "modelfile": f"# FROM x\nTEMPLATE {{{{ .Prompt }}}}\nFROM /m/blobs/sha256-{gguf}\n" + (f"FROM /m/blobs/sha256-{reader}\n" if whole else "")}
    monkeypatch.setattr(provision, "about", about)
    job = _do(prov, what=name, vision=True)  # asked for with it
    assert job.stage == "failed" and "projector" in job.message and not ollama.created
    job = _do(prov, what=name)
    assert job.stage == "done" and "text only" in job.message
    assert ollama.created == [{"model": name, "files": {"model.gguf": f"sha256:{gguf}"}, "stream": False,
                               "renderer": "glimmer", "parser": "own", "system": "Be brief.",
                               "parameters": {"temperature": 0.7, "stop": ["<|a b|>", "<|c|>"]}}]
    job = _do(prov, what=name, vision=True)  # not said to be ready with what it has not
    assert job.stage == "failed" and "without an image reader" in job.message
    assert ollama.pulled == [EMBED] and prov.cfg.roles["primary_chat"].model == name
    assert prov.cfg.roles["vision"].model != name if "vision" in prov.cfg.roles else True


def test_each_glimmer_has_the_format_of_its_version():
    old, new = {"renderer": "glimmer", "parser": "glimmer"}, {"renderer": "glimmer-1.5", "parser": "glimmer"}
    for name, template, want in ((MUSE, "", new), ("o/muse_glimmer_1.5-GGUF", "", new), ("o/Muse-Glimmer-30B", "", old),
                                 ("mine", "{%- set reasoning_effort_map = {} -%}", new), ("o/Glimmer-15B", "", old)):
        assert source.format_of("muse-glimmer", name, template) == want, name
    assert source.format_of("qwen4exp", "Glimmer-1.5") == {"renderer": "qwen4", "parser": "qwen4"}
    assert source.format_of("llama", MUSE) == {}


def test_a_drafter_beside_the_models_is_not_one_of_them(hub):
    hub.files = {**hub.files, "dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf": 2959526912, "dflash-Muse-Glimmer-1.5-30B-Q4_0.gguf": 1573620736}
    try:
        r = resolve(parse(MUSE), GOOD_HW)
    finally:
        hub.files = {k: v for k, v in hub.files.items() if "dflash" not in k}
    assert r["model"] == NAME + ":IQ2_M" and "dflash" not in r["note"]


def test_a_format_an_older_ollama_has_not_is_said_before_the_download(prov, ollama, recipe):  # noqa: F811
    ollama.version = "0.40.21"
    job = _do(prov, what=MUSE)
    assert job.stage == "failed" and "needs Ollama 0.40.25" in job.message and "hearth update ollama" in job.message
    assert not ollama.created and not ollama.blobs
    ollama.version = "0.40.25"
    assert _do(prov, what=MUSE).stage == "done"


def test_a_glimmer_built_with_the_format_before_gets_its_own(prov, ollama, monkeypatch):  # noqa: F811
    name = NAME + ":Q4_K_M"
    ollama.models[name] = "d" * 64
    monkeypatch.setattr(provision, "about", lambda base, model: {
        "renderer": ollama.created[-1]["renderer"] if ollama.created else "glimmer", "parser": "glimmer",
        "capabilities": ["completion"], "model_info": {"general.architecture": "muse-glimmer"}})
    ollama.version = "0.40.21"
    assert "needs Ollama 0.40.25" in _do(prov, what=name).message and not ollama.created
    ollama.version = "0.40.25"
    for _ in range(2):  # once is enough
        assert _do(prov, what=name).stage == "done"
    assert ollama.created == [{"model": name, "from": name, "stream": False, "renderer": "glimmer-1.5", "parser": "glimmer"}]


def test_what_is_left_of_a_stopped_download_is_purged(prov, ollama, recipe):  # noqa: F811
    recipe["files"].append({"name": "gone.gguf", "sha256": "0" * 64, "size": 5, "url": recipe["files"][0]["url"]})
    assert _do(prov, what=MUSE).stage == "failed"
    name = NAME + ":IQ2_M"
    assert list(provision.partial()) == [name] and prov.state()["partial"] == [name]
    assert (provision.build_dir(name) / "m.gguf").is_file()
    assert prov.remove(name) >= len(_Files.data)
    assert not provision.build_dir(name).exists()
    with pytest.raises(Problem, match="not installed"):
        prov.remove(name)


def test_what_ollama_says_of_it_decides_how_it_is_run(prov, ollama, monkeypatch):  # noqa: F811
    known = {"capabilities": ["completion", "vision"], "model_info": _dense(context_length=12288)}
    monkeypatch.setattr(provision, "about", lambda base, model: known)
    assert _do(prov, what="new:1b").stage == "done"
    assert prov.cfg.roles["vision"].model == "new:1b" and prov.cfg.roles["primary_chat"].context == 12288
    known["capabilities"] = ["embedding"]
    job = _do(prov, what="embedder:1b")
    assert job.stage == "failed" and "not a model to chat with" in job.message
    assert prov.cfg.roles["primary_chat"].model == "new:1b"


def test_a_catalog_model_by_its_address_is_the_catalogs(prov, ollama, recipe):  # noqa: F811
    from .test_provision import BIT2
    recipe["model"] = BIT2
    job = _do(prov, what="https://huggingface.co/unsloth/Qwen3.8-27B-GGUF:UD-IQ2_S")
    assert job.stage == "done", job.message
    assert BIT2 in ollama.pulled and not ollama.created


def test_a_download_ollama_was_stopped_in_is_purged(prov, ollama, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.setattr(prov, "models_dir", lambda: tmp_path)
    (tmp_path / "blobs").mkdir()
    mine, other = "a" * 64, "b" * 64
    for name in (f"sha256-{mine}-partial", f"sha256-{mine}-partial-0", f"sha256-{other}-partial", f"sha256-{mine}"):
        (tmp_path / "blobs" / name).write_bytes(b"12345")
    provision.begun("big:1b", f"sha256:{mine}")
    assert prov.remove("big:1b") >= 10 and not provision.partial()
    assert sorted(p.name for p in (tmp_path / "blobs").iterdir()) == [f"sha256-{mine}", f"sha256-{other}-partial"]
    assert _do(prov, what="whole:1b").stage == "done" and not provision.partial()


def test_a_file_that_changed_meanwhile_is_begun_again(prov, ollama, recipe):  # noqa: F811
    d = provision.build_dir(NAME + ":IQ2_M")
    d.mkdir(parents=True)
    (d / "m.gguf.part").write_bytes(b"old" * 1000)
    (d / "m.gguf.sha256").write_text("e" * 64)
    assert _do(prov, what=MUSE).stage == "done"


def test_uninstalling_takes_unfinished_downloads_with_it():
    from hearth import install
    assert provision.build_dir("m:1b").parent.name in install._PARTS


def test_vision_asked_for_meanwhile_is_a_job_of_its_own(prov, ollama):  # noqa: F811
    ollama.slow_pull = True
    a, b, c = prov.submit("model", "m:1b"), prov.submit("model", "m:1b", vision=True), prov.submit("model", "m:1b")
    assert a is c and a is not b
    for j in (a, b):
        prov.stop_job(j.id)
        prov.wait(j)


def test_an_address_that_is_none_is_refused_at_once(prov):  # noqa: F811
    with pytest.raises(Problem, match="https"):
        prov.submit("model", "http://huggingface.co/a/b")


def test_on_the_command_line(prov, ollama, recipe, monkeypatch, capsys):  # noqa: F811
    from hearth import cli

    cfgmod.save(prov.cfg)
    monkeypatch.setattr(cli, "_gateway_identity", lambda cfg: None)
    monkeypatch.setattr(cli, "_ensure_ollama", lambda cfg: prov.ollama())
    monkeypatch.setattr(provision.hardware, "probe", lambda: GOOD_HW)
    real = httpx.put
    monkeypatch.setattr(cli.httpx, "put", lambda url, **k: (_ for _ in ()).throw(httpx.ConnectError("none runs"))
                        if "/admin/" in url else real(url, **k))
    name = NAME + ":IQ2_M"
    assert cli.main(["model", "install", "--download-only", MUSE]) == 0
    out = capsys.readouterr().out
    assert f"hearth model use {name}" in out and "primary_chat" not in cfgmod.load().roles
    assert cli.main(["model", "use", name]) == 0 and cfgmod.load().roles["primary_chat"].model == name
    assert cli.main(["model", "purge", MUSE]) == 1 and "hearth model use OTHER" in capsys.readouterr().err
    called = name.rsplit("/", 1)[-1].split(":")[0]
    assert cli.main(["model", "purge", called]) == 1 and "hearth model use OTHER" in capsys.readouterr().err
    assert cli.main(["model", "use", called, "--for", "vision"]) == 0 and cfgmod.load().roles["vision"].model == name
    assert cli.main(["model", "use", "qwen3.5:9b", "--for", "vision"]) == 1  # not here
    ollama.models["qwen3.5:9b"] = catalog.digest_of("qwen3.5:9b")
    assert cli.main(["model", "use", "qwen3.5:9b", "--for", "vision"]) == 0
    assert cli.main(["model", "use", "qwen3.5:9b"]) == 0
    assert cli.main(["model", "use", MUSE, "--for", "coding"]) == 0 and cfgmod.load().roles["coding"].model == name
    assert cli.main(["model", "use", "qwen3.5:9b"]) == 0
    capsys.readouterr()
    assert cli.main(["model", "purge", MUSE]) == 0 and f"removed {name}" in capsys.readouterr().out
    assert name not in ollama.models
    assert cli.main(["model", "purge", MUSE]) == 1 and "no model from" in capsys.readouterr().err
    assert cli.main(["model", "use", MUSE, "--for", "coding"]) == 1 and "no model from" in capsys.readouterr().err
    assert cli.main(["model", "install", "ftp://x/y/z"]) == 1 and "https://" in capsys.readouterr().err
    monkeypatch.setattr(cli, "_ensure_ollama", lambda cfg: None)
    assert cli.main(["model", "use", MUSE, "--for", "coding"]) == 1 and "not available" in capsys.readouterr().err
    assert cfgmod.load().roles["coding"].model == "qwen3.5:9b"


def test_the_catalogs_names_are_not_addresses():
    """hf.co/… names of the catalog are pulled as they were tested."""
    assert any(m.model.startswith("hf.co/") and not m.build for m in catalog.chat_models())

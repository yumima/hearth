"""Installing, checking, assigning and removing models — against a stand-in for
Ollama that does what the real one's API does, and no model."""

from __future__ import annotations

import hashlib
import http.server
import json
import socketserver
import threading
import time

import httpx
import pytest
from fastapi.testclient import TestClient

from hearth import catalog, hardware, model_check, paths, provision
from hearth import config as cfgmod
from hearth.app import create_app
from hearth.hardware import Gpu, Hardware
from hearth.provision import Problem, Provisioner

BIT2 = "hf.co/unsloth/Qwen3.8-27B-GGUF:UD-IQ2_S"
EMBED = "nomic-embed-text"
# 16 GB of RAM: too little for a mixture of experts' experts, so the 2-bit 27B is its best.
GOOD_HW = Hardware("linux", "x86_64", "cpu", 8, True, 16000, 16000, 500_000,
                   [Gpu("nvidia", "RTX", 12227, 12000, None, "cuda")])
SPLIT_HW = Hardware("linux", "x86_64", "cpu", 8, True, 31500, 31500, 500_000,
                    [Gpu("nvidia", "RTX", 12227, 12000, None, "cuda")])
MOE = "qwen4:35b-a3b"


class FakeOllama:
    """What it holds and how it behaves; `self.models` is name → digest."""

    def __init__(self):
        self.models: dict[str, str] = {}
        self.loaded: dict[str, int] = {}  # model → context
        self.fits = 40960                 # the largest context wholly on the GPU
        self.speed = 27.0
        self.serves = {}                  # model → digest a pull gives, else the catalog's
        self.pull_error = ""
        self.slow_pull = False
        self.cannot = set()               # checks it fails
        self.chat_error = ""
        self.version = "fake"
        self.thinks = 0                   # tokens it thinks for, told not to
        self.refuses_think = self.refuses_tools = self.stalls = False
        self.pulled: list[str] = []
        self.blobs: dict[str, int] = {}   # digest → bytes received
        self.created: list[dict] = []
        self.chats: list[dict] = []
        outer = self

        class H(http.server.BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def _reply(self, obj, status=200):
                body = json.dumps(obj).encode()
                self.send_response(status)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                if self.path == "/api/tags":
                    self._reply({"models": [{"name": n if ":" in n.rsplit("/", 1)[-1] else n + ":latest", "digest": d, "size": 5_000_000_000}
                                            for n, d in outer.models.items()]})
                elif self.path == "/api/ps":
                    self._reply({"models": [{"name": n, "size": 1000, "size_vram": 1000 if c <= outer.fits else 900}
                                            for n, c in outer.loaded.items()]})
                else:
                    self._reply({"version": outer.version})

            def do_HEAD(self):
                self.send_response(200 if self.path.rsplit("/", 1)[-1] in outer.blobs else 404)
                self.end_headers()

            def do_DELETE(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                found = outer.models.pop(body["model"], None)
                self._reply({} if found else {"error": "not found"}, 200 if found else 404)

            def do_POST(self):
                if self.path.startswith("/api/blobs/"):
                    data = self.rfile.read(int(self.headers["Content-Length"])) if self.headers.get("Content-Length") \
                        else self._chunked()
                    outer.blobs[self.path.rsplit("/", 1)[-1]] = len(data)
                    return self._reply({}, 201)
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if self.path == "/api/create":
                    if any(d not in outer.blobs for d in body.get("files", {}).values()):
                        return self._reply({"error": "blob not found"}, 400)
                    outer.created.append(body)
                    outer.models[body["model"]] = outer.serves.get(body["model"], catalog.digest_of(body["model"]) or "d" * 64)
                    return self._reply({"status": "success"})
                if self.path == "/api/show":
                    return self._reply({"details": {"format": "gguf"}})
                if self.path == "/api/copy":
                    outer.models[body["destination"]] = outer.models[body["source"]]
                    return self._reply({})
                if self.path == "/api/pull":
                    self._pull(body["model"])
                elif self.path == "/api/chat":
                    outer.chats.append(body)
                    if outer.chat_error:
                        return self._reply({"error": outer.chat_error}, 500)
                    if outer.refuses_think and "think" in body:
                        return self._reply({"error": "model does not support thinking"}, 400)
                    if outer.refuses_tools and body.get("tools"):
                        return self._reply({"error": "m does not support tools"}, 400)
                    outer.loaded = {body["model"]: body["options"]["num_ctx"]}
                    if body["options"]["num_predict"] < outer.thinks:
                        return self._reply({"message": {"content": "", "thinking": "Hm"}, "done_reason": "length",
                                            "eval_count": 100, "eval_duration": 1e9})
                    self._reply({"message": outer.answer(body), "load_duration": 2e9,
                                 "eval_count": 100, "eval_duration": int(100 / outer.speed * 1e9)})
                else:
                    self._reply({})

            def _chunked(self) -> bytes:
                out = b""
                while (n := int(self.rfile.readline().strip(), 16)):
                    out += self.rfile.read(n)
                    self.rfile.readline()
                self.rfile.readline()
                return out

            def _pull(self, model):
                outer.pulled.append(model)
                if outer.pull_error:
                    return self._reply({"error": outer.pull_error}, 412)
                self.send_response(200)
                self.end_headers()

                def line(o):
                    self.wfile.write(json.dumps(o).encode() + b"\n")
                    self.wfile.flush()

                try:
                    for done in range(0, 101, 10):
                        while outer.stalls and done:
                            time.sleep(0.2)
                        line({"status": "pulling", "digest": "sha256:a", "total": 100, "completed": done})
                        if outer.slow_pull:
                            time.sleep(0.3)
                    line({"status": "success"})
                except OSError:
                    return  # the asker left
                outer.models[model] = outer.serves.get(model, catalog.digest_of(model) or "d" * 64)

        class Server(socketserver.ThreadingMixIn, http.server.HTTPServer):
            daemon_threads = True

            def server_bind(self):
                socketserver.TCPServer.server_bind(self)
                self.server_name, self.server_port = self.server_address

        self.server = Server(("127.0.0.1", 0), H)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_port}"

    def answer(self, body) -> dict:
        text = body["messages"][0]["content"]
        if body.get("tools"):
            bad = "tool" in self.cannot
            return {"tool_calls": [{"function": {"name": "send_mail" if bad else "get_weather",
                                                 "arguments": {"city": "Oslo", "unit": "celsius"}}}]}
        if body.get("format") == "json":
            return {"content": "sorry" if "json" in self.cannot else '{"city": "Lund", "population": 120000}'}
        if "three figures" in text:
            return {"content": "4,817.36; 23.5%; -0.072" if "figures" in self.cannot else "4,817.36; 23.45%; -0.072"}
        if "vault code" in text:
            return {"content": "I do not know" if "long" in self.cannot else "58213"}
        return {"content": "OK"}


@pytest.fixture
def ollama():
    f = FakeOllama()
    yield f
    f.server.shutdown()
    f.server.server_close()


@pytest.fixture
def prov(ollama, tmp_path, monkeypatch):
    monkeypatch.setenv("HEARTH_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("HEARTH_DATA", str(tmp_path / "data"))
    monkeypatch.setattr(provision.hardware, "_disk_free", lambda p: 500_000)  # not this machine's
    monkeypatch.setattr(provision, "HF", "http://127.0.0.1:9")  # nobody there: no test asks Hugging Face
    cfg = cfgmod.Config(backends={"ollama": cfgmod.Backend("ollama", "ollama", ollama.url)},
                        path=tmp_path / "home" / "config.yaml")
    p = Provisioner(cfg, lambda: GOOD_HW)
    yield p
    p.close()


def _do(p, kind="model", what=BIT2, **kw):
    return p.wait(p.submit(kind, what, **kw))


# ── a model ───────────────────────────────────────────────────────────────────

def test_a_model_is_downloaded_checked_and_then_used(prov, ollama):
    job = _do(prov)
    assert job.stage == "done", job.message
    assert ollama.pulled == [BIT2, EMBED]  # and what memory search needs
    roles = {n: (r.model, r.context) for n, r in cfgmod.load().roles.items()}  # saved, not only in memory
    assert roles == {**{r: (BIT2, 40960) for r in ("primary_chat", "fast_chat", "coding", "vision")},
                     "embedding": (EMBED, 0)}
    assert "27 tokens a second" in job.message and "40960" in job.message
    assert job.result["ok"] and job.result["gpu_share"] == 1
    assert next(m for m in prov.installed() if m["model"] == BIT2)["measured"]["tokens_per_second"] == 27.0


def test_the_context_is_lowered_until_all_of_it_is_on_the_gpu(prov, ollama):
    ollama.fits = 20000
    job = _do(prov)
    assert job.stage == "done" and prov.cfg.roles["primary_chat"].context == 16384
    tried = [c["options"]["num_ctx"] for c in ollama.chats]
    assert tried[:5] == [40960, 32768, 24576, 16384, 16384]


def test_one_that_never_fits_is_used_at_the_least_context_and_that_is_said(prov, ollama):
    ollama.fits = 0
    job = _do(prov)
    assert job.stage == "done" and prov.cfg.roles["primary_chat"].context == catalog.LEAST_CONTEXT
    assert "90% of it is on the GPU" in job.message


def test_a_slow_one_is_used_and_a_faster_one_named(prov, ollama):
    ollama.speed = 3.0
    job = _do(prov)
    assert job.stage == "done" and "That is slow; Qwen 3.5 9B would be faster." in job.message


@pytest.mark.parametrize("check,words", [("json", "JSON"), ("tool", "tools"), ("figures", "figures"), ("long", "long text")])
def test_one_that_fails_a_check_is_not_used_unless_the_person_says_so(prov, ollama, check, words):
    prov.cfg.roles["primary_chat"] = cfgmod.RoleBinding("before", "ollama", 4096)
    ollama.cannot = {check}
    job = _do(prov)
    assert job.stage == "failed" and words in job.message and job.as_dict()["can_anyway"]
    assert prov.cfg.roles["primary_chat"].model == "before"  # what was used still is
    assert _do(prov, anyway=True).stage == "done"
    assert prov.cfg.roles["primary_chat"].model == BIT2


def test_one_that_cannot_be_run_is_never_used(prov, ollama):
    ollama.chat_error = "unable to load model"
    for anyway in (False, True):
        job = _do(prov, anyway=anyway)
        assert job.stage == "failed" and "unable to load model" in job.message and not job.as_dict()["can_anyway"]
    assert "primary_chat" not in prov.cfg.roles


def test_one_that_is_not_the_build_that_was_tested(prov, ollama):
    ollama.serves[BIT2] = "e" * 64
    job = _do(prov)
    assert job.stage == "failed" and "has changed since it was tested" in job.message and job.as_dict()["can_anyway"]
    assert "primary_chat" not in prov.cfg.roles and not ollama.chats  # not even run
    assert _do(prov, anyway=True).stage == "done"


def test_one_already_here_is_not_downloaded_again(prov, ollama):
    ollama.models = {BIT2: catalog.digest_of(BIT2), EMBED: catalog.digest_of(EMBED)}
    assert _do(prov).stage == "done" and ollama.pulled == []


def test_one_that_is_here_is_never_downloaded_over(prov, ollama):
    """A role may be using it as it is; the tag may be another model by now."""
    ollama.models = {BIT2: "0" * 64, EMBED: "1" * 64}  # other builds than the tested ones
    job = _do(prov)
    assert job.stage == "failed" and "that is here is not the build that was tested" in job.message
    assert _do(prov, anyway=True).stage == "done"
    assert ollama.pulled == [] and ollama.models == {BIT2: "0" * 64, EMBED: "1" * 64}


def test_going_on_in_spite_of_one_thing_is_not_in_spite_of_another(prov, ollama):
    ollama.serves[BIT2] = "e" * 64
    ollama.cannot = {"json"}
    assert "has changed" in _do(prov).message
    job = _do(prov, anyway=True)
    assert job.stage == "failed" and "JSON" in job.message and job.as_dict()["can_anyway"]
    job = _do(prov, anyway=True)  # and now of both
    assert job.stage == "done" and "In use although it does not answer in JSON" in job.message


def test_a_model_that_refuses_tools_can_still_be_chosen(prov, ollama):
    ollama.refuses_tools = True
    job = _do(prov, what="no-tools:1b")
    assert job.stage == "failed" and "does not use tools" in job.message and job.as_dict()["can_anyway"]
    assert _do(prov, what="no-tools:1b", anyway=True).stage == "done"


def test_a_model_for_the_processor_is_judged_as_one(prov, ollama):
    """A computer with a GPU too small for any model."""
    prov._find = lambda: Hardware("linux", "x86_64", "cpu", 8, True, 32000, 32000, 500_000,
                                  [Gpu("nvidia", "small", 2048, 2000, None, "cuda")])
    ollama.fits, ollama.speed = 0, 5.0
    job = _do(prov, what="qwen3.5:4b")
    assert job.stage == "done" and "slow" not in job.message and "GPU" not in job.message
    assert not any("vault code" in c["messages"][0]["content"] for c in ollama.chats)


def test_a_stalled_download_can_be_stopped(prov, ollama):
    ollama.stalls = True
    job = prov.submit("model", BIT2)
    deadline = time.monotonic() + 10
    while not job.total and time.monotonic() < deadline:
        time.sleep(0.05)
    t = time.monotonic()
    prov.stop_job(job.id)
    prov.wait(job)
    assert job.stage == "stopped" and time.monotonic() - t < 5


def test_the_disk_that_counts_is_the_one_models_go_to(prov, monkeypatch, tmp_path):
    asked = []
    monkeypatch.setattr(provision.hardware, "_disk_free", lambda p: asked.append(p) or 500_000)
    prov.cfg.backends["ollama"].models_dir = str(tmp_path / "big")
    _do(prov)
    assert set(asked) == {tmp_path / "big"}
    prov.cfg.backends["ollama"].models_dir = ""
    monkeypatch.setenv("OLLAMA_MODELS", str(tmp_path / "theirs"))
    assert prov.models_dir() == tmp_path / "theirs"


def test_any_other_model_by_name(prov, ollama):
    job = _do(prov, what="somebody/elses:1b")
    assert job.stage == "done" and prov.cfg.roles["primary_chat"].model == "somebody/elses:1b"
    assert "vision" not in prov.cfg.roles  # nothing is known of that
    ollama.refuses_think = True
    assert _do(prov, what="no-thinking:1b").stage == "done"


def test_names_that_are_none(prov):
    for bad in ("", "a b", "x" * 300, "a\nb", "a\x00"):
        with pytest.raises(Problem):
            prov.submit("model", bad)
    with pytest.raises(Problem):
        prov.submit("everything")


def test_a_bound_embedding_model_is_never_changed(prov, ollama):
    """What other programs have embedded is of no use to another model."""
    prov.cfg.roles["embedding"] = cfgmod.RoleBinding("mxbai-embed-large", "ollama")
    assert _do(prov).stage == "done"
    assert prov.cfg.roles["embedding"].model == "mxbai-embed-large" and EMBED not in ollama.pulled


def test_a_download_that_is_refused(prov, ollama):
    ollama.pull_error = "requires a newer version of Ollama"
    job = _do(prov)
    assert job.stage == "failed" and "hearth update ollama" in job.message


class _HF(http.server.BaseHTTPRequestHandler):
    """Hugging Face as Ollama asks it: a model, its licence and a file that is not what it says."""
    licence = b"Apache License 2.0 " * 600
    asked: list[str] = []
    busy = 0  # how many times it fails at the settings, which are asked for first

    def log_message(self, *_):
        pass

    def do_GET(self):
        type(self).asked.append(self.path)
        if type(self).busy and "/blobs/" in self.path:
            type(self).busy -= 1
            self.send_response(503)
            self.send_header("Content-Length", "0")
            return self.end_headers()
        digest = "sha256:" + hashlib.sha256(self.licence).hexdigest()
        if self.path == "/v2/o/m-GGUF/manifests/Q4_K_M":
            body = json.dumps({"config": {"digest": "sha256:" + hashlib.sha256(b"other").hexdigest(), "size": 5},
                               "layers": [{"digest": "sha256:" + "a" * 64, "size": 17_000_000_000},
                                          {"digest": digest, "size": len(self.licence)},
                                          {"digest": "sha256:" + "b" * 64, "size": 5}]}).encode()
        elif self.path == f"/v2/o/m-GGUF/blobs/{digest}":
            self.send_response(307)
            self.send_header("Location", "/licence")
            self.send_header("Content-Length", "0")
            return self.end_headers()
        else:
            body = self.licence if self.path == "/licence" else b"other"
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


@pytest.fixture
def hf(monkeypatch):
    s = socketserver.TCPServer(("127.0.0.1", 0), _HF)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    monkeypatch.setattr(provision, "HF", f"http://127.0.0.1:{s.server_address[1]}")
    monkeypatch.setattr(_HF, "asked", [])
    monkeypatch.setattr(_HF, "busy", 0)
    yield _HF
    s.shutdown()
    s.server_close()


def _sizes(*files):
    return {"sha256:" + hashlib.sha256(d).hexdigest(): len(d) for d in files}


def test_ollama_is_given_the_small_files_it_cannot_get_itself(prov, ollama, hf):
    provision.pull(ollama.url, "hf.co/o/m-GGUF:Q4_K_M", provision.Job(1, "model", ""))
    # the settings and the licence, whole; neither the model itself nor what is not the published file
    assert ollama.blobs == _sizes(b"other", hf.licence)
    assert not any("a" * 64 in p for p in hf.asked)
    assert ollama.pulled == ["hf.co/o/m-GGUF:Q4_K_M"] and not provision.partial()


def test_a_small_file_that_fails_does_not_keep_the_others_and_is_tried_again(prov, ollama, hf, monkeypatch):
    job = provision.Job(1, "model", "")
    hf.busy = 1
    provision.small_files(ollama.url, "hf.co/o/m-GGUF:Q4_K_M", job)
    assert ollama.blobs == _sizes(hf.licence)
    monkeypatch.setattr(provision, "RETRY_AFTER", (0,))
    ollama.blobs.clear()
    ollama.pull_error, hf.busy = "http: no Location header in response", 1
    with pytest.raises(provision.Problem):
        provision.pull(ollama.url, "hf.co/o/m-GGUF:Q4_K_M", job)
    assert ollama.blobs == _sizes(b"other", hf.licence)


def test_stopping_among_the_small_files(prov, ollama, hf):
    job = provision.Job(1, "model", "")
    job.stop.set()
    with pytest.raises(provision.Stopped):
        provision.pull(ollama.url, "hf.co/o/m-GGUF:Q4_K_M", job)
    assert not ollama.blobs and not ollama.pulled


def test_an_answer_without_the_files_address_is_asked_for_again(prov, ollama, monkeypatch):
    monkeypatch.setattr(provision, "RETRY_AFTER", (0, 0))
    ollama.pull_error = "http: no Location header in response"
    job = _do(prov)
    assert job.stage == "failed" and "no Location header" in job.message
    assert len(ollama.pulled) == 3
    monkeypatch.setattr(provision, "RETRY_AFTER", (0.5,))
    threading.Timer(0.2, lambda: setattr(ollama, "pull_error", "")).start()
    assert _do(prov).stage == "done"


def test_no_ollama(prov, ollama):
    ollama.server.shutdown()
    ollama.server.server_close()
    job = _do(prov)
    assert job.stage == "failed" and "Start it again to go on" in job.message
    assert prov.installed() == []


def test_a_full_disk_is_said_before_the_download(prov, ollama, monkeypatch):
    monkeypatch.setattr(provision.hardware, "_disk_free", lambda p: 5000)
    job = _do(prov)
    assert job.stage == "failed" and "Not enough free disk space" in job.message and ollama.pulled == []


def test_stopping_and_starting_again(prov, ollama):
    ollama.slow_pull = True
    job = prov.submit("model", BIT2)
    assert prov.submit("model", BIT2) is job  # asked for twice is asked for once
    waiting = prov.submit("model", "another:1b")
    deadline = time.monotonic() + 10
    while not job.done and time.monotonic() < deadline:
        time.sleep(0.05)
    assert job.total == 100
    assert prov.stop_job(waiting.id) and waiting.stage == "stopped"
    assert prov.stop_job(job.id)
    prov.wait(job)
    assert job.stage == "stopped" and "primary_chat" not in prov.cfg.roles
    assert prov.stop_job(job.id) is False and prov.stop_job(999) is False
    ollama.slow_pull = False
    again = _do(prov)
    assert again is not job and again.stage == "done" and "another:1b" not in ollama.pulled


def test_one_job_failing_does_not_stop_the_next(prov, ollama, files, monkeypatch):
    import hashlib

    from hearth import kokoro_tts
    monkeypatch.setattr(kokoro_tts, "RELEASE", files.rsplit("/", 1)[0] + "/")  # not the real voices: 350 MB
    monkeypatch.setattr(kokoro_tts, "FILES", {"voice.bin": hashlib.sha256(_Files.data).hexdigest()})
    ollama.serves["bad:1b"] = ""
    ollama.cannot = {"json"}
    a, b = prov.submit("model", "bad:1b"), prov.submit("kokoro")
    prov.wait(a)
    ollama.cannot = set()
    prov.wait(b)
    assert a.stage == "failed" and b.finished
    assert _do(prov).stage == "done"


def test_a_mixture_of_experts_keeps_its_context_with_experts_in_system_memory(prov, ollama):
    """Never wholly on the GPU, by design: the context is not lowered to chase that."""
    prov._find = lambda: SPLIT_HW
    ollama.fits = 0  # every context leaves part of it off the GPU
    job = _do(prov, what=MOE)
    assert job.stage == "done", job.message
    assert prov.cfg.roles["primary_chat"].context == 65536 and "experts in system memory" in job.message
    assert {c["options"]["num_ctx"] for c in ollama.chats} == {65536}
    assert all(c["options"]["draft_num_predict"] == 0 and c["options"]["num_batch"] == 2048 for c in ollama.chats)  # loaded alike every time


def test_on_the_processor_it_is_not_kept_busy_for_minutes(prov, ollama):
    prov._find = lambda: Hardware("linux", "x86_64", "cpu", 8, True, 32000, 32000, 500_000)
    job = _do(prov, what="qwen3.5:4b")
    assert job.stage == "done" and prov.cfg.roles["primary_chat"].context == 8192
    assert not any("vault code" in c["messages"][0]["content"] for c in ollama.chats)


# ── removing ──────────────────────────────────────────────────────────────────

def test_a_model_in_use_cannot_be_removed(prov, ollama):
    _do(prov)
    with pytest.raises(Problem, match="primary_chat"):
        prov.remove(BIT2)
    with pytest.raises(Problem, match="embedding"):
        prov.remove(EMBED + ":latest")  # the same model by its other name
    assert BIT2 in ollama.models
    assert _do(prov, what="qwen3.5:9b").stage == "done"
    prov.remove(BIT2)
    assert BIT2 not in ollama.models
    with pytest.raises(Problem, match="not installed"):
        prov.remove(BIT2)


def test_a_model_being_installed_cannot_be_removed(prov, ollama):
    ollama.slow_pull = True
    job = prov.submit("model", BIT2)
    with pytest.raises(Problem, match="being installed"):
        prov.remove(BIT2)
    prov.stop_job(job.id)
    prov.wait(job)


# ── files ─────────────────────────────────────────────────────────────────────

class _Files(http.server.BaseHTTPRequestHandler):
    data = bytes(range(256)) * 4000
    cut = 0

    def log_message(self, *_):
        pass

    def do_GET(self):
        start = int(self.headers["Range"][6:-1]) if self.headers.get("Range") else 0
        if start >= len(self.data):
            self.send_response(416)
            self.end_headers()
            return
        self.send_response(206 if start else 200)
        self.send_header("Content-Length", str(len(self.data) - start))
        self.end_headers()
        end = type(self).cut or len(self.data)
        type(self).cut = 0
        self.wfile.write(self.data[start:end])


@pytest.fixture
def files():
    s = socketserver.TCPServer(("127.0.0.1", 0), _Files)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{s.server_address[1]}/voice.bin"
    s.shutdown()
    s.server_close()


def test_a_download_goes_on_where_it_was_cut(files, tmp_path):
    import hashlib

    want = hashlib.sha256(_Files.data).hexdigest()
    dest = tmp_path / "d" / "voice.bin"
    _Files.cut = 300_000
    with pytest.raises(httpx.HTTPError):
        provision.fetch(files, dest, want)
    assert not dest.exists()  # nothing is there until it is the file it should be
    assert (tmp_path / "d" / "voice.bin.part").stat().st_size > 0
    provision.fetch(files, dest, want)
    assert dest.read_bytes() == _Files.data and not (tmp_path / "d" / "voice.bin.part").exists()
    # whole already, though its last step was lost
    dest.rename(tmp_path / "d" / "voice.bin.part")
    provision.fetch(files, dest, want)
    assert dest.read_bytes() == _Files.data


def test_a_file_that_is_not_the_published_one_is_not_kept(files, tmp_path):
    dest = tmp_path / "voice.bin"
    with pytest.raises(Problem, match="not the published file"):
        provision.fetch(files, dest, "0" * 64)
    assert list(tmp_path.iterdir()) == []


def test_a_model_that_is_built_here(prov, ollama, files, monkeypatch):
    import hashlib

    digest = hashlib.sha256(_Files.data).hexdigest()
    recipe = {"url": files.rsplit("/", 1)[0] + "/", "renderer": "qwen4", "parser": "qwen4", "parameters": {"top_k": 20},
              "files": [{"name": "m.gguf", "sha256": digest, "size": len(_Files.data)}]}
    monkeypatch.setattr(provision.catalog, "build_of", lambda m: recipe if m == "mine:1b" else {})
    job = _do(prov, what="mine:1b")
    assert job.stage == "done", job.message
    assert ollama.pulled == [EMBED]  # built, not pulled
    assert ollama.blobs == {f"sha256:{digest}": len(_Files.data)}
    assert ollama.created == [{"model": "mine:1b", "files": {"m.gguf": f"sha256:{digest}"}, "stream": False,
                               "renderer": "qwen4", "parser": "qwen4", "parameters": {"top_k": 20}}]
    assert not (prov.build_dir("mine:1b") / "m.gguf").exists()  # Ollama has its own copy
    assert cfgmod.load().roles["primary_chat"].model == "mine:1b"
    # a file that is not the published one is never handed to Ollama
    recipe["files"][0]["sha256"] = "0" * 64
    ollama.created.clear()
    ollama.models.pop("mine:1b")
    job = _do(prov, what="mine:1b")
    assert job.stage == "failed" and "not the published file" in job.message and not ollama.created


def test_the_uncensored_qwen4_is_built_from_pinned_checked_files():
    r = catalog.build_of("qwen4-uncensored:35b-a3b")
    assert "/resolve/" in r["url"] and len(r["url"].split("/resolve/")[1].strip("/")) == 40  # a commit, not a branch
    assert all(len(f["sha256"]) == 64 and f["size"] > 0 for f in r["files"])
    assert (r["renderer"], r["parser"]) == ("qwen4", "qwen4")
    assert catalog.find("qwen4-uncensored:35b-a3b").download == sum(f["size"] for f in r["files"])
    assert catalog.build_of("qwen4:35b-a3b") == {}


# ── over HTTP ─────────────────────────────────────────────────────────────────

@pytest.fixture
def client(prov):
    app = create_app(prov.cfg, backends_override={})
    app.state.provisioner = prov
    return TestClient(app, base_url="http://127.0.0.1:11435")


def test_the_page(client):
    r = client.get("/")
    assert r.status_code == 200 and "<title>hearth setup</title>" in r.text
    assert "default-src 'none'" in r.headers["content-security-policy"] and r.headers["x-frame-options"] == "DENY"
    assert 'src="http' not in r.text and "<link" not in r.text and "//cdn" not in r.text  # all of it is here
    assert client.get("/app", follow_redirects=False).headers["location"] == "/"


def test_setting_up_over_http(client, prov, ollama):
    s = client.get("/admin/setup").json()
    assert s["plan"]["verdict"] == "recommended" and s["installed"] == [] and s["jobs"] == []
    best = next(o for o in s["plan"]["offers"] if o["recommended"])
    job = client.post("/admin/jobs", json={"kind": "model", "what": best["model"]}).json()
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        s = client.get("/admin/setup").json()
        if s["jobs"][-1]["stage"] in ("done", "failed"):
            break
        time.sleep(0.1)
    assert s["jobs"][-1]["id"] == job["id"] and s["jobs"][-1]["stage"] == "done"
    assert s["roles"]["primary_chat"]["model"] == best["model"]
    assert client.get("/admin/roles").json()["roles"]["primary_chat"]["model"] == best["model"]  # what finterm reads
    r = client.delete("/admin/models/" + best["model"])
    assert r.status_code == 409 and "primary_chat" in r.json()["error"]
    ollama.models["extra/one:1b"] = "f" * 64
    assert client.delete("/admin/models/extra/one:1b").json() == {"deleted": "extra/one:1b", "bytes": 5_000_000_000}


def test_what_is_not_a_job(client):
    for body in (b"", b"[]", b'"x"', b"{", b'{"kind":"model"}', b'{"kind":"model","what":["x"]}', b'{"kind":"nope","what":"x"}'):
        r = client.post("/admin/jobs", content=body)
        assert r.status_code in (200, 400), body
        if body != b'{"kind":"model","what":["x"]}':
            assert r.status_code == 400
    assert client.post("/admin/jobs/77/stop").json() == {"stopping": False}


def test_another_site_cannot_install_or_remove(client, ollama):
    evil = {"origin": "https://evil.example", "content-type": "text/plain"}
    assert client.post("/admin/jobs", content=b'{"kind":"model","what":"x:1b"}', headers=evil).status_code == 403
    assert client.delete("/admin/models/x", headers=evil).status_code == 403
    assert ollama.pulled == []


# ── the command line ──────────────────────────────────────────────────────────

def test_the_command_line_without_a_gateway(prov, ollama, monkeypatch, capsys):
    from hearth import cli

    cfgmod.save(prov.cfg)
    monkeypatch.setattr(cli, "_gateway_identity", lambda cfg: None)
    monkeypatch.setattr(hardware, "probe", lambda: GOOD_HW)
    monkeypatch.setattr(provision.hardware, "probe", lambda: GOOD_HW)
    assert cli.main(["model", "suggest"]) == 0 and "★ Qwen 3.8 27B, 2-bit" in capsys.readouterr().out
    assert cli.main(["model", "suggest", "--json"]) == 0 and json.loads(capsys.readouterr().out)["verdict"] == "recommended"
    assert cli.main(["setup", "--yes", "--no-voice"]) == 0
    assert "tokens a second" in capsys.readouterr().out
    assert cfgmod.load().roles["primary_chat"].model == BIT2
    assert cli.main(["model", "remove", BIT2]) == 1 and "primary_chat" in capsys.readouterr().err
    ollama.cannot = {"json"}
    assert cli.main(["model", "install", "qwen3.5:9b"]) == 1 and "--force" in capsys.readouterr().err
    assert cli.main(["model", "install", "qwen3.5:9b", "--force"]) == 0
    assert cli.main(["model", "remove", BIT2]) == 0
    assert cli.main(["model", "install", "a b"]) == 1 and "a model's name" in capsys.readouterr().err
    ollama.server.shutdown()
    ollama.server.server_close()
    monkeypatch.setattr(cli, "_ensure_ollama", lambda cfg: object())
    assert cli.main(["model", "remove", "x:1b"]) == 1  # said, not a traceback


@pytest.fixture
def registry(monkeypatch):
    """ollama.com, with what it publishes now."""
    published: dict[str, bytes] = {}
    real = httpx.get

    def get(url, **kw):
        if not url.startswith(provision.REGISTRY):
            return real(url, **kw)
        body = published.get(url.removeprefix(provision.REGISTRY + "/v2/"))
        return httpx.Response(200, content=body) if body else httpx.Response(404)

    monkeypatch.setattr(provision.httpx, "get", get)
    return published


def test_a_newer_build_replaces_a_model_only_if_it_works(prov, ollama, registry, monkeypatch):
    monkeypatch.setattr(provision, "about", lambda *a: {"capabilities": ["completion"]})
    old, new = hashlib.sha256(b"old").hexdigest(), hashlib.sha256(b"new").hexdigest()
    ollama.models["m:1b"], ollama.serves["m:1b"] = old, new
    registry["library/m/manifests/1b"] = b"old"
    job = _do(prov, "update", "m:1b")
    assert job.stage == "done" and "up to date" in job.message and ollama.pulled == []
    registry["library/m/manifests/1b"] = b"new"
    ollama.cannot = {"json"}
    job = _do(prov, "update", "m:1b")
    assert job.stage == "failed" and "is back" in job.message and ollama.models == {"m:1b": old}
    ollama.pull_error = "no such luck"
    assert _do(prov, "update", "m:1b").stage == "failed" and ollama.models == {"m:1b": old}
    ollama.cannot, ollama.pull_error = set(), ""
    before = dict(prov.cfg.roles)
    job = _do(prov, "update", "m:1b")
    assert job.stage == "done" and ollama.models == {"m:1b": new}  # and nothing beside it
    assert prov.cfg.roles == before  # it is not put to a use it did not have
    assert "not installed" in _do(prov, "update", "none:1b").message
    ollama.models["mine:latest"] = old
    assert "not published" in _do(prov, "update", "mine").message


def test_the_persons_own_model_is_not_replaced_by_one_of_its_name(prov, ollama, registry, monkeypatch):
    monkeypatch.setattr(provision, "about", lambda *a: {"details": {"parent_model": "tuned.gguf"}})
    ollama.models["mistral:latest"] = "e" * 64
    registry["library/mistral/manifests/latest"] = b"theirs"
    job = _do(prov, "update", "mistral")
    assert job.stage == "failed" and "maybe your own" in job.message and ollama.pulled == []
    provision._downloaded("e" * 64)  # hearth got it: an older one (some published ones name a parent, too)
    assert provision.newer(prov.ollama().base_url, "mistral:latest", {"digest": "e" * 64}, GOOD_HW)[0]
    provision._downloaded(theirs := hashlib.sha256(b"theirs").hexdigest())
    assert not provision.newer(prov.ollama().base_url, "mistral:latest", {"digest": theirs}, GOOD_HW)[0]


def test_an_update_that_was_cut_off_is_put_right(prov, ollama, registry, monkeypatch):
    monkeypatch.setattr(provision, "about", lambda *a: {"capabilities": ["completion"]})
    old, new = hashlib.sha256(b"old").hexdigest(), hashlib.sha256(b"new").hexdigest()
    ollama.models.update({"m:1b": new, "m:1b-before-update": old})  # the new one was never checked
    registry["library/m/manifests/1b"], ollama.serves["m:1b"] = b"new", new
    ollama.cannot = {"json"}
    assert _do(prov, "update", "m:1b").stage == "failed" and ollama.models == {"m:1b": old}


def test_an_update_leaves_what_a_running_one_put_aside(prov, ollama, capsys, monkeypatch):
    from hearth import cli

    here = {"m:1b": "b" * 64, "m:1b-before-update": "a" * 64}
    ollama.models.update(here)
    monkeypatch.setattr(cli, "_ensure_ollama", lambda cfg: prov.ollama())
    monkeypatch.setattr("hearth.install.ended_in_order", lambda: None)
    with provision.updating():
        assert "Another" in _do(prov, "update", "m:1b").message
        assert cli.main(["model", "update", "--check"]) == 1 and "Another" in capsys.readouterr().err
    assert ollama.models == here


def test_an_update_is_stopped_with_what_was_here(prov, ollama, registry, monkeypatch):
    ollama.models["m:1b"], ollama.slow_pull = "e" * 64, True
    registry["library/m/manifests/1b"] = b"new"
    monkeypatch.setattr(provision, "about", lambda *a: {})
    job = prov.submit("update", "m:1b")
    time.sleep(0.5)
    prov.stop_job(job.id)
    prov.wait(job)
    assert job.stage == "stopped" and ollama.models == {"m:1b": "e" * 64}


def test_stopping_one_update_stops_the_others(monkeypatch, capsys):
    from hearth import cli

    did = []
    monkeypatch.setattr(cli, "_ensure_ollama", lambda cfg: type("B", (), {"base_url": "http://x"})())
    monkeypatch.setattr(provision, "put_back", lambda base: None)
    monkeypatch.setattr(provision, "_models", lambda base: {"a:1b": {}, "b:1b": {}})
    monkeypatch.setattr(provision, "newer", lambda *a: (True, {}))
    monkeypatch.setattr("hearth.install.ended_in_order", lambda: None)
    monkeypatch.setattr(cli, "_run_job", lambda kind, what: did.append(what) or 130)
    assert cli.main(["model", "update", "--yes"]) == 130 and did == ["a:1b"]


def test_the_catalogs_model_is_updated_to_the_tested_build(prov, ollama, monkeypatch):
    ollama.models["qwen3.5:9b"] = "e" * 64
    assert _do(prov, "update", "qwen3.5:9b").stage == "done"
    assert ollama.models["qwen3.5:9b"] == catalog.digest_of("qwen3.5:9b")
    ollama.models["qwen3.5:9b"], ollama.serves["qwen3.5:9b"] = "e" * 64, "f" * 64  # published: one nobody tested
    job = _do(prov, "update", "qwen3.5:9b")
    assert job.stage == "failed" and "Update hearth" in job.message and ollama.models["qwen3.5:9b"] == "e" * 64


def test_only_downloaded_it_is_not_used(prov, ollama):
    job = _do(prov, what="m:1b", only_get=True)
    assert job.stage == "done" and "hearth model use m:1b" in job.message
    assert ollama.pulled == ["m:1b"] and not ollama.chats and "primary_chat" not in {
        r for r, b in prov.cfg.roles.items() if b.model == "m:1b"}


def test_why_ollama_would_not_download_it(prov, ollama):
    ollama.pull_error = "pull model manifest: file does not exist"
    assert "There is no model nosuch" in _do(prov, what="nosuch").message
    ollama.pull_error = "requires a newer version of Ollama"
    assert "hearth update ollama" in _do(prov, what="m:9b").message


def test_the_command_line_when_the_gateway_goes_away(monkeypatch, capsys):
    from hearth import cli

    monkeypatch.setattr(cli, "_gateway_identity", lambda cfg: "hearth/9")
    replies = [httpx.Response(200, json={"id": 5, "kind": "model", "what": "m:1b", "stage": "waiting", "message": "",
                                         "done": 0, "total": 0})]

    def request(method, url, **kw):
        if replies:
            return replies.pop(0)
        raise httpx.ConnectError("refused")

    monkeypatch.setattr(cli.httpx, "request", request)
    assert cli.main(["model", "install", "m:1b"]) == 1 and "stopped answering" in capsys.readouterr().err
    replies[:] = [httpx.Response(200, json={"id": 5, "kind": "model", "what": "m:1b", "stage": "waiting", "message": "",
                                            "done": 0, "total": 0}), httpx.Response(200, json={"jobs": []})]
    assert cli.main(["model", "install", "m:1b"]) == 1 and "restarted" in capsys.readouterr().err


def test_what_was_measured_is_kept_whatever_is_in_the_file(prov, tmp_path):
    for text in ("", "[]", "not json"):
        provision._measured_path().parent.mkdir(parents=True, exist_ok=True)
        provision._measured_path().write_text(text)
        assert provision._measured() == {}
    provision._remember("d1", {"a": 1})
    provision._remember("d2", {"a": 2})
    provision._remember("", {"a": 3})
    assert provision._measured() == {"d1": {"a": 1}, "d2": {"a": 2}}


def test_a_figure_written_another_way_is_the_same_figure(ollama, monkeypatch):
    for text, ok in (("4817.36;23.45%;-0.072", True), ("4,817.36; 23.45 %; \u22120.072", True), ("4,817.4; 23.45%; -0.072", False),
                     ("4.817,36; 23,45%; -0,072", False), ("Revenue; 23.45%; -0.072", False)):
        monkeypatch.setattr(ollama, "answer", lambda body, text=text: {"content": text})
        c = model_check.Checker(ollama.url, "m:1b")
        assert c._figures(8192) is ok, text
        c.close()


def test_one_that_thinks_although_told_not_to_is_checked_by_its_answer(ollama):
    ollama.thinks = 1500
    c = model_check.Checker(ollama.url, "m:1b")
    assert c.run(40960, True).failed == []
    ollama.thinks = 5000  # never done
    assert len(c.run(40960, True).failed) == 4
    c.close()


def test_the_checks_know_a_wrong_answer(ollama):
    c = model_check.Checker(ollama.url, "m:1b")
    assert c.run(40960, True).failed == []
    ollama.cannot = {"json", "tool", "figures", "long"}
    assert len(c.run(40960, True).failed) == 4
    c.close()
    assert paths.home()

"""Which voice reads a text — the page's own code, run by node."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

PAGE = Path(__file__).resolve().parents[1] / "src" / "hearth_client" / "webui" / "index.html"
FR, ES, DE, IT, ZH = ("fr_FR-siwis-medium", "es_ES-davefx-medium", "de_DE-thorsten-medium",
                      "it_IT-paola-medium", "zh_CN-huayan-medium")
EN = ""  # no lesson: the chosen voice, which the server fills in


def _between(js: str, start: str, end: str) -> str:
    i = js.index(start)
    return js[i:js.index(end, i)]


def _voices(texts: list[str], lang: dict | None = None) -> list[list[str]]:
    js = re.findall(r"<script(?![^>]*src)[^>]*>(.*?)</script>", PAGE.read_text(encoding="utf-8"), re.S)[0]
    code = ('let cfgInfo = {tts_voice: "af_heart"};\n'
            + _between(js, "const EN_VOICE_DEFAULT", "// ── tutor session state")
            + re.search(r"^const normBraces.*$|^function normBraces[\s\S]*?^}", js, re.M).group(0) + "\n"
            + _between(js, "function speakable(s){", "function voiceSegments(")
            + _between(js, "function voiceSegments(", "\n}\n") + "\n}\n"
            + f"console.log(JSON.stringify({json.dumps(texts)}.map("
              f"t => voiceSegments(t, {json.dumps(lang)}).map(s => s.voice))));")
    r = subprocess.run(["node", "-e", code], capture_output=True, text=True, timeout=30)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


needs_node = pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")


@needs_node
def test_english_stays_with_the_chosen_voice():
    texts = ["There was no bread, so everyone was hungry.",
             "Who was Napoleon? He was a French general.",
             "The die was cast in Rome.",
             "Die Hard was the film he was in, and it was a hit.",
             "La La Land won; El Niño and Los Angeles did not.",
             "Yes."]
    assert _voices(texts) == [[EN]] * len(texts)


@needs_node
def test_a_text_plainly_in_another_language_gets_its_voice():
    texts = {"Le chat et la souris mangent avec nous dans la maison.": FR,
             "La casa es una maravilla y está muy bien para usted.": ES,
             "Ich bin nicht müde, aber das ist auch gut.": DE,
             "Il gatto non è molto grande, ma mi piace perché è bello.": IT}
    assert _voices(list(texts)) == [[v] for v in texts.values()]


@needs_node
def test_chinese_runs_get_the_mandarin_voice_and_japanese_does_not():
    assert _voices(["I say 你好世界 to you", "日本語です"]) == [[EN, ZH, EN], [EN]]


@needs_node
def test_a_lessons_english_is_not_read_by_a_third_language():
    lang = {"code": "it", "voice": IT}
    assert _voices(["Say {{ciao}}: there was no other word, and it was polite."], lang) == [
        ["af_heart", IT, "af_heart"]]


# ── the window server's voice calls to the engine ───────────────────────────
# (no node needed for these)

import asyncio  # noqa: E402

import httpx  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from hearth_client import app as appmod  # noqa: E402
from hearth_client import config as cfgmod  # noqa: E402
from hearth_client import prompts  # noqa: E402


def _speech(cfg, **body):
    return appmod._speech_request(cfg, {"text": "hi", **body}, "hi")


def test_a_kokoro_voice_chosen_without_a_model_is_left_to_the_engine():
    """config `tts_voice: bf_isabella`, empty `tts_model`: sending "tts-1" made
    the engine answer in Piper's Amy. No model → the engine picks Kokoro by the id."""
    cfg = cfgmod.Config(tts_voice="bf_isabella", tts_model="")
    assert _speech(cfg) == {"input": "hi", "voice": "bf_isabella"}
    assert _speech(cfg, voice="fr_FR-siwis-medium") == {"input": "hi", "voice": "fr_FR-siwis-medium"}
    assert _speech(cfgmod.Config(tts_voice="en_US-amy-medium", tts_model="piper"))["model"] == "piper"


class _Req:
    def __init__(self, gone_after: float | None):
        self.gone_after, self.t = gone_after, None

    async def is_disconnected(self):
        loop = asyncio.get_running_loop()
        self.t = self.t or loop.time()
        return self.gone_after is not None and loop.time() - self.t >= self.gone_after


def test_the_engine_call_is_cancelled_when_the_page_hangs_up():
    cancelled = []

    async def engine():
        try:
            await asyncio.sleep(10)
        except asyncio.CancelledError:
            cancelled.append(True)
            raise

    async def run():
        t = asyncio.get_running_loop().time()
        with pytest.raises(appmod._Gone):
            await appmod._upstream(_Req(0.1), engine(), 30)
        return asyncio.get_running_loop().time() - t

    assert asyncio.run(run()) < 1.5 and cancelled == [True]


def test_the_engine_call_has_a_limit_and_an_answer_passes_through():
    async def slow():
        await asyncio.sleep(10)

    async def quick():
        return 42

    async def run():
        with pytest.raises(TimeoutError):
            await appmod._upstream(_Req(None), slow(), 0.3)
        return await appmod._upstream(_Req(None), quick(), 5)

    assert asyncio.run(run()) == 42


def test_a_final_transcript_that_takes_too_long_is_an_error_not_a_wait(monkeypatch):
    async def post(self, url, **kw):
        await asyncio.sleep(10)

    monkeypatch.setattr(httpx.AsyncClient, "post", post)
    monkeypatch.setattr(appmod, "TRANSCRIBE_S", 0.3)
    c = TestClient(appmod.create_app(cfgmod.Config()), base_url="http://localhost")
    r = c.post("/api/transcribe", files={"file": ("s.wav", b"RIFF", "audio/wav")})
    assert r.status_code == 504 and "longer than" in r.json()["error"]


def test_speak_says_which_engine_answered(monkeypatch):
    async def post(self, url, **kw):
        return httpx.Response(200, content=b"RIFF", headers={"content-type": "audio/wav", "X-Hearth-TTS-Engine": "kokoro"},
                              request=httpx.Request("POST", url))

    monkeypatch.setattr(httpx.AsyncClient, "post", post)
    c = TestClient(appmod.create_app(cfgmod.Config(tts_voice="bf_isabella")), base_url="http://localhost")
    r = c.post("/api/speak", json={"text": "hi"})
    assert r.status_code == 200 and r.headers["x-hearth-tts-engine"] == "kokoro"


def test_a_voice_turn_asks_for_a_short_plain_answer_after_the_system_notes():
    msgs = [{"role": "system", "content": "a"}, {"role": "user", "content": "hi"}]
    out = prompts.with_spoken(msgs)
    assert [m["role"] for m in out] == ["system", "system", "user"] and out[1]["content"] == prompts.SPOKEN
    assert msgs[1:] == out[2:]


def test_the_spoken_note_goes_to_the_model_with_a_voice_turn_only(monkeypatch):
    from test_app import _sent

    voiced = _sent(monkeypatch, cfgmod.Config(memory=False), spoken=True)
    assert "spoken" not in voiced
    notes = [m["content"] for m in voiced["messages"] if m["role"] == "system"]
    assert prompts.SPOKEN in notes and len(notes) >= 2  # (after hearth's own system prompt, not instead of it)
    typed = _sent(monkeypatch, cfgmod.Config(memory=False))
    assert all(m["content"] != prompts.SPOKEN for m in typed["messages"])

"""Kokoro-82M TTS: natural-sounding voices for /v1/audio/speech.

Piper is fast but sounds synthetic; Kokoro (82M params, Apache-2.0, ONNX) is
close to human read-aloud quality and still runs ~4x faster than real time on
a laptop CPU. It is optional: the ``kokoro-onnx`` package plus two model files
under ``paths.voices_dir("kokoro")`` (``hearth voice install kokoro``
provisions both). When either is missing, callers fall back to Piper.

One model instance serves every voice (a voice is a 256-float style vector,
not a separate model), loaded on first use and unloaded after IDLE_SECS so an
unused engine doesn't hold ~350 MB of RAM. Synthesis runs in a worker thread,
serialized on a lock: onnxruntime spreads one utterance over half the cores
(synth_threads).
"""

from __future__ import annotations

import asyncio
import io
import os
import re
import threading
import time
import wave
from pathlib import Path

from hearth import paths
from hearth.speech_text import normalize

MODEL_FILE = "kokoro-v1.0.onnx"
VOICES_FILE = "voices-v1.0.bin"
DEFAULT_VOICE = os.environ.get("HEARTH_KOKORO_VOICE", "af_heart")
IDLE_SECS = float(os.environ.get("HEARTH_KOKORO_IDLE_SECS", "600"))

# Curated read-aloud voices, best first (Kokoro's own quality grades: heart A,
# bella A-, the rest B/C). Other voices in the pack still work by id; these are
# the ones offered by name. Prefix: a = American English, b = British English;
# f/m = female/male.
CURATED: list[tuple[str, str]] = [
    ("af_heart", "Heart — warm, natural (US)"),
    ("af_bella", "Bella — bright, expressive (US)"),
    ("af_nicole", "Nicole — soft, close (US)"),
    ("af_sarah", "Sarah — calm (US)"),
    ("af_sky", "Sky — light (US)"),
    ("bf_emma", "Emma — gentle (UK)"),
    ("bf_isabella", "Isabella — clear (UK)"),
    ("am_michael", "Michael — male (US)"),
    ("bm_george", "George — male (UK)"),
]


class KokoroError(Exception):
    pass


# Not ':' — a colon inside a line is read as a comma (speech_text), and a
# piece synthesised on its own ends on a falling, sentence-final pitch.
_SENTENCE_END = re.compile(r"(?<=[.!?;])\s+")

# Pause after a piece, by how it ends — Kokoro is synthesised a piece at a
# time and the pieces used to be butted together with no gap at all, which is
# what made sentences run into each other. Tuned to a newsreader's pace.
PAUSE_SENTENCE_S = 0.32
PAUSE_CLAUSE_S = 0.18  # ':' / ';'
# A line break is a paragraph, a heading or a bullet: a reader takes a longer
# breath there than between two sentences. Without it "DEFENSE" ran straight
# into the section's first bullet.
PAUSE_PARAGRAPH_S = 0.5
# A blank line is a section break (the client puts one before a heading): the
# topic changes, and a newsreader takes the longest breath there.
PAUSE_SECTION_S = 0.8
SILENCE_THRESHOLD = 0.004  # |sample| below this at a piece's edges is trimmed


def synth_threads(cpus: int | None = None) -> int:
    """Threads for one synthesis: half the logical CPUs — the
    reranker's rule (rerank.py), since speech and the desktop share them.

    onnxruntime's default is one thread per logical CPU, and each operator
    waits for its slowest thread. With other work on the machine one of them
    is always late: on a Core Ultra 9 285H (6 performance, 8 efficient, 2
    low-power cores) under load, Kokoro ran at 0.64-0.67x real time with the
    default and 2.55-2.60x with 8 threads (2026-12-16, same text, three
    interleaved rounds). Below real time, a reading runs out of audio at every
    clip seam: the long pauses between bullets."""
    n = cpus if cpus is not None else (os.cpu_count() or 2)
    return max(1, n // 2)


# How a piece ends: mid-paragraph, at a line break, or at a blank line.
BREAK_NONE, BREAK_PARAGRAPH, BREAK_SECTION = 0, 1, 2


def split_pieces(text: str, min_len: int = 160) -> list[tuple[str, int]]:
    """Sentence-sized pieces, each with the break that follows it (BREAK_*).
    Short sentences merge up to `min_len` so the model phrases them as one
    passage — but never across a line break: a heading or a bullet is read as
    its own phrase, then paused after. Synthesis runs one piece at a time so a
    cancelled request stops within a piece instead of holding the engine for
    the whole text."""
    out: list[tuple[str, int]] = []
    for line in text.splitlines():
        if not line.strip():
            if out:
                out[-1] = (out[-1][0], BREAK_SECTION)
            continue
        start = len(out)
        for s in _SENTENCE_END.split(" ".join(line.split())):
            if len(out) > start and len(out[-1][0]) < min_len:
                out[-1] = (f"{out[-1][0]} {s}", BREAK_NONE)
            elif s:
                out.append((s, BREAK_NONE))
        if len(out) > start:
            out[-1] = (out[-1][0], BREAK_PARAGRAPH)
    return out


def split_sentences(text: str, min_len: int = 160) -> list[str]:
    return [p for p, _ in split_pieces(text, min_len)]


def trailing_break(text: str) -> int:
    """The break a chunked client owes AFTER this text: it ends a chunk with
    '\n' when the next chunk starts a new paragraph, '\n\n' a new section."""
    tail = text[len(text.rstrip()):]
    n = tail.count("\n")
    return BREAK_SECTION if n >= 2 else BREAK_PARAGRAPH if n == 1 else BREAK_NONE


RELEASE = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/"
# Pinned: a swapped release asset must not be loaded into onnxruntime unnoticed.
FILES = {
    MODEL_FILE: "7d5df8ecf7d4b1878015a32686053fd0eebe2bc377234608764cc0ef3636a6c5",
    VOICES_FILE: "bca610b8308e8d99f32e6fe4197e7ec01679264efed0cac9140fe9c29f1fbf7d",
}


def package_present() -> bool:
    from importlib.util import find_spec

    return find_spec("kokoro_onnx") is not None


def override_dir() -> Path | None:
    override = os.environ.get("HEARTH_KOKORO_DIR")
    return Path(override) if override else None


def model_dir() -> Path:
    """Where its files are: the first of hearth's folders that has them all."""
    if (d := override_dir()) is not None:
        return d
    dirs = paths.voice_dirs("kokoro")
    return next((d for d in dirs if (d / MODEL_FILE).is_file() and (d / VOICES_FILE).is_file()), dirs[0])


def installed() -> bool:
    """Package importable AND both model files present (cheap; no model load)."""
    d = model_dir()
    if not ((d / MODEL_FILE).is_file() and (d / VOICES_FILE).is_file()):
        return False
    try:
        import importlib.util

        return importlib.util.find_spec("kokoro_onnx") is not None
    except (ImportError, ValueError):
        return False


def lang_for(voice: str) -> str:
    return "en-gb" if voice.startswith("b") else "en-us"


def _trim(samples):
    """Drop the near-silent head/tail Kokoro leaves on a piece (uneven, so the
    gaps between pieces were uneven), keeping 25 ms so no onset is clipped."""
    import numpy as np

    loud = np.flatnonzero(np.abs(samples) > SILENCE_THRESHOLD)
    if not len(loud):
        return samples
    pad = 600  # 25 ms at 24 kHz
    return samples[max(0, loud[0] - pad): loud[-1] + 1 + pad]


def _to_wav(samples, sample_rate: int) -> bytes:
    import numpy as np

    pcm = (np.clip(samples, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(pcm)
    return buf.getvalue()


class KokoroEngine:
    def __init__(self) -> None:
        self._model = None
        self._voices: list[str] = []
        self._lock = threading.Lock()  # one synthesis (and one load) at a time
        self._last_used = 0.0
        self._reaper: asyncio.Task | None = None
        self._closing = threading.Event()

    # ── blocking helpers (run in a worker thread) ──────────────────────────
    def _ensure_loaded(self):
        if self._model is None:
            d = model_dir()
            try:
                # The import is inside: find_spec can succeed for a package
                # whose import then fails (no onnxruntime wheel, numpy ABI).
                import onnxruntime as rt
                from kokoro_onnx import Kokoro

                opts = rt.SessionOptions()
                opts.intra_op_num_threads = synth_threads()
                # kokoro_onnx's own choice: CPU unless ONNX_PROVIDER names another
                providers = [os.getenv("ONNX_PROVIDER") or "CPUExecutionProvider"]
                session = rt.InferenceSession(str(d / MODEL_FILE), opts, providers=providers)
                model = Kokoro.from_session(session, str(d / VOICES_FILE))
                voices = sorted(model.get_voices())
            except Exception as e:  # broken install, corrupt download, …
                raise KokoroError(f"kokoro failed to load: {e}") from e
            self._model, self._voices = model, voices
        self._last_used = time.monotonic()  # a load counts as use: don't reap it at once
        return self._model

    def _synth_blocking(self, text: str, voice: str, speed: float, cancel: threading.Event) -> bytes:
        import numpy as np

        with self._lock:
            model = self._ensure_loaded()
            if voice not in self._voices:
                raise KokoroError(f"unknown kokoro voice {voice!r}")
            parts, sr = [], 24000
            british = lang_for(voice) == "en-gb"
            pieces = split_pieces(text)
            ends_with = trailing_break(text)
            for n, (piece, brk) in enumerate(pieces):
                # A request whose client went away (stop, voice change) — or a
                # gateway shutting down — gives the engine back here, not after
                # the rest of its text.
                if cancel.is_set() or self._closing.is_set():
                    raise KokoroError("cancelled")
                try:
                    # Numbers, money and shorthand as words: the phonemizer
                    # reads "2.5%" as "two, five percent" (speech_text).
                    samples, sr = model.create(normalize(piece, british=british), voice=voice, speed=speed,
                                               lang=lang_for(voice))
                except Exception as e:
                    raise KokoroError(f"kokoro synthesis failed: {e}") from e
                if samples is not None and len(samples):
                    samples = _trim(samples)
                    parts.append(samples)
                    tail = piece.rstrip()[-1:]
                    if n + 1 == len(pieces):
                        brk = ends_with  # the text's end is a paragraph only if the client says so
                    if brk == BREAK_SECTION:
                        pause = PAUSE_SECTION_S
                    elif brk == BREAK_PARAGRAPH:
                        pause = PAUSE_PARAGRAPH_S
                    else:
                        pause = PAUSE_SENTENCE_S if tail in ".!?" else PAUSE_CLAUSE_S if tail in ":;" else 0.12
                    # the pause keeps pace with the voice: 1.2x speech, 1.2x shorter gaps
                    parts.append(np.zeros(int(sr * pause / speed), dtype=samples.dtype))
            self._last_used = time.monotonic()
            if not parts:
                raise KokoroError("kokoro produced no audio")
            return _to_wav(np.concatenate(parts), sr)

    # ── async API ───────────────────────────────────────────────────────────
    async def synth(self, text: str, voice: str | None = None, speed: float = 1.0) -> bytes:
        self._closing.clear()
        if not installed():
            raise KokoroError("kokoro not installed — run `hearth voice install kokoro`")
        speed = min(max(float(speed), 0.5), 2.0)
        self._ensure_reaper()
        cancel = threading.Event()
        try:
            return await asyncio.to_thread(self._synth_blocking, text, voice or DEFAULT_VOICE, speed, cancel)
        except asyncio.CancelledError:
            cancel.set()  # the thread can't be killed; stop it at the next sentence
            raise

    def is_voice_id(self, voice: str | None) -> bool:
        """Kokoro voice ids look like 'af_heart'; Piper's like 'en_US-amy-medium'."""
        if not isinstance(voice, str) or len(voice) < 4 or voice[2] != "_":
            return False
        return voice[:2].isalpha() and voice[:2].islower() and voice[3:].isalpha()

    def _ensure_reaper(self) -> None:
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        # A reaper left pending on a loop that has since closed never becomes
        # done(): replace any reaper that doesn't belong to the running loop.
        if self._reaper is None or self._reaper.done() or self._reaper.get_loop() is not loop:
            self._reaper = loop.create_task(self._reap())

    async def _reap(self) -> None:
        while True:
            await asyncio.sleep(min(60.0, IDLE_SECS))
            if self._model is None:
                return
            if time.monotonic() - self._last_used > IDLE_SECS and self._lock.acquire(blocking=False):
                try:
                    self._model = None
                    self._voices = []
                finally:
                    self._lock.release()
                return

    async def aclose(self) -> None:
        self._closing.set()  # an in-flight synthesis stops at its next sentence
        if self._reaper is not None:
            self._reaper.cancel()
            self._reaper = None
        # Wait out that sentence (off the event loop), then drop the model.
        await asyncio.to_thread(self._lock.acquire)
        try:
            self._model = None
            self._voices = []
        finally:
            self._lock.release()


engine = KokoroEngine()

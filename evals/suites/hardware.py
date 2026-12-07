"""Hardware A/B: prefill and decode speed, energy per answer, peak memory for each option set (num_batch, context, model build) on this machine (M0.11). Higher tokens/s is better."""

from __future__ import annotations

import os
import subprocess
import threading
import time

import httpx

from ..record import TaskResult
from ._engine import OLLAMA

VERSION = "1"
KIND = "higher"
ROLE = "primary_chat"
_WORDS = "river stone market lantern orbit copper meadow signal harbor quiet".split()

# Each arm: a name and the Ollama options it changes from the role's own.
# HEARTH_EVAL_MODELS (comma-separated) adds the same arms for other builds.
ARMS = [
    ("batch512-ctx64k", {"num_batch": 512, "num_ctx": 65536}),
    ("batch2048-ctx64k", {"num_batch": 2048, "num_ctx": 65536}),
    ("batch2048-ctx128k", {"num_batch": 2048, "num_ctx": 131072}),
    # MTP: how many tokens the model's own draft head proposes per step
    ("mtp0-ctx64k", {"num_batch": 2048, "num_ctx": 65536, "draft_num_predict": 0}),
    ("mtp2-ctx64k", {"num_batch": 2048, "num_ctx": 65536, "draft_num_predict": 2}),
    ("mtp3-ctx64k", {"num_batch": 2048, "num_ctx": 65536, "draft_num_predict": 3}),
]


def _available_mib() -> int:
    try:
        for line in open("/proc/meminfo"):
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) // 1024
    except OSError:
        pass
    return 0


class _Sampler(threading.Thread):
    """GPU power (integrated into joules), GPU memory and the runner's RSS, peak."""

    def __init__(self):
        super().__init__(daemon=True)
        self.stop, self.joules, self.vram, self.rss = threading.Event(), 0.0, 0, 0
        self.base = _available_mib()  # system memory taken while the arm runs (weights are mapped, not in RSS)

    def run(self):
        last = time.monotonic()
        while not self.stop.is_set():
            try:
                w, mem = subprocess.run(["nvidia-smi", "--query-gpu=power.draw,memory.used", "--format=csv,noheader,nounits"],
                                        capture_output=True, text=True, timeout=5).stdout.split(",")
                now = time.monotonic()
                self.joules += float(w) * (now - last)
                last = now
                self.vram = max(self.vram, int(float(mem)))
                self.rss = max(self.rss, self.base - _available_mib())
            except (OSError, ValueError, subprocess.TimeoutExpired):
                pass
            time.sleep(0.5)


def _model() -> str:
    return httpx.get("http://127.0.0.1:11435/admin/roles", timeout=5).json()["roles"][ROLE]["model"]


def _gen(model, prompt, opts, predict):
    return httpx.post(f"{OLLAMA}/api/generate", json={"model": model, "prompt": prompt, "stream": False, "think": False,
                                                      "options": {**opts, "num_predict": predict}}, timeout=1800).json()


def run(only=None) -> list[TaskResult]:
    from hearth import catalog
    models = [_model()] + [m.strip() for m in os.environ.get("HEARTH_EVAL_MODELS", "").split(",") if m.strip()]
    long_prompt = "Summarise in one line: " + " ".join(_WORDS[i % len(_WORDS)] for i in range(12000))
    out = []
    for model in models:
        for arm, change in ARMS:
            tid = f"{model}:{arm}"
            if only and only not in tid:
                continue
            opts = {**catalog.options(model), **change}
            httpx.post(f"{OLLAMA}/api/generate", json={"model": model, "keep_alive": 0}, timeout=120)
            time.sleep(3)
            s = _Sampler()
            s.start()
            t0 = time.monotonic()
            try:
                _gen(model, "hi", opts, 1)  # load with these options
                p = _gen(model, long_prompt, opts, 8)
                d = _gen(model, "Write a long story about a lighthouse keeper.", opts, 400)
                err = ""
            except (httpx.HTTPError, ValueError) as e:
                p = d = {}
                err = f"{type(e).__name__}: {e}"
            s.stop.set()
            s.join()
            secs = round(time.monotonic() - t0, 1)
            if not err and not all(k in p for k in ("prompt_eval_count", "prompt_eval_duration")):
                err = f"prefill failed: {str(p)[:200]}"
            if err or "eval_count" not in d:
                out.append(TaskResult(f"{tid}:decode-tok-s", None, None, secs, err or str(d)[:200]))
                continue
            pre = p["prompt_eval_count"] / (p["prompt_eval_duration"] / 1e9)
            dec = d["eval_count"] / (d["eval_duration"] / 1e9)
            note = f"{s.joules:.0f} J, peak VRAM {s.vram} MiB, RAM taken {s.rss} MiB"
            out.append(TaskResult(f"{tid}:prefill-tok-s", None, round(pre, 1), secs, note))
            out.append(TaskResult(f"{tid}:decode-tok-s", None, round(dec, 1), 0.0, note))
            out.append(TaskResult(f"{tid}:tokens-per-kJ", None, round(1000 * (p["prompt_eval_count"] + d["eval_count"]) / max(s.joules, 1), 1), 0.0, note))
    return out

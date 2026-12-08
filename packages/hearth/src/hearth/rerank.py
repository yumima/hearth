"""A cross-encoder reranker on the CPU (3.5): /v1/rerank scores how well each
passage answers a query, reading both together, which an embedding (each read
alone) can't. The GPU stays the chat model's.

The model is an ONNX export of a cross-encoder with its tokenizer.json, in
``<data>/models/reranker/`` (model.onnx, tokenizer.json): none is installed by
default, and without one /v1/rerank answers 503 and retrieval keeps its fused
order. Loaded on first use, let go after a while unused (it is a few hundred MB).
"""

from __future__ import annotations

import math
import os
import threading
import time
from pathlib import Path

from . import paths

MAX_TOKENS = 512        # a query and one passage, together
BATCH = 8
IDLE_SECONDS = 600


def model_dir() -> Path:
    return Path(os.environ.get("HEARTH_RERANKER_DIR") or paths.data_dir() / "models" / "reranker")


def installed() -> bool:
    d = model_dir()
    return (d / "model.onnx").is_file() and (d / "tokenizer.json").is_file()


class Reranker:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._session = None
        self._tok = None
        self._used = 0.0
        self._timer: threading.Timer | None = None

    def _load(self) -> None:
        if self._session is not None:
            return
        import onnxruntime as ort
        from tokenizers import Tokenizer
        d = model_dir()
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = max(1, (os.cpu_count() or 2) // 2)  # half: speech and the desktop share them
        self._session = ort.InferenceSession(str(d / "model.onnx"), opts, providers=["CPUExecutionProvider"])
        tok = Tokenizer.from_file(str(d / "tokenizer.json"))
        tok.enable_truncation(MAX_TOKENS)
        tok.enable_padding()
        self._tok = tok

    def _release_later(self) -> None:
        if self._timer:
            self._timer.cancel()
        self._timer = threading.Timer(IDLE_SECONDS, self._release)
        self._timer.daemon = True
        self._timer.start()

    def _release(self) -> None:
        with self._lock:
            if time.monotonic() - self._used >= IDLE_SECONDS - 1:
                self._session = self._tok = None

    def score(self, query: str, passages: list[str]) -> list[float]:
        """A relevance in 0..1 for each passage (blocking: call it in a thread)."""
        import numpy as np
        with self._lock:
            self._load()
            names = {i.name for i in self._session.get_inputs()}
            out: list[float] = []
            for i in range(0, len(passages), BATCH):
                enc = self._tok.encode_batch([(query, p) for p in passages[i:i + BATCH]])
                feed = {"input_ids": np.array([e.ids for e in enc], dtype=np.int64),
                        "attention_mask": np.array([e.attention_mask for e in enc], dtype=np.int64)}
                if "token_type_ids" in names:
                    feed["token_type_ids"] = np.array([e.type_ids for e in enc], dtype=np.int64)
                logits = self._session.run(None, {k: v for k, v in feed.items() if k in names})[0]
                for row in logits.reshape(len(enc), -1):
                    # one logit; or two (not relevant, relevant): softmax's second
                    x = float(row[-1] - row[0]) if len(row) == 2 else float(row[-1])
                    out.append(1.0 / (1.0 + math.exp(-max(-60.0, min(60.0, x)))))
            self._used = time.monotonic()
        self._release_later()
        return out


_instance: Reranker | None = None


def get() -> Reranker:
    global _instance
    if _instance is None:
        _instance = Reranker()
    return _instance

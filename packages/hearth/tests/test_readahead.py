"""The experts read into the file cache ahead of the first message."""

import struct

import pytest

from hearth import readahead


def _gguf(path, tensors, align=64):
    """A GGUF file with some values of each shape and the tensors given as (name, bytes)."""
    def text(s):
        return struct.pack("<Q", len(s)) + s.encode()
    values = [text("general.alignment") + struct.pack("<II", 4, align),
              text("a.name") + struct.pack("<I", 8) + text("some model"),
              text("a.flag") + struct.pack("<IB", 7, 1),
              text("a.words") + struct.pack("<IIQ", 9, 8, 2) + text("one") + text("three"),
              text("a.numbers") + struct.pack("<IIQ", 9, 6, 3) + b"\0" * 12]
    head = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(values)) + b"".join(values)
    data, infos = b"", b""
    for name, body in tensors:
        data += b"\0" * (-len(data) % align)
        infos += text(name) + struct.pack("<IQQIQ", 2, 1, len(body), 24, len(data))
        data += body
    head += infos
    path.write_bytes(head + b"\0" * (-len(head) % align) + data)
    return path


def test_only_the_experts_are_found_and_neighbours_joined(tmp_path):
    f = _gguf(tmp_path / "m.gguf", [("ngram_embd.weight", b"T" * 500), ("blk.0.ffn_up_exps.weight", b"A" * 128),
                                    ("blk.0.ffn_down_exps.weight", b"B" * 128), ("blk.0.attn_q.weight", b"q" * 70),
                                    ("blk.1.ffn_up_exps.weight", b"C" * 100)])
    parts = readahead.experts(f)
    whole = f.read_bytes()
    assert [whole[o:o + n].rstrip(b"\0") for o, n in parts] == [b"A" * 128 + b"B" * 128, b"C" * 100]


def test_a_model_without_experts_or_another_file_has_none(tmp_path):
    assert readahead.experts(_gguf(tmp_path / "d.gguf", [("blk.0.ffn_up.weight", b"x" * 64)])) == []
    (tmp_path / "x").write_bytes(b"something else entirely")
    assert readahead.experts(tmp_path / "x") == []


@pytest.mark.skipif(not hasattr(readahead.os, "pread"), reason="no pread here")
def test_they_are_read_only_where_there_is_room(tmp_path, monkeypatch):
    f = _gguf(tmp_path / "m.gguf", [("blk.0.ffn_up_exps.weight", b"A" * 300)])
    monkeypatch.setattr(readahead, "_available", lambda: readahead._SPARE + 10_000)
    assert readahead.read(f) == 300
    monkeypatch.setattr(readahead, "_available", lambda: readahead._SPARE)
    assert readahead.read(f) == 0


@pytest.mark.skipif(not hasattr(readahead.os, "pread"), reason="no pread here")
def test_a_slow_disk_is_not_waited_for(tmp_path, monkeypatch):
    f = _gguf(tmp_path / "m.gguf", [("blk.0.ffn_up_exps.weight", b"A" * 300)])
    monkeypatch.setattr(readahead, "_available", lambda: readahead._SPARE + 10_000)
    monkeypatch.setattr(readahead, "MOST_S", 0.0)
    assert readahead.read(f) == 0


def test_models_not_in_use_are_let_go_of_first_but_never_the_file_of_one_that_is(monkeypatch):
    files = {"used": "/f/a", "its-other-name": "/f/a", "old": "/f/b", "elsewhere": None}
    did = []

    class Tags:
        def json(self):
            return {"models": [{"name": n} for n in files]}
    monkeypatch.setattr(readahead.httpx, "get", lambda *a, **k: Tags())
    monkeypatch.setattr(readahead, "file_of", lambda _, m: files[m])
    monkeypatch.setattr(readahead, "let_go", lambda p: did.append(("let go", p)))
    monkeypatch.setattr(readahead, "read", lambda p: did.append(("read", p)) or 1)
    readahead.start("http://o", ["used"]).join(5)
    assert did == [("let go", "/f/b"), ("read", "/f/a")]


def test_an_ollama_that_does_not_answer_costs_nothing():
    readahead.start("http://127.0.0.1:1", ["m"]).join(15)
    assert readahead._running.acquire(blocking=False)
    readahead._running.release()

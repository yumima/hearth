"""The eval harness itself: records keep what explains a score, and the gate allows for noise."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # the repo top, where evals/ lives

from evals import gate, record  # noqa: E402
from evals.record import Record, TaskResult


def _rec(kind, results, version="1", suite="s"):
    if kind == "pass":
        tasks = [TaskResult(f"t{i}", ok) for i, ok in enumerate(results)]
    else:
        tasks = [TaskResult(tid, None, v) for tid, v in results]
    return Record(suite, version, kind, "2026-12-07T10:00:00+00:00", 1.0, {"commit": "abc"}, tasks)


def test_pass_score_and_round_trip(tmp_path, monkeypatch):
    monkeypatch.setattr(record, "RESULTS", tmp_path)
    r = _rec("pass", [True, True, False, None])
    assert abs(r.score - 2 / 3) < 1e-9
    p = r.save()
    assert json.loads(p.read_text())["score"] == r.score
    back = record.load(p)
    assert back.score == r.score and back.env == {"commit": "abc"}
    assert record.records("s")[0][1].tasks[2].passed is False


def test_no_baseline_passes():
    ok, why = gate.check(_rec("pass", [True]), [])
    assert ok and "no baseline" in why


def test_a_drop_within_noise_passes_and_beyond_fails():
    base = [_rec("pass", [True] * 25 + [False] * 25)]   # 50%, n=50: noise ≈ ±19.6 points for two runs
    assert gate.check(_rec("pass", [True] * 20 + [False] * 30), base)[0]       # 40%
    assert not gate.check(_rec("pass", [True] * 10 + [False] * 40), base)[0]   # 20%


def test_measured_noise_from_repeated_baselines():
    base = [_rec("pass", [True] * k + [False] * (20 - k)) for k in (10, 10, 10)]
    assert gate.noise(base) == 1 / 20  # identical runs still allow one task's worth
    assert gate.check(_rec("pass", [True] * 9 + [False] * 11), base)[0]
    assert not gate.check(_rec("pass", [True] * 8 + [False] * 12), base)[0]


def test_one_task_baseline_allows_one_task():
    assert gate.noise([_rec("pass", [True])]) == 1.0


def test_records_in_the_same_second_are_both_kept(tmp_path, monkeypatch):
    monkeypatch.setattr(record, "RESULTS", tmp_path)
    a, b = _rec("pass", [True]).save(), _rec("pass", [False]).save()
    assert a != b and a.exists() and b.exists()


def test_baseline_needs_runs_and_real_records(tmp_path, monkeypatch, capsys):
    from evals import __main__ as m
    monkeypatch.setattr(record, "RESULTS", tmp_path)
    monkeypatch.setattr(m, "BASELINE", tmp_path / "baseline.json")
    assert m.main(["baseline", "vision"]) == 2
    _rec("pass", [True], suite="coding-claude").save()
    assert m.main(["baseline", "coding-claude", "nope.json"]) == 2
    assert m.main(["baseline", "coding-claude"]) == 0          # the coding suite's other series
    assert m.main(["gate", "coding-claude"]) == 0
    assert "coding-claude" in json.loads((tmp_path / "baseline.json").read_text())


def test_memory_judges_never_told():
    from evals.suites import memory
    import re as _re  # noqa: F401
    judge = memory.judge_never_said
    assert judge("You never mentioned a dog — you told me about a cat named Pixel.")
    assert judge("You haven’t told me about a dog.")
    assert not judge("Your dog is Rex — noted from session 12.")
    assert not judge("Nothing noted.")


def test_other_suite_versions_are_not_compared():
    ok, why = gate.check(_rec("pass", [False] * 10, version="2"), [_rec("pass", [True] * 10)])
    assert ok and "no baseline" in why


def test_measured_suites_gate_per_task():
    base = [_rec("lower", [("ttft", 1.0), ("decode", 3.0)])]
    ok, why = gate.check(_rec("lower", [("ttft", 1.1), ("decode", 3.2)]), base)
    assert ok, why
    ok, why = gate.check(_rec("lower", [("ttft", 2.0), ("decode", 3.0)]), base)
    assert not ok and "✗ ttft" in why
    # trial suffixes still match their task
    assert gate.check(_rec("lower", [("ttft#2", 1.0)]), base)[0]


def test_every_suite_declares_itself():
    from evals.__main__ import _suites
    s = _suites()
    assert {"tools", "contract", "latency", "rag", "citations", "canaries", "vision", "coding", "memory"} <= set(s)
    for mod in s.values():
        assert mod.KIND in ("pass", "lower", "higher") and mod.VERSION and mod.__doc__


@pytest.mark.skipif(os.name == "nt", reason="a task's tests make symlinks")
def test_coding_tasks_are_sound():
    from evals.suites import coding
    assert len(coding.tasks()) >= 20
    assert coding.self_check() == []

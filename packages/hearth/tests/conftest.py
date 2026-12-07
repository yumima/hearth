"""The CLI's tests drive the in-process coding agent; the agent core has its own (test_agent_core.py)."""

import pytest


@pytest.fixture(autouse=True)
def _in_process_agent(monkeypatch, tmp_path_factory):
    monkeypatch.setenv("HEARTH_AGENT_CORE", "0")
    # checkpoints, sessions and the agent token go to a test's own folder, never ~/.hearth
    monkeypatch.setenv("HEARTH_HOME", str(tmp_path_factory.mktemp("hearth-home")))

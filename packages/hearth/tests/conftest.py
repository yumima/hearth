"""The CLI's tests drive the in-process coding agent; the agent core has its own (test_agent_core.py)."""

import pytest


@pytest.fixture(autouse=True)
def _in_process_agent(monkeypatch):
    monkeypatch.setenv("HEARTH_AGENT_CORE", "0")

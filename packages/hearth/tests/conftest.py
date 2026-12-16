"""The CLI's tests drive the in-process coding agent; the agent core has its own (test_agent_core.py)."""

import pytest


@pytest.fixture(autouse=True)
def _in_process_agent(monkeypatch, tmp_path_factory):
    monkeypatch.setenv("HEARTH_AGENT_CORE", "0")
    # checkpoints, sessions and the agent token go to a test's own folder, never ~/.hearth
    monkeypatch.setenv("HEARTH_HOME", str(tmp_path_factory.mktemp("hearth-home")))


@pytest.fixture(autouse=True)
def _no_real_gpu_switch(monkeypatch, tmp_path_factory):
    """The laptop's GPU switch is this machine's: tests see none (4.12)."""
    from hearth import gpu
    none = tmp_path_factory.mktemp("no-asus")
    monkeypatch.setattr(gpu, "_ASUS", none)
    monkeypatch.setattr(gpu, "_ARMOURY", none)


@pytest.fixture(autouse=True)
def _no_owner_pronunciations(monkeypatch, tmp_path_factory):
    """The owner's pronunciations.txt is theirs: each test reads its own folder's."""
    from hearth import speech_text
    path = tmp_path_factory.mktemp("pronunciations") / speech_text.PRONUNCIATIONS_FILE
    monkeypatch.setattr(speech_text, "pronunciations_path", lambda: path)

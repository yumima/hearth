"""No test sees the real home: chats, lessons and settings are kept there."""

import pytest


@pytest.fixture(autouse=True)
def _a_home_of_its_own(tmp_path_factory, monkeypatch):
    home = tmp_path_factory.mktemp("home")
    for name in ("HOME", "USERPROFILE"):
        monkeypatch.setenv(name, str(home))
    for name in ("XDG_CONFIG_HOME", "XDG_DATA_HOME", "XDG_STATE_HOME"):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture(autouse=True)
def _no_live_reranker(monkeypatch):
    """Tests never reach a running engine's reranker (3.5)."""
    from hearth_client.mcp_servers import rag
    monkeypatch.setattr(rag, "RERANK_URL", "none")
    monkeypatch.setattr(rag, "_rerank_off_until", 0.0)

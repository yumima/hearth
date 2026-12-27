"""FastAPI app factory.

Builds the backend-adapter registry from config at startup and closes it on
shutdown. The gateway holds no model state of its own — it resolves roles and
proxies to backends.
"""

from __future__ import annotations

import asyncio
import os

from contextlib import asynccontextmanager

from fastapi import FastAPI

from . import __version__
from . import backends as backends_mod
from . import config as cfgmod
from . import tts
from . import kokoro_tts
from . import searxng
from . import gpu, ollama_supervisor, power, schedule
from .gpu import GpuLeaseMiddleware
from .middleware import SecurityMiddleware
from .provision import Provisioner
from .routes import admin, agent, v1, webui


def create_app(
    cfg: cfgmod.Config | None = None,
    *,
    allow_any_host: bool = False,
    api_key: str | None = None,
    backends_override: dict | None = None,
) -> FastAPI:
    """Build the gateway app.

    ``backends_override`` injects a pre-built adapter registry (used by tests
    with fakes); otherwise adapters are built from ``cfg.backends`` and closed
    on shutdown.
    """
    cfg = cfg or cfgmod.load()

    if backends_override is not None:
        registry = backends_override
        owned = False
    else:
        # httpx.AsyncClient construction doesn't need a running loop, so we can
        # build adapters eagerly. Doing it here (not in lifespan) means
        # app.state is populated even when the lifespan never runs — e.g. a
        # TestClient used without its `with` block.
        registry = {
            name: backends_mod.build(name, b.type, b.base_url, b.resolve_api_key())
            for name, b in cfg.backends.items()
        }
        owned = True

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        ollama = next((b.base_url for b in cfg.backends.values() if b.type == "ollama"), None)
        saver = asyncio.create_task(power.saver(app.state.gpu, ollama)) if ollama else None  # (4.14)
        sup = app.state.supervisor
        follow = asyncio.create_task(ollama_supervisor.follow(
            app.state.gpu, sup, lambda: app.state.pulling > 0 or app.state.provisioner.busy())) if sup else None
        timer = asyncio.create_task(schedule.loop()) if owned and not os.environ.get("HEARTH_NO_SCHEDULE") else None  # (5.9)
        try:
            yield
        finally:
            if saver is not None:
                saver.cancel()
            if follow is not None:
                follow.cancel()
            if timer is not None:
                timer.cancel()
                schedule.stop_running()
            app.state.provisioner.close()
            for f in app.state.at_shutdown:
                f()
            searxng.shutdown()
            await tts.pool.aclose()
            await kokoro_tts.engine.aclose()
            if owned:
                for b in registry.values():
                    await b.aclose()

    app = FastAPI(title="hearth", version=__version__, lifespan=lifespan)
    app.state.cfg = cfg
    app.state.backends = registry
    app.state.provisioner = Provisioner(cfg)
    app.state.gpu = gpu.Scheduler()  # (4.12: who has the GPU)
    app.state.supervisor = None  # `hearth serve` sets it, where Ollama is its to start
    app.state.pulling = 0  # downloads through /admin/models/pull
    app.state.at_shutdown = []  # called as the server goes down, before anything else is closed
    app.state.shutdown = None  # `hearth serve` sets it: /admin/shutdown ends the server
    app.add_middleware(GpuLeaseMiddleware)  # (inside the security check: 4.12)
    app.add_middleware(
        SecurityMiddleware, allow_any_host=allow_any_host, api_key=api_key
    )
    app.include_router(v1.router, prefix="/v1")
    app.include_router(admin.router, prefix="/admin")
    app.include_router(agent.router, prefix="/agent/v1")
    app.include_router(webui.router)  # the setup page, at /
    return app

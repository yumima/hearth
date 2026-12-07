"""A ComfyUI node with no nodes: it refuses any request whose Host header isn't
this machine's loopback name.

ComfyUI listens on 127.0.0.1, which a web page can still reach through DNS
rebinding: its own name re-resolved to 127.0.0.1, so the browser sends the
page's name as Host, and ComfyUI's own check (Host against Origin) passes,
since both are the page's. With this, the page could queue GPU jobs, upload
files and read every prompt and image. hearth copies this file into a folder of
its own and points ComfyUI at it (comfy_supervisor.guard_config); it is loaded
before the server starts listening, and adds the check to every route. hearth
then asks with a foreign Host and expects 403 (comfy_supervisor._check_guard).
"""

import os

from aiohttp import web

import server  # ComfyUI's

# Loopback, and the names hearth was told to reach it by (a COMFYUI_URL on the
# network, with --listen): HEARTH_COMFY_HOSTS, comma-separated.
_LOCAL_NAMES = {"127.0.0.1", "localhost", "::1"} | {
    h.strip().lower().strip("[]") for h in os.environ.get("HEARTH_COMFY_HOSTS", "").split(",") if h.strip()}


def _name(host: str) -> str:
    host = host.strip().lower()
    if host.startswith("["):  # [::1]:8188
        return host[1:host.find("]")] if "]" in host else host
    return host.rsplit(":", 1)[0] if host.count(":") == 1 else host


@web.middleware
async def hearth_host_guard(request: web.Request, handler):
    if _name(request.headers.get("Host", "")) not in _LOCAL_NAMES:
        return web.Response(status=403, text="host not allowed")
    return await handler(request)


server.PromptServer.instance.app.middlewares.append(hearth_host_guard)

NODE_CLASS_MAPPINGS: dict = {}
NODE_DISPLAY_NAME_MAPPINGS: dict = {}

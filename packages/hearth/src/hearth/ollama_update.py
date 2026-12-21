"""A newer Ollama than the one hearth came with, when the person asks for it
(`hearth update ollama`), and back.

It is put beside the one in use (data_dir()/ollama/VERSION), checked against the
SHA-256 its makers publish, and kept only if the chat model still answers with it.
Which one was chosen is in data_dir()/ollama/chosen; paths.ollama_version() reads it.
A source checkout has it, too.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import time
from typing import Callable
from urllib.parse import urlsplit

import httpx

from . import config as cfgmod
from . import hardware, install, ollama_supervisor, paths, procs, tokens
from .provision import Problem, same_model

LATEST = "https://api.github.com/repos/ollama/ollama/releases/latest"
# As in installer/pins.json, which says it for the one hearth comes with.
FILES = {"linux-x86_64": "ollama-linux-amd64.tar.zst", "linux-x86_64-amd": "ollama-linux-amd64-rocm.tar.zst",
         "windows-x86_64": "ollama-windows-amd64.zip", "windows-x86_64-amd": "ollama-windows-amd64-rocm.zip",
         "macos-arm64": "ollama-darwin.tgz"}

Say = Callable[[str], None]


def latest() -> install.Release:
    """The newest one its makers call finished (no release candidate)."""
    r = httpx.get(LATEST, follow_redirects=True, timeout=30.0, headers={"Accept": "application/vnd.github+json"})
    if r.status_code != 200:
        raise Problem(f"Ollama's releases could not be read (HTTP {r.status_code}). Try again later.")
    data = r.json()
    version = str(data.get("tag_name") or "").removeprefix("v")
    assets = {a["name"]: a for a in data.get("assets") or []}
    if not paths.version_tuple(version) or any(
            not str((assets.get(n) or {}).get("digest") or "").startswith("sha256:") for n in FILES.values()):
        raise Problem("Ollama's newest release is not complete yet. Try again later.")
    return install.Release({"ollama": {"version": version, "archives": {
        k: [{"url": assets[n]["browser_download_url"], "size": int(assets[n]["size"]),
             "sha256": assets[n]["digest"].removeprefix("sha256:")}] for k, n in FILES.items()}}}, "")


def running(cfg: cfgmod.Config) -> str:
    """The version that answers now, or ""."""
    try:
        return str(httpx.get(f"{_base(cfg)}/api/version", timeout=3.0).json().get("version") or "")
    except (httpx.HTTPError, ValueError):
        return ""


def installed(cfg: cfgmod.Config) -> str:
    """The version there is: the one that answers, else what the program says of itself."""
    if version := running(cfg) or paths.ollama_version():
        return version
    try:
        out = subprocess.run([ollama_supervisor.ollama_binary() or "", "--version"], capture_output=True, text=True, timeout=15)
    except (OSError, subprocess.TimeoutExpired):
        return ""
    found = re.findall(r"\d+(?:\.\d+)+", out.stdout + out.stderr)
    return found[-1] if found else ""


def _base(cfg: cfgmod.Config) -> str:
    b = cfg.backends.get("ollama")
    if b is None:
        raise Problem("This hearth uses no Ollama.")
    return b.base_url.rstrip("/")


def _ours(cfg: cfgmod.Config) -> None:
    """hearth can only change the one that it starts itself."""
    if os.environ.get("HEARTH_OLLAMA_BIN"):
        raise Problem("HEARTH_OLLAMA_BIN says which Ollama to run: update that one, or unset it.")
    base = _base(cfg)
    if not ollama_supervisor.is_up(base):
        return
    try:
        was = json.loads(ollama_supervisor.pid_path().read_text())
        if was["base_url"].rstrip("/") == base and procs.started_at(int(was["pid"])) == float(was["started"]):
            return
    except (OSError, ValueError, KeyError, TypeError):
        pass
    raise Problem(f"The Ollama at {urlsplit(base).netloc} was not started by hearth: update it where it came from.")


def _choose(version: str) -> None:
    f = paths.chosen_ollama()
    if not version:
        f.unlink(missing_ok=True)
        return
    tmp = f.with_suffix(".tmp")
    tmp.write_text(version)
    os.replace(tmp, f)


def _chosen() -> str:
    try:
        return paths.chosen_ollama().read_text().strip()
    except OSError:
        return ""


def _check(cfg: cfgmod.Config, version: str, say: Say) -> None:
    """It is this version that answers, and the chat model answers with it."""
    deadline = time.monotonic() + 60
    while (now := running(cfg)) != version and time.monotonic() < deadline:
        time.sleep(0.5)
    if now != version:
        raise Problem(f"Ollama {version} did not start" + (f" ({now} answers)" if now else ""))
    role, base = cfg.roles.get("primary_chat"), _base(cfg)
    if role is None or role.backend != "ollama":
        return
    here = [m["name"] for m in httpx.get(f"{base}/api/tags", timeout=10.0).json().get("models") or []]
    if not any(same_model(role.model, n) for n in here):
        return
    say(f"Checking that {role.model} answers with it…")
    r = httpx.post(f"http://{cfg.bind_host}:{cfg.bind_port}/v1/chat/completions", timeout=600.0, headers=tokens.own_header(),
                   json={"model": "primary_chat", "max_tokens": 30, "chat_template_kwargs": {"enable_thinking": False},
                         "messages": [{"role": "user", "content": "Say hello."}]})
    try:
        text = (r.json()["choices"][0]["message"].get("content") or "").strip()
    except (ValueError, KeyError, IndexError, TypeError, AttributeError):
        text = ""
    if r.status_code != 200 or not text:
        raise Problem(f"{role.model} does not answer with Ollama {version}: "
                      + (r.text[:300] if r.status_code != 200 else "an empty answer"))


def _switch(cfg: cfgmod.Config, version: str, restart: Callable[[], int] | None, check: Callable[[], None]) -> None:
    """To this one ("": the one hearth came with), or, whatever goes wrong, not at all."""
    before = _chosen()
    _choose(version)
    if restart is None:
        return
    try:
        if restart() != 0:
            raise Problem("hearth did not start again")
        check()
    except BaseException as e:
        _choose(before)
        again = restart()
        if not isinstance(e, Exception):
            raise
        raise Problem(f"{str(e) or type(e).__name__}\nhearth is back on the Ollama it had"
                      + ("." if again == 0 else ", and did not start: `hearth logs`.")) from e


def update(cfg: cfgmod.Config, rel: install.Release, restart: Callable[[], int] | None, say: Say) -> None:
    """`restart`: how hearth is started again; None if it does not run."""
    _ours(cfg)
    install.root().mkdir(parents=True, exist_ok=True)
    version = install.get_ollama(rel, hardware.probe(), say)
    try:
        _switch(cfg, version, restart, lambda: _check(cfg, version, say))
    finally:
        install.tidy_engines()  # the one before, or this one if it was not kept
    say(f"hearth runs on Ollama {version}." if restart else
        f"Ollama {version} is here, and is used when hearth is started. It was not tried: hearth does not run.")


def rollback(cfg: cfgmod.Config, restart: Callable[[], int] | None, say: Say) -> None:
    _ours(cfg)
    was = _chosen()
    if not was:
        raise Problem("hearth runs on the Ollama it came with: there is nothing to go back from.")
    _choose("")
    there = ollama_supervisor.ollama_binary()
    _choose(was)
    if there is None:
        raise Problem("There is no other Ollama here to go back to.")

    def check() -> None:
        if not running(cfg):
            raise Problem("Ollama did not start")

    _switch(cfg, "", restart, check)
    if was != paths.ollama_version():
        shutil.rmtree(install.root() / "ollama" / was, ignore_errors=True)
    say("hearth is back on the Ollama it came with" + (f": {running(cfg)}." if restart else ", when it is started."))

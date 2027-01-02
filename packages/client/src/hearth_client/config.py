"""Hearth configuration — providers + the active model.

M0 scope: a single default provider (local **hearth**, OpenAI-compatible on
loopback) and the active model. Stored at ``~/.config/hearth-client/config.yaml``;
sensible defaults apply when it's absent, so a fresh install Just Works against
a running hearth with zero config.

Forward shape (M1+): multiple providers (OpenAI/Anthropic/…), profiles that
bundle ``provider + model + mcp servers + system prompt``, and an ``mcp_servers``
section. Kept deliberately small here.
"""

from __future__ import annotations

import copy
import ipaddress
import logging
import os
import threading
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlparse

import yaml

# hearth's OpenAI-compatible gateway on loopback (see github.com/hanlexon/hearth).
DEFAULT_HEARTH_URL = "http://127.0.0.1:11435/v1"

log = logging.getLogger("hearth_client.config")


class ConfigError(RuntimeError):
    """config.yaml can't be read, so it is not written over: the reason, in words."""


def own_token_header(url: str | None = None) -> dict[str, str]:
    """hearth's own client token (5.13), if the engine has made one: for the
    window's calls to the engine on this machine (none to an address elsewhere)."""
    if url is not None:
        try:
            host = urlparse(url).hostname or ""
            if not (host == "localhost" or ipaddress.ip_address(host).is_loopback):
                return {}
        except ValueError:
            return {}
    try:
        home = Path(os.environ.get("HEARTH_HOME") or "~/.hearth").expanduser()
        t = (home / "tokens" / "hearth").read_text(encoding="utf-8").strip()
        return {"Authorization": f"Bearer {t}"} if t else {}
    except OSError:
        return {}


@dataclass
class Provider:
    """An OpenAI-compatible backend. ``api_key`` is empty for local hearth."""
    type: str = "openai"          # only "openai" (compatible) in M0
    base_url: str = DEFAULT_HEARTH_URL
    api_key: str = ""

    def may_be_hearth(self) -> bool:
        """An engine on this machine, by whatever name it is configured. (Told
        apart from a cloud, which may refuse hearth's own fields, by having no
        key; another local engine ignores them.)"""
        try:
            host = urlparse(self.base_url).hostname or ""
            local = host == "localhost" or ipaddress.ip_address(host).is_loopback
        except ValueError:
            local = False
        return local and not self.api_key

    def headers(self) -> dict[str, str]:
        if self.api_key:
            return {"Authorization": f"Bearer {self.api_key}"}
        # (5.13: hearth on this machine may want a client token: the window carries
        # hearth's own, which only this account can read; none is made here)
        return own_token_header() if self.may_be_hearth() else {}


@dataclass
class Config:
    host: str = "127.0.0.1"       # the client's own local server (loopback only)
    port: int = 8765
    provider: str = "hearth"      # the active provider key
    model: str = "primary_chat"   # hearth role alias by default
    vision_model: str = "vision"  # model/role used when a message carries an image
                                  # (hearth's `vision` role); "" disables routing
    # The system prompt a chat starts with when it has none of its own: "" for
    # hearth's (prompts.DEFAULT_SYSTEM), "none" for no system prompt at all.
    system_prompt: str = ""
    # What the user tells every chat about themselves and how to answer (4.10):
    # added after the system prompt, before a project's instructions.
    instructions: str = ""
    tts_model: str = ""           # the engine of that voice, as /audio/voices names it
    tts_voice: str = ""           # voice id for read-aloud (e.g. "en_US-amy-medium");
                                  # "" lets the backend pick its default voice
    web_search: bool = True       # ask hearth to add its web search/fetch to chats;
                                  # false keeps a chat (and your tools' results) off the web
    memory: bool = True           # memory across chats (5.2): the memory file in each chat, and its tools
    remote: bool = False          # (5.14) also listen on this computer's overlay-network addresses, for paired devices
    auto_retrieve: bool = True    # look in your indexed files before each question (3.6);
                                  # only passages that clearly bear on it are added
    providers: dict[str, Provider] = field(default_factory=lambda: {"hearth": Provider()})
    # name -> mcp_host.ServerConfig (kept as Any to avoid importing the MCP SDK
    # at config-import time; empty by default → it behaves as a plain chat).
    mcp_servers: dict = field(default_factory=dict)
    # Not a setting: why config.yaml could not be read ("" when it could). While
    # it is set these are the defaults, and save() refuses to write them over it.
    load_error: str = ""

    def active(self) -> Provider:
        return self.providers.get(self.provider, Provider())


def config_path() -> Path:
    base = os.environ.get("XDG_CONFIG_HOME") or str(Path.home() / ".config")
    return Path(base) / "hearth-client" / "config.yaml"


def state_dir() -> Path:
    """Per-user state dir for runtime files (pidfile, server log). XDG default
    is ~/.local/state/hearth-client — separate from config so it can be wiped safely."""
    base = os.environ.get("XDG_STATE_HOME") or str(Path.home() / ".local" / "state")
    return Path(base) / "hearth-client"


def pid_path() -> Path:
    return state_dir() / "hearth-client.pid"


def log_path() -> Path:
    return state_dir() / "hearth-client.log"


def _globs(v) -> list[str]:
    """A list of patterns, as written: one pattern alone (a string) is a list of one."""
    if isinstance(v, str):
        return [v] if v.strip() else []
    return [str(x) for x in v if isinstance(x, (str, int))] if isinstance(v, list) else []


def _unreadable(p: Path, e: Exception) -> str:
    """Why the settings file can't be read, for the person: its path, the line, the problem."""
    mark = getattr(e, "problem_mark", None)
    if mark is not None:
        return f"{p} line {mark.line + 1}: {getattr(e, 'problem', None) or e}"
    if isinstance(e, OSError):
        return f"{p}: {e.strerror or e}"
    return f"{p}: {e}"


def load() -> Config:
    """Load config, falling back to all-defaults (hearth on :11435) when the file
    is absent or unreadable — it must never fail to start over config. An
    unreadable file is not quietly replaced: ``load_error`` says why, and save()
    won't write over it."""
    cfg = Config()
    p = config_path()
    if not p.exists():
        return cfg
    try:
        data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        if not isinstance(data, dict):
            raise ValueError("it is not a list of settings (name: value)")
        return _parse(cfg, data)
    except Exception as e:  # noqa: BLE001 (any setting of a wrong shape, too)
        # There are settings and they cannot be read: one of them may be
        # web_search: false, so the web stays off.
        cfg = Config(web_search=False, load_error=_unreadable(p, e))
        log.warning("settings unreadable, defaults in use (nothing is saved over them): %s", cfg.load_error)
        return cfg


def _parse(cfg: Config, data: dict) -> Config:
    cfg.host = data.get("host", cfg.host)
    try:
        cfg.port = int(data.get("port", cfg.port))
    except (TypeError, ValueError):
        pass
    cfg.provider = data.get("provider", cfg.provider)
    cfg.model = data.get("model", cfg.model)
    cfg.vision_model = data.get("vision_model", cfg.vision_model)
    cfg.system_prompt = str(data.get("system_prompt") or "")
    cfg.instructions = str(data.get("instructions") or "")[:8000]
    cfg.tts_voice = data.get("tts_voice", cfg.tts_voice)
    cfg.tts_model = data.get("tts_model", cfg.tts_model)
    # Off unless it plainly says on: a typo must not put a chat on the web.
    cfg.web_search = data.get("web_search", cfg.web_search) is True
    cfg.auto_retrieve = data.get("auto_retrieve", True) is not False
    cfg.memory = data.get("memory", True) is not False
    cfg.remote = data.get("remote", False) is True
    provs = data.get("providers") or {}
    if isinstance(provs, dict) and provs:
        cfg.providers = {}
        for name, v in provs.items():
            v = v or {}
            cfg.providers[name] = Provider(
                type=v.get("type", "openai"),
                base_url=v.get("base_url", DEFAULT_HEARTH_URL),
                api_key=v.get("api_key", ""),
            )
    cfg.providers.setdefault(cfg.provider, Provider())  # active must resolve

    mcps = data.get("mcp_servers") or {}
    if isinstance(mcps, dict) and mcps:
        from .mcp_host import ServerConfig  # lazy — only import the MCP SDK if configured
        out: dict = {}
        for name, v in mcps.items():
            v = v or {}
            out[name] = ServerConfig(
                command=v.get("command", ""),
                args=list(v.get("args") or []),
                env=dict(v.get("env") or {}),
                enabled=bool(v.get("enabled", False)),
                auto_approve=_globs(v.get("auto_approve")),
                deny=_globs(v.get("deny")),
                ask=_globs(v.get("ask")),
                **({"call_timeout": float(v["call_timeout"])} if v.get("call_timeout") else {}),
            )
        _upgrade_seeds(out)
        cfg.mcp_servers = out
    return cfg


# The folder the model's file tools may read (the file server's and the RAG
# index's): not the whole home folder, which holds ~/.ssh and every key and
# token. ~/Documents, made if it isn't there (a file server won't start on a
# folder that doesn't exist). npm packages are pinned: npx would otherwise fetch
# whatever is newest on each start. Both ask for Node 24 (they run on 22 with a
# warning).
_PINS = {"filesystem": "@modelcontextprotocol/server-filesystem@2.4.2",
         "memory": "@modelcontextprotocol/server-memory@2.2.3"}


def files_folder() -> str:
    d = Path.home() / "Documents"
    try:
        d.mkdir(exist_ok=True)
    except OSError:
        pass
    return str(d)


def seed_args(name: str, folder: str | None = None) -> list[str]:
    """The args of the seeded npx servers, as this version writes them."""
    if name == "filesystem":
        return ["-y", _PINS["filesystem"], folder or files_folder()]
    return ["-y", _PINS[name]]


def _upgrade_seeds(servers: dict) -> None:
    """Seeds that earlier versions wrote, untouched, become what they are now:
    the file server reached the whole home folder, npx fetched the newest
    version on each start, and the RAG index had no bounds. Only the seeded
    names, and only args exactly as they were written: what someone changed is
    theirs."""
    fs, mem, rag = servers.get("filesystem"), servers.get("memory"), servers.get("rag")
    if fs and fs.args == ["-y", "@modelcontextprotocol/server-filesystem", str(Path.home())]:
        fs.args = seed_args("filesystem")
    if mem and mem.args == ["-y", "@modelcontextprotocol/server-memory"]:
        mem.args = seed_args("memory")
    if rag and not rag.env.get("HEARTH_RAG_ROOTS") and fs and fs.args[:2] == seed_args("filesystem", "x")[:2]:
        rag.env["HEARTH_RAG_ROOTS"] = os.pathsep.join(a for a in fs.args[2:] if not a.startswith("-"))


_SAVE_LOCK = threading.RLock()


def update(change, base: Config | None = None) -> Config:
    """One change, made to config.yaml as it is NOW (read again, changed, written,
    under one lock): what was changed since — by `hearth client …` while the
    window ran — stays. ``base``: what to start from when there is no file yet.
    Returns what was written. Raises ConfigError if the file can't be read."""
    with _SAVE_LOCK:
        if config_path().exists() or base is None:
            cfg = load()
        else:
            cfg = copy.deepcopy(base)
            cfg.load_error = ""  # (no file: nothing to write over)
        change(cfg)
        save(cfg)
    return cfg


def save(cfg: Config) -> Path:
    """Write ``cfg`` back to ~/.config/hearth-client/config.yaml; returns the path.
    Refuses (ConfigError) when ``cfg`` is the defaults that stand in for a file
    that can't be read: they would replace the person's settings."""
    p = config_path()
    if cfg.load_error:
        raise ConfigError(f"settings not saved: {cfg.load_error} — fix the file "
                          f"(hearth client config edit), then restart the window (hearth client restart)")
    p.parent.mkdir(parents=True, exist_ok=True)
    data: dict = {
        "host": cfg.host,
        "port": cfg.port,
        "provider": cfg.provider,
        "model": cfg.model,
        "vision_model": cfg.vision_model,
        **({"system_prompt": cfg.system_prompt} if cfg.system_prompt else {}),
        **({"instructions": cfg.instructions} if cfg.instructions else {}),
        "tts_model": cfg.tts_model,
        "tts_voice": cfg.tts_voice,
        "web_search": cfg.web_search,
        **({} if cfg.auto_retrieve else {"auto_retrieve": False}),
        **({} if cfg.memory else {"memory": False}),
        **({"remote": True} if cfg.remote else {}),
        "providers": {
            n: {"type": pr.type, "base_url": pr.base_url,
                **({"api_key": pr.api_key} if pr.api_key else {})}
            for n, pr in cfg.providers.items()
        },
    }
    if cfg.mcp_servers:
        data["mcp_servers"] = {
            n: {"command": s.command, "args": s.args, "env": s.env,
                "enabled": s.enabled, "auto_approve": s.auto_approve,
                **({"deny": s.deny} if getattr(s, "deny", None) else {}),
                **({"ask": s.ask} if getattr(s, "ask", None) else {}),
                **({"call_timeout": s.call_timeout} if getattr(s, "call_timeout", 600.0) != 600.0 else {})}
            for n, s in cfg.mcp_servers.items()
        }
    # may hold provider API keys → owner-only, from the first byte (mkstemp: 0600);
    # one save at a time, each its own temporary file
    text = yaml.safe_dump(data, sort_keys=False)
    with _SAVE_LOCK:
        fd, tmp = tempfile.mkstemp(prefix=".config.", suffix=".tmp", dir=p.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(text)
            os.replace(tmp, p)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise
    return p

"""Config + role registry.

Hearth resolves a request's ``model`` field two ways (design doc §4.2):

1. **Role alias** — ``primary_chat`` / ``fast_chat`` / ``coding`` /
   ``embedding`` / ``stt`` / ``vision`` → the role registry → a concrete
   ``(model_id, backend)``.
2. **Literal model id** — ``qwen3.8:27b`` routes straight to the default
   (first Ollama) backend, using the context of any role bound to it.

Config lives at ``~/.hearth/config.yaml`` (override via ``HEARTH_CONFIG``).
First run writes the default file so the engine is usable before the user
touches anything.
"""

from __future__ import annotations

import ipaddress
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import yaml

from . import paths

# Role names finterm (and other consumers) address. Keeping the set closed
# means an OpenAI-SDK client that sends model="primary_chat" always resolves.
ROLE_NAMES = ("primary_chat", "fast_chat", "coding", "embedding", "stt", "vision")

DEFAULT_BIND_HOST = "127.0.0.1"
DEFAULT_BIND_PORT = 11435  # one off from Ollama's 11434 (design doc §4.6)
DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"

# Defaults tuned for a 12 GB-VRAM consumer GPU (this box: RTX 5070 Ti 12 GB,
# CUDA compute healthy even though the dGPU is wedged for *display*).
# A 2-bit build of Qwen 3.8 27B (~9 GB) fits fully on the GPU. The first-run
# wizard (M3) will re-pick these from the hardware probe.
_QWEN38_2BIT = "hf.co/unsloth/Qwen3.8-27B-GGUF:UD-IQ2_S"
_DEFAULT_ROLES: dict[str, dict[str, Any]] = {
    "primary_chat": {"model": _QWEN38_2BIT, "backend": "ollama", "context": 40960},
    "fast_chat": {"model": _QWEN38_2BIT, "backend": "ollama", "context": 40960},
    "coding": {"model": _QWEN38_2BIT, "backend": "ollama", "context": 40960},
    "embedding": {"model": "nomic-embed-text", "backend": "ollama"},
    # stt/vision left unbound until M2/optional. An unbound role resolves to
    # None and the endpoint returns a clear "role not bound" error.
}


def config_path() -> Path:
    env = os.environ.get("HEARTH_CONFIG")
    if env:
        return Path(env).expanduser()
    return paths.home() / "config.yaml"


def where(url: str) -> str | None:
    """'local' (this computer or its private network), 'off', or None (not an address)."""
    from urllib.parse import urlsplit
    try:
        u = urlsplit(url or "")
        host = u.hostname
    except ValueError:
        return None
    if u.scheme not in ("http", "https") or not host:
        return None
    if host == "localhost" or host.endswith((".localhost", ".local", ".lan", ".home.arpa", ".internal")) or "." not in host:
        return "local"  # (a one-word name is one the local network answers for)
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return "off"  # (a name: where it points can change; treated as off the machine)
    shared = ip.version == 4 and ip in ipaddress.ip_network("100.64.0.0/10")  # (a private overlay: Tailscale's)
    return "local" if shared or ((ip.is_loopback or ip.is_private or ip.is_link_local) and not ip.is_global) else "off"


@dataclass
class Backend:
    name: str
    type: str  # "ollama" | "openai" | "llamacpp" | "vllm" | "whisper" | ...
    base_url: str
    api_key: str = ""       # literal key for an "openai" backend (avoid if possible)
    api_key_env: str = ""   # OR the name of an env var holding it (preferred — keeps
                            # the secret out of config.yaml)
    models_dir: str = ""    # an Ollama of hearth's own: where it keeps its models

    def resolve_api_key(self) -> str:
        """The effective API key: a literal one wins, else the named env var."""
        if self.api_key:
            return self.api_key
        if self.api_key_env:
            return os.environ.get(self.api_key_env, "")
        return ""

    @property
    def on_network(self) -> bool:
        """On this computer or its private network, as `hearth provider add` judges
        it (a .local or one-word name and a private overlay count, which is_remote,
        made for a warning, does not grant): what such a server is sent may carry
        fields beyond OpenAI's."""
        return where(self.base_url) == "local"

    @property
    def is_remote(self) -> bool:
        """Does traffic to this backend leave the machine?

        Hearth's default posture is loopback-only, but a role bound to a cloud
        backend silently ships every prompt off-box — so the CLI and /admin
        surface this rather than letting it be invisible (a self-hosted vLLM on
        127.0.0.1 is an ``openai``-typed backend that is NOT remote, so the
        answer comes from the URL, never the backend type).

        Literal-address check only: no DNS. A hostname we can't prove is local
        counts as remote, which is the safe direction to be wrong in.
        """
        host = urlparse(self.base_url).hostname or ""
        if not host:
            # No parseable host (e.g. a base_url typed without a scheme). We
            # cannot prove this is on-box, and the docstring's rule is that an
            # unprovable address counts as remote — under-warning about a
            # cloud backend is the worse error.
            return True
        if host in ("localhost", "localhost.localdomain", "ip6-localhost"):
            return False
        try:
            addr = ipaddress.ip_address(host)
        except ValueError:
            return True  # a name we can't resolve cheaply — assume off-box
        return not (addr.is_loopback or addr.is_private or addr.is_link_local)


@dataclass
class RoleBinding:
    model: str
    backend: str
    # Context window (tokens) for this role. Ollama otherwise applies its
    # daemon-wide default and silently drops the OLDEST messages when a
    # conversation overruns it — which eats the system prompt and the user's
    # original task, and looks exactly like the model ignoring instructions.
    # Sent per-request as num_ctx so each role pays only the KV cache it needs.
    # 0/None → leave it to the daemon.
    context: int = 0


@dataclass
class SearchConfig:
    """Live web access (see websearch.py).

    Search is the one feature that makes outbound requests, so nothing turns it
    on but the request: a client asks with {"web_search": true}. It is never
    attached to a conversation unasked — a client that puts private data in a
    chat (finterm: the user's portfolio) would hand a model reading untrusted
    pages a way to send that data out in a search or a URL.
    """
    enabled: bool = True
    # Do hearth's own chats (`hearth chat`, the chat window) ask? Read from the
    # old `auto` key where there is no `chat`: `auto: false` was someone turning
    # search off in them.
    chat: bool = True
    provider: str = "auto"  # auto | brave | searxng | brave_html | wikipedia
    # Key stays in an env var by default so it is never written to config.yaml
    # (which is a file users paste into issues) and never committed.
    brave_api_key: str = ""
    brave_api_key_env: str = "BRAVE_SEARCH_API_KEY"
    searxng_url: str = ""           # e.g. http://127.0.0.1:8888
    max_results: int = 5
    fetch_max_chars: int = 20000
    # Let web_fetch reach loopback/private addresses so the agent can diagnose
    # the services running on this box. Cloud metadata (169.254/16) stays
    # blocked regardless — see websearch.host_is_blocked.
    allow_localhost: bool = False
    max_tool_rounds: int = 6
    # Emit a "searching…" frame per tool call so a UI can show activity.
    # reasoning → folded into the thinking pane; content → inline in the answer.
    progress: str = "reasoning"     # reasoning | content | off

    def resolve_brave_key(self) -> str:
        if self.brave_api_key:
            return self.brave_api_key
        if self.brave_api_key_env:
            return os.environ.get(self.brave_api_key_env, "")
        return ""


@dataclass
class Config:
    bind_host: str = DEFAULT_BIND_HOST
    bind_port: int = DEFAULT_BIND_PORT
    backends: dict[str, Backend] = field(default_factory=dict)
    roles: dict[str, RoleBinding] = field(default_factory=dict)
    search: SearchConfig = field(default_factory=SearchConfig)
    path: Path | None = None

    def models_of(self, backend: str) -> list[str]:
        """The models the roles use from one backend."""
        return [b.model for b in list(self.roles.values()) if b.backend == backend]

    # ---- role resolution -------------------------------------------------
    def resolve(self, model: str) -> tuple[str, Backend]:
        """Map an incoming ``model`` to ``(concrete_model_id, backend)``.

        Role alias first, then literal id (routed to its default backend).
        Raises ``KeyError`` for an unbound role and ``LookupError`` for an
        unknown backend so the route layer can return a precise error.
        """
        binding = self.roles.get(model)
        if binding is not None:
            backend = self.backends.get(binding.backend)
            if backend is None:
                raise LookupError(
                    f"role {model!r} is bound to backend {binding.backend!r} "
                    f"which is not configured"
                )
            return binding.model, backend
        # Literal model id — route to the first ollama-typed backend (M1 has
        # exactly one). Multi-backend literal routing lands with the second
        # adapter (M4).
        backend = self._default_backend()
        return model, backend

    def _default_backend(self) -> Backend:
        if not self.backends:
            raise LookupError("no backends configured")
        # Prefer an ollama backend; otherwise first defined.
        for b in self.backends.values():
            if b.type == "ollama":
                return b
        return next(iter(self.backends.values()))

    def context_for(self, model: str) -> int:
        """Configured context window for a role alias or literal model id
        (0 = daemon default).

        A literal id borrows the context of a role bound to that model. Ollama
        reloads a model whose context changes, so the same model at two contexts
        costs a cold start on every switch, and its smaller window drops history.

        Kept off ``resolve()`` so its two-value contract stays intact for the
        callers that only care about routing.
        """
        binding = self.roles.get(model)
        if binding:
            return int(binding.context or 0)
        return self.context_of_model(model)

    def context_of_model(self, model: str, exclude_role: str | None = None) -> int:
        """Largest context of any role bound to this concrete model, else 0."""
        return max((int(r.context or 0) for name, r in self.roles.items()
                    if r.model == model and name != exclude_role), default=0)

    def role_is_remote(self, role: str) -> bool:
        """Does this role's traffic leave the machine? Unbound/unknown → False."""
        binding = self.roles.get(role)
        if binding is None:
            return False
        backend = self.backends.get(binding.backend)
        return bool(backend and backend.is_remote)

    def backend_for_role(self, role: str) -> tuple[str, Backend] | None:
        binding = self.roles.get(role)
        if binding is None:
            return None
        backend = self.backends.get(binding.backend)
        if backend is None:
            return None
        return binding.model, backend

    def to_yaml_dict(self) -> dict[str, Any]:
        return {
            "bind": {"host": self.bind_host, "port": self.bind_port},
            "backends": {
                name: {"type": b.type, "base_url": b.base_url,
                       **({"api_key": b.api_key} if b.api_key else {}),
                       **({"api_key_env": b.api_key_env} if b.api_key_env else {}),
                       **({"models_dir": b.models_dir} if b.models_dir else {})}
                for name, b in self.backends.items()
            },
            "roles": {
                name: {"model": r.model, "backend": r.backend,
                       **({"context": r.context} if r.context else {})}
                for name, r in self.roles.items()
            },
            "search": {
                "enabled": self.search.enabled,
                "chat": self.search.chat,
                "provider": self.search.provider,
                **({"brave_api_key": self.search.brave_api_key}
                   if self.search.brave_api_key else {}),
                "brave_api_key_env": self.search.brave_api_key_env,
                "searxng_url": self.search.searxng_url,
                "max_results": self.search.max_results,
                "fetch_max_chars": self.search.fetch_max_chars,
                "allow_localhost": self.search.allow_localhost,
                "max_tool_rounds": self.search.max_tool_rounds,
                "progress": self.search.progress,
            },
        }


def default_config() -> Config:
    return Config(
        backends={"ollama": Backend("ollama", "ollama", DEFAULT_OLLAMA_URL)},
        roles={k: RoleBinding(**v) for k, v in _DEFAULT_ROLES.items()},
    )


def load(create: bool = True) -> Config:
    """Load config from disk, writing defaults on first run if ``create``."""
    p = config_path()
    if not p.exists():
        cfg = default_config()
        cfg.path = p
        if create:
            save(cfg)
        return cfg
    raw = yaml.safe_load(p.read_text()) or {}
    bind = raw.get("bind", {})
    backends = {
        name: Backend(name, b.get("type", "ollama"), b["base_url"],
                      b.get("api_key", ""), b.get("api_key_env", ""), b.get("models_dir", ""))
        for name, b in (raw.get("backends") or {}).items()
    }
    if not backends:
        backends = {"ollama": Backend("ollama", "ollama", DEFAULT_OLLAMA_URL)}
    roles = {
        name: RoleBinding(model=r["model"], backend=r.get("backend", "ollama"),
                          context=int(r.get("context") or 0))
        for name, r in (raw.get("roles") or {}).items()
    }
    s = raw.get("search") or {}
    defaults = SearchConfig()
    search = SearchConfig(
        enabled=bool(s.get("enabled", defaults.enabled)),
        chat=bool(s.get("chat", s.get("auto", defaults.chat))),
        provider=str(s.get("provider", defaults.provider)),
        brave_api_key=str(s.get("brave_api_key", "")),
        brave_api_key_env=str(s.get("brave_api_key_env", defaults.brave_api_key_env)),
        searxng_url=str(s.get("searxng_url", "")),
        max_results=int(s.get("max_results", defaults.max_results)),
        fetch_max_chars=int(s.get("fetch_max_chars", defaults.fetch_max_chars)),
        allow_localhost=bool(s.get("allow_localhost", defaults.allow_localhost)),
        max_tool_rounds=int(s.get("max_tool_rounds", defaults.max_tool_rounds)),
        progress=str(s.get("progress", defaults.progress)),
    )
    return Config(
        bind_host=bind.get("host", DEFAULT_BIND_HOST),
        bind_port=int(bind.get("port", DEFAULT_BIND_PORT)),
        backends=backends,
        roles=roles,
        search=search,
        path=p,
    )


LOOPBACK = ("127.0.0.1", "localhost", "::1")


def previous_roles_path(config_file: Path | None = None) -> Path:
    return (config_file or config_path()).with_name("roles.previous.yaml")


def remember_roles(cfg: Config) -> None:
    """Before a person's change to the roles (`hearth model use`, a model
    install, a role set over the admin API): what they are, for
    `hearth model rollback`. Once per change, not per save, so a change that
    saves several times is undone whole."""
    from . import paths
    roles = cfg.to_yaml_dict().get("roles") or {}
    if roles:
        p = previous_roles_path(cfg.path)
        p.parent.mkdir(parents=True, exist_ok=True)
        paths.write_private(p, yaml.safe_dump(roles, sort_keys=False))


def previous_roles(cfg: Config) -> tuple[dict[str, RoleBinding] | None, str]:
    """(the roles before the last change, "") or (None, why not)."""
    try:
        raw = yaml.safe_load(previous_roles_path(cfg.path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None, "nothing to roll back to: the roles haven't changed since hearth began keeping them"
    except (OSError, yaml.YAMLError) as e:
        return None, f"the saved roles can't be read ({e})"
    if not isinstance(raw, dict) or not raw:
        return None, "the saved roles can't be read (not a list of roles)"
    out = {}
    for name, r in raw.items():
        if not isinstance(r, dict) or not r.get("model"):
            return None, f"the saved roles can't be read (role {name!r} names no model)"
        try:
            out[name] = RoleBinding(model=str(r["model"]), backend=str(r.get("backend") or "ollama"),
                                    context=int(r.get("context") or 0))
        except (TypeError, ValueError):
            return None, f"the saved roles can't be read (role {name!r})"
    return out, ""


def drift(cfg: Config) -> list[tuple[str, object, object, bool]]:
    """Settings that differ from hearth's defaults: (key, live, default, risky).
    Roles, backends and keys are this machine's own and not listed; `risky`
    marks a difference that widens what can reach hearth or what it reaches."""
    live, dflt = cfg.to_yaml_dict(), default_config().to_yaml_dict()
    out = []
    for section in ("bind", "search"):
        for k, v in (live.get(section) or {}).items():
            if "key" in k:
                continue
            d = (dflt.get(section) or {}).get(k)
            if v != d:
                risky = (section, k) in (("search", "allow_localhost"),) and bool(v) or \
                        (section, k) == ("bind", "host") and v not in LOOPBACK
                out.append((f"{section}.{k}", v, d, risky))
    return out


def save(cfg: Config) -> Path:
    p = cfg.path or config_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    from . import paths  # API keys or their names, the folders it may reach: the owner's
    paths.write_private(p, yaml.safe_dump(cfg.to_yaml_dict(), sort_keys=False))  # atomic
    cfg.path = p
    return p

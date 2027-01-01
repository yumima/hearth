"""The `hearth` command (build_parser() at the end has all of it).

`hearth start` is the one-shot: it brings up the bundled Ollama (if not
already running), then serves the OpenAI-compatible gateway on loopback.
"""

from __future__ import annotations

import argparse
import contextlib
import errno
import io
import atexit
import json
import os
import platform
import re
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path

import httpx

from . import __version__

from . import config as cfgmod
from . import catalog, hardware, ollama_supervisor, paths, procs, tokens, toolloop
from .background import gateway_identity as _gateway_identity
from . import mdterm
from . import commands, slash
from . import term
from .term import ask
from .code_agent import MODES


def _admin_base(cfg: cfgmod.Config) -> str:
    return f"http://{cfg.bind_host}:{cfg.bind_port}"


_LOOPBACK = cfgmod.LOOPBACK


def _pid_path() -> Path:
    """PID file for the running gateway, alongside config.yaml (~/.hearth)."""
    return cfgmod.config_path().parent / "hearth.pid"


def _pid_looks_like_hearth(pid: int) -> bool:
    """Is `pid` a hearth gateway? Asked before ending it: a pidfile left by a
    killed one may name another program's process by now."""
    return procs.runs(procs.argv(pid), "hearth", "serve")


def _listen_socket(host: str, port: int) -> socket.socket:
    """Claim the gateway's port before we announce anything.

    uvicorn binds late — after the lifespan has started — so leaving the bind
    to it means a port clash surfaces only once we have printed "serving ..."
    and written a pidfile, and the doomed process then deletes the live
    gateway's pidfile on its way out. Binding here turns a clash into an
    OSError we can report before touching any shared state. The socket is
    non-inheritable (Python's default), so a child we spawn later can't keep
    the port held after we exit.
    """
    # Same family rule uvicorn uses: IPv6 only for a literal IPv6 host. Letting
    # getaddrinfo pick could turn "localhost" into an IPv6-only ::1 listener
    # that clients dialing 127.0.0.1 can't reach.
    family = socket.AF_INET6 if ":" in (host or "") else socket.AF_INET
    infos = socket.getaddrinfo(host or None, port, family=family, type=socket.SOCK_STREAM,
                               flags=socket.AI_PASSIVE)
    family, socktype, proto, _canon, addr = infos[0]
    sock = socket.socket(family, socktype, proto)
    try:
        if sys.platform == "win32":
            # There SO_REUSEADDR lets two programs listen on one port at once.
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        else:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(addr)
        # Listen now, not when uvicorn gets to it: with SO_REUSEADDR a bound
        # but non-listening port can still be bound by a racing second start.
        sock.listen(2048)
    except OSError:
        sock.close()
        raise
    return sock


def cmd_start(args: argparse.Namespace) -> int:
    """Start the engine so that it outlives whoever asked: the service where one is
    installed, else a process of its own. Returns when it answers."""
    from . import background

    cfg = cfgmod.load()
    if args.bind:
        host, _, port = args.bind.rpartition(":")
        cfg.bind_host, cfg.bind_port = host or cfg.bind_host, int(port)
    extra = []
    if args.bind:
        extra += ["--bind", args.bind]
    if args.no_manage:
        extra.append("--no-manage")
    if args.log_level != "info":
        extra += ["--log-level", args.log_level]
    service = None
    if not extra and _has_service():
        # Type=simple: started means forked, so what became of it is asked again.
        service = background.Service(lambda: _systemctl("start", _UNIT_NAME),
                                     lambda: _systemctl("is-active", "--quiet", _UNIT_NAME) == 0
                                     or _unit_is("activating"))
    elif cfg.bind_host not in _LOOPBACK:
        print("an address others can reach is for `hearth serve --unsafe-bind` with a key in HEARTH_API_KEY", file=sys.stderr)
        return 2
    # This interpreter, as it was called: not _hearth_exec_argv(), which keeps
    # the launcher link — starting the engine must not change what is installed.
    # -P: the folder it runs in is no place to import from.
    ok, message = background.start(cfg, [sys.executable, "-P", "-m", "hearth", "serve", *extra], service)
    print(f"[hearth] {message}", file=sys.stdout if ok else sys.stderr)
    if not ok:
        args.why = message  # (for the window's launcher, which may have no terminal to show it)
    return 0 if ok else 1


def _has_service() -> bool:
    """Is the engine a service's here? (The service serves its own config at its own
    address: one named in the environment is an engine of its own.)"""
    own = any(os.environ.get(n) for n in ("HEARTH_HOME", "HEARTH_CONFIG", "HEARTH_DATA"))
    return not own and _unit_path().exists() and bool(shutil.which("systemctl"))


def _unit_runs() -> bool:
    return any(_unit_is(x) for x in ("active", "activating", "reloading", "deactivating"))


def _unit_is(state: str) -> bool:
    r = subprocess.run([shutil.which("systemctl") or "systemctl", "--user", "show", "-p", "ActiveState", "--value",
                        _UNIT_NAME], env=_sc_env(), capture_output=True, text=True, check=False)
    return r.stdout.strip() == state


def _api_key(args: argparse.Namespace) -> str | None:
    """The key for an engine others can reach (--unsafe-bind): from the
    environment, where other accounts can't read it. A loopback engine takes none,
    even with HEARTH_API_KEY set: hearth's own tools don't send one."""
    return os.environ.get("HEARTH_API_KEY") or None if getattr(args, "unsafe_bind", False) else None


def cmd_serve(args: argparse.Namespace) -> int:
    """The engine itself, in the foreground: what a service runs."""
    paths.make_private()
    cfg = cfgmod.load()
    if args.bind:
        host, _, port = args.bind.rpartition(":")
        cfg.bind_host, cfg.bind_port = host or cfg.bind_host, int(port)

    allow_any_host = bool(args.unsafe_bind)
    api_key = _api_key(args)
    if allow_any_host and not api_key:
        print("--unsafe-bind requires a key: HEARTH_API_KEY", file=sys.stderr)
        return 2
    if cfg.bind_host not in _LOOPBACK and not allow_any_host:
        print(f"{cfg.bind_host} can be reached by others: that takes --unsafe-bind and a key in HEARTH_API_KEY", file=sys.stderr)
        return 2

    import uvicorn

    from .app import create_app

    # (systemd sets INVOCATION_ID for what it runs.)
    if "INVOCATION_ID" not in os.environ and _unit_path().exists():
        print("note: hearth is installed as a service, and this is not it: `hearth start` starts that one "
              "(Ctrl-C ends this one)", file=sys.stderr)

    # Detect + suggest the best-fit model: if the bound primary_chat differs from
    # what fits this hardware best, say so. A model that overflows VRAM runs its
    # spillover on the CPU and starves the GPU (slow). Best-effort; never blocks.
    # A remote-bound role has no VRAM footprint on this box, so the fit advice
    # is meaningless for it (and reads as a nag to abandon a deliberate choice).
    try:
        hw = hardware.probe()
        rec = catalog.recommend_roles(hw, [cfg.roles["primary_chat"].model] if "primary_chat" in cfg.roles else []).get("primary_chat")
        cur = cfg.roles.get("primary_chat")
        if rec and cur and cur.model != rec and not cfg.role_is_remote("primary_chat"):
            print(f"tip: primary_chat = '{cur.model}', but '{rec}' fits your hardware "
                  f"better.\n     apply with:  hearth model install {rec}   (or: hearth setup)", file=sys.stderr)
    except Exception:
        pass

    # Refuse to start a second gateway on a port that's already serving — a
    # double-start would orphan the first one (overwritten pidfile) and
    # bind-fail. Done before anything with a side effect (Ollama, pidfile) so a
    # duplicate start is a single line and no more.
    if (ident := _gateway_identity(cfg)) is not None:
        print(f"[hearth] a gateway is already serving on {_admin_base(cfg)} ({ident}) "
              "— use `hearth stop` first to restart", file=sys.stderr)
        return 0

    # Claim the port now: whoever holds it, we find out here rather than from
    # uvicorn after we've already claimed to be serving.
    try:
        sock = _listen_socket(cfg.bind_host, cfg.bind_port)
    except OSError as exc:
        where = f"http://{cfg.bind_host}:{cfg.bind_port}"
        if exc.errno == errno.EADDRINUSE or (sys.platform == "win32" and exc.errno == errno.EACCES):
            pid = procs.listening_on(cfg.bind_port)
            who = f" by pid {pid}" if pid else ""
            cl = procs.command_line(pid)[:90] if pid else ""
            print(f"[hearth] {where} is already in use{who} — not starting."
                  + (f"\n         holder: {cl}" if cl else "")
                  + "\n         stop the gateway that holds it (`hearth stop`), or serve elsewhere "
                    "with `hearth serve --bind 127.0.0.1:PORT`", file=sys.stderr)
        else:
            print(f"[hearth] cannot bind {where} — {exc}", file=sys.stderr)
        return 1

    # Bring up Ollama unless told not to.
    supervisor = None
    ollama = cfg.backends.get("ollama")
    if ollama and not args.no_manage:
        supervisor = ollama_supervisor.Supervisor(ollama.base_url, ollama.models_dir, lambda: cfg.models_of(ollama.name))
        if supervisor.start():
            print(f"[ollama] started ({ollama.base_url})" if ollama_supervisor.is_up(ollama.base_url) else
                  f"[ollama] not up yet ({ollama.base_url}) — it is started again as it ends; "
                  f"log: {ollama_supervisor.log_path()}")
        elif ollama_supervisor.is_up(ollama.base_url):
            print(f"[ollama] already running ({ollama.base_url})")
            # Only a daemon hearth starts gets these, and the recommended contexts
            # assume them: without q8_0 the KV cache doubles and spills to the CPU.
            print("[ollama] note: if hearth didn't start this daemon, run it with "
                  "OLLAMA_FLASH_ATTENTION=1 OLLAMA_KV_CACHE_TYPE=q8_0", file=sys.stderr)
        else:
            print(
                f"[ollama] WARNING not running and no program found at {ollama.base_url}; "
                "chat/embeddings will be unavailable until it's up",
                file=sys.stderr,
            )

    # Write a PID file so `hearth stop` / `hearth status` can find this gateway.
    # Only remove it on exit if it still holds OUR pid (don't clobber a pidfile
    # a newer start may have written).
    pid_file = _pid_path()
    my_pid = os.getpid()
    pid_file.parent.mkdir(parents=True, exist_ok=True)
    pid_file.write_text(str(my_pid))

    def _cleanup_pid():
        try:
            if pid_file.exists() and pid_file.read_text().strip() == str(my_pid):
                pid_file.unlink()
        except OSError:
            pass

    atexit.register(_cleanup_pid)

    # Hint to run `hearth setup` when the primary_chat model isn't here yet.
    # Skipped for a remote-bound role: the provider hosts the weights, so there
    # is nothing to pull and downloading gemini-3.7-flash would just fail.
    pm = cfg.roles.get("primary_chat")
    if ollama and pm and not cfg.role_is_remote("primary_chat"):
        try:
            tags = httpx.get(f"{ollama.base_url}/api/tags", timeout=2.0).json().get("models", [])
            names = {t.get("name", "") for t in tags}
            if pm.model not in names:
                print(f"[hearth] primary_chat model '{pm.model}' not pulled — run "
                      f"`hearth setup` to auto-pick + pull a model that fits your hardware "
                      f"(or `hearth model install {pm.model}`)", file=sys.stderr)
        except httpx.HTTPError:
            pass

    app = create_app(cfg, allow_any_host=allow_any_host, api_key=api_key)
    print(f"[hearth] serving OpenAI-compatible API on http://{cfg.bind_host}:{cfg.bind_port}")
    print("[hearth] probe: GET /v1/models   health: GET /admin/health   chat: hearth chat")
    # server_header=False suppresses uvicorn's own "Server: uvicorn" so our
    # middleware's "Server: hearth/<v>" is the single, clean identity.
    # The socket is already bound (see _listen_socket) — uvicorn serves on it
    # instead of binding its own.
    config = uvicorn.Config(app, host=cfg.bind_host, port=cfg.bind_port,
                            log_level=args.log_level, server_header=False)
    server = uvicorn.Server(config)
    app.state.shutdown = lambda: setattr(server, "should_exit", True)
    if supervisor is not None:
        app.state.at_shutdown.append(supervisor.stop_watching)
        app.state.supervisor = supervisor
    if threading.current_thread() is threading.main_thread():
        # uvicorn, done, raises the SIGTERM that ended it once more: as the system takes
        # it, nothing registered for the exit would run, and Ollama would stay.
        signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    try:
        server.run(sockets=[sock])
    except KeyboardInterrupt:
        pass  # uvicorn has shut down in order, and raises what it caught
    return 0 if server.started else 1


def cmd_model_list(args: argparse.Namespace) -> int:
    """What is on this computer and what uses it; with --all, what the providers have, too."""
    cfg = cfgmod.load()
    ollama = _ensure_ollama(cfg)
    here = {}
    if ollama is not None:
        try:
            here = {m["name"]: m.get("size", 0) for m in
                    httpx.get(f"{ollama.base_url}/api/tags", timeout=5.0).json().get("models", [])}
        except (httpx.HTTPError, ValueError):
            pass
    from .provision import same_model
    from .source import short

    used: dict[tuple[str, str], list[str]] = {}
    for role, r in cfg.roles.items():
        name = r.model
        if ollama is not None and r.backend == ollama.name:
            name = next((n for n in here if same_model(n, r.model)), r.model)
        used.setdefault((r.backend, name), []).append(role)
    if args.json:
        print(json.dumps([{"model": n, "short": short(n, list(here)), "bytes": size, "roles": used.get((ollama.name, n), [])}
                          for n, size in here.items()], indent=2))
        return 0 if ollama is not None else 1
    for name, size in here.items():
        roles = used.pop((ollama.name, name), [])
        mark = f"  ⚠ {ollama.name}" if ollama.is_remote else ""
        print(f"{short(name, list(here)):52s} {size / 1e9:6.1f} GB  {', '.join(roles) or '—'}{mark}")
    far = ollama is not None and ollama.is_remote
    for (backend, name), roles in used.items():
        remote = cfg.role_is_remote(roles[0])
        far |= remote
        where = ("⚠ " if remote else "") + backend if ollama is None or backend != ollama.name else "not here"
        print(f"{name:52s} {where:>9s}  {', '.join(roles)}")
    if far:
        print("\n⚠ a provider's model: what is sent to it leaves this computer.")
    if ollama is None:
        print("(Ollama is not running: what is on this computer is not known)", file=sys.stderr)
    if args.all:
        try:
            data = httpx.get(f"{_admin_base(cfg)}/v1/models", timeout=10.0, headers=tokens.own_header()).json().get("data", [])
        except (httpx.HTTPError, ValueError):
            print("the engine is not running: `hearth start`", file=sys.stderr)
            return 1
        print("\neverything that can be used:")
        for m in data:
            if m.get("owned_by") != "hearth-role":
                print(f"  {m['id']:50s} {m.get('owned_by', '')}")
    return 0


def _ensure_ollama(cfg: cfgmod.Config):
    """Return the ollama backend with its daemon up, or None."""
    ollama = cfg.backends.get("ollama")
    if not ollama:
        return None
    if not ollama_supervisor.is_up(ollama.base_url):
        if _gateway_identity(cfg) is not None:
            # Its to start: it is doing that, or has said in the log why it cannot.
            print("waiting for the running gateway's Ollama…")
            deadline = time.monotonic() + 30
            while time.monotonic() < deadline and not ollama_supervisor.is_up(ollama.base_url):
                time.sleep(0.5)
        else:
            ollama_supervisor.Supervisor(ollama.base_url, ollama.models_dir, lambda: cfg.models_of(ollama.name)).start(keep_up=False)
        if not ollama_supervisor.is_up(ollama.base_url):
            return None
    return ollama


# ── local TTS voice (Piper) ──────────────────────────────────────────────────
#
# Speech is part of the local AI runtime, so `hearth setup`/`hearth voice install`
# provision it: install the piper CLI (into hearth's venv, symlinked onto PATH)
# and download a voice model to hearth's own folder (paths.voices_dir), where finterm's
# read-aloud auto-discovers — no manual config.

_DEFAULT_VOICE = "en_US-amy-medium"
_KOKORO = "kokoro"  # the natural voices, all at once


def _voice_dir() -> Path:
    return paths.voices_dir("piper")


def _voice_url(voice: str, ext: str) -> str:
    # piper voice id "en_US-amy-medium" → HF path "en/en_US/amy/medium".
    parts = voice.split("-", 2)
    if len(parts) != 3:
        raise ValueError(f"voice id should look like 'en_US-amy-medium', got {voice!r}")
    region, name, quality = parts
    lang = region.split("_")[0]
    return ("https://huggingface.co/rhasspy/piper-voices/resolve/main/"
            f"{lang}/{region}/{name}/{quality}/{voice}{ext}")


def _download(url: str, dest: Path) -> bool:
    try:
        with httpx.stream("GET", url, follow_redirects=True, timeout=180.0) as r:
            r.raise_for_status()
            expected = int(r.headers.get("content-length") or 0)
            written = 0
            with open(dest, "wb") as f:
                for chunk in r.iter_bytes(65536):
                    f.write(chunk)
                    written += len(chunk)
        if written == 0 or (expected and written < expected):
            dest.unlink(missing_ok=True)
            print(f"  download incomplete ({written}/{expected or '?'} bytes)", file=sys.stderr)
            return False
        return True
    except (httpx.HTTPError, OSError) as e:
        dest.unlink(missing_ok=True)
        print(f"  download failed: {e}", file=sys.stderr)
        return False


_PIPER_RELEASE = (
    "https://github.com/rhasspy/piper/releases/download/2023.11.14-2/piper_linux_x86_64.tar.gz"
)


def _ensure_piper() -> bool:
    """Make the `piper` CLI available on PATH. Uses piper's self-contained native
    binary (bundles its own onnxruntime + espeak-ng-data) rather than the
    `piper-tts` pip package — the pip path has no wheels for very new Pythons
    (e.g. 3.14). Extracts to ~/.local/share/piper and symlinks onto ~/.local/bin."""
    if shutil.which("piper") or shutil.which("piper-tts"):
        return True
    if not (sys.platform.startswith("linux") and platform.machine() == "x86_64"):
        print("  Piper voices can be installed on 64-bit Linux only, for now; the natural voices "
              "(hearth voice install kokoro) work here", file=sys.stderr)
        return False
    pdir = Path.home() / ".local" / "share" / "piper"
    bin_ = pdir / "piper" / "piper"  # the release tars to a `piper/` dir
    if not bin_.exists():
        pdir.mkdir(parents=True, exist_ok=True)
        tar = pdir / "piper.tar.gz"
        print("  downloading the piper runtime (native binary)…")
        if not _download(_PIPER_RELEASE, tar):
            return False
        import tarfile
        try:
            with tarfile.open(tar) as t:
                t.extractall(pdir, filter="data")  # filter required on 3.14
        except (tarfile.TarError, OSError, TypeError) as e:
            print(f"  extracting piper failed: {e}", file=sys.stderr)
            return False
        tar.unlink(missing_ok=True)
    if not bin_.exists():
        print("  piper binary missing after extract", file=sys.stderr)
        return False
    bin_.chmod(0o755)
    link = Path.home() / ".local" / "bin" / "piper"
    try:
        link.parent.mkdir(parents=True, exist_ok=True)
        if link.exists() or link.is_symlink():
            link.unlink()
        link.symlink_to(bin_)
    except OSError as e:
        print(f"  could not symlink piper onto PATH: {e}", file=sys.stderr)
        return False
    print(f"  ✓ piper → {link}")
    return True


def _provision_voice(voice: str) -> bool:
    """Provision a local Piper voice (CLI + model) that finterm auto-discovers.
    Best-effort: never raises (returns False), and removes a half-downloaded
    voice so finterm can't discover a broken one."""
    try:
        if not _ensure_piper():
            return False
        vdir = _voice_dir()
        vdir.mkdir(parents=True, exist_ok=True)
        for ext in (".onnx", ".onnx.json"):
            dest = vdir / (voice + ext)
            if dest.exists() and dest.stat().st_size > 0:
                continue
            print(f"  downloading {voice}{ext}…")
            if not _download(_voice_url(voice, ext), dest):
                for e2 in (".onnx", ".onnx.json"):  # don't leave a .onnx without its .json
                    (vdir / (voice + e2)).unlink(missing_ok=True)
                return False
        print(f"  ✓ voice ready: {vdir / (voice + '.onnx')}")
        return True
    except Exception as e:  # voice provisioning must never crash setup
        print(f"  voice provisioning error: {e}", file=sys.stderr)
        return False


def cmd_voice_install(args: argparse.Namespace) -> int:
    if args.name == _KOKORO:
        return _run_job("kokoro")
    if _provision_voice(args.name):
        return 0
    print("the voice could not be installed.", file=sys.stderr)
    return 1


def cmd_voice_list(args: argparse.Namespace) -> int:
    from . import kokoro_tts

    print(f"{_KOKORO:32s} {'installed' if kokoro_tts.installed() else '—'}   the natural voices")
    for d in paths.voice_dirs("piper"):
        for p in sorted(d.glob("*.onnx")):
            print(f"{p.stem:32s} installed   Piper")
    return 0


def cmd_voice_remove(args: argparse.Namespace) -> int:
    engine, name = (_KOKORO, "") if args.name == _KOKORO else ("piper", args.name)
    if engine != _KOKORO and (not name or Path(name).name != name or name.startswith(".")):
        print(f"not a voice: {name!r}", file=sys.stderr)
        return 2
    d = paths.voices_dir(engine)
    doomed = [p for p in ([d] if engine == _KOKORO else [d / f"{name}.onnx", d / f"{name}.onnx.json"]) if p.exists()]
    if not doomed:
        elsewhere = [x for x in paths.voice_dirs(engine) if x != d and (not name or (x / f"{name}.onnx").exists())]
        print(f"{args.name} is not in {d}" + (f"; it is in {elsewhere[0]}, which is not hearth's own" if elsewhere else ""),
              file=sys.stderr)
        return 1
    for p in doomed:
        shutil.rmtree(p) if p.is_dir() else p.unlink()
    print(f"removed {args.name}")
    return 0


# ── models and voices: the same jobs as on the setup page ────────────────────


class _Jobs:
    """The running gateway's jobs, or ones of our own when there is none."""

    def __init__(self, cfg: cfgmod.Config, own: bool = False):
        """`own`: here in any case (what changes no setting needs no gateway)."""
        self.cfg = cfg
        self.base = _admin_base(cfg) if not own and _gateway_identity(cfg) else None
        self.own = None
        if self.base is None:
            from .provision import Provisioner

            if _ensure_ollama(cfg) is None:
                raise RuntimeError("Ollama is not available: " + (ollama_supervisor.last_lines(3) or "no program found"))
            self.own = Provisioner(cfg)
        else:  # it does the work: an older one does it as it did then
            try:
                runs = httpx.get(f"{self.base}/admin/version", timeout=3.0).json()["version"]
            except (httpx.HTTPError, ValueError, KeyError, TypeError):
                runs = __version__
            if runs != __version__:
                print(f"⚠ the hearth that is running is {runs}, and this command is {__version__}: `hearth restart` first, "
                      "or it may not do what this command says.", file=sys.stderr)

    def _ask(self, method: str, path: str, timeout: float = 30.0, **kw) -> dict:
        try:
            r = httpx.request(method, self.base + path, timeout=timeout, **kw)
            data = r.json() if r.content else {}
        except (httpx.HTTPError, ValueError) as e:
            raise RuntimeError(f"hearth stopped answering ({e or type(e).__name__}). Start it, and run this again to go on.") from e
        if r.status_code >= 400:
            raise RuntimeError(data.get("error") or f"HTTP {r.status_code}")
        return data

    def state(self) -> dict:
        return self.own.state() if self.own else self._ask("GET", "/admin/setup")

    def remove(self, model: str) -> int:
        """The bytes it took."""
        if self.own:
            return self.own.remove(model)
        return int(self._ask("DELETE", f"/admin/models/{model}", timeout=120.0).get("bytes") or 0)

    def run(self, kind: str, what: str = "", anyway: bool = False, vision: bool = False, only_get: bool = False) -> dict:
        """Submit, show its progress, return it finished. Ctrl-C stops it."""
        body = {"kind": kind, "what": what, "anyway": anyway, **({"vision": True} if vision else {}),
                **({"only_get": True} if only_get else {})}
        job = self.own.submit(**body).as_dict() if self.own else self._ask("POST", "/admin/jobs", json=body)
        shown = ""
        width = max(40, shutil.get_terminal_size((80, 24)).columns - 1)
        try:
            while job["stage"] not in ("done", "failed", "stopped"):
                text = job["message"] or "Waiting for the engine…"
                if job["stage"] == "download" and job["total"]:
                    text += f"  {job['done'] / 1e9:.2f} of {job['total'] / 1e9:.2f} GB"
                if text != shown:
                    # a step that is over stays on its line, with its time; the next one gets its own
                    if shown and text.split("…")[0] != shown.split("…")[0] and not shown.startswith("Waiting"):
                        print()
                    print("\r" + text.ljust(width)[:width], end="", flush=True)
                    shown = text
                time.sleep(0.5)
                jobs = self.state()["jobs"] if self.base else [j.as_dict() for j in self.own._jobs]
                found = next((j for j in jobs if j["id"] == job["id"] and j["what"] == what), None)
                if found is None:
                    raise RuntimeError("hearth was restarted meanwhile. Run this again to go on.")
                job = found
        except (KeyboardInterrupt, SystemExit) as e:
            if self.own:  # (it ends with this process: what it has to put back, first)
                self.own.stop_job(job["id"])
                self.own.wait(next(j for j in self.own._jobs if j.id == job["id"]))
            else:
                self._ask("POST", f"/admin/jobs/{job['id']}/stop")
            job = {**job, "stage": "stopped", "message": "Stopped. Start it again to go on."}
            if isinstance(e, SystemExit):  # (the terminal was closed: install.ended_in_order)
                raise
        print("\r" + " " * width + "\r" + job["message"])
        return job


def _jobs(own: bool = False) -> _Jobs | None:
    try:
        return _Jobs(cfgmod.load(), own)
    except RuntimeError as e:
        print(e, file=sys.stderr)
        return None


def _run_job(kind: str, what: str = "", anyway: bool = False, vision: bool = False, only_get: bool = False) -> int:
    from .provision import Problem

    jobs = _jobs(own=only_get or kind == "update")
    if jobs is None:
        return 1
    try:
        job = jobs.run(kind, what, anyway, vision, only_get)
    except (RuntimeError, Problem) as e:
        print(f"\n{e}", file=sys.stderr)
        return 1
    if job.get("can_anyway"):
        print(f"to use it all the same:  hearth model use {job.get('model') or what} --force", file=sys.stderr)
    return 0 if job["stage"] == "done" else 130 if job["stage"] == "stopped" else 1


def cmd_model_suggest(args: argparse.Namespace) -> int:
    plan = catalog.plan(hardware.probe())
    if args.json:
        print(json.dumps(plan, indent=2))
        return 0
    print(plan["summary"])
    for o in plan["offers"]:
        mark = "★" if o["recommended"] else " "
        print(f" {mark} {o['title']:24s} {o['download'] / 1e9:5.1f} GB  {o['note']}\n     {o['model']}")
    return 0


def _from_address(text: str, names: list[str]) -> str:
    """The model here that came from a web address or is called this for short; what
    is neither as it is. Raises source.Problem if there is no such one, or more than one."""
    from . import source
    from .provision import same_model

    if any(same_model(text, n) for n in names) or catalog.find(text):
        return text
    src = source.parse(text)
    found = sorted(set(source.matching(src, names) if src else source.called(text, names)))
    if not src and not found:
        return text
    if len(found) == 1:
        return found[0]
    raise source.Problem(f"which one? {', '.join(found)}" if found else f"no model from {text} is on this computer: hearth model install {text}")


def _named_here(base: str, text: str) -> str:
    """The whole name of the model that `hearth model list` shows as this; else as it is."""
    from . import source

    found = source.called(text, _chat_models(base)[0]) if text else []
    return found[0] if len(found) == 1 else text


def _names_here(ollama_base_url: str) -> list[str]:
    return [m["name"] for m in httpx.get(f"{ollama_base_url}/api/tags", timeout=5.0).json()["models"]]


def _yes(question: str, default: bool = True) -> bool | None:
    """None: there is nobody to answer."""
    try:
        said = input(f"{question} [{'Y/n' if default else 'y/N'}] ").strip().lower()
    except EOFError:
        print("\n(nobody to ask: --yes does it without asking)", file=sys.stderr)
        return None
    return default if not said else said in ("y", "yes")


def cmd_model_install(args: argparse.Namespace) -> int:
    return _run_job("model", args.model, args.force, vision=args.vision, only_get=args.download_only)


def cmd_model_update(args: argparse.Namespace) -> int:
    """A newer build of one model, or of all that are here."""
    from . import install, provision, source

    install.ended_in_order()
    ollama = _ensure_ollama(cfgmod.load())
    if ollama is None:
        print("Ollama is not available", file=sys.stderr)
        return 1
    try:
        with provision.updating():
            provision.put_back(ollama.base_url)
        here = provision._models(ollama.base_url)
        name = _from_address(args.model, list(here)) if args.model else ""
    except (source.Problem, httpx.HTTPError, ValueError, KeyError) as e:
        print(e, file=sys.stderr)
        return 1
    names = [n for n in here if not name or provision.same_model(n, name)]
    if not names:
        print(f"{name} is not on this computer: hearth model install {name}" if name else "There are no models here.",
              file=sys.stderr)
        return 1
    newer = _newer_models(ollama.base_url, {n: here[n] for n in names})
    if args.check or not newer:
        return 0
    if not args.yes and not (yes := _yes(f"Update {', '.join(source.short(n, list(here)) for n in newer)}?")):
        return 1 if yes is None else 0
    codes = []
    for n in newer:
        codes.append(_run_job("update", n))
        if codes[-1] == 130:  # stopped: the others, too
            break
    return max(codes)


def _newer_models(base_url: str, here: dict) -> list[str]:
    """Says of each whether there is a newer build; those that have one."""
    from . import provision, source

    hw, out = hardware.probe(), []
    for n, have in here.items():
        try:
            is_newer = provision.newer(base_url, n, have, hw)[0]
            says = "a newer build is published" if is_newer else "up to date"
        except (source.Problem, httpx.HTTPError, ValueError, KeyError) as e:
            is_newer, says = False, f"can't tell: {str(e) or type(e).__name__}"
        print(f"{source.short(n, list(here)):52s} {says}", flush=True)
        out += [n] if is_newer else []
    return out


def cmd_model_remove(args: argparse.Namespace) -> int:
    from .provision import Problem

    jobs = _jobs()
    if jobs is None:
        return 1
    try:
        model = args.model
        state = jobs.state()
        model = _from_address(model, [m["model"] for m in state["installed"]] + state.get("partial", []))
        size = jobs.remove(model)
    except (RuntimeError, Problem, httpx.HTTPError) as e:
        print(e, file=sys.stderr)
        return 1
    print(f"removed {model}: its files are deleted" + (f" ({size / 1e9:.1f} GB)" if size else ""))
    return 0


def cmd_setup(args: argparse.Namespace) -> int:
    """What the setup page does, here: the model that suits this computer, then
    the natural voices."""
    plan = catalog.plan(hardware.probe())
    print(plan["summary"])
    standard = getattr(args, "standard", False)
    bests = {o["uncensored"]: o for o in plan["offers"] if o["best"]}
    best = bests.get(not standard) or (None if standard else bests.get(False))
    if best is None:
        print("No model is recommended for this computer. `hearth model suggest` lists them all; a cloud model can be "
              "used with `hearth provider add`.")
        return 1
    if not standard and not best["uncensored"]:
        print("No uncensored model fits this computer (it needs a GPU with 8 GB or more and about 32 GB of memory); "
              "a standard one does.")
    print(f"Recommended: {best['title']} — {best['download'] / 1e9:.1f} GB, {best['license']}. {best['note']}")
    if best["uncensored"]:
        print("It is uncensored: it does not refuse. For one that declines some requests, as its makers trained it: "
              "hearth setup --standard")
    if not args.yes and not (yes := _yes("Install it?")):
        return 1 if yes is None else 0
    if (rc := _run_job("model", best["model"])) != 0:
        return rc
    if not args.no_voice:
        _run_job("kokoro")
    print("Done. Try: hearth")
    return 0


def cmd_model_use(args: argparse.Namespace) -> int:
    """Which model answers for what. A model of this computer, for the chat: as it
    is installed, measured and checked. Anything else is as it is said."""
    from . import source
    from .provision import CHAT_ROLES, UNSEEN, may_use

    cfg = cfgmod.load()
    ollama = next((n for n, b in cfg.backends.items() if b.type == "ollama"), "ollama")
    provider = args.provider or ollama
    if provider not in cfg.backends:
        print(f"no provider {provider!r}: `hearth provider list`", file=sys.stderr)
        return 2
    if args.context is not None and args.context < 0:
        print("--context must be >= 0", file=sys.stderr)
        return 2
    model, measured, names = args.model, not args.roles and args.context is None, None
    if provider == ollama:  # one that is here, by its name, its short one or its address; never a download
        import difflib

        from .provision import same_model

        try:
            if _ensure_ollama(cfg) is not None:
                names = _names_here(cfg.backends[ollama].base_url)
                model = _from_address(model, names)
            elif not catalog.find(model) and source.parse(model):
                raise source.Problem("Ollama is not available")
        except source.Problem as e:
            print(e, file=sys.stderr)
            return 1
        except (httpx.HTTPError, ValueError, KeyError) as e:
            if not catalog.find(model) and source.parse(model):
                print(f"Ollama did not answer: {e}", file=sys.stderr)
                return 1  # (a name can stay as it is)
        if names is not None and not any(same_model(model, n) for n in names) and (
                measured or set(args.roles or CHAT_ROLES) <= {*CHAT_ROLES, "vision", "embedding"}):
            near = difflib.get_close_matches(model, [source.short(n, names) for n in names], 1)
            print(f"{model} is not on this computer." + (f" Did you mean {near[0]}?" if near else "")
                  + f"\nTo download it: hearth model install {model}", file=sys.stderr)
            return 1
    if measured and provider == ollama:
        return _run_job("model", model, args.force)
    if cfg.backends[provider].type == "ollama":
        try:
            note = UNSEEN if provider == ollama and names is None else \
                may_use(cfg.backends[provider].base_url, model, args.force)
        except source.Problem as e:
            print(e, file=sys.stderr)
            return 1
        except (httpx.HTTPError, ValueError, KeyError) as e:
            print(f"Ollama did not answer: {e}", file=sys.stderr)
            return 1
        if note:
            print(note, file=sys.stderr)
    cfgmod.remember_roles(cfg)  # once, before all the roles change: rollback undoes the whole of it
    return max(_bind(cfg, role, model, provider, args.context) for role in (args.roles or CHAT_ROLES))


def _bind(cfg: cfgmod.Config, role: str, model: str, backend: str, ctx_arg: int | None) -> int:
    # A role's context is tuned to the MODEL that was bound (what fits in VRAM
    # at full-GPU speed), so it can't carry over to a different one. Dropping it
    # silently is the trap: the daemon falls back to its own default and starts
    # discarding the oldest messages — which reads as the model ignoring its
    # system prompt, not as a config change. So say it out loud.
    previous = cfg.roles.get(role)
    prior_ctx = int(previous.context or 0) if previous else 0
    # With no --context, match a role already on this model: Ollama reloads a
    # model whose context changes, so hopping between the two would cost a cold
    # start every time. An explicit --context 0 still clears it.
    shared_ctx = cfg.context_of_model(model, exclude_role=role) if ctx_arg is None else 0
    if shared_ctx:
        ctx_arg = shared_ctx
    cfg.roles[role] = cfgmod.RoleBinding(
        model=model, backend=backend, context=int(ctx_arg or 0))
    cfgmod.save(cfg)
    print(f"{role} -> {model} ({backend})")
    if shared_ctx:
        print(f"context: {shared_ctx} (matches other roles on this model)")
    elif prior_ctx and not ctx_arg:
        print(f"note: cleared this role's context ({prior_ctx}); the daemon default "
              f"applies now.\n      keep it with:  hearth model use {model} --for {role} "
              f"--provider {backend} --context {prior_ctx}")
    elif ctx_arg:
        print(f"context: {int(ctx_arg)}")
    # If a gateway is running, hot-apply via admin so no restart is needed.
    base = _admin_base(cfg)
    try:
        r = httpx.put(
            f"{base}/admin/roles/{role}",
            json={"model": model, "backend": backend, "remember": False,
                  "context": int(ctx_arg or 0)}, timeout=3.0, headers=tokens.own_header(),
        )
    except httpx.HTTPError:
        return 0  # no gateway running; the saved config applies when one starts
    if r.is_success:
        print("(applied to running gateway)")
    else:
        print(f"warning: saved, but the running gateway refused it (HTTP {r.status_code}) "
              "and keeps its old binding; restart it to apply.", file=sys.stderr)
    return 0


def cmd_schedule(args: argparse.Namespace) -> int:
    """Scheduled tasks (5.9)."""
    from . import schedule
    action = getattr(args, "action", None)
    tasks = schedule.load()
    if action in (None, "list"):
        if not tasks:
            print("(no scheduled tasks: hearth schedule add NAME --at 08:30 -- \"what to do\")")
        now = time.time()
        for n, t in sorted(tasks.items()):
            nxt = schedule.next_due(t, t.get("last_run") or t.get("created") or now)
            last = schedule.runs(n)
            print(f"{n:16s} {schedule.describe(t):28s} next {time.strftime('%a %H:%M', time.localtime(max(nxt, now)))}"
                  f"  {'plan' if t['mode'] == 'plan' else 'edits':6s} {t['dir']}")
            print(f"{'':16s} {t['prompt'][:100]}" + (f"   (last: {last[-1].name})" if last else ""))
        return 0
    if action == "add":
        if not schedule._NAME.match(args.name):
            print("a name: lower-case letters, digits, - and _", file=sys.stderr)
            return 2
        if bool(args.at) == bool(args.every):
            print("give one of --at 08:30 or --every 6h", file=sys.stderr)
            return 2
        if args.every and args.days:
            print("--days goes with --at (an --every task runs every day)", file=sys.stderr)
            return 2
        root = Path(args.dir or os.getcwd()).expanduser().resolve()
        if not root.is_dir():
            print(f"no folder {root}", file=sys.stderr)
            return 2
        if args.mode != "plan" and _trusted(root) is not None:
            print(f"{root} isn't a folder you trust: a task that may change it runs only in one "
                  "(run `hearth` there once and say so), or use --mode plan", file=sys.stderr)
            return 2
        try:
            t = {"prompt": " ".join(args.prompt).strip(), "dir": str(root),
                 "mode": "accept_edits" if args.mode == "edits" else "plan",
                 "created": time.time(), "enabled": True}
            if args.every:
                t["every"] = schedule.parse_every(args.every)
            else:
                t["at"], t["days"] = schedule.parse_at(args.at), schedule.parse_days(args.days)
        except ValueError as e:
            print(str(e), file=sys.stderr)
            return 2
        if not t["prompt"]:
            print("say what to do, after --", file=sys.stderr)
            return 2
        with schedule.editing() as tasks:
            tasks[args.name] = t
        print(f"scheduled {args.name!r}: {schedule.describe(t)}, in {root} ({args.mode})")
        print("the engine runs it (it is to be running then); answers: hearth schedule log " + args.name)
        return 0
    t = tasks.get(args.name)
    if t is None:
        print(f"no scheduled task {args.name!r}", file=sys.stderr)
        return 2
    if action == "remove":
        with schedule.editing() as tasks:
            tasks.pop(args.name, None)
        print(f"removed {args.name!r} (its answers stay in {schedule.folder() / args.name})")
        return 0
    if action in ("on", "off"):
        with schedule.editing() as tasks:
            if (t := tasks.get(args.name)) is not None:
                t["enabled"] = action == "on"
                if action == "on":
                    t["last_run"] = time.time()  # (from now: not every run it missed while off)
        print(f"{args.name}: {schedule.describe(t)}")
        return 0
    if action == "run":
        print(f"running {args.name!r} in {t['dir']}…", file=sys.stderr)
        rc, f = schedule.run_now(args.name, t)
        print(f.read_text(encoding="utf-8"))
        return rc
    if action == "log":
        got = schedule.runs(args.name)
        if not got:
            print("(no runs yet)")
            return 0
        print(got[-1].read_text(encoding="utf-8"))
        if len(got) > 1:
            print(f"(and {len(got) - 1} before it, in {got[-1].parent})")
        return 0
    return 2


def cmd_token(args: argparse.Namespace) -> int:
    """Per-client API tokens (5.13)."""
    action = getattr(args, "action", None)
    if action in (None, "list"):
        rows = tokens.listing()
        print(f"tokens are {'required' if tokens.required() else 'not required (hearth token require on)'}")
        for r in rows:
            print(f"  {r['name']:16s} since {time.strftime('%Y-%m-%d', time.localtime(r['created']))}  {r['file'] if r['has_file'] else ''}")
        if not rows:
            print("  (none: hearth token add <name>)")
        return 0
    if action == "add":
        if args.name == tokens.OWN:
            print(f"{tokens.OWN!r} is hearth's own (made when needed)", file=sys.stderr)
            return 2
        try:
            t = tokens.add(args.name)
        except (ValueError, tokens.Damaged) as e:
            print(str(e), file=sys.stderr)
            return 2
        print(t)
        print(f"(also in {tokens.folder() / args.name}, readable by this account only; send it as "
              "Authorization: Bearer …)", file=sys.stderr)
        if not tokens.required():
            print("(not required yet: hearth token require on)", file=sys.stderr)
        return 0
    if action == "remove":
        if args.name == tokens.OWN:
            print(f"{tokens.OWN!r} is hearth's own: its terminal and window use it", file=sys.stderr)
            return 2
        if not tokens.remove(args.name):
            print(f"no token named {args.name!r}", file=sys.stderr)
            return 2
        print(f"removed {args.name!r}: a program using it is refused from now on" if tokens.required()
              else f"removed {args.name!r}")
        return 0
    if action == "require":
        try:
            tokens.set_require(args.state == "on")
        except tokens.Damaged as e:
            print(str(e), file=sys.stderr)
            return 1
        print("tokens required: a program without one is refused (hearth's terminal and window carry theirs)"
              if args.state == "on" else "tokens not required: the Host and Origin checks alone")
        if args.state == "on":
            print("(the engine's own page at its address needs one too: use the window, `hearth client`)")
        return 0
    return 2


_where = cfgmod.where  # (config's: the same answer for what a provider is sent)


def cmd_provider(args: argparse.Namespace) -> int:
    """Where models are: the local Ollama, or another OpenAI-compatible server
    (a llama-server or vLLM on this machine or the local network). Hearth is
    100% local (5.6): a server off the network is refused unless --off-machine."""
    cfg = cfgmod.load()
    action = getattr(args, "action", None)

    if action in (None, "list"):
        if not cfg.backends:
            print("(no providers)")
        for name, b in cfg.backends.items():
            key = "literal" if b.api_key else (f"env:{b.api_key_env}" if b.api_key_env else "—")
            print(f"{name:12s} type={b.type:7s} base_url={b.base_url}  api_key={key}")
        return 0

    if action == "add":
        where = _where(args.url)
        if where is None:
            print(f"not a server address: {args.url!r} (e.g. http://192.168.1.20:8000/v1)", file=sys.stderr)
            return 2
        if where == "off" and not getattr(args, "off_machine", False):
            print(f"{args.url} is off this computer and its network: every chat, file and memory sent to a model\n"
                  "there leaves the machine, which hearth otherwise never does. Add --off-machine if that is what you "
                  "mean.", file=sys.stderr)
            return 2
        if where == "off":
            print("warning: this provider is off the machine: what goes to its models leaves it.", file=sys.stderr)
        if args.type == "openai" and where == "off" and not args.api_key_env:
            print("an openai provider off the machine needs --api-key-env", file=sys.stderr)
            return 2
        cfg.backends[args.name] = cfgmod.Backend(
            args.name, args.type, args.url, "", args.api_key_env or "")
        cfgmod.save(cfg)
        print(f"added provider {args.name!r} ({args.type}) -> {args.url}")
        print("next: the engine loads it when it is restarted  →  hearth restart")
        print(f"      then use a model of it                    →  hearth model use <model> --provider {args.name}")
        return 0

    if action == "remove":
        b = cfg.backends.get(args.name)
        if b is None:
            print(f"no such provider {args.name!r}", file=sys.stderr)
            return 2
        if b.type == "ollama":
            print("the local Ollama stays", file=sys.stderr)
            return 2
        bound = [rn for rn, rb in cfg.roles.items() if rb.backend == args.name]
        if bound:
            print(f"note: choose another model for: {', '.join(bound)}", file=sys.stderr)
        del cfg.backends[args.name]
        cfgmod.save(cfg)
        print(f"removed provider {args.name!r}; `hearth restart` to apply.")
        return 0
    return 0


def cmd_search(args: argparse.Namespace) -> int:
    """Run the engine's web search directly — no model in the loop.

    The point is separating "search is broken" from "the model didn't search":
    this exercises the exact provider chain /v1 uses and names which provider
    answered, so a bad key or a changed markup shows up here first.
    """
    import asyncio

    from . import websearch

    bold, dim, reset = "\033[1m", "\033[2m", "\033[0m"
    cfg = cfgmod.load()
    scfg = cfg.search
    if args.provider:
        scfg.provider = args.provider

    if args.fetch:
        out = asyncio.run(websearch.fetch(args.query, scfg))
        if "error" in out:
            print(out["error"], file=sys.stderr)
            return 1
        print(f"{dim}[{out['status']}] {out['url']} ({out['content_type']}){reset}\n")
        print(out["text"] + ("\n…(truncated)" if out["truncated"] else ""))
        return 0

    try:
        results = asyncio.run(websearch.search(args.query, scfg, args.count))
    except websearch.SearchError as e:
        print(f"search failed — {e}", file=sys.stderr)
        return 1
    print(f"{dim}provider: {results[0].source}{reset}\n")
    for i, r in enumerate(results, 1):
        age = f" {dim}({r.age}){reset}" if r.age else ""
        print(f"{bold}{i}. {r.title}{reset}{age}\n   {dim}{r.url}{reset}")
        if r.snippet:
            print(f"   {r.snippet}")
        print()
    return 0


REVIEW_PROMPT = """Review the changes in this folder that are not yet committed: `git status`, `git diff HEAD`, and the untracked files. {focus}

Report, the most serious first:
- bugs and wrong behaviour, each with file:line and the case that goes wrong
- risks: security, lost data, races, what breaks for whoever calls this
- what is missing: a test for the new behaviour, an error not handled

Don't retell what the change does, don't list matters of style, and don't change any file. If nothing is wrong, say so in one line."""

_MODE_SAYS = {"default": "asks before it edits, runs a command or goes to the web",
              "accept_edits": "edits without asking; still asks for commands and the web",
              "plan": "reads and plans only; you approve the plan",
              "bypass": "asks nothing: edits, commands and the web"}
_MODE_FOOT = {"accept_edits": "⏵⏵ accept edits on (shift+tab to cycle)", "plan": "⏸ plan mode on (shift+tab to cycle)",
              "bypass": "⏵⏵ bypass on: nothing is asked (shift+tab to cycle)"}
_FOOT = "/ for commands · @ for files · ! for shell"


def _custom(root: str | Path | None = None) -> dict[str, dict]:
    """Your own /commands; a project's only where you trust the folder (4.21)."""
    root = Path(root) if root is not None else Path.cwd()
    return slash.load(root if _trusted(root) is None else None)


def _model_items(base: str) -> list[tuple[str, str, str]]:
    """What /model lists: the roles (and the model each stands for), then the models."""
    concrete, roles = _chat_models(base)
    try:
        stands = httpx.get(f"{base}/admin/roles", timeout=5.0, headers=tokens.own_header()).json().get("roles", {})
    except (httpx.HTTPError, ValueError):
        stands = {}
    emb = re.compile("embed", re.I)  # (an embedding model can't chat)
    out = [(r, r, f"role → {(stands.get(r) or {}).get('model') or '?'}") for r in roles if not emb.search(r)]
    return out + [(m, m, "") for m in concrete if not emb.search(m)]


def _choose_model(base: str, current: str, arg: str) -> str | None:
    """The model /model switches to: the one named, or one picked from the list.
    None: left as it is (and said why, if it is because there is no list)."""
    if arg:
        return _named_here(base, arg)
    items = _model_items(base)
    if not items:
        print(f"\033[2m(could not list models at {base}: is the engine running?)\033[0m")
        return None
    return term.pick("Select model", items, current, "For this session. /model <name> switches without the list.")


def _export_md(messages: list[dict]) -> tuple[str, int]:
    """A conversation as Markdown: what was said, by whom (tool steps left out)."""
    kept = [h for h in messages if h.get("role") in ("system", "user", "assistant") and h.get("content")]
    return "\n".join(f"### {h['role']}\n\n" + (h["content"] if isinstance(h["content"], str) else " ".join(
        p.get("text", "[image]") for p in h["content"] if isinstance(p, dict))) + "\n" for h in kept), len(kept)


def _to_clipboard(text: str) -> bool:
    """`text` on the clipboard: by the desktop's own tool, else by the terminal (OSC 52)."""
    import base64
    for argv in (["wl-copy"], ["xclip", "-selection", "clipboard"], ["xsel", "--clipboard", "--input"], ["pbcopy"], ["clip.exe"]):
        if shutil.which(argv[0]):
            try:
                if subprocess.run(argv, input=text.encode(), timeout=5, stdout=subprocess.DEVNULL,
                                  stderr=subprocess.DEVNULL).returncode == 0:
                    return True
            except (OSError, subprocess.SubprocessError):
                continue
    if sys.stdout.isatty() and len(text) < 75_000:
        sys.stdout.write(f"\033]52;c;{base64.b64encode(text.encode()).decode()}\a")
        sys.stdout.flush()
        return True
    return False


def _last_answer(messages: list[dict]) -> str:
    for h in reversed(messages):
        if h.get("role") == "assistant" and isinstance(h.get("content"), str) and h["content"].strip():
            return h["content"]
    return ""


_SWITCH = -1  # from one interactive mode to the other


def _modes(mode: str, args: argparse.Namespace) -> int:
    """The terminal's two modes: the coding agent (plain `hearth`), and the chat.
    Each keeps its conversation while the other is used."""
    # (4.19) history across sessions, Tab completion, bracketed paste
    term.setup(commands.names() + [f"/{n}" for n in _custom()])  # (4.21: yours too)
    args.models = {mode: args.model}  # the one asked for is for the mode it was started in
    other = {"chat": "code", "code": "chat"}
    came_from = None
    while True:
        args.model = args.models.get(mode)
        rc = (_chat_mode if mode == "chat" else _code_mode)(args)
        if rc == _SWITCH:
            mode, came_from = other[mode], mode
        elif rc != 0 and came_from is not None:  # it could not be gone to: the one before goes on
            mode, came_from = came_from, None
        else:
            return rc


def _engine_ready(cfg: cfgmod.Config, role: str, model: str | None) -> str | None:
    """The engine's address, started if it was not. None, and said, if there is no
    engine or no model to talk to."""
    from . import background

    base = _admin_base(cfg)
    if background.gateway_identity(cfg) is None:
        print("Starting hearth…", file=sys.stderr)
        with contextlib.redirect_stdout(sys.stderr):  # what is asked for may be read by a program
            if cmd_start(build_parser().parse_args(["start"])) != 0:
                return None
    try:
        roles = httpx.get(f"{base}/admin/roles", timeout=10.0, headers=tokens.own_header()).json().get("roles", {})
    except (httpx.HTTPError, ValueError) as e:
        print(f"hearth does not answer at {base}: {str(e) or type(e).__name__}", file=sys.stderr)
        return None
    if model is None and role not in roles:
        print(f"No model is chosen yet. Choose one at {base}/ , or run `hearth setup`.", file=sys.stderr)
        return None
    return base


def _trusted_path() -> Path:
    return cfgmod.config_path().parent / "trusted.json"


def _trusted(root: Path) -> list[str] | None:
    """The folders the person trusts, if this is one of them or in one; else None."""
    try:
        known = [str(p) for p in json.loads(_trusted_path().read_text(encoding="utf-8"))]
    except (OSError, ValueError, TypeError):
        known = []
    return None if any(root == Path(k) or Path(k) in root.parents for k in known) else known


def _trusts(root: Path) -> bool:
    """Whether the person said so, of this folder or one it is in; asked if not."""
    known = _trusted(root)
    if known is None:
        return True
    wide = root == Path.home() or root in Path.home().parents
    print(f"hearth will work in {root}" + (
        "\nThat is everything you have: better to start it in a project's folder." if wide else ""))
    print("It can read what is in there. It asks before it changes a file, runs a command or goes to the web.")
    try:
        if input("Do you trust what is in this folder? [y/N] ").strip().lower() not in ("y", "yes"):
            return False
    except (EOFError, KeyboardInterrupt):
        print()
        return False
    if not wide:  # home is asked for each time, and does not answer for what is in it
        p = _trusted_path()
        p.parent.mkdir(parents=True, exist_ok=True)
        # which folders an agent may change without asking: the owner's to say
        paths.write_private(p, json.dumps([*known, str(root)], indent=1))
    return True


def cmd_code(args: argparse.Namespace) -> int:
    """Coding agent: the model reads and edits files + runs shell in a folder."""
    return _modes("code", args)


STDIN_MAX = 400_000  # characters of piped material taken in
STDIN_WAIT = 5.0     # seconds for the first of it


def _with_stdin(prompt: str, stdin) -> tuple[str, str | None]:
    """The task with what was piped in: after it, marked as material (its URLs
    aren't the person's words). `-p -` takes the task itself from the pipe.
    Returns (task, why it can't be had)."""
    if stdin is None or stdin.isatty():
        return ("", "-p - needs the task piped in") if prompt == "-" else (prompt, None)
    try:  # (a pipe nobody writes to or closes, as a program may leave it: not waited on for ever)
        import select
        if not select.select([stdin], [], [], STDIN_WAIT)[0]:
            return ("", f"nothing was piped in within {STDIN_WAIT:.0f} s") if prompt == "-" else (prompt, None)
    except (OSError, ValueError, TypeError):
        pass  # (not a file that select takes: read as before)
    try:
        data = stdin.read(STDIN_MAX + 1)
    except UnicodeDecodeError as e:
        return prompt, f"what was piped in isn't text: {e}"
    except OSError:  # (no stdin to read: closed, or taken by a test runner) — nothing was piped
        return ("", "-p - needs the task piped in") if prompt == "-" else (prompt, None)
    cut = len(data) > STDIN_MAX
    data = data[:STDIN_MAX]
    if prompt == "-":
        return (data.strip(), None) if data.strip() else ("", "nothing was piped in to be the task")
    if not data.strip():
        return prompt, None
    return (f'{prompt}\n\n<file path="stdin">\n{term.material(data.rstrip())}' + ("\n… (cut here)" if cut else "") + "\n</file>"), None


def _code_mode(args: argparse.Namespace) -> int:
    root = Path(getattr(args, "path", None) or ".").resolve()
    if not root.is_dir():
        print(f"not a directory: {root}", file=sys.stderr)
        return 2
    prompt = getattr(args, "prompt", None)
    if prompt is not None:  # (4.22) what is piped in is the task's material: git diff | hearth -p "review"
        prompt, why = _with_stdin(prompt, sys.stdin)
        if why:
            print(f"hearth: {why}", file=sys.stderr)
            return 2
    if not prompt and not (sys.stdin and sys.stdin.isatty()):
        print('hearth asks before it changes something, and there is nobody here to ask. '
              'For one task without asking: hearth -p "…"', file=sys.stderr)
        return 2
    if not prompt and not hasattr(args, "agent") and not _trusts(root):
        return 1
    # `hearth -p` without --yolo works only where the person has said they trust
    # the folder — asked before anything is started.
    # (plan mode changes nothing, so it needs no trust: it reads and answers with a plan)
    if prompt and not getattr(args, "yolo", False) and getattr(args, "mode", None) != "plan" \
            and _trusted(root) is not None:
        wide = root == Path.home() or root in Path.home().parents
        print(f"hearth -p changes files only in a folder you trust; {root} is " + (
            "all you have, which is never trusted once and for all: use a project's folder"
            if wide else "not one: run `hearth` there once and say so")
            + " (or add --yolo, which also runs commands and uses the web)", file=sys.stderr)
        return 1
    if hasattr(args, "agent"):
        cfg = cfgmod.load()  # come back to: what was said stays, whatever became of the engine
        base = _engine_ready(cfg, "coding", args.agent.model) or _admin_base(cfg)
    else:
        base = _engine_ready(cfgmod.load(), "coding", args.model)
    if base is None:
        return 1

    from .code_agent import CodeAgent, image_url
    model = _named_here(base, args.model) or "coding"
    # The loop runs in the engine's agent core (2.1), unless HEARTH_AGENT_CORE=0 keeps it in this process.
    if os.environ.get("HEARTH_AGENT_CORE", "1") != "0":
        from .agent_client import RemoteAgent as CodeAgent  # noqa: F811
    # Non-interactive mode: one task, then exit, for a Makefile, a git hook or
    # another agent. There is nobody to ask, so only what needs no asking is
    # done: in a folder the person trusts, edits — but not to files that run by
    # themselves — and no commands, no web. --yolo is all of it, unasked.
    if prompt:
        yolo = bool(getattr(args, "yolo", False)) or getattr(args, "mode", None) == "bypass"
        fmt = getattr(args, "output_format", None) or "text"
        if fmt != "text" and CodeAgent.__name__ != "RemoteAgent":
            print("hearth: --output-format needs the agent core (unset HEARTH_AGENT_CORE=0)", file=sys.stderr)
            return 2
        try:
            images = [image_url(p) for p in getattr(args, "image", None) or []]
        except (OSError, ValueError) as e:
            print(f"hearth: {e}", file=sys.stderr)
            return 2
        resume = getattr(args, "resume", None)
        if resume and CodeAgent.__name__ != "RemoteAgent":
            print("hearth: --resume needs the agent core (unset HEARTH_AGENT_CORE=0)", file=sys.stderr)
            return 2
        try:
            if resume:
                from .agent_client import last_session
                sid = last_session(base, root) if resume == "last" else resume
                if sid is None:
                    print(f"hearth: no earlier session in {root}", file=sys.stderr)
                    return 1
                agent = CodeAgent(str(root), base, model, session=sid, quiet=bool(args.quiet) or fmt != "text")
            else:
                agent = CodeAgent(str(root), base, model, auto=yolo, unattended=not yolo,
                                  max_rounds=args.max_rounds, quiet=bool(args.quiet) or fmt != "text")
        except httpx.HTTPError as e:
            print(f"hearth: the agent core didn't start a session: {e}", file=sys.stderr)
            return 1
        if fmt != "text":
            agent.output = fmt
        if getattr(args, "mode", None) not in (None, "bypass"):
            agent.mode = args.mode
        if getattr(args, "effort", None):
            agent.set_effort(args.effort)
        try:
            out = agent.ask(prompt, images) if images else agent.ask(prompt)
        except KeyboardInterrupt:
            return 130
        if getattr(agent, "interrupted", False):
            return 130
        if args.quiet and out and fmt == "text":
            print(out)
        return 0 if out else 1  # (4.22: 0 done · 1 no answer · 2 wrong use · 130 stopped)

    agent = getattr(args, "agent", None)
    resume = getattr(args, "resume", None)
    if resume and CodeAgent.__name__ != "RemoteAgent":
        print("hearth: --resume needs the agent core (unset HEARTH_AGENT_CORE=0)", file=sys.stderr)
        return 2
    if agent is None:
        try:
            if resume:
                from .agent_client import last_session
                sid = last_session(base, root) if resume == "last" else resume
                if sid is None:
                    print(f"hearth: no earlier session in {root}", file=sys.stderr)
                    return 1
                agent = args.agent = CodeAgent(str(root), base, model, session=sid)
                print(f"\033[2m(going on with: {agent.title or sid})\033[0m")
            else:
                agent = args.agent = CodeAgent(str(root), base, model, auto=bool(getattr(args, "yolo", False))
                                               or getattr(args, "mode", None) == "bypass",
                                               max_rounds=getattr(args, "max_rounds", 60))
        except httpx.HTTPError as e:
            print(f"hearth: the agent core didn't start a session: {e}", file=sys.stderr)
            return 1
        if getattr(args, "mode", None):
            agent.mode = args.mode
        if getattr(args, "effort", None):
            agent.set_effort(args.effort)

    pending_images: list[str] = []
    last_answer = ""
    bold, dim, reset = "\033[1m", "\033[2m", "\033[0m"
    print(f"{dim}hearth — {agent.root} · model {agent.model}"
          f"{' · AUTO-APPROVE' if agent.auto else ''} · /help · /exit{reset}")

    def next_mode() -> str:  # (Shift+Tab, and /mode with nobody to pick: the next one round; bypass only by name)
        cycle = [m for m in MODES if m != "bypass"]
        args.agent.mode = cycle[(cycle.index(args.agent.mode) + 1) % len(cycle)] if args.agent.mode in cycle else "default"
        return _MODE_FOOT.get(args.agent.mode, "default mode: asks first (shift+tab to cycle)")

    # (4.23) what the editor shows for this session: its commands, its mode, Shift+Tab
    term.ui.commands = commands.menu("code", _custom(agent.root))
    term.ui.shift_tab = next_mode
    term.ui.footer = lambda: _MODE_FOOT.get(getattr(args.agent, "mode", ""), _FOOT + " · shift+tab: mode")
    while True:
        try:
            user = term.ask_turn(f"\n{bold}hearth>{reset} ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not user:
            continue
        mine = None  # (a command of the person's own that had its name before a built-in of 4.23 did)
        if commands.gives_way(user, "code", (customs := _custom(agent.root))):
            mine, user = slash.expand(user, customs), "\0"
        user = commands.canonical(user, "code")  # (Claude Code's names, and the ones from before)
        if user.startswith("!") and len(user) > 1:  # (4.19) a shell line, the person's own; the deny rules still hold
            cmd = user[1:].strip()
            rules = getattr(agent, "rules", None)  # (in the agent core: its rules are read here too)
            if rules is None:
                from . import permissions
                rules = permissions.Rules.load(Path(agent.root))
            if rules.decide("run", cmd)[0] == "deny":
                print(f"{dim}(refused by your deny rules: /rules){reset}")
                continue
            from . import sandbox
            if sandbox.active():  # (as the agent's own commands run: confined)
                rc, out = term.run_bang(sandbox.wrap(cmd, Path(agent.root)), agent.root, env=sandbox.env())
            else:
                rc, out = term.run_bang(cmd, agent.root)
            try:
                agent.add_context(term.bang_note(cmd, rc, out), said=False)
            except ValueError as e:
                print(f"{dim}(the output couldn't be added: {e}){reset}")
                continue
            print(f"{dim}(exit {rc} · the output goes with your next request){reset}")
            continue
        if user == "/memory" or user.startswith("/memory "):  # (5.2) the notes kept for this project
            from .code_agent import project_memory, project_memory_path
            p, arg = project_memory_path(Path(agent.root)), user[len("/memory"):].strip()
            if arg == "edit":
                p.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
                if not p.exists():
                    paths.write_private(p, "")
                editor = os.environ.get("VISUAL") or os.environ.get("EDITOR") or ("nano" if shutil.which("nano") else "vi")
                subprocess.run([*shlex.split(editor), str(p)])
                print(f"{dim}(the notes go with the next session here){reset}")
            elif arg == "clear":
                p.unlink(missing_ok=True)
                print(f"{dim}(cleared){reset}")
            else:
                text = project_memory(Path(agent.root)).strip()
                print(f"{dim}{text or '(no notes for this project yet)'}\n— {p} · /memory edit · /memory clear{reset}")
            continue
        if user in ("/context", "/stats", "/init"):  # (4.20)
            from . import termstatus as ts
            st = ts.stats_of(agent)
            if user == "/context":
                window = _context_window(agent.model)
                c = ts.context(getattr(agent, "messages", None), window, st.last_prompt)
                print(dim + "\n".join(ts.context_lines(c)) + reset)
                continue
            if user == "/stats":
                print(dim + "\n".join(ts.stats_of(agent).lines()) + reset)
                continue
            user = ts.init_prompt(agent.root)  # (/init: a request like any other, its writes approved as usual)
            print(f"{dim}(looking over the project to write AGENTS.md){reset}")
        if user == "/paste":
            img = term.clipboard_image()
            if img:
                pending_images.append(img)
            print(f"{dim}({'the picture goes with your next request' if img else 'no picture on the clipboard'}){reset}")
            continue
        if user == "/chat":
            args.models["code"] = agent.model
            return _SWITCH
        if user == "/exit":
            break
        if user == "/help":
            print(dim + commands.help_text("code") + reset)
            if (mine := slash.help_lines(_custom(agent.root))):
                print(f"{dim}your commands (.hearth/commands, ~/.hearth/commands):\n" + "\n".join(mine) + reset)
            continue
        if user == "/status":
            from . import sandbox
            from . import termstatus as ts
            up = _gateway_identity(cfgmod.load()) is not None
            branch = ts.git_branch(agent.root)
            print(f"{dim}hearth {__version__} · engine {base} ({'up' if up else 'down'})\n"
                  f"folder: {agent.root}{f' · ⎇ {branch}' if branch else ''}\n"
                  f"model: {agent.model} · mode: {agent.mode} · effort: {getattr(agent, 'effort', 'low')}"
                  f"{f' · session {agent.id}' if hasattr(agent, 'id') else ''}\n"
                  f"sandbox: {sandbox.describe()}{reset}")
            continue
        if user == "/copy":
            text = last_answer or _last_answer(getattr(agent, "messages", []))
            print(f"{dim}({'copied the last answer' if text and _to_clipboard(text) else 'nothing copied: no answer yet, or no clipboard here'}){reset}")
            continue
        if user == "/export" or user.startswith("/export "):
            path = os.path.expanduser(user[len("/export"):].strip() or "hearth-session.md")
            try:
                msgs = agent.messages[1:] if hasattr(agent, "messages") else agent._call("GET", f"/sessions/{agent.id}")["transcript"]
                body, n = _export_md(msgs)
                Path(path).write_text(body, encoding="utf-8")
                print(f"{dim}(saved {n} messages → {path}){reset}")
            except (OSError, httpx.HTTPError, KeyError, ValueError) as e:
                print(f"{dim}(not saved: {e}){reset}")
            continue
        if user == "/diff":
            try:
                got = subprocess.run(["git", "-c", "color.ui=always", "--no-pager", "status", "--short"], cwd=agent.root,
                                     capture_output=True, text=True, timeout=20)
                if got.returncode != 0:
                    print(f"{dim}({(got.stderr or 'not a git repository').strip().splitlines()[-1]}){reset}")
                    continue
                diff = subprocess.run(["git", "-c", "color.ui=always", "--no-pager", "diff", "HEAD"], cwd=agent.root,
                                      capture_output=True, text=True, timeout=30).stdout
            except (OSError, subprocess.SubprocessError) as e:
                print(f"{dim}(git: {e}){reset}")
                continue
            lines = diff.splitlines()
            print(got.stdout.rstrip() or f"{dim}(nothing changed since the last commit){reset}")
            if lines:
                print("\n".join(lines[:400]) + (f"\n{dim}… {len(lines) - 400} more lines: git diff HEAD{reset}" if len(lines) > 400 else ""))
            continue
        if user == "/skills":
            from . import skills
            got = skills.load(agent.root, project=_trusted(Path(agent.root)) is None)
            print(dim + ("\n".join(f"  {n}: {v['description']}" for n, v in sorted(got.items()))
                         or "(no skills: a folder with a SKILL.md in ~/.hearth/skills, or the project's .hearth/skills)") + reset)
            continue
        if user == "/resume" or user.startswith("/resume "):
            if CodeAgent.__name__ != "RemoteAgent":
                print(f"{dim}(/resume needs the agent core: unset HEARTH_AGENT_CORE=0){reset}")
                continue
            sid = user[len("/resume"):].strip()
            try:
                if not sid:
                    here = [x for x in agent._call("GET", "/sessions")["sessions"]
                            if x.get("root") == str(agent.root) and x["id"] != agent.id and x.get("messages")]
                    if not here:
                        print(f"{dim}(no earlier session in {agent.root}){reset}")
                        continue
                    sid = term.pick("Resume a session", [(x["id"], x.get("title") or x["id"], time.strftime(
                        "%b %d %H:%M", time.localtime(x["updated"])) + f" · {x['messages']} messages") for x in here],
                        subtitle=f"Earlier sessions in {agent.root}, the newest first.")
                    if not sid:
                        continue
                agent = args.agent = CodeAgent(str(root), base, model, session=sid)
                last_answer = ""
                print(f"{dim}(going on with: {agent.title or sid}){reset}")
            except (httpx.HTTPError, KeyError, ValueError) as e:
                print(f"{dim}(not resumed: {e}){reset}")
            continue
        if user == "/review" or user.startswith("/review "):
            focus = user[len("/review"):].strip()
            user = REVIEW_PROMPT.format(focus=f"Look especially at: {focus}." if focus else "").strip()
            print(f"{dim}(reviewing what is not committed){reset}")
        if user == "/image" or user.startswith("/image "):
            arg = user[len("/image"):].strip()
            try:
                pending_images.append(image_url(os.path.abspath(os.path.expanduser(arg))))  # the person's own choice of file
                print(f"{dim}(the picture goes with your next request){reset}")
            except (OSError, ValueError) as e:
                print(f"{dim}(not added: {e}){reset}")
            continue
        if user == "/undo":
            print(f"{dim}({agent.undo()}){reset}")
            continue
        if user == "/effort" or user.startswith("/effort "):
            words = user[len("/effort"):].split()
            if not words and term.interactive():
                got = term.pick("Effort", [("low", "low", "little thinking: the fastest (the default)"),
                                           ("high", "high", "more thinking before each step"),
                                           ("deep", "deep", f"{agent.attempts} tries, the project's tests choose")],
                                agent.effort, "How much the agent thinks. /effort deep 4 sets the tries.")
                words = [got] if got else []
            if words:
                if words[0] not in ("low", "high", "deep") or (len(words) > 1 and not words[1].isdigit()):
                    print(f"{dim}(usage: /effort low|high|deep [2-4]){reset}")
                    continue
                agent.set_effort(words[0], int(words[1]) if len(words) > 1 else None)
            print(f"{dim}(effort: {agent.effort}" + (f", up to {agent.attempts} tries, the tests choose"
                                                     if agent.effort == "deep" else "") + f"){reset}")
            continue
        if user == "/hooks":
            from . import hooks
            f = hooks.project_file(Path(root))
            h = hooks.Hooks(Path(root), f[0] if f and f[1] else None)
            for event, groups in h.table.items():
                for matcher, cmds in groups:
                    for c in cmds:
                        print(f"{dim}  {event}{f' [{matcher}]' if matcher else ''}: {c['command']}{reset}")
            if not h.table:
                print(f"{dim}(no hooks: see ~/.hearth/agent/hooks.json){reset}")
            if f and not f[1]:
                print(f"{dim}(this project's .hearth/hooks.json isn't approved yet: asked at the next request){reset}")
            for p in h.problems:
                print(f"{dim}({p}){reset}")
            continue
        if user == "/sandbox" or user.startswith("/sandbox "):
            from . import sandbox
            arg = user[len("/sandbox"):].strip()
            if arg in ("on", "off"):
                try:
                    sandbox.set_wanted(arg == "on")
                except OSError as e:
                    print(f"{dim}(not kept: {e}){reset}")
            print(f"{dim}(sandbox: {sandbox.describe()}){reset}")
            continue
        if user == "/verify" or user.startswith("/verify "):
            arg = user[len("/verify"):].strip()
            if arg:
                try:
                    agent.set_verify("" if arg == "off" else None if arg == "auto" else arg)
                except OSError as e:
                    print(f"{dim}(not kept: {e}){reset}")
                    continue
            cmd = agent.verify_command()
            print(f"{dim}(after changes, the agent runs: {cmd}){reset}" if cmd else
                  f"{dim}(no tests run after changes{' — none found; /verify <command> sets one' if arg != 'off' else ''}){reset}")
            continue
        if user == "/compact" or user.startswith("/compact "):
            words = user[len("/compact"):].strip()
            how = "reset" if words.split()[:1] == ["reset"] else "summary"
            focus = words[len("reset"):].strip() if how == "reset" else words
            try:
                said = agent.compact("manual", how, focus)
            except KeyboardInterrupt:  # Ctrl-C ends the summary, not the session
                print(f"{dim}(not summarised){reset}")
                continue
            if said and not hasattr(agent, "messages"):  # (in-process, the agent said it already)
                print(f"{dim}({said}){reset}")
            elif not said and hasattr(agent, "messages") and len(agent.messages) < 3:
                print(f"{dim}(nothing to summarise yet){reset}")
            continue
        if user == "/clear":
            agent.clear()
            print(f"{dim}(context cleared){reset}")
            continue
        if user == "/auto":
            agent.auto = not agent.auto
            print(f"{dim}(auto-approve {'ON' if agent.auto else 'OFF'}){reset}")
            continue
        if user in ("/mode", "/plan") or user.startswith("/mode "):
            arg = "plan" if user == "/plan" else user[len("/mode"):].strip().replace("-", "_")
            if not arg and term.interactive():
                arg = term.pick("Mode", [(m, m.replace("_", " "), _MODE_SAYS[m]) for m in MODES], agent.mode,
                                "What the agent may do without asking. Shift+Tab goes to the next.")
                if not arg:
                    continue
            if not arg:  # the next one round; bypass only by name (/mode bypass, /auto, --yolo)
                cycle = [m for m in MODES if m != "bypass"]
                arg = cycle[(cycle.index(agent.mode) + 1) % len(cycle)] if agent.mode in cycle else "default"
            try:
                agent.mode = arg
                print(f"{dim}(mode: {agent.mode}){reset}")
            except ValueError as e:
                print(f"{dim}({e}){reset}")
            continue
        if user == "/rules":
            r = getattr(agent, "rules", None)
            if r is None:
                print(f"{dim}(rules live in ~/.hearth/agent/rules.json and {agent.root}/.hearth/rules.json){reset}")
            else:
                for k in ("deny", "ask", "allow"):
                    print(f"{dim}{k:>6}: {', '.join(getattr(r, k)) or '—'}{reset}")
                for prob in r.problems:
                    print(f"{dim}(not read: {prob}){reset}")
                if r.ignored:
                    print(f"{dim}(ignored, a project can't allow: {', '.join(r.ignored)}){reset}")
            continue
        if user == "/model" or user.startswith("/model "):
            got = _choose_model(base, agent.model, user[len("/model"):].strip())
            if got:
                agent.model = got
            print(f"{dim}({'model → ' + agent.model if got else 'model: ' + agent.model + ', as it was'}){reset}")
            continue
        if user == "/add" or user.startswith("/add "):
            arg = user[len("/add"):].strip()
            try:
                p = agent._safe(arg)
                agent.add_context(f"For reference, here is {arg}:\n\n{p.read_text(errors='replace')[:60000]}")
                print(f"{dim}(added {arg} to context){reset}")
            except (OSError, ValueError) as e:
                print(f"{dim}(add failed: {e}){reset}")
            continue
        if mine is not None or (mine := slash.expand(user, _custom(agent.root))) is not None:  # (4.21) yours; a project's only where you trust it
            user = mine
        elif user.startswith("/"):
            print(f"{dim}(unknown command {user.split()[0]!r} — /help lists them){reset}")
            continue
        user, at_images, notes = term.expand_at(user, agent.root)  # (4.19) @file, @folder, @picture
        if notes:
            print(f"{dim}(with {', '.join(notes)}){reset}")
        pending_images += at_images
        from . import termstatus as ts
        st = ts.stats_of(agent)
        st.begin()
        try:
            with term.esc_stops():
                last_answer = (agent.ask(user, pending_images) if pending_images else agent.ask(user)) or last_answer
        except KeyboardInterrupt:  # (an Esc or Ctrl-C just as it ended: the session goes on)
            print()
        finally:
            st.end()
        pending_images = []
        if sys.stdout.isatty() and not getattr(args, "no_status", False):  # (4.20) where things stand, under the answer
            window = _context_window(agent.model)
            share = ts.context(getattr(agent, "messages", None), window, st.last_prompt)["share"] if window else None
            print(f"{dim}{ts.status_line(agent.model, share, getattr(agent, 'mode', None), agent.root)}{reset}")
    return 0


def _context_window(model: str) -> int:
    from .code_agent import _context_budget
    try:
        return _context_budget(model)
    except Exception:  # noqa: BLE001 (not known: said so)
        return 0


def cmd_comfyui_guard(args: argparse.Namespace) -> int:
    """A ComfyUI run as a service of its own is guarded with this flag."""
    from . import comfy_supervisor
    try:
        print(f"--extra-model-paths-config {shlex.quote(str(comfy_supervisor.guard_config()))}")
    except OSError as e:
        print(f"can't write the guard: {e}", file=sys.stderr)
        return 1
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    cfg = cfgmod.load()
    base = _admin_base(cfg)
    try:
        ver = httpx.get(f"{base}/admin/version", timeout=3.0).json()
        health = httpx.get(f"{base}/admin/health", timeout=3.0).json()
    except httpx.HTTPError:
        if args.json:
            print(json.dumps({"running": False, "url": base}))
            return 1
        print(f"hearth: NOT running at {base}  (start with `hearth start`)")
        print(f"at login: {_at_login()}")
        return 1
    from . import ollama_update
    engine = ollama_update.running(cfg) if "ollama" in cfg.backends else ""
    if args.json:
        try:
            roles = httpx.get(f"{base}/admin/roles", timeout=3.0, headers=tokens.own_header()).json().get("roles", {})
        except (httpx.HTTPError, ValueError):
            roles = {}
        print(json.dumps({"running": True, "url": base, "version": ver.get("version"), "contract": ver.get("contract"),
                          "ollama": engine, "status": health.get("status"), "backends": health.get("backends"),
                          "roles": roles}, indent=2))
        return 0
    print(f"hearth {ver.get('version')}  (contract {ver.get('contract')})  @ {base}" + (f"   Ollama {engine}" if engine else ""))
    print(f"status: {health.get('status')}   providers: {health.get('backends')}   at login: {_at_login()}")
    try:
        roles = httpx.get(f"{base}/admin/roles", timeout=3.0, headers=tokens.own_header()).json().get("roles", {})
        remote_any = False
        for k, v in roles.items():
            remote = bool(v.get("remote"))
            remote_any = remote_any or remote
            print(f"  {k:14s} -> {v['model']}{'  ⚠ off-box' if remote else ''}")
        if remote_any:
            print("\n⚠ marked roles send prompts to a remote provider — "
                  "they leave this machine.")
    except httpx.HTTPError:
        pass
    builds = _model_builds(cfg)
    if builds:
        print()
        for line in builds:
            print(line)
    differs = cfgmod.drift(cfg)
    if differs:
        print("\nsettings changed from hearth's defaults:")
        for key, live, dflt, risky in differs:
            print(f"  {'⚠ ' if risky else '  '}{key}: {live!r} (default {dflt!r})")
    warnings = _placement_warnings(cfg)
    if warnings:
        print()
        for w in warnings:
            print(w)
    return 0


def _model_builds(cfg) -> list[str]:
    """For each model a role uses: is it the build hearth tested (its digest,
    catalog.json), another build of the same name, or not installed."""
    out = []
    seen = set()
    for b in cfg.backends.values():
        if b.type != "ollama":
            continue
        try:
            tags = httpx.get(f"{b.base_url}/api/tags", timeout=3.0).json().get("models", [])
        except (httpx.HTTPError, ValueError):
            continue
        have = {t.get("name"): t.get("digest", "") for t in tags}
        for r in cfg.roles.values():
            if r.backend != b.name or r.model in seen:
                continue
            seen.add(r.model)
            name = r.model if ":" in r.model else r.model + ":latest"
            want = catalog.digest_of(r.model)
            got = have.get(name, have.get(r.model))
            if got is None:
                out.append(f"  ⚠ {r.model}: not installed (`hearth model install {r.model}`)")
            elif want and got != want:
                out.append(f"  ⚠ {r.model}: not the build hearth tested ({got[:12]}, tested {want[:12]})")
            elif want:
                out.append(f"  ✓ {r.model}: the build hearth tested ({got[:12]})")
    return out


def cmd_model_rollback(args: argparse.Namespace) -> int:
    """The roles as they were before they last changed, all of them (run it
    again to undo)."""
    cfg = cfgmod.load()
    prev, why = cfgmod.previous_roles(cfg)
    if prev is None:
        print(why)
        return 1
    gone = sorted({r.backend for r in prev.values()} - set(cfg.backends))
    if gone:
        print(f"can't roll back: the roles then used provider {', '.join(gone)}, which is no longer set up "
              f"(`hearth provider add` it again first)", file=sys.stderr)
        return 1
    if prev == cfg.roles:
        print("the roles are already as they were before the last change")
        return 0
    from .provision import Problem, may_use

    for backend, model in sorted({(r.backend, r.model) for n, r in prev.items() if r != cfg.roles.get(n)}):
        if cfg.backends[backend].type == "ollama":  # (it may have come before hearth looked, or have changed since)
            try:
                note = may_use(cfg.backends[backend].base_url, model)
            except Problem as e:
                roles = "".join(f" --for {n}" for n, r in sorted(prev.items())
                                if (r.backend, r.model) == (backend, model) and r != cfg.roles.get(n))
                print(f"can't roll back: {e}\nTo use it all the same: hearth model use {model} --provider {backend}{roles} --force",
                      file=sys.stderr)
                return 1
            except (httpx.HTTPError, ValueError, KeyError) as e:
                print(f"can't roll back: Ollama did not answer: {e}", file=sys.stderr)
                return 1
            if note:
                print(f"{model}: {note}", file=sys.stderr)
    cfgmod.remember_roles(cfg)  # what they are now: a second rollback comes back here
    for role in sorted(set(cfg.roles) | set(prev)):
        old, new = cfg.roles.get(role), prev.get(role)
        if old != new:
            print(f"{role}: {old.model if old else '(none)'} -> "
                  f"{(new.model + ' (' + new.backend + (f', context {new.context}' if new.context else '') + ')') if new else '(none)'}")
    cfg.roles = dict(prev)
    cfgmod.save(cfg)
    try:
        r = httpx.post(f"{_admin_base(cfg)}/admin/roles/reload", timeout=5.0, headers=tokens.own_header())
        print("(applied to the running engine)" if r.is_success
              else f"warning: saved, but the running engine refused it (HTTP {r.status_code}); restart it to apply")
    except httpx.HTTPError:
        print("(the engine isn't running: this applies when it starts)")
    for line in _model_builds(cfg):
        if "not installed" in line:
            print(line)
    return 0


def _has_experts(base_url: str, model: str) -> bool:
    """One the catalog does not know (installed from an address): what Ollama says of it."""
    from . import provision

    return any(k.endswith(".expert_count") and v for k, v in (provision.about(base_url, model).get("model_info") or {}).items())


def _placement_warnings(cfg, probe=None, gpu_mode=None) -> list[str]:
    """Models Ollama has loaded that are not (wholly) in GPU memory. Ollama falls
    back to the CPU without saying so — when the GPU is off or its driver gone —
    and a reply then takes minutes. Only what is loaded can be told about."""
    warnings = []
    for b in cfg.backends.values():
        if b.type != "ollama":
            continue
        try:
            loaded = httpx.get(f"{b.base_url.rstrip('/')}/api/ps", timeout=3.0).json().get("models") or []
        except (httpx.HTTPError, ValueError):
            continue
        for m in loaded:
            size, vram = m.get("size") or 0, m.get("size_vram") or 0
            if size <= 0 or vram >= size:
                continue
            # A mixture of experts keeps the experts the GPU has no room for in
            # system memory by design; only one wholly off the GPU is a fault.
            name = m.get("name") or m.get("model") or ""
            if vram > 0 and (catalog.splits(name.removesuffix(":latest")) or _has_experts(b.base_url, name)):
                continue
            where = ("on the CPU only" if vram <= 0
                     else f"partly on the CPU ({vram * 100 // size}% in GPU memory)")
            warnings.append(f"⚠ {m.get('name') or m.get('model')} is running {where} — replies will be slow")
    from . import gpu  # (4.12: a laptop's discrete GPU switched off says why, before anything is slow)
    if (m := (gpu_mode or gpu.mode)()).get("note"):
        warnings.append("⚠ " + m["note"])
    if warnings and (probe or hardware.probe)().best_gpu() is None:
        warnings.append("  no GPU a model can use was found: its driver is not answering, "
                        "or the GPU is switched off (check `nvidia-smi`, or the laptop's GPU mode); "
                        "restart hearth once it is back")
    return warnings


def cmd_stop(args: argparse.Namespace) -> int:
    if _has_service() and _unit_runs():
        # systemd's to end: what it keeps up, it would bring back.
        rc = _systemctl("stop", _UNIT_NAME)
        print("stopped the hearth service" if rc == 0 else f"the hearth service did not stop (exit {rc})",
              file=sys.stdout if rc == 0 else sys.stderr)
        if rc != 0 or _engine_pid()[0] is None:
            return rc
        # …and one that was started beside it
    pid, via = _engine_pid()
    if pid is None:
        print(f"no running hearth gateway found "
              f"(no pidfile; nothing hearth-like listening on :{cfgmod.load().bind_port})",
              file=sys.stderr)
        return 1
    if not _ask_to_stop(cfgmod.load(), pid):
        procs.end_tree(pid)
    if procs.alive(pid):
        print(f"could not stop pid {pid} (another user's?)", file=sys.stderr)
        return 1
    print(f"stopped hearth gateway (pid {pid}, via {via})")
    _pid_path().unlink(missing_ok=True)
    return 0


def _engine_pid() -> tuple[int | None, str]:
    """The engine's process, and how it was found."""
    pid_file = _pid_path()
    pid: int | None = None
    via = "pidfile"
    if pid_file.exists():
        try:
            pid = int(pid_file.read_text().strip())
        except (ValueError, OSError):
            pid_file.unlink(missing_ok=True)
            print("invalid pidfile (removed)", file=sys.stderr)
            pid = None
        # Guard against a stale pidfile whose PID was reused by another process.
        if pid is not None and not procs.alive(pid):
            pid_file.unlink(missing_ok=True)  # it ended without taking it along
            pid = None
        if pid is not None and not _pid_looks_like_hearth(pid):
            pid_file.unlink(missing_ok=True)
            print(f"stale pidfile: pid {pid} is not a hearth gateway (removed, did not signal)",
                  file=sys.stderr)
            pid = None
    if pid is None:
        # No (valid) pidfile — the gateway may have been started outside this
        # CLI (e.g. `python -m hearth serve`). Find it by the port it serves.
        port = cfgmod.load().bind_port
        found = procs.listening_on(port)
        if found is not None and _pid_looks_like_hearth(found):
            pid, via = found, f"port {port}"
    return pid, via


def _ask_to_stop(cfg: cfgmod.Config, pid: int, wait_s: float = 15.0) -> bool:
    """Have the gateway end itself, its Ollama with it. False: it did not."""
    if procs.listening_on(cfg.bind_port) not in (pid, None):
        return False  # another gateway has the configured port
    try:
        if httpx.post(f"{_admin_base(cfg)}/admin/shutdown", timeout=3.0, headers=tokens.own_header()).status_code != 200:
            return False
    except httpx.HTTPError:
        return False
    deadline = time.monotonic() + wait_s
    while time.monotonic() < deadline:
        if not procs.alive(pid):
            return True
        time.sleep(0.1)
    return False


def _chat_models(base: str) -> tuple[list[str], list[str]]:
    """(concrete model ids, role aliases) from the gateway's /v1/models."""
    try:
        r = httpx.get(f"{base}/v1/models", timeout=5.0, headers=tokens.own_header())
        r.raise_for_status()
        data = r.json().get("data", [])
    except (httpx.HTTPError, ValueError):
        return [], []
    concrete = [m["id"] for m in data if m.get("id") and m.get("owned_by") != "hearth-role"]
    roles = [m["id"] for m in data if m.get("id") and m.get("owned_by") == "hearth-role"]
    return concrete, roles


def cmd_chat(args: argparse.Namespace) -> int:
    return _modes("chat", args)


def _chat_mode(args: argparse.Namespace) -> int:
    """A tiny streaming REPL against the local gateway — like ChatGPT in the
    terminal, but fully local."""
    cfg = cfgmod.load()
    base = _engine_ready(cfg, "primary_chat", args.model)
    if base is None and hasattr(args, "history"):
        base = _admin_base(cfg)  # come back to: what was said stays, whatever became of the engine
    if base is None:
        return 1

    model = _named_here(base, args.model) or "primary_chat"
    think_on = not bool(getattr(args, "no_think", False))    # deep-think, default on
    research: str | None = None  # 3.10: /research [heavy|off]
    show_think = bool(getattr(args, "show_thinking", False))  # show full reasoning text
    think_on, show_think = getattr(args, "chat_settings", (think_on, show_think))
    bold, dim, reset = "\033[1m", "\033[2m", "\033[0m"
    print(f"{dim}hearth chat — model {model} · deep-think {'on' if think_on else 'off'} · "
          f"/help for commands · /exit to quit{reset}")
    history: list[dict] = getattr(args, "history", [])
    last_thought = ""  # (4.18: /thinking)
    shell_notes: list[str] = []  # (4.19: !command output, for the next message)
    from .termstatus import Stats
    chat_stats = Stats()  # (4.20)
    chat_images: list[str] = []
    retry_content = None
    from . import prompts
    # hearth's own system prompt (not one the person gave): chosen again each
    # turn for the model the turn goes to, which /think off and /model change.
    own_system = getattr(args, "own_system", False)
    if not history:  # hearth's own unless --system gives another ("none": no system prompt)
        text = getattr(args, "system", None)
        own_system = text is None
        text = prompts.default_system() if text is None else text
        if text and text.strip().lower() != "none":
            history.append({"role": "system", "content": text})

    # (4.23) what the editor shows for this session: its commands, and where things stand
    term.ui.commands = commands.menu("chat", _custom())
    term.ui.shift_tab = None
    term.ui.footer = lambda: f"{model} · deep-think {'on' if think_on else 'off'} · {_FOOT}"
    while True:
        try:
            user = term.ask_turn(f"\n{bold}you>{reset} ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not user:
            continue
        mine = None
        if commands.gives_way(user, "chat", (customs := _custom())):
            mine, user = slash.expand(user, customs), "\0"
        user = commands.canonical(user, "chat")  # (the same names as the coding agent's, and Claude Code's)
        if user.startswith("!") and len(user) > 1:  # (4.19) a shell line, the person's own
            rc, out = term.run_bang(user[1:].strip(), os.getcwd())
            shell_notes.append(term.bang_note(user[1:].strip(), rc, out))
            print(f"{dim}(exit {rc} · the output goes with your next message){reset}")
            continue
        if user == "/paste":
            img = term.clipboard_image()
            if img:
                chat_images.append(img)
            print(f"{dim}({'the picture goes with your next message' if img else 'no picture on the clipboard'}){reset}")
            continue
        if user == "/code":
            args.history, args.models["chat"], args.chat_settings = history, model, (think_on, show_think)
            args.own_system = own_system
            return _SWITCH
        if user == "/exit":
            break
        if user == "/help":
            print(dim + commands.help_text("chat") + reset)
            if (mine := slash.help_lines(_custom())):
                print(f"{dim}your commands (.hearth/commands, ~/.hearth/commands):\n" + "\n".join(mine) + reset)
            continue
        if user == "/copy":
            text = _last_answer(history)
            print(f"{dim}({'copied the last answer' if text and _to_clipboard(text) else 'nothing copied: no answer yet, or no clipboard here'}){reset}")
            continue
        if user in ("/context", "/stats"):  # (4.20)
            from . import termstatus as ts
            if user == "/context":
                c = ts.context(history, _context_window(model if think_on else "fast_chat"))
                print(dim + "\n".join(ts.context_lines(c)) + reset)
            else:
                print(dim + "\n".join(chat_stats.lines()) + reset)
            continue
        if user in ("/thinking", "/thoughts"):  # 4.18: the last answer's thinking, shown when asked
            print(f"{dim}{mdterm.clean(last_thought).strip() or '(no thinking for the last answer)'}{reset}")
            continue
        if user == "/clear":
            last_thought = ""
            history = [h for h in history if h["role"] == "system"]
            sys.stdout.write("\033[H\033[2J\033[3J")  # home + clear screen + scrollback
            sys.stdout.flush()
            print(f"{dim}(cleared){reset}")
            continue
        if user == "/reset":
            history = [h for h in history if h["role"] == "system"]
            print(f"{dim}(conversation reset){reset}")
            continue
        if user == "/models":
            concrete, roles = _chat_models(base)
            if not concrete and not roles:
                print(f"{dim}(could not reach {base}){reset}")
            else:
                print(f"{dim}models:  {'  '.join(concrete)}{reset}")
                if roles:
                    print(f"{dim}roles:   {'  '.join(roles)}{reset}")
            continue
        if user == "/model" or user.startswith("/model "):
            got = _choose_model(base, model, user[len("/model"):].strip())
            model = got or model
            print(f"{dim}({'model → ' + model if got else 'model: ' + model + ', as it was'}){reset}")
            continue
        if user == "/think" or user.startswith("/think "):
            arg = user[len("/think"):].strip().lower()
            if arg not in ("", "on", "off"):
                print(f"{dim}(usage: /think on|off){reset}")
                continue
            think_on = {"on": True, "off": False, "": not think_on}[arg]
            if think_on:
                print(f"{dim}(deep-think ON — model {model}, reasoning enabled){reset}")
            else:
                print(f"{dim}(deep-think OFF — fast lane: fast_chat, no reasoning){reset}")
            continue
        if user == "/research" or user.startswith("/research "):
            arg = user[len("/research"):].strip().lower()
            if arg not in ("", "on", "heavy", "off"):
                print(f"{dim}(usage: /research [on|heavy|off]){reset}")
                continue
            research = None if arg == "off" or (arg == "" and research) else ("heavy" if arg == "heavy" else "normal")
            said = "OFF" if not research else (f"{research}: plan, look into each angle, check quotes, then write;"
                                                f" up to {'25' if research == 'heavy' else '8'} minutes")
            print(f"{dim}(research {said}){reset}")
            continue
        if user == "/show":
            show_think = not show_think
            print(f"{dim}(reasoning display: {'full text' if show_think else 'compact indicator'}){reset}")
            continue
        if user == "/system" or user.startswith("/system "):
            arg = user[len("/system"):].strip()
            if not arg:
                cur = next((h["content"] for h in history if h["role"] == "system"), None)
                print(f"{dim}system: {cur if cur else '(none)'}{reset}")
            elif arg.lower() == "none":
                history = [h for h in history if h["role"] != "system"]
                own_system = False
                print(f"{dim}(no system prompt){reset}")
            else:
                history = [h for h in history if h["role"] != "system"]
                history.insert(0, {"role": "system", "content": arg})
                own_system = False
                print(f"{dim}(system prompt set){reset}")
            continue
        if user == "/status":
            n_turns = sum(1 for h in history if h["role"] == "user")
            try:
                up = httpx.get(f"{base}/admin/health", timeout=2.0).status_code in (200, 503)
            except httpx.HTTPError:
                up = False
            has_sys = any(h["role"] == "system" for h in history)
            print(f"{dim}model: {model} · deep-think: {'on' if think_on else 'off'} · "
                  f"reasoning: {'full' if show_think else 'compact'}\n"
                  f"gateway: {base} ({'up' if up else 'down'}) · turns: {n_turns} · "
                  f"system: {'set' if has_sys else 'none'}{reset}")
            continue
        if user == "/export" or user.startswith("/export "):
            path = os.path.expanduser(user[len("/export"):].strip() or "hearth-chat.md")
            try:
                body, n = _export_md(history)
                Path(path).write_text(body, encoding="utf-8")
                print(f"{dim}(saved {n} messages → {path}){reset}")
            except OSError as e:
                print(f"{dim}(save failed: {e}){reset}")
            continue
        if user == "/retry":
            # Drop the last assistant reply + re-send the last user message;
            # fall through (no `continue`) so the send block below re-runs it.
            if history and history[-1]["role"] == "assistant":
                history.pop()
            last_user = None
            for i in range(len(history) - 1, -1, -1):
                if history[i]["role"] == "user":
                    last_user = history[i]["content"]
                    history = history[:i]  # removed; the send block re-appends it
                    break
            if last_user is None:
                print(f"{dim}(nothing to retry){reset}")
                continue
            user = last_user
            retry_content = last_user  # (4.19: sent again as it was, its @files and pictures already in it)
        elif mine is not None or (mine := slash.expand(user, _custom())) is not None:  # (4.21)
            user = mine
        elif user.startswith("/"):
            print(f"{dim}(unknown command {user.split()[0]!r} — /help lists them){reset}")
            continue

        if retry_content is not None:
            history.append({"role": "user", "content": retry_content})
            retry_content = None
        else:
            text, at_images, notes = term.expand_at(user, os.getcwd())  # (4.19)
            if notes:
                print(f"{dim}(with {', '.join(notes)}){reset}")
            if shell_notes:
                text = "\n\n".join(shell_notes) + "\n\n" + text
            imgs = chat_images + at_images
            history.append({"role": "user", "content": [{"type": "text", "text": text}] + [
                {"type": "image_url", "image_url": {"url": u}} for u in imgs] if imgs else text})
            shell_notes, chat_images = [], []
        reply = ""
        steps: list[dict] = []  # the engine's searches and fetches this turn, condensed (3.1)
        found: dict[int, dict] = {}  # its numbered sources (3.2)
        checked: dict | None = None  # its quotes, checked against them (3.9)
        asked: dict[str, dict] = {}
        err = None
        answered = False        # have we printed any answer content yet?
        md = mdterm.Stream()    # 4.18: the answer drawn as markdown (as it came, into a pipe)
        thought = ""            # this answer's thinking, for /thinking
        think_start = None      # monotonic clock when the first reasoning token arrived
        think_tokens = 0
        # Deep-think on → the selected model on the default path (Qwen3 reasons
        # by default). Off → the fast lane: fast_chat with thinking disabled. A
        # `think` field tells the gateway to use Ollama's native API, the only
        # surface that can actually suppress a reasoning model's thinking.
        if think_on:  # deep-think: a question asked of it gets the most thought
            req = {"model": model, "messages": history, "stream": True, "think": "high", "stream_options": {"include_usage": True}}
        else:
            req = {"model": "fast_chat", "messages": history, "stream": True, "think": False, "stream_options": {"include_usage": True}}
        req["web_search"] = cfg.search.chat  # the engine adds its web tools only when asked
        if research:  # (3.10) the web, always, for research
            req.update({"research": "heavy" if research == "heavy" else True, "web_search": True,
                        "model": model, "think": "low"})
        if own_system and history and history[0].get("role") == "system":
            bound = cfg.roles.get(req["model"])
            history[0] = {"role": "system", "content": prompts.default_system(
                catalog.is_uncensored(bound.model if bound else req["model"]))}
        spin = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"
        # Instant feedback: in deep-think mode the model usually reasons for a
        # beat before the first token, so seed the spinner now instead of
        # leaving a frozen prompt. (--show-thinking prints the reasoning itself;
        # the fast lane has no thinking to announce.)
        if think_on and not show_think:
            think_start = time.monotonic()
            sys.stdout.write(f"\r{dim}💭 thinking {spin[0]} 0 tok · 0s{reset}\033[K")
            sys.stdout.flush()
        chat_stats.begin()
        try:
            with term.esc_stops(), httpx.stream(  # (4.19: Esc stops it, as Ctrl-C does)
                "POST", f"{base}/v1/chat/completions",
                json=req, headers=tokens.own_header(),
                timeout=None,
            ) as r:
                if r.status_code != 200:
                    print(f"\n{dim}[error {r.status_code}] {r.read().decode()[:300]}{reset}",
                          file=sys.stderr)
                    history.pop()
                    continue
                for line in r.iter_lines():
                    if not line or not line.startswith("data: "):
                        continue
                    payload = line[6:]
                    if payload.strip() == "[DONE]":
                        break
                    try:
                        obj = json.loads(payload)
                    except ValueError:
                        continue
                    # The gateway streams backend failures as an error frame
                    # over an already-200 response — surface it, don't swallow.
                    if obj.get("error"):
                        e = obj["error"]
                        err = e.get("message", str(e)) if isinstance(e, dict) else str(e)
                        break
                    if isinstance(obj.get("hearth_citations"), dict) or isinstance(obj.get("hearth_research"), dict):
                        checked = obj.get("hearth_citations") or checked  # its quotes, checked (3.9)
                        if isinstance(obj.get("hearth_research"), dict):  # (3.10)
                            ri = obj["hearth_research"]
                            print(f"\n{dim}(research: {ri.get('looked_into')} of {ri.get('sub_questions')} angles, "
                                  f"{ri.get('seconds')}s; {ri.get('dropped_findings')} finding(s) dropped){reset}",
                                  end="")
                        continue
                    # `choices` can be an empty list on the final/usage chunk —
                    # guard against IndexError (the [{}] default only applies
                    # when the key is absent, not when the list is empty).
                    if isinstance(obj.get("usage"), dict):  # (4.20: /stats)
                        chat_stats.usage(obj["usage"])
                    choices = obj.get("choices") or []
                    if not choices:
                        continue
                    delta = choices[0].get("delta", {})
                    ht = delta.get("hearth_tool")
                    if isinstance(ht, dict) and ht.get("phase") == "call":
                        chat_stats.tool_calls += 1
                    if isinstance(ht, dict) and ht.get("name"):
                        if ht.get("phase") == "call":
                            asked[str(ht.get("id"))] = ht.get("arguments") or {}
                        if ht.get("phase") == "result":
                            for src in ht.get("sources") or []:
                                if isinstance(src, dict) and isinstance(src.get("n"), int):
                                    found.setdefault(src["n"], src)
                        if ht.get("phase") == "result" and len(steps) < toolloop.STEPS_MAX:
                            got = ht.get("condensed") or ht.get("content") or ""
                            steps.append({"name": ht["name"], "args": asked.get(str(ht.get("id")), {}),
                                          "result": got if ht.get("ok", True) else f"(failed) {got}"})
                    content = delta.get("content") or ""
                    # Reasoning models (Qwen3, …) stream their chain of thought
                    # in a separate `reasoning` field with empty `content` — if
                    # we only watched `content`, the REPL would look frozen for
                    # the whole (often long) thinking phase. Surface it: a live
                    # in-place indicator by default, the full text with --show-thinking.
                    reasoning = delta.get("reasoning") or delta.get("reasoning_content") or ""
                    if reasoning and not answered:
                        if not delta.get("hearth_tool"):
                            thought += reasoning
                        if think_start is None:
                            think_start = time.monotonic()
                            if show_think:
                                sys.stdout.write(f"{dim}💭 thinking…\n")
                        if show_think:
                            sys.stdout.write(mdterm.clean(reasoning))
                            sys.stdout.flush()
                        elif delta.get("hearth_tool"):
                            # A search step, not a token: name it rather than
                            # counting it, as these are the long silent stretches.
                            sys.stdout.write(f"\r{dim}{mdterm.clean(reasoning).strip()}{reset}\033[K")
                            sys.stdout.flush()
                        else:
                            think_tokens += 1
                            el = time.monotonic() - think_start
                            spinner = spin[think_tokens % len(spin)]
                            sys.stdout.write(
                                f"\r{dim}💭 thinking {spinner} {think_tokens} tok · {el:.0f}s{reset}\033[K")
                            sys.stdout.flush()
                    if content:
                        if not answered:
                            # Close the thinking indicator before the answer:
                            # full reasoning gets a blank line; the compact
                            # one-liner is wiped (\r + clear-to-end-of-line).
                            if think_start is not None:
                                sys.stdout.write(f"{reset}\n\n" if show_think else "\r\033[K")
                            sys.stdout.write(f"{bold}hearth>{reset}" + ("\n" if md.styled else " "))
                            answered = True
                            thought_s = time.monotonic() - think_start if think_start is not None else 0.0
                        md.feed(content)
                        reply += content
        except (httpx.HTTPError, KeyboardInterrupt) as e:
            chat_stats.end()
            if answered:  # (4.18) what came, shown, not lost with the line it was on
                md.end()
            last_thought = thought
            print(f"\n{dim}[interrupted: {e}]{reset}", file=sys.stderr)
            history.pop()
            continue
        # Finalize a thinking indicator that was never replaced by an answer
        # (empty reply, mid-stream error frame, or [DONE] with no content):
        # terminate the answer line if we printed one, else wipe the compact
        # one-liner / close the dim --show-thinking block so it neither lingers
        # nor bleeds colour into the next prompt.
        if answered:
            md.end()
            if not md.styled:
                print()
            if thought.strip() and not show_think and think_start is not None:
                print(f"{dim}  (thought for {thought_s:.0f}s · /thinking to read it){reset}")
            cited = sorted({int(n) for n in re.findall(r"\[(\d+)\]", reply)} & set(found))
            for n in cited:  # what the answer cites, where it can be read (from the web: no control characters)
                title, url = (re.sub(r"[\x00-\x1f\x7f-\x9f]", "", str(found[n].get(k) or "")) for k in ("title", "url"))
                print(f"{dim}  [{n}] {title} — {url}{reset}")
            for u in (checked or {}).get("unverified") or []:
                q = re.sub(r"[\x00-\x1f\x7f-\x9f]", "", str(u.get("quote") or ""))[:100]
                print(f"  ⚠ not found in [{']['.join(str(n) for n in u.get('cited') or [])}]: “{q}”")
        elif think_start is not None:
            sys.stdout.write(f"{reset}\n" if show_think else "\r\033[K")
            sys.stdout.flush()
        last_thought = thought
        chat_stats.end()
        if err:
            print(f"{dim}[engine error: {err}]{reset}", file=sys.stderr)
            history.pop()  # drop the user turn that failed
        elif reply:
            from .webtools import fence
            n = len(history)
            if steps:  # what it found stays, so a later question can use the same sources (3.1)
                calls = [{"id": f"h{n}-{i}", "type": "function",
                          "function": {"name": s["name"], "arguments": json.dumps(s["args"])}}
                         for i, s in enumerate(steps)]
                history.append({"role": "assistant", "content": None, "tool_calls": calls})
                history += [{"role": "tool", "tool_call_id": c["id"], "name": s["name"],
                             "content": fence(s["result"], f"{s['name']} {s['args'].get('url') or s['args'].get('query') or ''}".strip())}
                            for c, s in zip(calls, steps)]
            history.append({"role": "assistant", "content": reply})
        else:
            history.pop()  # no content — don't pollute history with an empty turn
    return 0


# ---- control the background gateway service (systemd --user) -------------
#
# These subcommands drive a systemd --user unit that runs `hearth start`.
# Installing the unit is intentionally NOT exposed here: the desktop app
# (`hearth client install` → an icon that runs `hearth client open`) starts the gateway on
# demand, and `hearth start` / `hearth stop` cover manual control. So `service`
# operates on a unit that already exists (start/stop/restart/status/logs/autostart).

_UNIT_NAME = "hearth.service"


def _unit_path() -> Path:
    base = os.environ.get("XDG_CONFIG_HOME") or str(Path.home() / ".config")
    return Path(base) / "systemd" / "user" / _UNIT_NAME


def _sc_env() -> dict:
    # systemctl --user needs the user bus; supply XDG_RUNTIME_DIR if a
    # non-login shell didn't set it.
    env = dict(os.environ)
    env.setdefault("XDG_RUNTIME_DIR", f"/run/user/{os.getuid()}")
    return env


def _systemctl(*sc_args: str) -> int:
    sc = shutil.which("systemctl")
    if not sc:
        print("systemctl not found — there is no systemd user session here",
              file=sys.stderr)
        return 127
    return subprocess.run([sc, "--user", *sc_args], env=_sc_env()).returncode


def _service_autostart(on: bool, boot: bool) -> int:
    from . import install, service

    if not on:
        service.disable()
        print("hearth no longer starts at login")
    elif _unit_path().exists() and service.foreign():
        if service.systemctl("enable", _UNIT_NAME) != 0:  # the person's own unit: theirs to write, ours to enable
            return 1
        print("hearth starts at login")
    else:
        program = install.root() / "bin" / install.exe("hearthw" if sys.platform == "win32" else "hearth")
        if not install.managed() or not program.exists():
            print("only an installed hearth can be started at login (or a hearth.service of your own)", file=sys.stderr)
            return 1
        try:
            service.enable(str(program))
        except (service.Foreign, OSError) as e:
            print(e, file=sys.stderr)
            return 1
        print("hearth starts at login")
    lg = shutil.which("loginctl")
    if lg and (boot or not on):  # 'off' fully reverses 'on --boot'
        user = os.environ.get("USER") or str(os.getuid())
        subprocess.run([lg, "enable-linger" if on else "disable-linger", user], check=False)
    return 0


def _at_login() -> str:
    from . import service

    if _unit_path().exists() and service.foreign():
        return "started, by a unit of your own" if service.systemctl("is-enabled", "--quiet", _UNIT_NAME) == 0 else "not started"
    return "started" if service.enabled() else "not started"


def cmd_autostart(args: argparse.Namespace) -> int:
    if args.state is None:
        print(f"at login: {_at_login()}")
        return 0
    return _service_autostart(args.state == "on", args.boot)


def cmd_restart(args: argparse.Namespace) -> int:
    if _has_service() and _unit_runs():
        if (rc := _systemctl("stop", _UNIT_NAME)) != 0:
            return rc
        return cmd_start(build_parser().parse_args(["start"]))
    pid, _ = _engine_pid()  # answering or not
    if pid is None:
        if _gateway_identity(cfgmod.load()) is not None:
            print("a hearth answers, and its process was not found (another user's?): it was not restarted", file=sys.stderr)
            return 1
        return cmd_start(build_parser().parse_args(["start"]))
    start = _started_as(pid)
    if start is None:  # what could not be started again is not stopped
        print("it was started with options of its own (hearth serve …): end that, and run it again", file=sys.stderr)
        return 2
    return cmd_stop(args) or cmd_start(start)


def _started_as(pid: int) -> argparse.Namespace | None:
    """`hearth start` as this one was started; None if that can't be done again."""
    argv = procs.argv(pid)
    how = argv[argv.index("serve") + 1:] if "serve" in argv else []
    try:
        with contextlib.redirect_stderr(io.StringIO()):
            served = build_parser().parse_args(["serve", *how])
            start = build_parser().parse_args(["start", *how])
    except SystemExit:
        served = start = None
    host = cfgmod.load().bind_host
    if served is not None and served.bind:
        host = served.bind.rpartition(":")[0] or host
    return start if host in _LOOPBACK else None


def cmd_logs(args: argparse.Namespace) -> int:
    """The service's journal, where that is what runs it; else the log file."""
    from . import background

    jc = shutil.which("journalctl")
    if jc and _has_service() and (_unit_runs() or _engine_pid()[0] is None):  # also when it failed: it is where it says why
        tail = ["-n", str(args.lines), *(["-f"] if args.follow else ["--no-pager"])]
        return subprocess.run([jc, "--user", "-u", _UNIT_NAME, *tail], env=_sc_env()).returncode
    p = background.log_path()
    if not p.exists():
        print(f"no log yet ({p})")
        return 0
    with open(p, encoding="utf-8", errors="replace") as f:
        sys.stdout.writelines(deque(f, maxlen=args.lines))
        try:
            while args.follow:
                sys.stdout.write(f.read())
                sys.stdout.flush()
                time.sleep(0.5)
        except KeyboardInterrupt:
            pass
    return 0


# ---- the chat window: hearth-client -------------------------------------


def cmd_client(args: argparse.Namespace) -> int:
    """hearth's chat window, a program of its own (client.py). What is not about
    having it is its own command, and passed on."""
    from . import client, install
    from .provision import Problem

    rest = list(getattr(args, "rest", []))
    if rest[:1] not in (["install"], ["uninstall"]):
        # A chat window without an engine is of no use; the other commands do not need one.
        start = build_parser().parse_args(["start"])
        def engine() -> str | None:  # None once it is up, else why not
            return None if cmd_start(start) == 0 else (getattr(start, "why", "") or "it did not start")
        return client.open_window(engine if rest in ([], ["open"]) else None, rest)
    p = argparse.ArgumentParser(prog=f"hearth client {rest[0]}")
    if rest[0] == "install":
        p.description = "Build the chat window, if it is not as it should be, and add it to the app menu."
        p.add_argument("--build", action="store_true", help="build it again")
    a = p.parse_args(rest[1:])
    try:
        if rest[0] == "install":
            install.ended_in_order()
            client.add(a.build, install.say)
        else:
            client.remove(install.say)
        return 0
    except (Problem, *install.ERRORS, httpx.HTTPError) as e:
        print(str(e) or type(e).__name__, file=sys.stderr)
        return 1


def cmd_update(args: argparse.Namespace) -> int:
    from . import install
    from .provision import Problem

    install.ended_in_order()
    try:
        return (_update_ollama if args.what == "ollama" else _update_hearth)(args)
    except Problem as e:
        print(e, file=sys.stderr)
        return 1
    except httpx.HTTPError as e:
        print(f"The connection failed ({e or type(e).__name__}).", file=sys.stderr)
        return 1
    except install.ERRORS as e:
        print(f"{type(e).__name__}: {e}", file=sys.stderr)
        return 1


def _update_hearth(args: argparse.Namespace) -> int:
    from . import install

    if args.rollback:
        prev = install.rollback_to()
        print(f"This goes back to hearth {prev['version']}, with the settings and chats from before the update. "
              "Those of now are kept in a folder.")
        if not args.yes and not (yes := _yes("Go back?", default=False)):
            return 1 if yes is None else 0
        install.rollback(install.say)
        return 0
    have, rel = install.current().get("version") or __version__, install.available()
    print(f"hearth {rel.version} is available (you have {have})." if rel else f"hearth {have} is the latest.")
    if rel is None or args.check:
        return 0
    if not install.managed():
        print("This is a source checkout: update it with git.")
        return 1
    if not args.yes and not (yes := _yes("Update now?")):
        return 1 if yes is None else 0
    install.update(rel, install.say)
    return 0


def _restarter(cfg: cfgmod.Config, args: argparse.Namespace):
    """How the hearth that runs is started again; None if none runs. Raises Problem, before
    anything is downloaded, if it can't be."""
    from .provision import Problem

    if not (_has_service() and _unit_runs()):
        pid, _ = _engine_pid()
        answers = _gateway_identity(cfg) is not None
        if pid is None and not answers:
            return None
        if pid is None or not answers or _started_as(pid) is None:
            raise Problem("The hearth that runs can't be started again from here (it is busy, or was started with options of "
                          "its own). End it, and run this again.")
    return lambda: cmd_restart(args)


def _update_ollama(args: argparse.Namespace) -> int:
    from . import install, ollama_update

    cfg = cfgmod.load()
    restart = None if args.check else _restarter(cfg, args)
    if args.rollback:
        ollama_update.rollback(cfg, restart, install.say)
        return 0
    rel = ollama_update.latest()
    new, archives = rel.ollama(hardware.probe())
    have = ollama_update.installed(cfg)
    if have and paths.version_tuple(have) >= paths.version_tuple(new):
        print(f"Ollama {have} is the latest.")
        return 0
    print(f"Ollama {new} is available (you have {have or 'none'}), {sum(a['size'] for a in archives) / 1e9:.1f} GB.")
    if args.check:
        return 0
    if restart:
        print("hearth restarts with it, and goes back to the one it has if your chat model does not answer.")
    if not args.yes and not (yes := _yes("Update now?")):
        return 1 if yes is None else 0
    ollama_update.update(cfg, rel, restart, install.say)
    return 0


def cmd_uninstall(args: argparse.Namespace) -> int:
    from . import install
    from .provision import Problem

    keep = args.keep_models
    if not args.yes:
        if not (yes := _yes("Remove hearth from this computer?", default=False)):
            return 1 if yes is None else 0
        if not keep and (keep := _yes("Keep the downloaded models and voices?", default=False)) is None:
            return 1
    try:
        install.uninstall(keep, args.keep_settings, lambda t: print(t, flush=True))
        return 0
    except (Problem, *install.ERRORS) as e:
        print(e, file=sys.stderr)
        return 1


_HELP = """\
AI on your own computer.

Use it
  hearth                      a coding agent in this folder; it asks before it changes anything
  hearth -p "…"               one task for it, and the answer (for scripts)
  hearth code FOLDER          the same in another folder
  hearth chat                 chat in the terminal
  hearth client               the chat window (`client install` adds it to the app menu)
  hearth search "…"           search the web, without a model

Set it up
  hearth setup                install the model that suits this computer, and natural voices
  hearth model …              list · suggest · install · use · update · remove · rollback
  hearth voice …              list · install · remove
  hearth provider …           list · add · remove (model servers on your network)
  hearth schedule …           list · add · remove · run · log · on · off (tasks at set times)
  hearth token …              list · add · remove · require (keys for programs that use the API)

Run it
  hearth status               what runs, and which model does what
  hearth start · stop · restart · logs
  hearth autostart on|off     start at login
  hearth serve                run in the foreground (for a service)

Keep it up to date
  hearth update               hearth itself
  hearth update ollama        the Ollama that runs the models
  hearth model update         the models
  hearth uninstall            remove hearth

`hearth help COMMAND` says more. `hearth --version` prints the version."""


class _Layout(argparse.HelpFormatter):
    def _format_action(self, action):  # the commands without a line of their own that says "command"
        text = super()._format_action(action)
        return text.split("\n", 1)[1] if isinstance(action, argparse._SubParsersAction) and "\n" in text else text


class _Parser(argparse.ArgumentParser):
    """What was mistyped is said in a line, with what may have been meant."""

    def __init__(self, **kw):
        super().__init__(**{"formatter_class": _Layout, **kw})

    def error(self, message: str):
        import difflib

        if m := re.match(r"argument command: invalid choice: '(.*?)' \(choose from (.*)\)$", message, re.S):
            said, choices = m[1], re.findall(r"[\w-]+", m[2])
            near = difflib.get_close_matches(said, choices, 1)
            message = f"there is no command {said!r}." + (
                f' For a task: {self.prog} -p "{said}"' if " " in said else f" Did you mean `{self.prog} {near[0]}`?" if near else "")
        elif message.startswith("the following arguments are required: "):
            message = f"missing: {message.split(': ', 1)[1]}"
        self.exit(2, f"{self.prog}: {message}\n`{self.prog} --help` says how it is used.\n")


def build_parser() -> argparse.ArgumentParser:
    p = _Parser(prog="hearth", usage="hearth [COMMAND] …", description=_HELP,
                formatter_class=argparse.RawDescriptionHelpFormatter, add_help=False, allow_abbrev=False)
    p.add_argument("-h", "--help", action="help", help=argparse.SUPPRESS)
    p.add_argument("-V", "--version", action="version", version=f"hearth {__version__}", help=argparse.SUPPRESS)
    sub = p.add_subparsers(dest="cmd", prog="hearth", metavar="command", help=argparse.SUPPRESS, required=False)

    def command(where, name: str, func, what: str, more: str = "", **kw) -> argparse.ArgumentParser:
        s = where.add_parser(name, help=what[0].lower() + what[1:], description=f"{what}. {more}".strip(), allow_abbrev=False, **kw)
        s.set_defaults(func=func)
        return s

    def group(name: str, func, what: str, more: str = ""):
        """Without a command of its own, it lists."""
        g = command(sub, name, func, what, more)
        g.set_defaults(action="list")
        return g, g.add_subparsers(dest="action", metavar="command", title="commands")

    def yes(s) -> None:
        s.add_argument("-y", "--yes", action="store_true", help="don't ask")

    def check(s) -> None:
        s.add_argument("--check", action="store_true", help="only say whether there is anything newer")

    # ── use it. Bare `hearth` is `hearth code` in this folder, like bare `claude`.
    def agent(s, shown: bool) -> None:
        def add(*names, help: str, **kw) -> None:
            s.add_argument(*names, help=help if shown else argparse.SUPPRESS, **kw)

        add("-p", "--prompt", metavar="TASK",
            help="do one task without asking, and print the answer. It edits files in a trusted folder, and runs no "
                 "commands and uses no web unless --yolo. What is piped in goes with it (git diff | hearth -p review); "
                 "-p - reads the task from the pipe. Exit: 0 done, 1 no answer, 2 wrong use, 130 stopped")
        add("-q", "--quiet", action="store_true", help="with -p: only the answer")
        add("--output-format", choices=("text", "json", "stream-json"),
            help="with -p: text (default), one JSON result, or each event as a line of JSON")
        add("--image", action="append", metavar="FILE", help="with -p: a picture to go with the task")
        add("--resume", nargs="?", const="last", metavar="SESSION", help="go on with the last session in this folder, or this one")
        add("--model", help="the model, or a role (default: coding)")
        add("--effort", choices=("low", "high", "deep"),
            help="how much it thinks: low (default), high, or deep (several tries; the project's tests choose)")
        add("--mode", choices=MODES, help="default (asks), accept_edits, plan (changes nothing) or bypass (the same as --yolo)")
        add("--yolo", action="store_true", help="never ask: changes, commands and the web")
        add("--max-rounds", type=int, default=60, metavar="N", help="steps before it stops and asks (default: 60)")

    agent(p, shown=False)
    p.set_defaults(func=cmd_code, path=".")
    s = command(sub, "code", cmd_code, "The coding agent, in a folder",
                "It reads, and asks before it changes a file, runs a command or uses the web.")
    s.add_argument("path", nargs="?", default=".", metavar="FOLDER", help="default: this one")
    agent(s, shown=True)
    s = command(sub, "chat", cmd_chat, "Chat in the terminal")
    s.add_argument("--model", help="the model, or a role (default: primary_chat)")
    s.add_argument("--system", metavar="TEXT", help='instructions for it, in place of hearth\'s own ("none" for none)')
    s.add_argument("--no-think", action="store_true", help="answer at once (/think on changes it)")
    s.add_argument("--show-thinking", action="store_true", help="show what it thinks, in full")
    # (The window's arguments are its own: main() passes them on unread.)
    sub.add_parser("client", add_help=False).set_defaults(func=cmd_client, rest=[])
    s = command(sub, "search", cmd_search, "Search the web, without a model", "It shows which search service answered.")
    s.add_argument("query", help="what to look for; with --fetch, a page's address")
    s.add_argument("-n", "--count", type=int, default=0, metavar="N", help="how many results")
    s.add_argument("--provider", choices=["auto", "brave", "searxng", "brave_html", "wikipedia"], help="use only this one")
    s.add_argument("--fetch", action="store_true", help="print the text of the page")

    # ── set it up
    s = command(sub, "setup", cmd_setup, "Install the model that suits this computer, and natural voices")
    yes(s)
    s.add_argument("--no-voice", action="store_true", help="without the voices")
    s.add_argument("--standard", action="store_true",
                   help="a standard model, which declines some requests, rather than hearth's uncensored pick")

    def listing(s) -> None:
        s.add_argument("--all", action="store_true", help="also what the providers have")
        s.add_argument("--json", action="store_true", help="for scripts")

    g, m = group("model", cmd_model_list, "Models: what is here, what suits this computer, what is used")
    listing(g)
    listing(command(m, "list", cmd_model_list, "What is on this computer, and what it is used for"))
    s = command(m, "suggest", cmd_model_suggest, "What suits this computer, best first")
    s.add_argument("--json", action="store_true", help="for scripts; with what was found out about the computer")
    s = command(m, "install", cmd_model_install, "Download a model, check it, and use it",
                "It is used for the chat and the agent if it passes; otherwise what was in use stays.")
    s.add_argument("model", metavar="MODEL|URL",
                   help="a name from `hearth model suggest` or ollama.com, or the address of a repository with GGUF "
                        "files, such as https://huggingface.co/OWNER/MODEL. The largest file that suits this computer "
                        "is taken; for another, URL:Q5_K_M")
    s.add_argument("--vision", action="store_true", help="from a URL: with its image reader, even if that leaves less room")
    s.add_argument("--download-only", action="store_true", help="neither check it nor use it")
    s.add_argument("--force", action="store_true", help="use it even if it fails a check, or is not the tested build (not one whose template is refused)")
    s = command(m, "use", cmd_model_use, "Use a model that is here", "It is checked first; `install` gets one that is not here.")
    s.add_argument("model", metavar="MODEL", help="its name, as `hearth model list` shows it")
    s.add_argument("--for", dest="roles", action="append", choices=cfgmod.ROLE_NAMES, metavar="ROLE",
                   help=f"only for this (may be repeated): {', '.join(cfgmod.ROLE_NAMES)}. Default: the chat and the agent")
    s.add_argument("--provider", metavar="NAME", help="it is on this provider, not on this computer")
    s.add_argument("--context", type=int, default=None, metavar="TOKENS", help="how much it reads at once (default: measured)")
    s.add_argument("--force", action="store_true", help="even if it fails a check, is not the tested build, or you were told that its template is refused")
    s = command(m, "update", cmd_model_update, "Get the newer build of a model",
                "It is checked, and the one that was here comes back if it fails. Without a name: all that are here.")
    s.add_argument("model", nargs="?", metavar="MODEL")
    check(s)
    yes(s)
    s = command(m, "remove", cmd_model_remove, "Delete a model and all that belongs to it",
                "Its files, what is left of a stopped download, and what was measured. Not while it is used.")
    s.add_argument("model", metavar="MODEL", help="its name, or the address it was installed from")
    command(m, "rollback", cmd_model_rollback, "Use the models that were used before the last change", "Again to undo it.")

    _, v = group("voice", cmd_voice_list, "Voices for reading aloud")
    command(v, "list", cmd_voice_list, "What is here")
    s = command(v, "install", cmd_voice_install, "Get a voice")
    s.add_argument("name", metavar="NAME", help=f"{_KOKORO} (the natural voices), or a Piper voice such as {_DEFAULT_VOICE}")
    s = command(v, "remove", cmd_voice_remove, "Delete a voice")
    s.add_argument("name", metavar="NAME")

    _, b = group("provider", cmd_provider, "Other places models are: a server on your network that speaks OpenAI's API")
    command(b, "list", cmd_provider, "Which there are")
    s = command(b, "add", cmd_provider, "Add one", "`hearth restart` makes the engine use it.")
    s.add_argument("name", metavar="NAME")
    s.add_argument("url", metavar="URL", help="such as http://192.168.1.20:8000/v1")
    s.add_argument("--type", default="openai", choices=["ollama", "openai", "llamacpp"], help="default: openai")
    s.add_argument("--api-key-env", metavar="VARIABLE", help="the environment variable that holds its key")
    s.add_argument("--off-machine", action="store_true",
                   help="allow one outside your network: what is sent to it leaves this computer")
    s = command(b, "remove", cmd_provider, "Take one out")
    s.add_argument("name", metavar="NAME")

    _, b = group("schedule", cmd_schedule, "Tasks for the agent at set times",
                 "Nobody is there to ask, so what would be asked about is refused. The answers are kept in ~/.hearth/schedules.")
    command(b, "list", cmd_schedule, "Which there are, and when they run next")
    s = command(b, "add", cmd_schedule, "Add a task",
                "Such as: hearth schedule add news --at 08:30 --days mon-fri -- \"What changed in this project?\"")
    s.add_argument("name", metavar="NAME")
    s.add_argument("--at", metavar="TIME", help="a time of day: 08:30")
    s.add_argument("--days", help="with --at: mon-fri, or sat,sun (default: daily)")
    s.add_argument("--every", metavar="TIME", help="30m, 6h or 1d; at least 15m")
    s.add_argument("--dir", metavar="FOLDER", help="where it works (default: this folder)")
    s.add_argument("--mode", choices=["plan", "edits"], default="plan",
                   help="plan changes nothing (default); edits may change files, in a folder you trust")
    s.add_argument("prompt", nargs="+", metavar="TASK", help="what to do, after --")
    for name, what in (("remove", "Take one out"), ("run", "Run one now"), ("log", "Show its last answer"),
                       ("on", "Turn one back on"), ("off", "Keep one, but don't run it")):
        command(b, name, cmd_schedule, what).add_argument("name", metavar="NAME")

    _, b = group("token", cmd_token, "Keys for the programs that use hearth's API, one each",
                 "Not asked for until `hearth token require on`. hearth's own terminal and window have theirs.")
    command(b, "list", cmd_token, "Which there are")
    command(b, "add", cmd_token, "Make one for a program", "It is printed once, and kept in ~/.hearth/tokens/NAME."
            ).add_argument("name", metavar="NAME")
    command(b, "remove", cmd_token, "Take one back").add_argument("name", metavar="NAME")
    command(b, "require", cmd_token, "Whether every request needs one").add_argument("state", choices=["on", "off"])

    # ── run it
    command(sub, "status", cmd_status, "What runs, and which model does what").add_argument(
        "--json", action="store_true", help="for scripts")
    for name, func, what in (("start", cmd_start, "Start hearth; it keeps running"),
                             ("serve", cmd_serve, "Run hearth in the foreground (for a service)")):
        s = command(sub, name, func, what)
        s.add_argument("--bind", metavar="HOST:PORT", help="where it listens (default: from the settings)")
        s.add_argument("--no-manage", action="store_true", help="leave Ollama alone: neither start nor stop it")
        s.add_argument("--log-level", default="info", metavar="LEVEL", help="debug, info (default), warning or error")
        if name == "serve":
            s.add_argument("--unsafe-bind", action="store_true",
                           help="let other computers in; the key they need is in HEARTH_API_KEY")
        else:
            s.add_argument("--background", action="store_true", help=argparse.SUPPRESS)  # how apps say it
    command(sub, "stop", cmd_stop, "Stop hearth, and its Ollama")
    command(sub, "restart", cmd_restart, "Stop hearth, and start it again")
    s = command(sub, "logs", cmd_logs, "What hearth has logged")
    s.add_argument("-f", "--follow", action="store_true", help="go on printing what is added")
    s.add_argument("-n", "--lines", type=int, default=200, metavar="N", help="how many lines (default: 200)")
    s = command(sub, "autostart", cmd_autostart, "Start hearth at login", "Without on or off: says whether it does.")
    s.add_argument("state", nargs="?", choices=["on", "off"])
    s.add_argument("--boot", action="store_true", help="with on: when the computer starts, before login (Linux)")
    command(sub, "comfyui-guard", cmd_comfyui_guard, "Print the option that guards a ComfyUI of your own against web pages")

    # ── keep it up to date
    s = command(sub, "update", cmd_update, "Update hearth, or the Ollama it runs models with",
                "What does not work is taken back by itself. For models: hearth model update.")
    s.add_argument("what", nargs="?", choices=["hearth", "ollama"], default="hearth", help="default: hearth")
    check(s)
    s.add_argument("--rollback", action="store_true", help="go back: hearth to the version before, Ollama to the one hearth came with")
    yes(s)
    s = command(sub, "uninstall", cmd_uninstall, "Remove hearth from this computer")
    s.add_argument("--keep-models", action="store_true", help="keep the models and voices")
    s.add_argument("--keep-settings", action="store_true", help="keep ~/.hearth")
    yes(s)
    return p


# Other words for the same, which people type.
_WORDS = {("version",): ["--version"], ("upgrade",): ["update"], ("model", "purge"): ["model", "remove"],
          ("models",): ["model"]}


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["help"]:
        argv = [*argv[1:], "--help"]
    for said, meant in _WORDS.items():
        if tuple(argv[:len(said)]) == said:
            argv[:len(said)] = meant
    if argv[:1] == ["client"]:
        return cmd_client(argparse.Namespace(rest=argv[1:]))
    args = build_parser().parse_args(argv)
    try:
        code = args.func(args)
        if sys.stdout is not None:  # (hearthw has none)
            sys.stdout.flush()
        return code
    except KeyboardInterrupt:
        print(file=sys.stderr)
        return 130
    except BrokenPipeError:  # `hearth model list | head`: who read has gone
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        return 0


if __name__ == "__main__":
    raise SystemExit(main())

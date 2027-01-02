"""hearth's chat window, from the command line. People run it as `hearth client …`;
`hearth-client …` is the program behind that.

  hearth client            open the window (starts the window's local server)
  hearth client serve      run the local server in the foreground (headless / dev)
  hearth client stop       stop the local server (the engine goes on)
  hearth client restart    restart the local server
  hearth client logs [-f]  show (or follow) the local server log
  hearth client install    build it, and add it to the app menu / Start menu
  hearth client uninstall  take it out of the menu

It is a *client*: the window shows its own loopback server, which serves the UI
and proxies to the configured backend (default: the hearth engine on :11435).
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

import httpx
import psutil

from . import __version__
from . import config as cfgmod
from . import devices


def _server_url(cfg: cfgmod.Config) -> str:
    return f"http://{cfg.host}:{cfg.port}/"


def _server_version(cfg: cfgmod.Config, timeout: float = 0.5) -> str | None:
    """The version of the hearth client serving on the port ("" if it doesn't
    say), or None if none is — not some other app that happens to answer
    /api/health (so we never reuse a foreign server)."""
    try:
        r = httpx.get(f"http://{cfg.host}:{cfg.port}/api/health", timeout=timeout)
        data = r.json()
        if r.status_code == 200 and isinstance(data, dict) and data.get("app") == "hearth-client":
            return str(data.get("version") or "")
    except (httpx.HTTPError, ValueError):
        pass
    return None


def _server_up(cfg: cfgmod.Config, timeout: float = 0.5) -> bool:
    """True only if *this client* (any version) is serving on the port."""
    return _server_version(cfg, timeout) is not None


def _read_pid() -> int | None:
    """The PID of a live client server from the pidfile, or None if the file is
    absent/garbage, the process is gone, or it is another program's by now."""
    try:
        pid = int(cfgmod.pid_path().read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return None
    # (Not os.kill(pid, 0): on Windows that ends the process.)
    try:
        p = psutil.Process(pid)
        return pid if p.status() != psutil.STATUS_ZOMBIE and _is_server(p.cmdline()) else None
    except psutil.NoSuchProcess:
        return None
    except psutil.Error:
        return pid  # there, and not ours to look at


def _is_server(args: list[str]) -> bool:
    """Is this command line `hearth client serve`, by its name or as `python -m hearth_client`?
    Not merely one that mentions it: a Python in a folder of that name does."""
    for i, a in enumerate(args):
        name = a.replace("\\", "/").rsplit("/", 1)[-1].lower().removesuffix(".exe").removesuffix("-script.py")
        if name in ("hearth-client", "hearth_client") and (i == 0 or args[i - 1] == "-m" or "/" in a or "\\" in a):
            return args[i + 1:i + 2] == ["serve"]
    return False


def _open_server_log():
    """Open the server log for append, rotating once when it grows past ~2 MB so a
    long-lived daemon can't fill the disk. Returns a file object (or None on error,
    in which case the caller should fall back to DEVNULL)."""
    lp = cfgmod.log_path()
    try:
        lp.parent.mkdir(parents=True, exist_ok=True)
        if lp.exists() and lp.stat().st_size > 2_000_000:
            lp.replace(lp.with_name(lp.name + ".1"))
        return open(lp, "a", buffering=1, encoding="utf-8")
    except OSError:
        return None


def cmd_remote(args: argparse.Namespace) -> int:
    cfg = cfgmod.load()
    addrs = devices.overlay_addresses()
    if args.action in ("on", "off"):
        cfg.remote = args.action == "on"
        cfgmod.save(cfg)
        print(f"remote access {args.action} (restart the window: hearth client restart)")
    print(f"remote access: {'on' if cfg.remote else 'off'}")
    print("overlay network: " + (", ".join(addrs) if addrs else "none up (install Tailscale, ZeroTier or WireGuard)"))
    if cfg.remote and addrs:
        print(f"open http://{addrs[0]}:{cfg.port} on a device, then pair it: hearth client device add <name>")
    return 0


def cmd_device(args: argparse.Namespace) -> int:
    if args.action == "list":
        rows = devices.listing()
        for d in rows:
            print(f"{d['name']:<20} {'paired' if d['paired'] else 'waiting for its code' if d['waiting'] else '-'}")
        if not rows:
            print("no devices")
        return 0
    if args.action == "remove":
        try:
            ok = devices.remove(args.name)
        except devices.Damaged as e:
            print(f"error: {e}", file=sys.stderr)
            return 1
        print("removed" if ok else "no device of that name")
        return 0 if ok else 1
    try:
        code = devices.add(args.name)
    except (ValueError, devices.Damaged) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    print(f"on the device, open the window's address and type this code (good for 15 minutes, once):\n\n    {code}\n")
    if not cfgmod.load().remote:
        print("(remote access is off: hearth client remote on)")
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    from .app import create_app

    cfg = cfgmod.load()
    # Take the port FIRST, before the slow app start-up: a port another program
    # holds is then reported in a moment, by name, not after the MCP servers load.
    addrs, nets = [], {}
    if cfg.remote:  # (5.14: the overlay's own addresses as well; never the LAN, never 0.0.0.0)
        nets = devices.overlay_networks()
        addrs = sorted(nets)
        if not addrs:
            print("[hearth client] remote access is on, but no overlay network (Tailscale, ZeroTier, WireGuard) is up: local only")
    try:
        sockets = _bind(cfg.host, addrs, cfg.port)
    except OSError as e:
        print(f"[hearth client] {e.strerror or e}", file=sys.stderr)
        return 1

    print(f"[hearth client] serving http://{cfg.host}:{cfg.port}  (backend: {cfg.active().base_url})")
    print(f"[hearth client] open the UI at {_server_url(cfg)}")
    if addrs:
        print(f"[hearth client] remote access: http://{addrs[0]}:{cfg.port} for paired devices")

    # Record our PID so `hearth client stop`/`restart` can find this server (works whether
    # we were launched in the foreground or detached by _ensure_server). Remove it
    # on exit, but only if it's still ours — a racing restart may have replaced it.
    pid_file = cfgmod.pid_path()
    try:
        pid_file.parent.mkdir(parents=True, exist_ok=True)
        pid_file.write_text(str(os.getpid()), encoding="utf-8")
    except OSError:
        pid_file = None  # non-fatal: serve anyway, just not stoppable via pidfile

    server = None
    try:
        app = create_app(cfg)
        server = uvicorn.Server(uvicorn.Config(app, host=cfg.host, port=cfg.port,
                                               log_level=getattr(args, "log_level", "info"),
                                               timeout_graceful_shutdown=5))  # (an open page doesn't hold it up)
        app.state.shutdown = lambda: (setattr(app.state, "closing", True), setattr(server, "should_exit", True))
        if addrs:
            app.state.remote_hosts = {a.lower() for a in addrs}
            app.state.remote_nets = tuple(nets.values())
        server.run(sockets=sockets)
    except KeyboardInterrupt:
        pass  # uvicorn has shut down in order, and raises what it caught
    finally:
        for s in sockets:
            s.close()
        if pid_file is not None:
            try:
                if pid_file.read_text(encoding="utf-8").strip() == str(os.getpid()):
                    pid_file.unlink()
            except OSError:
                pass
    return 0 if server is not None and server.started else 1


def _bind(host: str, extra: list[str], port: int) -> list:
    """Bind host:port (and each extra address) now; raise OSError naming the
    address, and the program holding the port when that is knowable. A name
    ("localhost") is every address it stands for, as uvicorn bound it."""
    import errno
    import socket
    sockets = []
    try:
        for a in [host, *extra]:
            infos = socket.getaddrinfo(a, port, type=socket.SOCK_STREAM, flags=socket.AI_PASSIVE)
            for fam, addr in dict.fromkeys((i[0], i[4]) for i in infos):
                s = socket.socket(fam, socket.SOCK_STREAM)
                sockets.append(s)
                if os.name != "nt":  # (on Windows SO_REUSEADDR would let us take a port in use)
                    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                if fam == socket.AF_INET6:  # (so ::1 and 127.0.0.1 don't collide)
                    s.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 1)
                try:
                    s.bind(addr)
                except OSError as e:
                    if e.errno in (errno.EADDRINUSE, getattr(errno, "WSAEADDRINUSE", None)):
                        raise OSError(e.errno, f"port {port} on {a} is already in use{_port_holder(port)}: "
                                      f"stop that, or give hearth another `port` "
                                      f"(hearth client config edit)") from e
                    raise OSError(e.errno, f"can't listen on {a}:{port}: {e.strerror or e}") from e
    except OSError:
        for s in sockets:
            s.close()
        raise
    return sockets


def _port_holder(port: int) -> str:
    """' by <program> (pid N)' for whoever listens on the port, or '' if the OS
    won't say (another user's process, or macOS without root)."""
    try:
        for c in psutil.net_connections(kind="tcp"):
            if c.status == psutil.CONN_LISTEN and c.laddr and c.laddr.port == port and c.pid:
                p = psutil.Process(c.pid)
                cmd = " ".join(p.cmdline()) or p.name()
                return f" by `{cmd[:80]}` (pid {c.pid})"
    except (psutil.Error, OSError):
        pass
    return ""


def _newer(a: str, b: str) -> bool:
    """Is version `a` newer than `b`? ("0.4.10" > "0.4.9"; a part that isn't a number counts as 0)."""
    def key(v: str) -> tuple:
        return tuple(int(x) if x.isdigit() else 0 for x in v.split("."))
    return key(a) > key(b)


def _ensure_server(cfg: cfgmod.Config) -> str | None:
    """Ensure the client's server is up, starting it as a DETACHED process if needed.
    Returns None once it's serving, else why not (in words for the person).

    The server must outlive the launcher. Chrome's single-instance reuse makes the
    spawned browser process exit immediately when a window for the profile already
    exists (e.g. a leftover Chrome from a prior session), and the previous
    in-process daemon-thread server died with it — the freshly-opened window then
    loaded a dead port ("first launch refused, second works"). A detached
    `hearth client serve` survives independently and is reused on the next open, so the
    window always finds a live server.

    An older server (still running from before an update) is stopped and this
    one started: it would serve the old page, from a folder that may be gone.
    A newer one is kept."""
    running = _server_version(cfg)
    if running == __version__ or (running and _newer(running, __version__)):
        return None  # (a newer one, e.g. after an update from another install, is kept: never replaced by an older)
    if running is not None:
        print(f"[hearth client] the window's server is version {running or '(older)'}; starting {__version__}")
        cmd_stop(argparse.Namespace())
        if _server_up(cfg):
            return (f"the window's server of version {running or '(older)'} is still running on "
                    f"{cfg.host}:{cfg.port} and could not be stopped: `hearth client stop`, then open it again")
    # The detached server's output goes to a log file, so a failed start leaves its
    # reason there: `hearth client logs` tails it, and we read its last line below.
    lp = cfgmod.log_path()
    log = _open_server_log()
    start = log.tell() if log is not None else 0
    try:
        if sys.platform == "win32":
            detached = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW}
        else:
            detached = {"start_new_session": True}
        # Unbuffered, so the log is in the order things happened and its last
        # line is the reason a failed start gives.
        proc = subprocess.Popen([sys.executable, "-m", "hearth_client", "serve"], **detached,
                                stdin=subprocess.DEVNULL, stdout=log or subprocess.DEVNULL,
                                stderr=subprocess.STDOUT, env={**os.environ, "PYTHONUNBUFFERED": "1"})
    finally:
        if log is not None:
            log.close()  # child inherited the fd; parent doesn't need its copy
    # Cold start can take a while (fresh .pyc + the MCP SDK import); poll until up,
    # but stop the moment the server exits: it has failed, and says why in the log.
    deadline = time.monotonic() + 45.0
    while time.monotonic() < deadline:
        if _server_up(cfg):
            return None
        # Ours has exited: it failed, unless another hearth server (a second click,
        # a restart) holds the port and is still starting — then wait for that one.
        if proc.poll() is not None and _read_pid() is None:
            return _last_line(lp, start) or f"the client's server stopped (exit {proc.returncode})"
        time.sleep(0.2)
    return f"the client's server didn't answer on {cfg.host}:{cfg.port} within 45 s"


def _last_line(path: Path, start: int) -> str:
    """The last non-blank line written to the log since offset `start`, without
    its "[hearth client] " prefix."""
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            f.seek(start)
            lines = [ln.strip() for ln in f.read().splitlines() if ln.strip()]
    except OSError:
        return ""
    return lines[-1].removeprefix("[hearth client] ") if lines else ""


def _tell_person(title: str, msg: str) -> None:
    """Print, and when there is no terminal to see it (started from the app menu
    or a desktop icon) show it on the desktop too — a click must never just do nothing."""
    print(f"{title}: {msg}", file=sys.stderr)
    try:
        if sys.stderr.isatty():
            return
    except (AttributeError, ValueError):
        pass
    try:
        if sys.platform == "win32":
            import ctypes
            ctypes.windll.user32.MessageBoxW(None, msg, title, 0x10)  # MB_ICONERROR
        elif sys.platform == "darwin":
            q = lambda t: '"' + t.replace("\\", "\\\\").replace('"', '\\"') + '"'
            subprocess.run(["osascript", "-e", f"display alert {q(title)} message {q(msg)} as critical"],
                           check=False, timeout=120)
        elif shutil.which("notify-send"):
            subprocess.run(["notify-send", "-a", "Hearth", "-i", "dialog-error", "-u", "critical",
                            title, msg], check=False, timeout=10)
    except (OSError, subprocess.SubprocessError):
        pass


def cmd_open(args: argparse.Namespace) -> int:
    cfg = cfgmod.load()
    if cfg.load_error:  # (it opens on the defaults; nothing is saved over the file)
        _tell_person("Hearth's settings can't be read",
                     f"{cfg.load_error}\nThe window opens with the defaults and won't save over the file. "
                     f"Fix it (hearth client config edit), then: hearth client restart")
    why = _ensure_server(cfg)
    if why is not None:
        _tell_person("Hearth couldn't open",
                     f"{why}\n(details: `hearth client logs`)")
        return 1
    from . import desktop
    url = _server_url(cfg)
    rc = desktop.open_window(url)
    if rc != 0:
        _tell_person("Hearth couldn't show its window",
                     f"no window or browser could be opened; the chat is at {url}")
    return rc


def cmd_stop(args: argparse.Namespace) -> int:
    cfg = cfgmod.load()
    pid = _read_pid()
    if pid is None:
        cfgmod.pid_path().unlink(missing_ok=True)  # clear a stale pidfile
        if _server_up(cfg):
            print("the window's server is running but no pid file was found "
                  "(started by an older build?); stop it manually.", file=sys.stderr)
            return 1
        print("The window's server is not running.")
        return 0
    # Asked first, so it ends in order; then made to.
    try:
        httpx.post(f"{_server_url(cfg)}api/shutdown", timeout=3.0)
    except httpx.HTTPError:
        pass
    for end in (lambda p: None, lambda p: p.terminate(), lambda p: p.kill()):
        try:
            p = psutil.Process(pid)
            end(p)
            p.wait(5)
        except psutil.NoSuchProcess:
            break
        except psutil.Error:  # not ended yet, or not ours to end
            continue
    if _read_pid() == pid:
        print(f"could not stop the window's server (pid {pid}) — another user's?", file=sys.stderr)
        return 1
    cfgmod.pid_path().unlink(missing_ok=True)
    print(f"stopped the window's server (pid {pid}).")
    return 0


def cmd_restart(args: argparse.Namespace) -> int:
    cmd_stop(args)
    cfg = cfgmod.load()
    why = _ensure_server(cfg)
    if why is None:
        print(f"restarted on {cfg.host}:{cfg.port}  ·  logs: {cfgmod.log_path()}")
        return 0
    print(f"it didn't come back up: {why} — see {cfgmod.log_path()}", file=sys.stderr)
    return 1


def cmd_logs(args: argparse.Namespace) -> int:
    lp = cfgmod.log_path()
    if not lp.exists():
        print(f"no log yet at {lp}  (start the server with `hearth client` or `hearth client serve`).")
        return 0
    if getattr(args, "follow", False):
        tail = shutil.which("tail")
        if tail:
            return subprocess.call([tail, "-n", "200", "-f", str(lp)])
        print("(`tail` not found — showing the last 200 lines instead)\n", file=sys.stderr)
    # Print the tail without slurping a large file into memory.
    from collections import deque
    with open(lp, encoding="utf-8", errors="replace") as f:
        for line in deque(f, maxlen=200):
            sys.stdout.write(line)
    return 0


def cmd_install(args: argparse.Namespace) -> int:
    from . import desktop
    return desktop.install(_launch_command())


_GNOME_KEYS = "org.gnome.settings-daemon.plugins.media-keys"
_HOTKEY_PATH = "/org/gnome/settings-daemon/plugins/media-keys/custom-keybindings/hearth/"


def _gsettings(*a: str, run=subprocess.run) -> str | None:
    try:
        r = run(["gsettings", *a], capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return None
    return r.stdout.strip() if r.returncode == 0 else None


def cmd_hotkey(args: argparse.Namespace, run=subprocess.run) -> int:
    """A keyboard shortcut that opens (or brings up) the window (4.13). Shown by
    default; written to GNOME's custom shortcuts only with --install."""
    import ast
    import shlex
    cmd = shlex.join(_launch_command())
    key = args.key
    if not (args.install or args.remove):
        print(f"To open hearth with a key, bind it to:\n  {cmd}\n"
              f"On GNOME, `hearth client hotkey --install` adds it as {key} (Settings → Keyboard → Shortcuts);"
              f" `--remove` takes it away.")
        return 0
    have = _gsettings("get", _GNOME_KEYS, "custom-keybindings", run=run)
    if have is None:
        print("GNOME's settings aren't reachable here (gsettings): bind the command above in your desktop's "
              f"shortcut settings:\n  {cmd}", file=sys.stderr)
        return 1
    try:
        got = ast.literal_eval(have.removeprefix("@as "))
        if not isinstance(got, list) or not all(isinstance(p, str) for p in got):
            raise ValueError(have)
    except (ValueError, SyntaxError):  # (unread, nothing is written: the user's other shortcuts stay)
        print(f"couldn't read GNOME's shortcut list ({have[:80]}); nothing changed", file=sys.stderr)
        return 1
    paths = [p for p in got if p != _HOTKEY_PATH]
    schema = f"{_GNOME_KEYS}.custom-keybinding:{_HOTKEY_PATH}"
    if args.remove:
        ok = _gsettings("set", _GNOME_KEYS, "custom-keybindings", str(paths), run=run) is not None
        _gsettings("reset-recursively", schema, run=run)
        print("removed the hearth shortcut" if ok else "couldn't change GNOME's shortcuts", file=sys.stdout if ok else sys.stderr)
        return 0 if ok else 1
    ok = all(_gsettings("set", schema, k, v, run=run) is not None
             for k, v in (("name", "Hearth"), ("command", cmd), ("binding", key))) \
        and _gsettings("set", _GNOME_KEYS, "custom-keybindings", str(paths + [_HOTKEY_PATH]), run=run) is not None
    print(f"{key} now opens hearth" if ok else "couldn't change GNOME's shortcuts", file=sys.stdout if ok else sys.stderr)
    return 0 if ok else 1


def cmd_backup(args: argparse.Namespace) -> int:
    from . import backup
    dest = Path(args.to).expanduser() if args.to else backup.backups_dir()
    made = backup.make(dest)
    print(f"backed up to {made}")
    return 0


def cmd_restore(args: argparse.Namespace) -> int:
    from . import backup
    cfg = cfgmod.load()
    if _server_up(cfg):
        print("the window's server is running: stop it first (`hearth client stop`), then restore", file=sys.stderr)
        return 1
    try:
        got = backup.restore(Path(args.archive).expanduser())
    except (OSError, ValueError, KeyError, tarfile.TarError, backup.RestoreError) as e:
        print(f"couldn't restore: {e}", file=sys.stderr)
        return 1
    print("restored: " + ", ".join(got["restored"]) + (f"\n(what was there is in {got['saved_first']})" if got["saved_first"] else ""))
    return 0


def cmd_uninstall(args: argparse.Namespace) -> int:
    from . import desktop
    return desktop.uninstall()


def _launch_command() -> list[str]:
    """What a click on the icon runs: hearth, which starts the engine and opens the
    window, if hearth said where it is; else this program itself.

    NB: do NOT realpath the interpreter — a venv python is a symlink to the base
    python, which doesn't have the client (or its deps) installed."""
    if program := os.environ.get("HEARTH_PROGRAM"):
        return [program, "client"]
    return [sys.executable, "-m", "hearth_client"]


# ── environment management (hearth-style) ─────────────────────────────────────


def _probe_models(base_url: str) -> tuple[bool, list[dict]]:
    """(reachable, models) from an OpenAI-compatible /models endpoint."""
    try:
        r = httpx.get(f"{base_url}/models", timeout=4.0, headers=cfgmod.own_token_header(base_url))
        if r.status_code == 200:
            return True, (r.json().get("data") or [])
    except (httpx.HTTPError, ValueError):
        pass
    return False, []


def _mark(ok: bool) -> str:
    return "✓" if ok else "✗"


def _enumerate_tools(cfg: cfgmod.Config) -> tuple[list[dict], dict]:
    """Start the configured MCP servers transiently to list their tools."""
    if not cfg.mcp_servers:
        return [], {}
    import asyncio

    from .mcp_host import MCPHost

    async def go():
        h = MCPHost(cfg.mcp_servers)
        await h.start()
        tools = [{"name": t["function"]["name"], "description": t["function"]["description"]}
                 for t in h.openai_tools()]
        errs = dict(h.errors)
        await h.stop()
        return tools, errs

    try:
        return asyncio.run(go())
    except Exception as e:  # noqa: BLE001
        return [], {"_": str(e)}


def _live_or_transient_tools(cfg: cfgmod.Config) -> tuple[list[dict], dict]:
    if _server_up(cfg):
        try:
            j = httpx.get(f"http://{cfg.host}:{cfg.port}/api/tools", timeout=5.0).json()
            return j.get("tools", []), j.get("errors", {})
        except (httpx.HTTPError, ValueError):
            pass
    return _enumerate_tools(cfg)


def _example_mcp_servers() -> dict:
    """Safe, **disabled** servers to seed the config: two Node/npx examples plus
    the client's built-in RAG server (local embeddings-backed search over your files)."""
    from .mcp_host import ServerConfig
    docs = cfgmod.files_folder()  # not the whole home folder (cfgmod.files_folder says why)
    return {
        "filesystem": ServerConfig(
            command="npx", args=cfgmod.seed_args("filesystem", docs),
            enabled=False, auto_approve=["read_*", "list_*", "directory_*", "search_*"]),
        "memory": ServerConfig(
            command="npx", args=cfgmod.seed_args("memory"),
            enabled=False, auto_approve=["*"]),
        # Built-in: RAG over the user's files via the backend's embeddings.
        # sys.executable is the venv python running this → `import hearth_client` works.
        "rag": ServerConfig(
            command=sys.executable, args=["-m", "hearth_client.mcp_servers.rag"],
            env={"HEARTH_RAG_ROOTS": docs}, enabled=False, auto_approve=["*"]),
        # Built-in: fetch a web page/API by URL (readable text).
        "web": ServerConfig(
            command=sys.executable, args=["-m", "hearth_client.mcp_servers.web"],
            enabled=False, auto_approve=["*"]),
        # Built-in: text-to-image (ComfyUI/SDXL via hearth /v1/images/generations).
        "image": ServerConfig(
            command=sys.executable, args=["-m", "hearth_client.mcp_servers.image"],
            enabled=False, auto_approve=["*"]),
    }


def cmd_setup(args: argparse.Namespace) -> int:
    """First-run wizard: find a backend, pick a model, seed MCP examples."""
    cfg = cfgmod.load()
    print("hearth client setup\n")
    url = cfgmod.DEFAULT_HEARTH_URL
    print(f"Looking for a local hearth engine at {url} …")
    ok, models = _probe_models(url)
    if ok:
        cfg.provider = "hearth"
        cfg.providers["hearth"] = cfgmod.Provider(base_url=url)
        ids = [m.get("id") for m in models]
        cfg.model = "primary_chat" if "primary_chat" in ids else (ids[0] if ids else "primary_chat")
        print(f"  ✓ found hearth ({len(models)} models) — using model '{cfg.model}'")
    else:
        print("  · none found. Run a local hearth (github.com/hanlexon/hearth), or edit the")
        print("    config to point at a cloud backend (`hearth client config edit`).")

    if not cfg.mcp_servers and shutil.which("npx"):
        cfg.mcp_servers = _example_mcp_servers()
        print("\nMCP: `npx` found — seeded two safe, disabled example servers")
        print("     (filesystem, memory). Enable with `hearth client mcp enable <name>`.")
    elif not cfg.mcp_servers:
        print("\nMCP: no `npx`/`uvx` runtime found — add servers later with `hearth client config edit`.")

    p = cfgmod.save(cfg)
    print(f"\n✓ wrote {p}")
    try:
        import webview  # type: ignore  # noqa: F401
    except Exception:  # noqa: BLE001
        print("\nTip: for a native window (instead of a Chromium --app window), install")
        print("     pywebview:  pip install 'hearth-client[gui]'  (the chrome fallback works without it)")
    print("\nNext:  hearth client        # open the chat window")
    print("       hearth client status # check backend + tools")
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    cfg = cfgmod.load()
    prov = cfg.active()
    ok, models = _probe_models(prov.base_url)
    print(f"hearth client  ·  config: {cfgmod.config_path()}"
          f"{'' if cfgmod.config_path().exists() else '  (defaults)'}")
    pid = _read_pid()
    print(f"  server:  http://{cfg.host}:{cfg.port}  "
          f"({('running, pid ' + str(pid)) if _server_up(cfg) else 'not running'})")
    if _server_up(cfg):
        print(f"  logs:    {cfgmod.log_path()}")
    print(f"  backend: {cfg.provider} → {prov.base_url}  "
          f"({str(len(models)) + ' models' if ok else 'unreachable'})")
    print(f"  model:   {cfg.model}")
    if not cfg.mcp_servers:
        print("  mcp:     no servers (run `hearth client setup` or `hearth client config edit`)")
    else:
        enabled = [n for n, s in cfg.mcp_servers.items() if s.enabled]
        print(f"  mcp:     {len(cfg.mcp_servers)} server(s), {len(enabled)} enabled"
              + (f": {', '.join(enabled)}" if enabled else ""))
        if enabled:
            tools, errs = _live_or_transient_tools(cfg)
            print(f"  tools:   {len(tools)} available"
                  + (f"  ·  errors: {', '.join(errs)}" if errs else ""))
    return 0


def cmd_doctor(args: argparse.Namespace) -> int:
    cfg = cfgmod.load()
    print("hearth client doctor — environment check\n")
    ok, models = _probe_models(cfg.active().base_url)
    print(f"  [{_mark(ok)}] backend  {cfg.provider} ({cfg.active().base_url})"
          + (f" — {len(models)} models" if ok else " — unreachable"))
    for rt, why in (("node", "needed for npx servers"), ("npx", "Node MCP servers"),
                    ("uvx", "Python MCP servers (uv)")):
        path = shutil.which(rt)
        print(f"  [{_mark(bool(path))}] {rt:5} {('— ' + why):36}{path or 'missing'}")
    try:
        import webview  # type: ignore  # noqa: F401
        have_pw = True
    except Exception:  # noqa: BLE001
        have_pw = False
    have_chrome = any(shutil.which(b) for b in
                      ("google-chrome", "chromium", "chromium-browser", "microsoft-edge", "brave-browser"))
    print(f"  [{_mark(have_pw)}] window   pywebview (native)"
          + ("" if have_pw else "  — pip install 'hearth-client[gui]'"))
    print(f"  [{_mark(have_chrome)}] window   chromium/edge --app fallback")
    return 0


def cmd_models(args: argparse.Namespace) -> int:
    cfg = cfgmod.load()
    ok, models = _probe_models(cfg.active().base_url)
    if not ok:
        print(f"backend unreachable at {cfg.active().base_url}", file=sys.stderr)
        return 1
    for m in models:
        print(f"  {m.get('id', ''):40s} {m.get('owned_by', '')}")
    return 0


def cmd_config(args: argparse.Namespace) -> int:
    p = cfgmod.config_path()
    action = getattr(args, "action", None)
    if action == "path":
        print(p)
        return 0
    if action == "edit":
        if not p.exists():
            cfgmod.save(cfgmod.load())  # materialize defaults so there's something to edit
        editor = os.environ.get("VISUAL") or os.environ.get("EDITOR") or "nano"
        return subprocess.call([editor, str(p)])
    if p.exists():
        print(f"# {p}\n{p.read_text(encoding='utf-8').rstrip()}")
    else:
        print(f"# {p}  (defaults — not written yet; `hearth client setup` or `hearth client config edit` to create)")
    return 0


def cmd_mcp(args: argparse.Namespace) -> int:
    cfg = cfgmod.load()
    action = args.action
    if action == "list":
        if not cfg.mcp_servers:
            print("no MCP servers configured  (run `hearth client setup`).")
            return 0
        for n, s in cfg.mcp_servers.items():
            print(f"  {'●' if s.enabled else '○'} {n:14s} {s.command} {' '.join(s.args)}")
            if s.auto_approve:
                print(f"      auto-approve: {', '.join(s.auto_approve)}")
        return 0
    if action == "tools":
        tools, errs = _live_or_transient_tools(cfg)
        for t in tools:
            print(f"  {t['name']:34s} {t.get('description', '')[:60]}")
        for n, e in errs.items():
            print(f"  ! {n}: {e}", file=sys.stderr)
        if not tools and not errs:
            print("no tools — enable a server with `hearth client mcp enable <name>`.")
        return 0
    if action in ("enable", "disable"):
        if args.name not in cfg.mcp_servers:
            print(f"no such server '{args.name}'  (see `hearth client mcp list`)", file=sys.stderr)
            return 1
        cfg.mcp_servers[args.name].enabled = (action == "enable")
        cfgmod.save(cfg)
        print(f"✓ {args.name} {action}d — `hearth client restart` to apply.")
        return 0
    print(f"unknown mcp action {action!r}", file=sys.stderr)
    return 2


def cmd_provider(args: argparse.Namespace) -> int:
    cfg = cfgmod.load()
    action = args.action
    if action == "list":
        for n, pr in cfg.providers.items():
            print(f"  {'●' if n == cfg.provider else '○'} {n:12s} {pr.base_url}")
        return 0
    if action == "use":
        if args.name not in cfg.providers:
            print(f"no such provider '{args.name}'  (see `hearth client provider list`)", file=sys.stderr)
            return 1
        cfg.provider = args.name
        cfgmod.save(cfg)
        print(f"✓ active provider → {args.name} — `hearth client restart` to apply.")
        return 0
    print(f"unknown provider action {action!r}", file=sys.stderr)
    return 2


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="hearth client",
        description="Universal, MCP-native chat client — defaults to a local hearth engine.")
    p.set_defaults(func=cmd_open)  # bare `hearth client` opens the window
    sub = p.add_subparsers(dest="cmd")

    sub.add_parser("setup", help="first-run wizard — find a backend, pick a model, seed MCP examples") \
       .set_defaults(func=cmd_setup)

    s = sub.add_parser("serve", help="run the local server in the foreground (headless / dev)")
    s.add_argument("--log-level", default="info")
    s.set_defaults(func=cmd_serve)

    sub.add_parser("open", help="open the desktop chat window").set_defaults(func=cmd_open)
    sub.add_parser("stop", help="stop the local server").set_defaults(func=cmd_stop)
    sub.add_parser("restart", help="restart the local server (stop, then start detached)") \
       .set_defaults(func=cmd_restart)
    lg = sub.add_parser("logs", help="show the local server log")
    lg.add_argument("-f", "--follow", action="store_true", help="follow the log (tail -f)")
    lg.set_defaults(func=cmd_logs)
    sub.add_parser("status", help="backend reachability, model, MCP servers + tools").set_defaults(func=cmd_status)
    sub.add_parser("doctor", help="diagnose the environment (backend, MCP runtimes, window)").set_defaults(func=cmd_doctor)
    sub.add_parser("models", help="list models from the active backend").set_defaults(func=cmd_models)

    cf = sub.add_parser("config", help="show / edit the config file")
    cf.add_argument("action", nargs="?", choices=["show", "path", "edit"], default="show")
    cf.set_defaults(func=cmd_config)

    mp = sub.add_parser("mcp", help="manage MCP servers")
    mp_sub = mp.add_subparsers(dest="action", required=True)
    mp_sub.add_parser("list", help="list configured servers")
    mp_sub.add_parser("tools", help="list the tools the enabled servers expose")
    for act in ("enable", "disable"):
        sp = mp_sub.add_parser(act, help=f"{act} a server")
        sp.add_argument("name")
    mp.set_defaults(func=cmd_mcp)

    pv = sub.add_parser("provider", help="manage backends")
    pv_sub = pv.add_subparsers(dest="action", required=True)
    pv_sub.add_parser("list", help="list providers")
    pv_use = pv_sub.add_parser("use", help="set the active provider")
    pv_use.add_argument("name")
    pv.set_defaults(func=cmd_provider)

    sub.add_parser("install", help="install the clickable desktop app (app menu / Start menu)") \
       .set_defaults(func=cmd_install)
    sub.add_parser("uninstall", help="remove the desktop app launcher") \
       .set_defaults(func=cmd_uninstall)
    bk = sub.add_parser("backup", help="back up chats, projects, indexes and settings (one a day is made anyway)")
    bk.add_argument("--to", help="a folder or a file (default: the backups folder)")
    bk.set_defaults(func=cmd_backup)
    rs = sub.add_parser("restore", help="put a backup back (the window stopped; what is there is backed up first)")
    rs.add_argument("archive")
    rs.set_defaults(func=cmd_restore)
    rm = sub.add_parser("remote", help="the window from your phone or laptop, over Tailscale/ZeroTier/WireGuard (off by default)")
    rm.add_argument("action", nargs="?", choices=["status", "on", "off"], default="status")
    rm.set_defaults(func=cmd_remote)
    dv = sub.add_parser("device", help="pair or remove a device for remote access")
    dv_sub = dv.add_subparsers(dest="action", required=True)
    dv_sub.add_parser("list", help="paired devices")
    for act, h in (("add", "a one-time code to pair a device (15 minutes)"), ("remove", "unpair a device")):
        dv_sub.add_parser(act, help=h).add_argument("name")
    dv.set_defaults(func=cmd_device)
    hk = sub.add_parser("hotkey", help="a keyboard shortcut that opens the window (GNOME: --install)")
    hkx = hk.add_mutually_exclusive_group()
    hkx.add_argument("--install", action="store_true", help="add it to GNOME's custom shortcuts")
    hkx.add_argument("--remove", action="store_true", help="take it away")
    hk.add_argument("--key", default="<Super><Alt>h", help="the key (GNOME's notation; default <Super><Alt>h)")
    hk.set_defaults(func=cmd_hotkey)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except cfgmod.ConfigError as e:  # (a settings file that can't be read is not written over)
        print(f"error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

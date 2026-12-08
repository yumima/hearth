"""Remote access (5.14): the window from a phone or another computer, over a
private overlay network (Tailscale, ZeroTier, WireGuard), never port forwarding.

- Off by default. `hearth client remote on` makes the window listen on the
  overlay's own addresses as well as 127.0.0.1; never on the LAN or 0.0.0.0.
- Each device is paired by name with a one-time code (`hearth client device add
  phone`); the device opens the window's overlay address, enters the code, and
  keeps a long random token in an HttpOnly, SameSite=Strict cookie. Only a hash
  of each token is kept here, and `device remove` takes it back.
- A device chats, talks, reads its chats and files; it can't drive the coding
  agent, change MCP servers, providers or tool rules, export everything, or stop
  the window. Those stay at the computer.
"""

from __future__ import annotations

import contextlib
import fcntl
import hashlib
import hmac
import ipaddress
import json
import os
import re
import secrets
import socket
import tempfile
import time
from pathlib import Path

COOKIE = "hearth_device"
CODE_TTL_S = 15 * 60
_NAME = re.compile(r"^[a-z0-9][a-z0-9_-]{0,31}\Z")
OVERLAY_NETS = [ipaddress.ip_network("100.64.0.0/10"), ipaddress.ip_network("fd7a:115c:a1e0::/48")]  # (Tailscale's)
OVERLAY_IFACES = ("tailscale", "zt", "wg", "nebula", "netbird")  # (a WireGuard VPN to a company or a provider counts too: see the README)

# What a remote device may not reach: these stay at the computer.
DENIED = re.compile(r"^/api/(agent(/|$)|mcp/|provider/|tools/policy$|shutdown$|export$|projects/[^/]+/index$|rag/notes$|servers$)")
# Nor change what every chat at the computer starts from (only read it).
READ_ONLY = re.compile(r"^/api/(instructions|memory|voice|projects(/[^/]+)?|tutor/[^/]+/profile)$")


def refused(method: str, path: str) -> bool:
    return bool(DENIED.match(path)) or (method not in ("GET", "HEAD") and bool(READ_ONLY.match(path)))


def data_dir() -> Path:
    base = os.environ.get("XDG_DATA_HOME") or str(Path.home() / ".local" / "share")
    return Path(base) / "hearth-client"


def _store() -> Path:
    return data_dir() / "devices.json"


def _hash(t: str) -> str:
    return hashlib.sha256(t.encode()).hexdigest()


class Damaged(RuntimeError):
    pass


def load(strict: bool = False) -> dict:
    """The devices (entries that aren't whole left out). `strict`: a file that can't be read is
    an error, not none (so a change never writes over it)."""
    try:
        d = json.loads(_store().read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as e:
        if strict:
            raise Damaged(f"{_store()} can't be read ({e}); fix or remove it") from e
        return {}
    if not isinstance(d, dict):
        if strict:
            raise Damaged(f"{_store()} isn't a list of devices; fix or remove it")
        return {}
    return {n: v for n, v in d.items() if isinstance(v, dict)}


def _save(d: dict) -> None:
    p = _store()
    p.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    fd, tmp = tempfile.mkstemp(prefix=".devices.", dir=p.parent)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(d, f, indent=1, sort_keys=True)
    os.chmod(tmp, 0o600)
    os.replace(tmp, p)


@contextlib.contextmanager
def _editing():
    data_dir().mkdir(parents=True, exist_ok=True, mode=0o700)
    with open(data_dir() / ".devices.lock", "a") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        d = load(strict=True)
        yield d
        _save(d)


def add(name: str) -> str:
    """A one-time pairing code for a device (15 minutes); its old token, if any, goes."""
    if not _NAME.match(name or ""):
        raise ValueError("a name: lower-case letters, digits, - and _")
    code = "-".join(secrets.token_hex(2) for _ in range(4))  # (typed on a phone: 16 hex digits)
    with _editing() as d:
        d[name] = {"code": _hash(code), "code_until": time.time() + CODE_TTL_S, "created": time.time()}
    return code


def pair(code: str) -> tuple[str, str] | None:
    """(device name, its token) for a valid code, used once; else None."""
    code = re.sub(r"[^0-9a-f]", "", (code or "").lower())
    if len(code) != 16:
        return None
    code = "-".join(code[i:i + 4] for i in range(0, 16, 4))
    h = _hash(code)
    if not any(dev.get("code") and hmac.compare_digest(dev["code"], h) for dev in load().values()):
        return None  # (a wrong code writes nothing)
    with _editing() as d:
        for name, dev in d.items():
            if dev.get("code") and hmac.compare_digest(dev["code"], h) and dev.get("code_until", 0) > time.time():
                token = secrets.token_urlsafe(32)
                dev.pop("code", None)
                dev.pop("code_until", None)
                dev["token"], dev["paired"] = _hash(token), time.time()
                return name, token
    return None


_cache: tuple = (None, {})


def _current() -> dict:
    """The devices, read again only when the file changed (asked on every remote request)."""
    global _cache
    try:
        st = _store().stat()
        key = (st.st_mtime_ns, st.st_ino, st.st_size)
    except OSError:
        key = None
    if key != _cache[0] or key is None:
        _cache = (key, load())
    return _cache[1]


def who(token: str) -> str | None:
    if not token:
        return None
    h = _hash(token)
    for name, dev in _current().items():
        if isinstance(dev, dict) and dev.get("token") and hmac.compare_digest(dev["token"], h):
            return name
    return None


def remove(name: str) -> bool:
    with _editing() as d:
        return d.pop(name, None) is not None


def listing() -> list[dict]:
    return [{"name": n, "paired": bool(dev.get("token")), "waiting": bool(dev.get("code")),
             "since": dev.get("paired") or dev.get("created") or 0} for n, dev in sorted(load().items())]


def overlay_networks() -> dict[str, str]:
    """This computer's own address → its network (a.b.c.d/n), on each overlay interface."""
    out: dict[str, str] = {}
    try:
        names = [n for _, n in socket.if_nameindex()]
    except OSError:
        names = []
    try:
        import fcntl as _f
        import struct
        for n in names:
            if not n.startswith(OVERLAY_IFACES):
                continue
            with contextlib.suppress(OSError), socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
                req = struct.pack("256s", n[:15].encode())
                addr = socket.inet_ntoa(_f.ioctl(s.fileno(), 0x8915, req)[20:24])  # SIOCGIFADDR
                mask = socket.inet_ntoa(_f.ioctl(s.fileno(), 0x891B, req)[20:24])  # SIOCGIFNETMASK
                out[addr] = str(ipaddress.ip_network(f"{addr}/{mask}", strict=False))
    except ImportError:
        pass
    return out


def overlay_addresses() -> list[str]:
    """This computer's own addresses on an overlay network (none: remote access can't be on)."""
    return sorted(overlay_networks())


def from_overlay(peer: str, nets) -> bool:
    """A request's source is on an overlay network (Linux takes a packet for any of its own
    addresses on any interface: a LAN host can route to the overlay address)."""
    try:
        ip = ipaddress.ip_address(peer)
    except ValueError:
        return False
    return any(ip in ipaddress.ip_network(n) for n in nets) or is_overlay(peer)


def is_overlay(addr: str) -> bool:
    try:
        ip = ipaddress.ip_address(addr)
    except ValueError:
        return False
    return any(ip in n for n in OVERLAY_NETS if n.version == ip.version)

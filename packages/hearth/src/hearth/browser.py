"""The browser helper's browser (5.15): Chrome or Chromium, headless, in a profile
of its own made for the task and deleted after it, driven over the DevTools
protocol through a pipe (no port another program could use). It holds none of
the person's sign-ins, cookies, files or memory.

What it may reach: the internet, and only that. Every connection it makes (pages,
scripts, WebSockets, service workers, preconnects) goes through a small proxy here
that resolves the name itself, refuses an address on this computer or the local
network, and connects to the address it checked; the browser resolves no names of
its own, and WebRTC goes nowhere but through the proxy. Downloads are refused.
What would act for the person (a form sent, a purchase, a message, a deletion) is
asked first by the caller (`acts`). Passwords and card numbers aren't typed.
"""

from __future__ import annotations

import atexit
import contextlib
import ipaddress
import json
import os
import re
import select
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import weakref
from urllib.parse import urlparse

WIDTH, HEIGHT = 1280, 800
_CANDIDATES = ("google-chrome", "google-chrome-stable", "chromium", "chromium-browser", "chrome")
# The words on a control that make a click (or Enter) an act for the person.
_ACTS = re.compile(r"\b(buy|pay|purchase|order|checkout|check out|place|subscribe|donate|send|post|publish|tweet|reply|"
                   r"comment|submit|sign ?up|register|join|delete|remove|cancel (?:my|subscription|account)|confirm|"
                   r"agree|accept|book|reserve|transfer|apply|upload|share|follow|like)\b", re.I)
_LIVE: "weakref.WeakSet[Browser]" = weakref.WeakSet()


@atexit.register
def _close_all() -> None:  # (hearth ending mid-task leaves no browser behind)
    for b in list(_LIVE):
        b.close()


def find_chrome() -> str | None:
    if os.name == "nt":  # (driven over a pipe on inherited file descriptors: POSIX only)
        return None
    for n in _CANDIDATES:
        if p := shutil.which(n):
            return p
    return None


def _local_addr(ip: str) -> bool:
    try:
        a = ipaddress.ip_address(ip.split("%")[0])
    except ValueError:
        return True
    if isinstance(a, ipaddress.IPv6Address) and a.ipv4_mapped:
        a = a.ipv4_mapped
    return not a.is_global or a in ipaddress.ip_network("100.64.0.0/10")


def _bad_name(host: str) -> str:
    host = host.lower().rstrip(".").strip("[]")
    if not host or host == "localhost" or host.endswith((".localhost", ".local", ".lan", ".internal", ".home.arpa")) \
            or ("." not in host and ":" not in host):
        return "this computer and the local network are not for the browser helper"
    return ""


def resolve(host: str, port: int) -> tuple[tuple | None, str]:
    """(the address to connect to, '') when `host` is on the internet, else (None, why)."""
    if why := _bad_name(host):
        return None, why
    try:
        infos = socket.getaddrinfo(host.strip("[]"), port, type=socket.SOCK_STREAM)
    except OSError:
        return None, "the name doesn't resolve"
    if not infos or any(_local_addr(ai[4][0]) for ai in infos):
        return None, "that address is on this computer or the local network"
    return infos[0], ""


def allowed(url: str) -> str:
    """'' when the address is one the browser may open, else why not (the proxy checks again)."""
    try:
        u = urlparse(url)
    except ValueError:
        return "not a web address"
    if u.scheme not in ("http", "https"):
        return f"{u.scheme}: addresses are not for the browser helper"
    return _bad_name(u.hostname or "") or resolve(u.hostname or "", u.port or 443)[1]


class _Proxy:
    """HTTP proxy on 127.0.0.1 for one browser: CONNECT tunnels and plain requests,
    each to the address it checked."""

    def __init__(self, check=None):
        self.check = check or resolve
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.sock.bind(("127.0.0.1", 0))
        self.sock.listen(64)
        self.port = self.sock.getsockname()[1]
        self.refused: list[str] = []
        self._stop = False
        threading.Thread(target=self._serve, daemon=True).start()

    def close(self) -> None:
        self._stop = True
        with contextlib.suppress(OSError):
            self.sock.close()

    def _serve(self) -> None:
        while not self._stop:
            try:
                c, _ = self.sock.accept()
            except OSError:
                return
            threading.Thread(target=self._one, args=(c,), daemon=True).start()

    def _one(self, c: socket.socket) -> None:
        up = None
        try:
            c.settimeout(30)
            buf = b""
            while b"\r\n\r\n" not in buf:
                got = c.recv(65536)
                if not got or len(buf) > 65536:
                    return
                buf += got
            head, rest = buf.split(b"\r\n\r\n", 1)
            lines = head.decode("latin-1").split("\r\n")
            method, target, version = (lines[0].split(" ") + ["", ""])[:3]
            if method == "CONNECT":
                host, _, port = target.rpartition(":")
                url = f"https://{target}"
            else:
                u = urlparse(target)
                if u.scheme != "http" or not u.hostname:
                    c.sendall(b"HTTP/1.1 400 Bad Request\r\nContent-Length: 0\r\n\r\n")
                    return
                host, port, url = u.hostname, str(u.port or 80), target
            ai, why = self.check(host, int(port)) if port.isdigit() else (None, "no port")
            if ai is None:
                self.refused.append(f"{url[:120]} ({why})")
                c.sendall(b"HTTP/1.1 403 Forbidden\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
                return
            up = socket.socket(ai[0], socket.SOCK_STREAM)
            up.settimeout(20)
            up.connect(ai[4])  # (the address that was checked, not the name again)
            if method == "CONNECT":
                c.sendall(b"HTTP/1.1 200 Connection established\r\n\r\n")
                if rest:
                    up.sendall(rest)
            else:
                u = urlparse(target)
                path = (u.path or "/") + (f"?{u.query}" if u.query else "")
                keep = [ln for ln in lines[1:] if not ln.lower().startswith(("proxy-", "connection:", "keep-alive:"))]
                up.sendall("\r\n".join([f"{method} {path} {version}", *keep, "Connection: close"]).encode("latin-1")
                           + b"\r\n\r\n" + rest)
            self._pipe(c, up)
        except (OSError, ValueError):
            pass
        finally:
            for s in (c, up):
                if s is not None:
                    with contextlib.suppress(OSError):
                        s.close()

    @staticmethod
    def _pipe(a: socket.socket, b: socket.socket) -> None:
        a.settimeout(None)
        b.settimeout(None)
        peer = {a: b, b: a}
        while True:
            r, _, _ = select.select([a, b], [], [], 300)
            if not r:
                return
            for s in r:
                data = s.recv(65536)
                if not data:
                    return
                peer[s].sendall(data)


class BrowserError(RuntimeError):
    pass


# One control, described (in a page's script): the words on it, what it is, whether it sends a form.
_DESCRIBE = """function __d(c) {
  if (!c) return {};
  const tag = c.tagName.toLowerCase();
  if (['iframe', 'frame', 'embed', 'object'].includes(tag)) {
    let src = ''; try { src = new URL(c.src || c.data || '', location.href).host; } catch (e) {}
    return {tag, frame: true, text: src};
  }
  c = c.closest('a,button,input,select,textarea,label,summary,[role=button],[role=link],[onclick],[contenteditable=true]') || c;
  const t = (c.getAttribute('type') || '').toLowerCase(), g = c.tagName.toLowerCase(), f = c.form || c.closest('form');
  const get = !!f && (f.getAttribute('method') || 'get').toLowerCase() === 'get' && !f.querySelector('input[type=password]');
  const submits = !!f && ((g === 'button' && (t === '' || t === 'submit')) || (g === 'input' && (t === 'submit' || t === 'image')));
  return {tag: g, type: t, text: (c.innerText || c.value || c.getAttribute('aria-label') || c.title || '').trim().slice(0, 80),
          href: c.href || '', submits, get, form: !!f, password: t === 'password',
          card: /^cc-/.test(c.getAttribute('autocomplete') || ''), editable: g === 'textarea' || !!c.isContentEditable,
          formtext: f ? [...f.querySelectorAll('button,input[type=submit]')].map(b => b.innerText || b.value).join(' ').slice(0, 80) : ''};
}"""


class Browser:
    """One headless browser, one tab. Use as a context manager."""

    def __init__(self, exe: str | None = None, timeout: float = 20.0, check=None):
        self.exe = (shutil.which(exe) if exe else find_chrome()) if os.name != "nt" else None
        if not self.exe:
            raise BrowserError("no Chrome or Chromium on this computer")
        self.timeout = timeout
        self.check = check  # (tests: the proxy's check)
        self.proc: subprocess.Popen | None = None
        self.profile = ""
        self.proxy: _Proxy | None = None
        self.sid = ""
        self._id = 0
        self._wlock = threading.Lock()
        self._cv = threading.Condition()
        self._replies: dict[int, dict] = {}
        self._loaded = threading.Event()
        self._dead = False
        self._to = self._from = -1
        self.downloads: list[str] = []

    @property
    def refused(self) -> list[str]:
        return self.proxy.refused if self.proxy else []

    # ── life ────────────────────────────────────────────────────────────────
    def __enter__(self) -> "Browser":
        self.start()
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def start(self) -> None:
        _LIVE.add(self)
        try:
            self._start()
        except BaseException:
            self.close()
            raise

    def _start(self) -> None:
        self.proxy = _Proxy(self.check)
        self.profile = tempfile.mkdtemp(prefix="hearth-browser-")
        os.chmod(self.profile, 0o700)
        argv = [self.exe, "--headless=new", f"--user-data-dir={self.profile}", "--remote-debugging-pipe",
                f"--proxy-server=http://127.0.0.1:{self.proxy.port}", "--proxy-bypass-list=<-loopback>",
                # (names are the proxy's to resolve; the browser connects only to it)
                "--host-resolver-rules=MAP * ~NOTFOUND , EXCLUDE 127.0.0.1",
                "--force-webrtc-ip-handling-policy=disable_non_proxied_udp",
                "--webrtc-ip-handling-policy=disable_non_proxied_udp", "--disable-quic", "--dns-prefetch-disable",
                "--no-first-run", "--no-default-browser-check", "--disable-extensions", "--disable-sync",
                "--disable-background-networking", "--disable-component-update", "--disable-default-apps",
                "--disable-features=MediaRouter,OptimizationHints,Translate,AutofillServerCommunication",
                "--password-store=basic", "--use-mock-keychain", "--mute-audio", "--deny-permission-prompts",
                f"--window-size={WIDTH},{HEIGHT}", "about:blank"]
        to_r, to_w = os.pipe()      # we write commands, it reads them on fd 3
        from_r, from_w = os.pipe()  # it writes answers on fd 4

        # (a step that puts the pipes on 3 and 4, where Chrome looks, and becomes Chrome; from
        # fds above 9 first, so neither end is written over by the other's move)
        import fcntl
        hi_r, hi_w = fcntl.fcntl(to_r, fcntl.F_DUPFD, 10), fcntl.fcntl(from_w, fcntl.F_DUPFD, 10)
        os.close(to_r)
        os.close(from_w)
        step = ("import os, sys; a, b = int(sys.argv[1]), int(sys.argv[2]); os.dup2(a, 3); os.dup2(b, 4); "
                "os.close(a); os.close(b); os.execv(sys.argv[3], sys.argv[3:])")
        try:
            self.proc = subprocess.Popen([sys.executable, "-I", "-c", step, str(hi_r), str(hi_w), *argv],
                                         stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                         start_new_session=True, pass_fds=(hi_r, hi_w))
        finally:
            os.close(hi_r)
            os.close(hi_w)
        self._to, self._from = to_w, from_r
        threading.Thread(target=self._read, daemon=True).start()
        end, page = time.monotonic() + self.timeout, None
        while page is None:
            if time.monotonic() > end or self._dead:
                raise BrowserError("the browser didn't start")
            page = next((t for t in self.call("Target.getTargets", session=False).get("targetInfos", [])
                         if t.get("type") == "page"), None)
            if page is None:
                time.sleep(0.1)
        self.sid = self.call("Target.attachToTarget", {"targetId": page["targetId"], "flatten": True}, session=False)["sessionId"]
        self.call("Page.enable")
        self.call("Runtime.enable")
        with contextlib.suppress(BrowserError):
            self.call("Browser.setDownloadBehavior", {"behavior": "deny", "eventsEnabled": True}, session=False)
        self.call("Emulation.setDeviceMetricsOverride", {"width": WIDTH, "height": HEIGHT, "deviceScaleFactor": 1, "mobile": False})

    def close(self) -> None:
        _LIVE.discard(self)
        if self.proc is not None and self.proc.poll() is None:
            with contextlib.suppress(OSError):
                os.killpg(self.proc.pid, 15)
            try:
                self.proc.wait(5)
            except subprocess.TimeoutExpired:
                with contextlib.suppress(OSError):
                    os.killpg(self.proc.pid, 9)
                with contextlib.suppress(subprocess.TimeoutExpired):
                    self.proc.wait(5)
        self.proc = None
        for fd in (self._to, self._from):
            if fd >= 0:
                with contextlib.suppress(OSError):
                    os.close(fd)
        self._to = self._from = -1
        if self.proxy is not None:
            self.proxy.close()
        if self.profile:
            shutil.rmtree(self.profile, ignore_errors=True)
            self.profile = ""

    # ── protocol ────────────────────────────────────────────────────────────
    def _read(self) -> None:
        """Everything the browser says, as it says it (it never waits on us)."""
        buf, fd = b"", self._from
        try:
            while True:
                got = os.read(fd, 1 << 20)
                if not got:
                    break
                buf += got
                while b"\0" in buf:
                    raw, buf = buf.split(b"\0", 1)
                    try:
                        m = json.loads(raw)
                    except ValueError:
                        continue
                    if "id" in m:
                        with self._cv:
                            self._replies[m["id"]] = m
                            self._cv.notify_all()
                    else:
                        with contextlib.suppress(BrowserError):
                            self._event(m)
        except OSError:
            pass
        with self._cv:
            self._dead = True
            self._cv.notify_all()

    def _event(self, m: dict) -> None:
        meth, p = m.get("method"), m.get("params") or {}
        if meth == "Page.loadEventFired" and m.get("sessionId") == self.sid:
            self._loaded.set()
        elif meth in ("Page.downloadWillBegin", "Browser.downloadWillBegin"):
            self.downloads.append(p.get("url", "")[:200])
        elif meth == "Page.javascriptDialogOpening":  # (nobody to answer it: dismissed)
            self._send("Page.handleJavaScriptDialog", {"accept": False}, m.get("sessionId", ""))

    def _send(self, method: str, params: dict | None = None, sid: str = "") -> int:
        with self._wlock:
            if self._to < 0:
                raise BrowserError("the browser isn't running")
            self._id += 1
            msg = {"id": self._id, "method": method, "params": params or {}, **({"sessionId": sid} if sid else {})}
            data = json.dumps(msg).encode() + b"\0"
            try:
                while data:
                    data = data[os.write(self._to, data):]
            except OSError as e:
                raise BrowserError(f"the browser stopped: {e}") from e
            return self._id

    def call(self, method: str, params: dict | None = None, timeout: float | None = None, session: bool = True) -> dict:
        i = self._send(method, params, self.sid if session else "")
        end = time.monotonic() + (timeout or self.timeout)
        with self._cv:
            while i not in self._replies:
                left = end - time.monotonic()
                if self._dead:
                    raise BrowserError("the browser stopped")
                if left <= 0:
                    raise BrowserError(f"{method}: no answer")
                self._cv.wait(left)
            m = self._replies.pop(i)
        if "error" in m:
            raise BrowserError(f"{method}: {m['error'].get('message')}")
        return m.get("result") or {}

    def _settle(self, timeout: float = 10.0) -> None:
        """Until the page has loaded (or `timeout`), then a moment for what it draws."""
        self._loaded.wait(timeout)
        time.sleep(0.4)

    def js(self, expr: str):
        r = self.call("Runtime.evaluate", {"expression": expr, "returnByValue": True, "awaitPromise": True})
        if r.get("exceptionDetails"):
            raise BrowserError("the page's script failed")
        return (r.get("result") or {}).get("value")

    # ── what the helper does ────────────────────────────────────────────────
    def open(self, url: str) -> str:
        url = url.strip()
        if not re.match(r"^[a-z][a-z0-9+.-]*:", url, re.I):
            url = "https://" + url
        if self.check is None and (why := allowed(url)):
            return f"ERROR: {why}"
        if urlparse(url).scheme not in ("http", "https"):
            return "ERROR: only http and https addresses"
        self._loaded.clear()
        r = self.call("Page.navigate", {"url": url})
        if r.get("errorText"):
            return f"ERROR: {r['errorText']}" + (f" ({self.refused[-1]})" if self.refused else "")
        self._settle()
        return f"opened {self.where()}"

    def where(self) -> str:
        return str(self.js("location.href") or "")

    def title(self) -> str:
        return str(self.js("document.title.slice(0, 120)") or "")

    def shot(self) -> str:
        """The page as you'd see it: a JPEG data: URL, WIDTH × HEIGHT."""
        r = self.call("Page.captureScreenshot", {"format": "jpeg", "quality": 70})
        return "data:image/jpeg;base64," + r["data"]

    def text(self, limit: int = 12000) -> str:
        t = self.js("document.body ? document.body.innerText : ''") or ""
        t = re.sub(r"\n{3,}", "\n\n", t).strip()
        return t[:limit] + ("\n[… more on the page: scroll, or read again after]" if len(t) > limit else "")

    def find(self, text: str) -> dict | None:
        """The visible control whose words (text, label, placeholder, value) are `text`: its centre."""
        js = """((want) => {
          want = want.trim().toLowerCase(); let best = null;
          for (const c of document.querySelectorAll('a,button,input,select,textarea,summary,label,[role=button],[role=link],[role=tab],[role=menuitem],[contenteditable=true]')) {
            const r = c.getBoundingClientRect();
            if (r.width < 2 || r.height < 2 || r.bottom < 0 || r.top > innerHeight || r.right < 0 || r.left > innerWidth) continue;
            const s = getComputedStyle(c); if (s.visibility === 'hidden' || s.display === 'none') continue;
            const words = [c.innerText, c.value, c.getAttribute('aria-label'), c.placeholder, c.title, c.name,
                           c.labels && c.labels[0] && c.labels[0].innerText].filter(Boolean).map(w => String(w).trim().toLowerCase());
            const score = words.includes(want) ? 2 : words.some(w => w.includes(want)) ? 1 : 0;
            if (score > (best ? best.score : 0)) best = {score, x: Math.round(r.left + r.width / 2), y: Math.round(r.top + r.height / 2)};
            if (score === 2) break;
          }
          return best;
        })(""" + json.dumps(text) + ")"
        return self.js(js)

    def at(self, x: int, y: int) -> dict:
        """What is under (x, y), through shadow roots: the control a click there would work."""
        return self.js(f"""(() => {{ {_DESCRIBE}
          let e = document.elementFromPoint({int(x)}, {int(y)});
          while (e && e.shadowRoot) {{ const i = e.shadowRoot.elementFromPoint({int(x)}, {int(y)}); if (!i || i === e) break; e = i; }}
          return __d(e); }})()""") or {}

    def focused(self) -> dict:
        return self.js(f"""(() => {{ {_DESCRIBE}
          let c = document.activeElement;
          while (c && c.shadowRoot && c.shadowRoot.activeElement) c = c.shadowRoot.activeElement;
          return c && c !== document.body ? __d(c) : {{}}; }})()""") or {}

    def click(self, x: int, y: int) -> str:
        x, y = max(0, min(WIDTH - 1, int(x))), max(0, min(HEIGHT - 1, int(y)))
        before = self.where()
        self._loaded.clear()
        for kind in ("mouseMoved", "mousePressed", "mouseReleased"):
            self.call("Input.dispatchMouseEvent", {"type": kind, "x": x, "y": y, "button": "left", "clickCount": 1})
        time.sleep(0.3)
        after = self.where()
        if after != before:
            self._settle(4.0)
            after = self.where()
        return f"clicked ({x}, {y})" + (f"; now at {after}" if after != before else "")

    def type(self, text: str) -> str:
        self.call("Input.insertText", {"text": text})
        time.sleep(0.3)
        return f"typed {len(text)} characters"

    _KEYS = {"enter": ("Enter", 13, "\r"), "tab": ("Tab", 9, ""), "escape": ("Escape", 27, ""), "backspace": ("Backspace", 8, ""),
             "arrowdown": ("ArrowDown", 40, ""), "arrowup": ("ArrowUp", 38, ""), "arrowleft": ("ArrowLeft", 37, ""),
             "arrowright": ("ArrowRight", 39, ""), "pagedown": ("PageDown", 34, ""), "pageup": ("PageUp", 33, ""),
             "home": ("Home", 36, ""), "end": ("End", 35, "")}

    def key(self, name: str) -> str:
        k = self._KEYS.get(re.sub(r"[\s_-]", "", name.lower()))
        if k is None:
            return f"ERROR: keys: {', '.join(sorted(self._KEYS))}"
        key, code, text = k
        before = self.where()
        self._loaded.clear()
        self.call("Input.dispatchKeyEvent", {"type": "keyDown", "key": key, "windowsVirtualKeyCode": code, **({"text": text} if text else {})})
        self.call("Input.dispatchKeyEvent", {"type": "keyUp", "key": key, "windowsVirtualKeyCode": code})
        time.sleep(0.4)
        if self.where() != before:
            self._settle(4.0)
        return f"pressed {key}"

    def scroll(self, dy: int) -> str:
        self.call("Input.dispatchMouseEvent", {"type": "mouseWheel", "x": WIDTH // 2, "y": HEIGHT // 2, "deltaX": 0, "deltaY": int(dy)})
        time.sleep(0.4)
        return f"scrolled {'down' if dy > 0 else 'up'}"

    def back(self) -> str:
        self._loaded.clear()
        self.js("history.back()")
        self._settle(4.0)
        return f"back; now at {self.where()}"


def acts(what: dict, key: str = "") -> str:
    """'' when a click on (or Enter in) `what` is browsing; else what it would do for the person."""
    if what.get("frame"):  # (inside another site's frame: payment and comment widgets live there; nothing to read)
        return f"use something inside an embedded frame ({what.get('text') or 'another site'})"
    words = " ".join(str(what.get(k) or "") for k in ("text", "href"))
    if key == "enter":
        if what.get("editable"):
            return "send what was typed (Enter in a text box)"
        if what.get("form") and not what.get("get"):
            return "send a form" + (f" ({what.get('formtext')})" if what.get("formtext") else "")
    elif what.get("submits") and not what.get("get"):
        return "send a form" + (f" ({what.get('text')})" if what.get("text") else "")
    if (key != "enter" or what.get("tag") in ("button", "a", "input")) and _ACTS.search(words):
        return f"press “{(what.get('text') or words)[:60]}”"
    return ""

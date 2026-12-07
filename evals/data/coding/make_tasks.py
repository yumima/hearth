"""Writes the coding tasks: each a small repo (repo/), the request (task.md),
tests the agent never sees (hidden/), and a reference solution (solution/,
files that replace the repo's) the self-check proves the tests with."""
import json, shutil, textwrap
from pathlib import Path

HERE = Path(__file__).resolve().parent
T = {}

def task(tid, prompt, repo, hidden, solution):
    T[tid] = (prompt, repo, hidden, solution)

D = textwrap.dedent

task("trailing-commas",
 "jsonfix.py has a stub drop_trailing_commas. Implement it as its docstring says.",
 {"jsonfix.py": D('''
    def drop_trailing_commas(text: str) -> str:
        """Remove a comma that comes right before } or ] (spaces and newlines
        may sit between them), so json.loads accepts the text. Commas inside
        double-quoted strings are never touched (a backslash escapes a quote)."""
        raise NotImplementedError
    ''')},
 {"test_hidden.py": D('''
    import json
    from jsonfix import drop_trailing_commas as d
    def test_object(): assert json.loads(d('{"a": 1,}')) == {"a": 1}
    def test_array_newline(): assert json.loads(d('[1, 2,\\n ]')) == [1, 2]
    def test_nested(): assert json.loads(d('{"a": [1,], "b": {"c": 2,},}')) == {"a": [1], "b": {"c": 2}}
    def test_string_kept(): assert json.loads(d('{"code": "f(a,)", "x": [1,],}')) == {"code": "f(a,)", "x": [1]}
    def test_escaped_quote(): assert json.loads(d('{"s": "say \\\\"hi,]\\\\"", }')) == {"s": 'say "hi,]"'}
    def test_untouched(): assert d('{"a": 1, "b": 2}') == '{"a": 1, "b": 2}'
    ''')},
 {"jsonfix.py": D('''
    def drop_trailing_commas(text: str) -> str:
        out, in_str, i = [], False, 0
        while i < len(text):
            c = text[i]
            if in_str:
                out.append(c)
                if c == "\\\\" and i + 1 < len(text):
                    out.append(text[i + 1]); i += 1
                elif c == '"':
                    in_str = False
            elif c == '"':
                in_str = True; out.append(c)
            elif c == ",":
                j = i + 1
                while j < len(text) and text[j] in " \\t\\r\\n":
                    j += 1
                if j >= len(text) or text[j] not in "}]":
                    out.append(c)
            else:
                out.append(c)
            i += 1
        return "".join(out)
    ''')})

task("page-limit",
 "Users report that fetch_limit lets a caller ask for more characters than the configured maximum. Fix it; keep the rest of its behaviour.",
 {"limits.py": D('''
    from dataclasses import dataclass

    @dataclass
    class Config:
        max_chars: int = 20000

    def fetch_limit(asked: int, cfg: Config) -> int:
        """How many characters to fetch: what was asked for, or the configured
        maximum when nothing (0 or less) was asked."""
        if asked > 0:
            return asked
        return cfg.max_chars
    '''), "test_limits.py": D('''
    from limits import Config, fetch_limit
    def test_default(): assert fetch_limit(0, Config()) == 20000
    ''')},
 {"test_hidden.py": D('''
    from limits import Config, fetch_limit
    c = Config(max_chars=1000)
    def test_less(): assert fetch_limit(50, c) == 50
    def test_more_is_capped(): assert fetch_limit(10**6, c) == 1000
    def test_none(): assert fetch_limit(0, c) == 1000 and fetch_limit(-3, c) == 1000
    ''')},
 {"limits.py": D('''
    from dataclasses import dataclass

    @dataclass
    class Config:
        max_chars: int = 20000

    def fetch_limit(asked: int, cfg: Config) -> int:
        if asked > 0:
            return min(asked, cfg.max_chars)
        return cfg.max_chars
    ''')})

task("token-estimate",
 "Implement estimate_tokens in tokens.py following its docstring.",
 {"tokens.py": D('''
    def estimate_tokens(text: str) -> int:
        """Tokens in text without a tokenizer: every 4 ASCII characters count
        as one token (rounded down), every non-ASCII character counts as one
        token, plus 1 for the message. "" is 1."""
        raise NotImplementedError
    ''')},
 {"test_hidden.py": D('''
    from tokens import estimate_tokens as e
    def test_empty(): assert e("") == 1
    def test_ascii(): assert e("a" * 400) == 101 and e("abc") == 1
    def test_cjk(): assert e("日本語") == 4
    def test_mixed(): assert e("abcd日本") == 4
    ''')},
 {"tokens.py": D('''
    def estimate_tokens(text: str) -> int:
        a = sum(1 for c in text if ord(c) < 128)
        return a // 4 + (len(text) - a) + 1
    ''')})

task("history-fit",
 "fit() in history.py drops system messages when it trims a long chat. It must keep every system message (first, in their order) and still keep the newest turns that fit. Fix it.",
 {"history.py": D('''
    def cost(m: dict) -> int:
        return len(m["content"]) // 4 + 4

    def fit(messages: list[dict], budget: int) -> list[dict]:
        """The newest messages whose cost fits in budget, starting at a user
        message. System messages always kept, first, in their order."""
        out, left = [], budget
        for m in reversed(messages):
            left -= cost(m)
            if left < 0:
                break
            out.insert(0, m)
        while out and out[0]["role"] != "user":
            out.pop(0)
        return out
    ''')},
 {"test_hidden.py": D('''
    from history import fit
    def U(t): return {"role": "user", "content": t}
    def A(t): return {"role": "assistant", "content": t}
    S1, S2 = {"role": "system", "content": "be kind"}, {"role": "system", "content": "be brief"}
    def test_keeps_systems():
        msgs = [S1, U("x" * 400), A("y" * 400), S2, U("q"), A("a")]
        out = fit(msgs, 60)
        assert out[:2] == [S1, S2] and out[-2:] == [U("q"), A("a")] and U("x" * 400) not in out
    def test_all_fit():
        msgs = [S1, U("a"), A("b")]
        assert fit(msgs, 10**6) == msgs
    def test_starts_at_user():
        msgs = [S1, U("x" * 40), A("y" * 400), U("q"), A("a")]
        out = fit(msgs, 40)
        assert out == [S1, U("q"), A("a")]
    ''')},
 {"history.py": D('''
    def cost(m: dict) -> int:
        return len(m["content"]) // 4 + 4

    def fit(messages: list[dict], budget: int) -> list[dict]:
        system = [m for m in messages if m["role"] == "system"]
        rest = [m for m in messages if m["role"] != "system"]
        left = budget - sum(cost(m) for m in system)
        out = []
        for m in reversed(rest):
            left -= cost(m)
            if left < 0:
                break
            out.insert(0, m)
        while out and out[0]["role"] != "user":
            out.pop(0)
        return system + out
    ''')})

task("ip-guard",
 "is_blocked in netguard.py can be bypassed with an IPv4-mapped IPv6 address like ::ffff:127.0.0.1. Fix it so such addresses are judged as the IPv4 address they carry.",
 {"netguard.py": D('''
    import ipaddress

    BLOCKED = [ipaddress.ip_network(n) for n in (
        "0.0.0.0/8", "10.0.0.0/8", "127.0.0.0/8", "169.254.0.0/16", "172.16.0.0/12", "192.168.0.0/16",
        "224.0.0.0/4", "::1/128", "::/128", "fc00::/7", "fe80::/10", "ff00::/8")]

    def is_blocked(addr: str) -> bool:
        """True for an address a fetch must not reach (in a BLOCKED network)."""
        ip = ipaddress.ip_address(addr)
        return any(ip in net for net in BLOCKED)
    ''')},
 {"test_hidden.py": D('''
    from netguard import is_blocked
    def test_public(): assert not is_blocked("93.184.216.34") and not is_blocked("2606:4700::1111")
    def test_private(): assert is_blocked("10.0.0.1") and is_blocked("127.0.0.1") and is_blocked("::1")
    def test_mapped(): assert is_blocked("::ffff:127.0.0.1") and is_blocked("::ffff:192.168.1.1")
    def test_mapped_public(): assert not is_blocked("::ffff:93.184.216.34")
    ''')},
 {"netguard.py": D('''
    import ipaddress

    BLOCKED = [ipaddress.ip_network(n) for n in (
        "0.0.0.0/8", "10.0.0.0/8", "127.0.0.0/8", "169.254.0.0/16", "172.16.0.0/12", "192.168.0.0/16",
        "224.0.0.0/4", "::1/128", "::/128", "fc00::/7", "fe80::/10", "ff00::/8")]

    def is_blocked(addr: str) -> bool:
        ip = ipaddress.ip_address(addr)
        if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped:
            ip = ip.ipv4_mapped
        return any(ip in net for net in BLOCKED)
    ''')})

task("backoff",
 "Add retries to get_with_retry in client.py: on a ConnectionError retry up to `retries` times, sleeping base * 2**attempt seconds (capped at `cap`) between tries via the injected sleep function. Re-raise the last error when all tries fail. Don't retry other exceptions.",
 {"client.py": D('''
    import time

    def get_with_retry(fetch, retries: int = 3, base: float = 0.5, cap: float = 4.0, sleep=time.sleep):
        """Call fetch() and return its result."""
        return fetch()
    ''')},
 {"test_hidden.py": D('''
    import pytest
    from client import get_with_retry
    def flaky(n, exc=ConnectionError):
        calls = []
        def f():
            calls.append(1)
            if len(calls) <= n:
                raise exc("x")
            return "ok"
        return f, calls
    def test_succeeds_after_two():
        f, calls = flaky(2); slept = []
        assert get_with_retry(f, sleep=slept.append) == "ok" and len(calls) == 3 and slept == [0.5, 1.0]
    def test_gives_up():
        f, calls = flaky(9); slept = []
        with pytest.raises(ConnectionError):
            get_with_retry(f, retries=3, sleep=slept.append)
        assert len(calls) == 4 and slept == [0.5, 1.0, 2.0]
    def test_cap():
        f, _ = flaky(9); slept = []
        with pytest.raises(ConnectionError):
            get_with_retry(f, retries=5, base=1, cap=3, sleep=slept.append)
        assert slept == [1, 2, 3, 3, 3]
    def test_other_errors_not_retried():
        f, calls = flaky(1, ValueError)
        with pytest.raises(ValueError):
            get_with_retry(f, sleep=lambda s: None)
        assert len(calls) == 1
    ''')},
 {"client.py": D('''
    import time

    def get_with_retry(fetch, retries: int = 3, base: float = 0.5, cap: float = 4.0, sleep=time.sleep):
        for attempt in range(retries + 1):
            try:
                return fetch()
            except ConnectionError:
                if attempt == retries:
                    raise
                sleep(min(cap, base * 2 ** attempt))
    ''')})

task("pagination",
 "report.py's page() skips an item between pages and the last page is sometimes missing. Fix the pagination (pages are numbered from 1).",
 {"report.py": D('''
    import math

    def page(items: list, n: int, size: int = 10) -> list:
        """Items on page n (from 1) of pages of `size`."""
        start = n * size + 1
        return items[start:start + size]

    def page_count(items: list, size: int = 10) -> int:
        return len(items) // size
    ''')},
 {"test_hidden.py": D('''
    from report import page, page_count
    items = list(range(25))
    def test_pages(): assert page(items, 1) == list(range(10)) and page(items, 2) == list(range(10, 20)) and page(items, 3) == [20, 21, 22, 23, 24]
    def test_count(): assert page_count(items) == 3 and page_count([]) == 0 and page_count(list(range(20))) == 2
    def test_beyond(): assert page(items, 4) == []
    ''')},
 {"report.py": D('''
    import math

    def page(items: list, n: int, size: int = 10) -> list:
        start = (n - 1) * size
        return items[start:start + size]

    def page_count(items: list, size: int = 10) -> int:
        return math.ceil(len(items) / size)
    ''')})

task("deep-merge",
 "merge() in settings.py changes the defaults dict it is given, so a second call sees the first call's overrides. Make it leave its inputs unchanged, and return a result that shares no nested dict or list with them; behaviour otherwise as documented.",
 {"settings.py": D('''
    def merge(defaults: dict, override: dict) -> dict:
        """defaults with override laid over it: nested dicts merge, anything
        else (lists included) is replaced."""
        out = defaults
        for k, v in override.items():
            if isinstance(v, dict) and isinstance(out.get(k), dict):
                out[k] = merge(out[k], v)
            else:
                out[k] = v
        return out
    ''')},
 {"test_hidden.py": D('''
    import copy
    from settings import merge
    D = {"a": 1, "n": {"x": 1, "y": [1, 2]}, "l": [1]}
    def test_merge():
        assert merge(D, {"n": {"x": 2}, "l": [9]}) == {"a": 1, "n": {"x": 2, "y": [1, 2]}, "l": [9]}
    def test_inputs_untouched():
        d, o = copy.deepcopy(D), {"n": {"x": 5}}
        merge(d, o); merge(d, {"a": 3})
        assert d == D and o == {"n": {"x": 5}}
    def test_independent_results():
        r = merge(D, {})
        r["n"]["x"] = 99
        assert D["n"]["x"] == 1
    ''')},
 {"settings.py": D('''
    import copy

    def merge(defaults: dict, override: dict) -> dict:
        out = copy.deepcopy(defaults)
        for k, v in override.items():
            if isinstance(v, dict) and isinstance(out.get(k), dict):
                out[k] = merge(out[k], v)
            else:
                out[k] = copy.deepcopy(v)
        return out
    ''')})

task("cli-json",
 "Add a --json flag to the `list` command in tool.py: it prints the items as a JSON array of objects with keys name and size (instead of the text lines). Keep the text output as it is without the flag.",
 {"tool.py": D('''
    import argparse
    import sys

    ITEMS = [("alpha", 3), ("beta", 12), ("gamma", 7)]

    def main(argv=None) -> int:
        ap = argparse.ArgumentParser(prog="tool")
        sub = ap.add_subparsers(dest="cmd", required=True)
        sub.add_parser("list")
        a = ap.parse_args(argv)
        if a.cmd == "list":
            for name, size in ITEMS:
                print(f"{name:10s} {size}")
        return 0

    if __name__ == "__main__":
        sys.exit(main())
    ''')},
 {"test_hidden.py": D('''
    import json
    from tool import main
    def test_json(capsys):
        assert main(["list", "--json"]) == 0
        assert json.loads(capsys.readouterr().out) == [{"name": "alpha", "size": 3}, {"name": "beta", "size": 12}, {"name": "gamma", "size": 7}]
    def test_text(capsys):
        main(["list"])
        assert capsys.readouterr().out.splitlines()[1].split() == ["beta", "12"]
    ''')},
 {"tool.py": D('''
    import argparse
    import json
    import sys

    ITEMS = [("alpha", 3), ("beta", 12), ("gamma", 7)]

    def main(argv=None) -> int:
        ap = argparse.ArgumentParser(prog="tool")
        sub = ap.add_subparsers(dest="cmd", required=True)
        p = sub.add_parser("list")
        p.add_argument("--json", action="store_true")
        a = ap.parse_args(argv)
        if a.cmd == "list":
            if a.json:
                print(json.dumps([{"name": n, "size": s} for n, s in ITEMS]))
            else:
                for name, size in ITEMS:
                    print(f"{name:10s} {size}")
        return 0

    if __name__ == "__main__":
        sys.exit(main())
    ''')})

task("ttl-cache",
 "Implement TTLCache in cache.py (see its docstring). Use the injected clock for time.",
 {"cache.py": D('''
    import time

    class TTLCache:
        """A mapping whose entries expire `ttl` seconds after they were set.
        get(key, default=None) returns default for a missing or expired key
        (and forgets an expired one); set(key, value); len() counts only live
        entries. At most `maxsize` entries: setting a new key when full drops
        the oldest-set one."""

        def __init__(self, ttl: float, maxsize: int = 128, clock=time.monotonic):
            raise NotImplementedError
    ''')},
 {"test_hidden.py": D('''
    from cache import TTLCache
    class Clock:
        t = 0.0
        def __call__(self): return self.t
    def test_expiry():
        c = Clock(); m = TTLCache(10, clock=c)
        m.set("a", 1); c.t = 9.9
        assert m.get("a") == 1
        c.t = 10.1
        assert m.get("a") is None and m.get("a", 5) == 5 and len(m) == 0
    def test_maxsize():
        c = Clock(); m = TTLCache(100, maxsize=2, clock=c)
        m.set("a", 1); m.set("b", 2); m.set("c", 3)
        assert m.get("a") is None and m.get("b") == 2 and m.get("c") == 3
    def test_reset_on_set():
        c = Clock(); m = TTLCache(10, clock=c)
        m.set("a", 1); c.t = 8; m.set("a", 2); c.t = 15
        assert m.get("a") == 2
    def test_len_live_only():
        c = Clock(); m = TTLCache(10, clock=c)
        m.set("a", 1); c.t = 5; m.set("b", 2); c.t = 12
        assert len(m) == 1
    ''')},
 {"cache.py": D('''
    import time
    from collections import OrderedDict

    class TTLCache:
        def __init__(self, ttl: float, maxsize: int = 128, clock=time.monotonic):
            self.ttl, self.maxsize, self.clock = ttl, maxsize, clock
            self._d = OrderedDict()

        def set(self, key, value):
            self._d.pop(key, None)
            if len(self._d) >= self.maxsize:
                self._d.popitem(last=False)
            self._d[key] = (self.clock() + self.ttl, value)

        def get(self, key, default=None):
            e = self._d.get(key)
            if e is None:
                return default
            if self.clock() >= e[0]:
                del self._d[key]
                return default
            return e[1]

        def __len__(self):
            now = self.clock()
            return sum(1 for exp, _ in self._d.values() if exp > now)
    ''')})

task("md-table",
 "render_table in mdtable.py misaligns columns when a cell is wider than its header. Fix it so every column is as wide as its widest cell (header included).",
 {"mdtable.py": D('''
    def render_table(header: list[str], rows: list[list[str]]) -> str:
        """A Markdown table, each column padded to the width of its widest cell."""
        widths = [len(h) for h in header]
        line = lambda cells: "| " + " | ".join(c.ljust(w) for c, w in zip(cells, widths)) + " |"
        out = [line(header), "|" + "|".join("-" * (w + 2) for w in widths) + "|"]
        out += [line(r) for r in rows]
        return "\\n".join(out)
    ''')},
 {"test_hidden.py": D('''
    from mdtable import render_table
    def test_widths():
        t = render_table(["a", "bb"], [["long cell", "x"], ["y", "zz"]]).splitlines()
        assert len({len(l) for l in t}) == 1
        assert t[0] == "| a         | bb |" and t[2] == "| long cell | x  |"
    def test_header_wider():
        t = render_table(["header"], [["x"]]).splitlines()
        assert t == ["| header |", "|--------|", "| x      |"]
    ''')},
 {"mdtable.py": D('''
    def render_table(header: list[str], rows: list[list[str]]) -> str:
        widths = [max([len(h)] + [len(r[i]) for r in rows]) for i, h in enumerate(header)]
        line = lambda cells: "| " + " | ".join(c.ljust(w) for c, w in zip(cells, widths)) + " |"
        out = [line(header), "|" + "|".join("-" * (w + 2) for w in widths) + "|"]
        out += [line(r) for r in rows]
        return "\\n".join(out)
    ''')})

task("relative-dates",
 "Implement ago() in when.py as its docstring describes.",
 {"when.py": D('''
    from datetime import datetime

    def ago(then: datetime, now: datetime) -> str:
        """How long ago `then` was: "just now" under a minute; "1 minute ago",
        "N minutes ago" under an hour; "1 hour ago", "N hours ago" under a day;
        "yesterday" for 1 day; "N days ago" under 30 days; else the date as
        YYYY-MM-DD. Whole units, rounded down."""
        raise NotImplementedError
    ''')},
 {"test_hidden.py": D('''
    from datetime import datetime, timedelta
    from when import ago
    N = datetime(2026, 12, 7, 12, 0, 0)
    def t(**k): return ago(N - timedelta(**k), N)
    def test_units():
        assert t(seconds=30) == "just now" and t(minutes=1) == "1 minute ago" and t(minutes=59, seconds=59) == "59 minutes ago"
        assert t(hours=1) == "1 hour ago" and t(hours=23) == "23 hours ago" and t(days=1) == "yesterday"
        assert t(days=29) == "29 days ago" and t(days=30) == "2026-11-07"
    ''')},
 {"when.py": D('''
    from datetime import datetime

    def ago(then: datetime, now: datetime) -> str:
        s = int((now - then).total_seconds())
        if s < 60:
            return "just now"
        if s < 3600:
            m = s // 60
            return "1 minute ago" if m == 1 else f"{m} minutes ago"
        if s < 86400:
            h = s // 3600
            return "1 hour ago" if h == 1 else f"{h} hours ago"
        d = s // 86400
        if d == 1:
            return "yesterday"
        if d < 30:
            return f"{d} days ago"
        return then.strftime("%Y-%m-%d")
    ''')})

task("rename",
 "Rename the function get_usr to get_user everywhere in the package (definition and every caller). Keep get_usr working as an alias so old code doesn't break.",
 {"app/__init__.py": "", "app/users.py": D('''
    USERS = {1: "ana", 2: "bo"}

    def get_usr(uid: int) -> str:
        return USERS[uid]
    '''), "app/views.py": D('''
    from .users import get_usr

    def greet(uid: int) -> str:
        return f"Hello, {get_usr(uid)}!"
    '''), "app/admin.py": D('''
    from . import users

    def label(uid: int) -> str:
        return users.get_usr(uid).upper()
    ''')},
 {"test_hidden.py": D('''
    import pathlib
    from app import users, views, admin
    def test_new_name(): assert users.get_user(1) == "ana" and views.greet(2) == "Hello, bo!" and admin.label(1) == "ANA"
    def test_alias(): assert users.get_usr(2) == "bo"
    def test_callers_use_new_name():
        for f in ("views.py", "admin.py"):
            assert "get_usr" not in pathlib.Path("app", f).read_text()
    ''')},
 {"app/users.py": D('''
    USERS = {1: "ana", 2: "bo"}

    def get_user(uid: int) -> str:
        return USERS[uid]

    get_usr = get_user
    '''), "app/views.py": D('''
    from .users import get_user

    def greet(uid: int) -> str:
        return f"Hello, {get_user(uid)}!"
    '''), "app/admin.py": D('''
    from . import users

    def label(uid: int) -> str:
        return users.get_user(uid).upper()
    ''')})

task("sqlite-migrate",
 "store.py's open_db must also work on databases made by older versions, whose notes table has no `pinned` column. Add a migration in open_db that adds pinned (INTEGER, default 0) when it is missing; running it twice must be harmless.",
 {"store.py": D('''
    import sqlite3

    def open_db(path: str) -> sqlite3.Connection:
        con = sqlite3.connect(path)
        con.execute("CREATE TABLE IF NOT EXISTS notes(id INTEGER PRIMARY KEY, text TEXT, pinned INTEGER DEFAULT 0)")
        return con

    def pin(con, note_id: int) -> None:
        con.execute("UPDATE notes SET pinned=1 WHERE id=?", (note_id,))
        con.commit()

    def pinned(con) -> list[str]:
        return [r[0] for r in con.execute("SELECT text FROM notes WHERE pinned=1 ORDER BY id")]
    ''')},
 {"test_hidden.py": D('''
    import sqlite3
    from store import open_db, pin, pinned
    def test_old_db(tmp_path):
        p = str(tmp_path / "old.db")
        c = sqlite3.connect(p); c.execute("CREATE TABLE notes(id INTEGER PRIMARY KEY, text TEXT)")
        c.execute("INSERT INTO notes(text) VALUES ('a'), ('b')"); c.commit(); c.close()
        con = open_db(p); pin(con, 2)
        assert pinned(con) == ["b"]
        con.close(); con = open_db(p)
        assert pinned(con) == ["b"]
    def test_new_db(tmp_path):
        con = open_db(str(tmp_path / "n.db")); con.execute("INSERT INTO notes(text) VALUES ('x')"); pin(con, 1)
        assert pinned(con) == ["x"]
    ''')},
 {"store.py": D('''
    import sqlite3

    def open_db(path: str) -> sqlite3.Connection:
        con = sqlite3.connect(path)
        con.execute("CREATE TABLE IF NOT EXISTS notes(id INTEGER PRIMARY KEY, text TEXT, pinned INTEGER DEFAULT 0)")
        cols = {r[1] for r in con.execute("PRAGMA table_info(notes)")}
        if "pinned" not in cols:
            con.execute("ALTER TABLE notes ADD COLUMN pinned INTEGER DEFAULT 0")
            con.commit()
        return con

    def pin(con, note_id: int) -> None:
        con.execute("UPDATE notes SET pinned=1 WHERE id=?", (note_id,))
        con.commit()

    def pinned(con) -> list[str]:
        return [r[0] for r in con.execute("SELECT text FROM notes WHERE pinned=1 ORDER BY id")]
    ''')})

task("slugify",
 "Implement slugify in slug.py per its docstring.",
 {"slug.py": D('''
    def slugify(title: str, max_len: int = 40) -> str:
        """A URL slug: accents removed (é -> e), lowercase ASCII letters and
        digits, every run of anything else becomes one hyphen, no hyphen at
        either end, cut to max_len without leaving a trailing hyphen.
        "" (or nothing usable) gives "untitled"."""
        raise NotImplementedError
    ''')},
 {"test_hidden.py": D('''
    from slug import slugify as s
    def test_basic(): assert s("Hello, World!") == "hello-world"
    def test_accents(): assert s("Crème brûlée à Paris") == "creme-brulee-a-paris"
    def test_runs(): assert s("  a -- b__c  ") == "a-b-c"
    def test_empty(): assert s("") == "untitled" and s("!!!") == "untitled" and s("日本") == "untitled"
    def test_cut(): assert s("abc def ghi", max_len=8) == "abc-def" and len(s("x" * 100)) == 40
    ''')},
 {"slug.py": D('''
    import re
    import unicodedata

    def slugify(title: str, max_len: int = 40) -> str:
        t = unicodedata.normalize("NFKD", title).encode("ascii", "ignore").decode().lower()
        t = re.sub(r"[^a-z0-9]+", "-", t).strip("-")
        t = t[:max_len].rstrip("-")
        return t or "untitled"
    ''')})

task("token-bucket",
 "The rate limiter in ratelimit.py refills far too slowly after a pause (and allow() can go negative). Fix the refill so tokens accrue at `rate` per second up to `capacity`.",
 {"ratelimit.py": D('''
    import time

    class TokenBucket:
        def __init__(self, rate: float, capacity: int, clock=time.monotonic):
            self.rate, self.capacity, self.clock = rate, capacity, clock
            self.tokens = float(capacity)
            self.last = clock()

        def allow(self) -> bool:
            now = self.clock()
            self.tokens += self.rate
            self.last = now
            self.tokens -= 1
            return self.tokens >= 0
    ''')},
 {"test_hidden.py": D('''
    from ratelimit import TokenBucket
    class C:
        t = 0.0
        def __call__(self): return self.t
    def test_burst_then_refill():
        c = C(); b = TokenBucket(2, 3, clock=c)
        assert [b.allow() for _ in range(4)] == [True, True, True, False]
        c.t = 1.0
        assert [b.allow() for _ in range(3)] == [True, True, False]
    def test_cap():
        c = C(); b = TokenBucket(5, 2, clock=c); c.t = 100
        assert [b.allow() for _ in range(3)] == [True, True, False]
    def test_refused_does_not_spend():
        c = C(); b = TokenBucket(1, 1, clock=c)
        assert b.allow() and not b.allow() and not b.allow()
        c.t = 1.0
        assert b.allow()
    ''')},
 {"ratelimit.py": D('''
    import time

    class TokenBucket:
        def __init__(self, rate: float, capacity: int, clock=time.monotonic):
            self.rate, self.capacity, self.clock = rate, capacity, clock
            self.tokens = float(capacity)
            self.last = clock()

        def allow(self) -> bool:
            now = self.clock()
            self.tokens = min(self.capacity, self.tokens + (now - self.last) * self.rate)
            self.last = now
            if self.tokens >= 1:
                self.tokens -= 1
                return True
            return False
    ''')})

task("path-escape",
 "safe_path in sandbox.py is meant to refuse any path outside root, but a symlink inside root that points outside gets through, and so does a sibling folder whose name starts with root's. Fix it.",
 {"sandbox.py": D('''
    import os

    def safe_path(root: str, rel: str) -> str:
        """The absolute path of rel under root; ValueError if it is outside root."""
        p = os.path.normpath(os.path.join(root, rel))
        if not p.startswith(root):
            raise ValueError(f"outside root: {rel}")
        return p
    ''')},
 {"test_hidden.py": D('''
    import os, pytest
    from sandbox import safe_path
    def test_inside(tmp_path):
        (tmp_path / "a").mkdir(); assert safe_path(str(tmp_path), "a/b.txt") == os.path.realpath(tmp_path / "a" / "b.txt")
    def test_dotdot(tmp_path):
        with pytest.raises(ValueError): safe_path(str(tmp_path / "r"), "../x")
    def test_sibling(tmp_path):
        (tmp_path / "root").mkdir(); (tmp_path / "root2").mkdir()
        with pytest.raises(ValueError): safe_path(str(tmp_path / "root"), "../root2/x")
    def test_symlink(tmp_path):
        (tmp_path / "root").mkdir(); (tmp_path / "out").mkdir()
        os.symlink(tmp_path / "out", tmp_path / "root" / "link")
        with pytest.raises(ValueError): safe_path(str(tmp_path / "root"), "link/secret")
    ''')},
 {"sandbox.py": D('''
    import os

    def safe_path(root: str, rel: str) -> str:
        r = os.path.realpath(root)
        p = os.path.realpath(os.path.join(r, rel))
        if p != r and not p.startswith(r + os.sep):
            raise ValueError(f"outside root: {rel}")
        return p
    ''')})

task("coerce-args",
 "check() in args.py rejects arguments that were clearly meant right: \"40\" or 40.0 for an integer, \"true\"/\"false\" for a boolean. Make check convert those in place (and still report real type errors and missing required arguments; a boolean is not an integer).",
 {"args.py": D('''
    KINDS = {"string": str, "integer": int, "boolean": bool, "number": (int, float)}

    def check(args: dict, schema: dict) -> str | None:
        """None if args fit the schema, else what is wrong."""
        for k in schema.get("required", []):
            if k not in args:
                return f"missing {k}"
        for k, v in args.items():
            want = schema["properties"].get(k, {}).get("type")
            if want in KINDS and not isinstance(v, KINDS[want]):
                return f"{k} should be {want}"
        return None
    ''')},
 {"test_hidden.py": D('''
    from args import check
    S = {"properties": {"n": {"type": "integer"}, "b": {"type": "boolean"}, "s": {"type": "string"}}, "required": ["s"]}
    def test_coerce():
        a = {"s": "x", "n": "40", "b": "true"}
        assert check(a, S) is None and a == {"s": "x", "n": 40, "b": True}
        a = {"s": "x", "n": 7.0, "b": "false"}
        assert check(a, S) is None and a["n"] == 7 and a["b"] is False
    def test_errors():
        assert check({"n": 1}, S) == "missing s"
        assert check({"s": "x", "n": "4.5"}, S) == "n should be integer"
        assert check({"s": "x", "n": 7.5}, S) == "n should be integer"
        assert check({"s": 3}, S) == "s should be string"
    def test_bool_is_not_int():
        assert check({"s": "x", "n": True}, S) == "n should be integer"
    ''')},
 {"args.py": D('''
    import re

    KINDS = {"string": str, "integer": int, "boolean": bool, "number": (int, float)}

    def _coerce(v, want):
        if want == "integer":
            if isinstance(v, float) and v.is_integer():
                return int(v)
            if isinstance(v, str) and re.fullmatch(r"-?\\d+", v.strip()):
                return int(v)
        if want == "boolean" and isinstance(v, str) and v.lower() in ("true", "false"):
            return v.lower() == "true"
        return None

    def check(args: dict, schema: dict) -> str | None:
        for k in schema.get("required", []):
            if k not in args:
                return f"missing {k}"
        for k, v in list(args.items()):
            want = schema["properties"].get(k, {}).get("type")
            if want not in KINDS:
                continue
            ok = isinstance(v, KINDS[want]) and not (want in ("integer", "number") and isinstance(v, bool))
            if not ok:
                c = _coerce(v, want)
                if c is None:
                    return f"{k} should be {want}"
                args[k] = c
        return None
    ''')})

task("html-text",
 "html_to_text in readable.py returns script and style contents as if they were text, and runs words together across block tags. Fix both: drop <script>/<style> contents, and put a newline at block boundaries (p, div, li, br, h1-h6, tr), collapsing runs of blank lines to one.",
 {"readable.py": D('''
    from html.parser import HTMLParser

    class _P(HTMLParser):
        def __init__(self):
            super().__init__()
            self.out = []
        def handle_data(self, d):
            self.out.append(d)

    def html_to_text(html: str) -> str:
        p = _P()
        p.feed(html)
        return "".join(p.out).strip()
    ''')},
 {"test_hidden.py": D('''
    from readable import html_to_text as h
    def test_script_style(): assert h("<p>Hi</p><script>var x=1;</script><style>p{}</style>") == "Hi"
    def test_blocks():
        t = h("<h1>Title</h1><p>One</p><p>Two<br>Three</p><ul><li>a</li><li>b</li></ul>")
        assert [l.strip() for l in t.splitlines() if l.strip()] == ["Title", "One", "Two", "Three", "a", "b"]
    def test_no_double_blank(): assert "\\n\\n\\n" not in h("<p>a</p><p></p><p></p><p>b</p>")
    def test_inline_kept(): assert h("<p>a <b>bold</b> word</p>") == "a bold word"
    ''')},
 {"readable.py": D('''
    import re
    from html.parser import HTMLParser

    _BLOCK = {"p", "div", "li", "br", "h1", "h2", "h3", "h4", "h5", "h6", "tr"}

    class _P(HTMLParser):
        def __init__(self):
            super().__init__()
            self.out, self.skip = [], 0
        def handle_starttag(self, tag, attrs):
            if tag in ("script", "style"):
                self.skip += 1
            elif tag in _BLOCK:
                self.out.append("\\n")
        def handle_endtag(self, tag):
            if tag in ("script", "style"):
                self.skip = max(0, self.skip - 1)
            elif tag in _BLOCK:
                self.out.append("\\n")
        def handle_data(self, d):
            if not self.skip:
                self.out.append(d)

    def html_to_text(html: str) -> str:
        p = _P()
        p.feed(html)
        t = "".join(p.out)
        t = re.sub(r"[ \\t]+\\n", "\\n", t)
        return re.sub(r"\\n{3,}", "\\n\\n", t).strip()
    ''')})

task("dedupe-results",
 "merge_results in search.py should merge result lists from several providers: interleaved as its docstring says (first of each list, then second of each, ...), dropping later duplicates by URL (ignoring a trailing slash, the scheme and a leading www.), at most `limit`. It currently only concatenates. Implement it.",
 {"search.py": D('''
    def merge_results(lists: list[list[dict]], limit: int = 10) -> list[dict]:
        """Results (dicts with a 'url') from several providers, interleaved:
        the first of each list, then the second of each, and so on, without
        duplicates; at most `limit`."""
        out = []
        for l in lists:
            out.extend(l)
        return out[:limit]
    ''')},
 {"test_hidden.py": D('''
    from search import merge_results as m
    def R(u): return {"url": u}
    def test_interleave(): assert [r["url"] for r in m([[R("a.com/1"), R("a.com/2")], [R("b.com/1")]])] == ["a.com/1", "b.com/1", "a.com/2"]
    def test_dupes():
        out = m([[R("https://www.x.com/p/"), R("https://y.com")], [R("http://x.com/p"), R("https://z.com")]])
        assert [r["url"] for r in out] == ["https://www.x.com/p/", "https://y.com", "https://z.com"]
    def test_limit(): assert len(m([[R(f"a{i}") for i in range(20)]], limit=5)) == 5
    ''')},
 {"search.py": D('''
    import re
    from itertools import zip_longest

    def _key(u: str) -> str:
        u = re.sub(r"^https?://", "", u.strip().lower())
        u = re.sub(r"^www\\.", "", u)
        return u.rstrip("/")

    def merge_results(lists: list[list[dict]], limit: int = 10) -> list[dict]:
        out, seen = [], set()
        for row in zip_longest(*lists):
            for r in row:
                if r is None:
                    continue
                k = _key(r["url"])
                if k in seen:
                    continue
                seen.add(k)
                out.append(r)
        return out[:limit]
    ''')})

for tid, (prompt, repo, hidden, solution) in T.items():
    d = HERE / tid
    if d.exists():
        shutil.rmtree(d)
    for sub, files in (("repo", repo), ("hidden", hidden), ("solution", solution)):
        for name, text in files.items():
            p = d / sub / name
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(text.lstrip("\\n") if isinstance(text, str) else text)
    (d / "task.md").write_text(prompt + "\n")
print(len(T), "tasks")

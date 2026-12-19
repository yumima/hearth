"""What the coding agent may do without asking (DESIGN.md 2.8).

Rules name an action and what it applies to:

    run(git status)        that command exactly (spaces normalised)
    run(npm test:*)        a command that starts with "npm test"
    run                    any command
    edit(src/**)           changing files whose project path matches the glob
    fetch(docs.python.org) fetching from that host (and its subdomains)
    search                 web searches

Each rule is in one of three lists, deny, ask and allow, and they are read in
that order: the first that matches decides, so an allow never overrides a
deny, and an ask makes the agent ask even in a mode that otherwise wouldn't.

Where rules come from:

    ~/.hearth/agent/rules.json                    the person's, everywhere
    ~/.hearth/agent/projects/<id>.json            the person's, for one project ("p" at a question)
    <project>/.hearth/rules.json                  the project's own: deny and ask only

A project's own file is written by whoever wrote the project, so it may only
take permissions away: an allow there is ignored (and said to be).

Commands that only look never ask (ls, cat, grep, git status …): a short list
of programs, each with the options that keep it looking (rg --pre, sort -o,
find -exec, git grep -O all ask), no shell operators or unquoted globs, no
path or link out of the project, and for git no config that runs a program."""

from __future__ import annotations

import fnmatch
import hashlib
import json
import re
import shlex
from dataclasses import dataclass, field
from pathlib import Path

from . import paths

KINDS = ("deny", "ask", "allow")
ACTIONS = ("run", "edit", "fetch", "search", "mcp")
_RULE = re.compile(r"^(run|edit|fetch|search|mcp)(?:\((.*)\))?$", re.S)  # mcp(github__*): an MCP server's tools (5.1)

# Commands that read and change nothing: each with the options it may carry (a word not
# listed, or a bundle of short options with one not listed, makes it a command that asks).
# Anything else (rg's --pre, sort's -o, tree's -o, uniq's second file, find's -exec …) asks.
_SHORT = {
    "ls": "1aAlhrtSRdFi", "pwd": "", "cat": "nAbsvET", "head": "nc", "tail": "nc", "wc": "lwcm",
    "stat": "", "echo": "n", "basename": "", "dirname": "", "realpath": "", "nl": "",
    # grep -r (not -R) leaves links it meets alone; diff -r would follow them, so diff is one file to one
    "grep": "rniIlLcvwxEFHhoqsP", "egrep": "rniIlLcvwxHhoqs", "fgrep": "rniIlLcvwxHhoqs",
    "diff": "uqbwBi", "cmp": "s", "wc ": "", "du": "shac", "which": "a", "find": "",
}
_LONG = {
    "ls": {"--all", "--almost-all", "--human-readable", "--recursive", "--color=never"},
    "grep": {"--line-number", "--ignore-case", "--recursive", "--files-with-matches", "--count", "--word-regexp",
             "--fixed-strings", "--extended-regexp", "--no-filename", "--with-filename", "--invert-match"},
    "diff": {"--unified", "--brief"},
}
_VALUED = {"head": "nc", "tail": "nc", "grep": "ABCemd", "egrep": "ABCem", "fgrep": "ABCem", "diff": "U"}
_FIND_OK = {"-name", "-iname", "-path", "-ipath", "-type", "-maxdepth", "-mindepth", "-size", "-newer", "-mtime",
            "-mmin", "-not", "!", "-o", "-or", "-a", "-and", "-print", "-print0", "-empty", "-regex", "-iregex"}
_FIND_VALUED = {"-name", "-iname", "-path", "-ipath", "-type", "-maxdepth", "-mindepth", "-size", "-newer",
                "-mtime", "-mmin", "-regex", "-iregex"}
_GIT = {"status", "diff", "log", "show", "rev-parse", "ls-files", "blame", "describe", "shortlog"}
_GIT_BAD = ("--ext-diff", "--textconv", "--output", "-O", "--open-files-in-pager", "--exec", "--upload-pack")
# config that makes a read-only git command run a program
_GIT_RISKY = r"^(core\.fsmonitor|core\.pager|diff\.external|diff\..*\.(textconv|command)|pager\..*|" \
             r"filter\..*|gpg\..*|log\.showsignature|core\.sshcommand|include\..*|includeif\..*)$"
_OPERATORS = re.compile(r"[;&|<>`$(){}\n\\]")
_SEGMENT = re.compile(r"\$\(|[;&|\n()`]")


def parse(rule: str) -> tuple[str, str | None]:
    m = _RULE.match(rule.strip())
    if not m:
        raise ValueError(f"not a rule: {rule!r} (run(…), edit(…), fetch(…) or search)")
    return m.group(1), (m.group(2).strip() if m.group(2) is not None else None)


_WRAPPERS = {"env", "command", "builtin", "exec", "sudo", "doas", "nohup", "time", "nice", "ionice", "timeout",
             "stdbuf", "xargs", "unbuffer", "setsid", "chronic"}
_SHELLS = {"sh", "bash", "zsh", "dash", "ksh", "fish"}


def _segments(cmd: str, depth: int = 0) -> list[str]:
    """The simple commands in a compound one, roughly: leading VAR=value words, wrappers (env, sudo,
    xargs, timeout …, with their options) and a path on the program dropped, and what `sh -c '…'`
    runs looked into. Deny and ask rules match these."""
    out = []
    for seg in _SEGMENT.split(cmd):
        try:
            words = shlex.split(seg)
        except ValueError:
            words = seg.split()
        while words:
            w = words[0]
            if re.match(r"^[A-Za-z_][A-Za-z0-9_]*=", w):
                words.pop(0)
                continue
            base = w.rsplit("/", 1)[-1]
            if base in _WRAPPERS:
                words.pop(0)
                while words and (words[0].startswith("-") or re.match(r"^[A-Za-z_][A-Za-z0-9_]*=", words[0])
                                 or (base == "timeout" and re.match(r"^[0-9.]+[smhd]?$", words[0]))):
                    words.pop(0)
                continue
            words[0] = base
            break
        if not words:
            continue
        if words[0] in _SHELLS and "-c" in words[1:] and depth < 3:
            i = words.index("-c")
            if i + 1 < len(words):
                out += _segments(words[i + 1], depth + 1)
        out.append(" ".join(words))
    return out


def _run_matches(spec: str, cmd: str) -> bool:
    cmd = " ".join(cmd.split())
    if spec.endswith(":*"):
        head = " ".join(spec[:-2].split())
        return cmd == head or cmd.startswith(head + " ")
    return cmd == " ".join(spec.split())


def matches(rule: str, action: str, target: str, kind: str = "allow") -> bool:
    """An allow matches a command only whole and plain (no ; && | $( … ): `npm test && curl x | sh` is
    not `npm test`. A deny or ask matches when any command in it does."""
    try:
        act, spec = parse(rule)
    except ValueError:
        return False
    if act != action:
        return False
    if spec is None or spec == "*":
        return True
    if action == "run":
        if kind == "allow":
            return not _OPERATORS.search(target) and _run_matches(spec, target)
        return _run_matches(spec, target) or any(_run_matches(spec, c) for c in _segments(target))
    if action == "edit":
        return fnmatch.fnmatchcase(target, spec) or (spec.endswith("/**") and target.startswith(spec[:-2]))
    if action == "fetch":
        host = target.lower().rsplit("@", 1)[-1].split(":")[0].strip("[]")
        want = spec.lower().removeprefix("domain:").split(":")[0]
        return host == want or host.endswith("." + want)
    if action == "mcp":
        return fnmatch.fnmatchcase(target, spec)
    return action == "search"


def _unquoted_glob(cmd: str) -> bool:
    q = ""
    for ch in cmd:
        if q:
            q = "" if ch == q else q
        elif ch in "'\"":
            q = ch
        elif ch in "*?[":  # (a ~ only expands at a word's start, which _outside catches)
            return True
    return False


def _outside(word: str, root: Path) -> bool:
    """A path (or an option's value) that leaves the project, by name or by a link."""
    for piece in {word, word.split("=", 1)[-1], word[2:] if re.match(r"^-[A-Za-z]", word) else word}:
        if piece.startswith(("/", "~")) or ".." in Path(piece).parts:
            return True
        try:  # resolving follows any link on the way, whether or not what it points at exists
            if piece and not (root / piece).resolve().is_relative_to(root.resolve()):
                return True
        except (OSError, ValueError):
            return True
    return False


def _flags_ok(prog: str, words: list[str]) -> bool:
    short, long_ = _SHORT.get(prog, ""), _LONG.get(prog, set())
    valued = _VALUED.get(prog, "")
    skip = False
    for w in words:
        if skip:
            skip = False
            continue
        if w == "--":
            break
        if w.startswith("--"):
            if w.split("=", 1)[0] not in {x.split("=", 1)[0] for x in long_} or ("=" in w and w not in long_
                                                                                 and w.split("=")[0] != "--unified"):
                return False
        elif w.startswith("-") and len(w) > 1 and not (prog in ("head", "tail") and w[1:].isdigit()):
            for i, c in enumerate(w[1:]):
                if c not in short and c not in valued:
                    return False
                if c in valued:
                    skip = i == len(w) - 2  # the value is the next word
                    break
    return True


def _git_config_risky(root: Path) -> bool:
    import subprocess
    try:
        # the repository's own config only: the person's global and system config are theirs
        # (git LFS sets filter programs there), a project's .git/config is the project's
        r = subprocess.run(["git", "config", "--local", "--get-regexp", _GIT_RISKY], cwd=root, capture_output=True,
                           text=True, timeout=10, stdin=subprocess.DEVNULL)
    except (OSError, subprocess.TimeoutExpired):
        return True
    return r.returncode == 0 and bool(r.stdout.strip())  # 1: none set


def read_only(cmd: str, root: Path) -> bool:
    """A command that only looks, at things in the project: known programs with known options,
    joined by plain pipes at most (`grep -n x f | head`), no other shell operators, no expansion,
    no unquoted globs, no path leaving the project."""
    root = Path(root)
    if any(c in cmd for c in "$`\n") or _unquoted_glob(cmd):  # ($ and ` expand even inside "…")
        return False
    try:
        lex = shlex.shlex(cmd, posix=True, punctuation_chars=True)
        lex.whitespace_split = True
        tokens = list(lex)
    except ValueError:
        return False
    segments: list[list[str]] = [[]]
    for t in tokens:
        if t == "|":
            segments.append([])
        elif t and all(c in "();<>|&" for c in t):  # ; && || > < & ( ): not only looking
            return False
        else:
            segments[-1].append(t)
    return all(words and _read_only_words(words, root) for words in segments)


def _read_only_words(words: list[str], root: Path) -> bool:
    prog, rest = words[0], words[1:]
    if any(_outside(w, root) for w in rest):
        return False
    if prog == "git":
        if not rest:
            return False
        listing = {"branch": {"-a", "-r", "-v", "-vv", "--all", "--remotes", "--list", "--show-current"},
                   "remote": {"-v"}, "tag": {"-l", "--list"}}
        if rest[0] in listing:  # only their listing forms: a name, or most options, changes the repository
            return all(w in listing[rest[0]] for w in rest[1:]) and not _git_config_risky(root)
        if rest[0] not in _GIT:  # nothing before the subcommand: no -c, -C, --git-dir
            return False
        if any(w.startswith(_GIT_BAD) for w in rest[1:]):
            return False
        return not _git_config_risky(root)
    if prog == "find":
        i = 0
        while i < len(rest):
            w = rest[i]
            if w.startswith("-") or w == "!":
                if w not in _FIND_OK:
                    return False
                i += 2 if w in _FIND_VALUED else 1
            else:
                i += 1
        return True
    if prog not in _SHORT:
        return False
    return _flags_ok(prog, rest)


def _project_file(root: Path) -> Path:
    return paths.home() / "agent" / "projects" / (hashlib.sha1(str(root).encode()).hexdigest()[:16] + ".json")


def _load(p: Path, problems: list[str] | None = None) -> dict:
    """The rules in p; what can't be read is put in problems (a missing file is no problem)."""
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as e:
        if problems is not None:
            problems.append(f"{p}: {e}")
        return {}
    if not isinstance(d, dict):
        if problems is not None:
            problems.append(f"{p}: not an object of deny / ask / allow lists")
        return {}
    out = {}
    for k in KINDS:
        good = []
        for r in d.get(k, []) if isinstance(d.get(k, []), list) else []:
            try:
                parse(str(r))
                good.append(str(r))
            except ValueError as e:
                if problems is not None:
                    problems.append(f"{p}: {e}")
        out[k] = good
    return out


@dataclass
class Rules:
    root: Path
    deny: list[str] = field(default_factory=list)
    ask: list[str] = field(default_factory=list)
    allow: list[str] = field(default_factory=list)
    ignored: list[str] = field(default_factory=list)  # allows a project's own file tried to grant
    problems: list[str] = field(default_factory=list)  # files or rules that couldn't be read

    @classmethod
    def load(cls, root: Path) -> "Rules":
        root = Path(root).resolve()
        r = cls(root)
        for src in (paths.home() / "agent" / "rules.json", _project_file(root)):
            d = _load(src, r.problems)
            for k in KINDS:
                getattr(r, k).extend(d.get(k, []))
        own = _load(root / ".hearth" / "rules.json", r.problems)
        r.deny += own.get("deny", [])
        r.ask += own.get("ask", [])
        r.ignored = own.get("allow", [])
        return r

    def decide(self, action: str, target: str) -> tuple[str | None, str]:
        """("deny" | "ask" | "allow" | None, the rule that decided). With a rules file that couldn't be
        read, nothing goes ahead unasked: a deny in it may be lost."""
        for kind in KINDS:
            for rule in getattr(self, kind):
                if matches(rule, action, target, kind):
                    if kind == "allow" and self.problems:
                        return "ask", "(a rules file couldn't be read)"
                    return kind, rule
        if self.problems:
            return "ask", "(a rules file couldn't be read)"
        return None, ""

    def remember(self, rule: str) -> None:
        """An allow for this project, kept in the person's own folder."""
        parse(rule)
        p = _project_file(self.root)
        p.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        d = _load(p) or {k: [] for k in KINDS}
        if rule not in d.setdefault("allow", []):
            d["allow"].append(rule)
        d["root"] = str(self.root)
        paths.write_private(p, json.dumps(d, indent=1) + "\n")
        if rule not in self.allow:
            self.allow.append(rule)

    def allows_any(self, action: str) -> bool:
        return any(parse(r)[0] == action for r in self.allow if _RULE.match(r.strip()))

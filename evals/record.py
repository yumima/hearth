"""What a result means depends on what produced it: kept with every record."""

from __future__ import annotations

import datetime as _dt
import json
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path

import httpx

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
REPO = HERE.parent
ENGINE = "http://127.0.0.1:11435"


@dataclass
class TaskResult:
    id: str
    passed: bool | None = None     # a pass/fail task
    value: float | None = None     # a measured one (seconds, tok/s, a ratio)
    seconds: float = 0.0
    detail: str = ""


@dataclass
class Record:
    suite: str
    suite_version: str
    kind: str                      # "pass" (higher share passed is better) or "lower" / "higher" (value)
    started: str
    seconds: float
    env: dict
    tasks: list[TaskResult] = field(default_factory=list)
    trials: int = 1
    note: str = ""

    @property
    def score(self) -> float:
        if self.kind == "pass":
            done = [t for t in self.tasks if t.passed is not None]
            return sum(t.passed for t in done) / len(done) if done else 0.0
        vals = sorted(t.value for t in self.tasks if t.value is not None)
        return vals[len(vals) // 2] if vals else 0.0  # the median

    def save(self) -> Path:
        d = RESULTS / self.suite
        d.mkdir(parents=True, exist_ok=True)
        stem = self.started.replace(":", "").replace("-", "")[:15]
        p, n = d / f"{stem}.json", 1
        while p.exists():  # two runs in one second keep both
            n += 1
            p = d / f"{stem}-{n}.json"
        p.write_text(json.dumps({**asdict(self), "score": self.score}, indent=1) + "\n")
        return p


def load(p: Path) -> Record:
    d = json.loads(p.read_text())
    d.pop("score", None)
    d["tasks"] = [TaskResult(**t) for t in d["tasks"]]
    return Record(**d)


def records(suite: str) -> list[tuple[Path, Record]]:
    d = RESULTS / suite
    return [(p, load(p)) for p in sorted(d.glob("*.json"))] if d.is_dir() else []


def _git(*a: str) -> str:
    try:
        return subprocess.run(["git", *a], cwd=REPO, capture_output=True, text=True, timeout=5).stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        return ""


def environment(role: str = "primary_chat", model: str | None = None) -> dict:
    """The harness, the runtime and the model as they are now."""
    env: dict = {"commit": _git("rev-parse", "--short", "HEAD"),
                 "dirty": bool(_git("status", "--porcelain", "--untracked-files=no")), "role": role}
    try:
        env["hearth"] = httpx.get(f"{ENGINE}/admin/version", timeout=3).json()
        roles = httpx.get(f"{ENGINE}/admin/roles", timeout=3).json()["roles"]
        r = roles.get(role) or {}
        env["model"], env["context"] = r.get("model"), r.get("context")
        if model:  # another harness running a model straight through Ollama: not hearth's role or options
            env["model"], env["context"], env["outside_hearth"] = model, None, True
        env["ollama"] = httpx.get("http://127.0.0.1:11434/api/version", timeout=3).json().get("version")
        for m in httpx.get("http://127.0.0.1:11434/api/tags", timeout=3).json().get("models", []):
            if m.get("name") == env["model"]:
                env["digest"] = m.get("digest")
                env["quant"] = (m.get("details") or {}).get("quantization_level")
                env["size"] = m.get("size")
    except (httpx.HTTPError, ValueError, KeyError) as e:
        env["error"] = f"engine not reachable: {e}"
    try:
        from hearth import catalog
        if env.get("model") and not env.get("outside_hearth"):
            env["sampling"] = {"think": catalog.sampling(env["model"], True),
                               "no_think": catalog.sampling(env["model"], False)}
            env["options"] = catalog.options(env["model"])
    except Exception:  # noqa: BLE001 - a record is still worth keeping without these
        pass
    try:
        gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=5).stdout.strip()
        env["gpu"] = gpu
    except (OSError, subprocess.TimeoutExpired):
        pass
    return env


def now() -> str:
    return _dt.datetime.now().astimezone().isoformat(timespec="seconds")

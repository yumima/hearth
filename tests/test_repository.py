"""What holds across the two packages."""

from __future__ import annotations

import ast
import re
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
# folder, what it is imported as
PACKAGES = {"hearth": (ROOT / "packages" / "hearth", "hearth"), "hearth-client": (ROOT / "packages" / "client", "hearth_client")}


def _imports(path: Path) -> set[str]:
    out: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            out |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and not node.level and node.module:
            out.add(node.module.split(".")[0])
    return out


@pytest.mark.parametrize("name,other", [("hearth", "hearth-client"), ("hearth-client", "hearth")])
def test_neither_imports_the_other(name, other):
    """They are two programs: the engine holds no tools, files or keys of the
    chat's, and the chat works with other engines. HTTP is all they share."""
    files = list((PACKAGES[name][0] / "src").rglob("*.py"))
    assert len(files) > 5
    assert not [str(f) for f in files if PACKAGES[other][1] in _imports(f)]
    project = tomllib.loads((PACKAGES[name][0] / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    deps = [*project["dependencies"], *(d for extra in project["optional-dependencies"].values() for d in extra)]
    assert len(deps) > 5
    assert [d for d in deps if re.split(r"[^a-z0-9-]", d.lower())[0] == other] == []


def _version(name: str) -> str:
    text = (PACKAGES[name][0] / "src" / PACKAGES[name][1] / "__init__.py").read_text(encoding="utf-8")
    return re.search(r'^__version__ = "([^"]+)"', text, re.M).group(1)


def test_one_version():
    assert _version("hearth") == _version("hearth-client")


def test_everything_in_the_lock_is_checked_by_hash():
    lock = tomllib.loads((ROOT / "uv.lock").read_text(encoding="utf-8"))
    packages = {p["name"]: p for p in lock["package"]}
    assert {"hearth", "hearth-client", "fastapi", "mcp", "kokoro-onnx"} <= set(packages)
    for p in packages.values():
        files = [*p.get("wheels", []), *([p["sdist"]] if "sdist" in p else [])]
        assert all(f["hash"].startswith("sha256:") for f in files), p["name"]
        assert files or "virtual" in p["source"] or "editable" in p["source"], p["name"]
    assert packages["mcp"]["version"].startswith("1.")  # 2.x renamed what the client's servers are written for


def test_one_name():
    """The window was a project of its own once, under another name."""
    was = "man" + "tel"
    skip = {".git", "vendor", "build", "__pycache__", ".pytest_cache", ".claude"}
    text = {".py", ".html", ".md", ".toml", ".sh", ".ps1", ".yml", ".json", ".css", ".svg", ".txt", ""}
    found = []
    for p in ROOT.rglob("*"):
        rel = p.relative_to(ROOT)
        if skip & set(rel.parts) or any(x.endswith(".egg-info") or x.startswith(".venv") for x in rel.parts) or not p.is_file() or p.suffix not in text:
            continue
        for n, line in enumerate(p.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
            if was in line.lower() and "](https://github.com/hanlexon/hearth/commit/" not in line:  # (README's list of commits)
                found.append(f"{rel}:{n}")
    assert found == []


def test_the_release_notes_start_with_the_line_for_the_website(tmp_path):
    import importlib.util
    spec = importlib.util.spec_from_file_location("release_notes", ROOT / "tools" / "release_notes.py")
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    (tmp_path / "docs").mkdir()
    file = tmp_path / "docs" / "release-notes-9.9.9.md"
    with pytest.raises(SystemExit):
        tool.notes("9.9.9", tmp_path)
    for bad in ("# hearth 9.9.9\n\n- a list\n", "New: " + "x" * 200):
        file.write_text(bad, encoding="utf-8")
        with pytest.raises(SystemExit):
            tool.notes("9.9.9", tmp_path)
    file.write_text("# hearth 9.9.9\n\nNew: faster.\n\nSee [before](release-notes-9.9.8.md), [site](https://a.b/).\n", encoding="utf-8")
    assert tool.notes("9.9.9", tmp_path) == ("New: faster.\n\nSee [before](https://github.com/hanlexon/hearth/blob/main/docs/release-notes-9.9.8.md), "
                                             "[site](https://a.b/).\n")

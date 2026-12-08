"""Custom slash commands (4.21)."""

from hearth import slash


def test_commands_from_both_folders_with_arguments(tmp_path, monkeypatch):
    home, proj = tmp_path / "home", tmp_path / "proj"
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))  # (Windows)
    (home / ".hearth" / "commands").mkdir(parents=True)
    (proj / ".hearth" / "commands" / "db").mkdir(parents=True)
    (home / ".hearth" / "commands" / "review.md").write_text(
        "---\ndescription: Review the staged changes\nargument-hint: [focus]\n---\nReview it. Focus on $ARGUMENTS.\n")
    (home / ".hearth" / "commands" / "fix.md").write_text("mine")
    (proj / ".hearth" / "commands" / "fix.md").write_text("Fix issue $1 in $2.")
    (proj / ".hearth" / "commands" / "db" / "seed.md").write_text("Seed the database.")
    (proj / ".hearth" / "commands" / "Bad Name.md").write_text("x")
    got = slash.load(proj)
    assert set(got) == {"review", "fix", "db:seed"} and got["fix"]["source"] == "project"
    assert got["review"]["description"] == "Review the staged changes" and got["review"]["hint"] == "[focus]"
    assert slash.expand("/review the tests", got) == "Review it. Focus on the tests.\n"
    assert slash.expand('/fix 42 "the parser"', got) == "Fix issue 42 in the parser."
    assert slash.expand("/db:seed small", got) == "Seed the database.\n\nsmall"
    assert slash.expand("/nope", got) is None and slash.expand("hello", got) is None
    assert any("/review" in ln and "(user)" in ln for ln in slash.help_lines(got))
    assert set(slash.load(None)) == {"review", "fix"}

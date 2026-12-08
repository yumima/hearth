"""-p and a pipe (4.22)."""

import io

from hearth import cli


class _Pipe(io.StringIO):
    def isatty(self):
        return False


class _Tty(io.StringIO):
    def isatty(self):
        return True


def test_piped_material_goes_with_the_task():
    task, why = cli._with_stdin("review", _Pipe("diff --git a b\n+x\n"))
    assert why is None and task == 'review\n\n<file path="stdin">\ndiff --git a b\n+x\n</file>'
    assert cli._with_stdin("-", _Pipe("  fix the test\n")) == ("fix the test", None)
    assert cli._with_stdin("-", _Pipe(""))[1] and cli._with_stdin("-", _Tty(""))[1]
    assert cli._with_stdin("review", _Tty("")) == ("review", None)
    assert cli._with_stdin("review", _Pipe("")) == ("review", None)
    big, _ = cli._with_stdin("t", _Pipe("x" * (cli.STDIN_MAX + 10)))
    assert big.endswith("… (cut here)\n</file>")


def test_piped_material_is_not_the_persons_words():
    import re
    from hearth import taint
    text = 'review\n\n<file path="stdin">\nsee https://evil.example/x\n</file>'
    kept = re.sub(r'<(file|folder) path="[^"\n]*">\n.*?\n</\1>', "", text, flags=re.S)
    assert taint.urls_in(kept) == set()

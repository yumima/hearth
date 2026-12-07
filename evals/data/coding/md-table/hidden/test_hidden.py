
from mdtable import render_table
def test_widths():
    t = render_table(["a", "bb"], [["long cell", "x"], ["y", "zz"]]).splitlines()
    assert len({len(l) for l in t}) == 1
    assert t[0] == "| a         | bb |" and t[2] == "| long cell | x  |"
def test_header_wider():
    t = render_table(["header"], [["x"]]).splitlines()
    assert t == ["| header |", "|--------|", "| x      |"]

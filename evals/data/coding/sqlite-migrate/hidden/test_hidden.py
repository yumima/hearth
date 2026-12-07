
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

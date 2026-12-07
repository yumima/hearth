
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

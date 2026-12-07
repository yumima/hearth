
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

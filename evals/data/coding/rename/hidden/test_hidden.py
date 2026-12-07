
import pathlib
from app import users, views, admin
def test_new_name(): assert users.get_user(1) == "ana" and views.greet(2) == "Hello, bo!" and admin.label(1) == "ANA"
def test_alias(): assert users.get_usr(2) == "bo"
def test_callers_use_new_name():
    for f in ("views.py", "admin.py"):
        assert "get_usr" not in pathlib.Path("app", f).read_text()

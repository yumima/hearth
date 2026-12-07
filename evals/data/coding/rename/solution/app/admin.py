
from . import users

def label(uid: int) -> str:
    return users.get_user(uid).upper()

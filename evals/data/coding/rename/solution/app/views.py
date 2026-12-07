
from .users import get_user

def greet(uid: int) -> str:
    return f"Hello, {get_user(uid)}!"

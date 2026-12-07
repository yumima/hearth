
from .users import get_usr

def greet(uid: int) -> str:
    return f"Hello, {get_usr(uid)}!"

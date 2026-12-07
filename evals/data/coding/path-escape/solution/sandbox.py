
import os

def safe_path(root: str, rel: str) -> str:
    r = os.path.realpath(root)
    p = os.path.realpath(os.path.join(r, rel))
    if p != r and not p.startswith(r + os.sep):
        raise ValueError(f"outside root: {rel}")
    return p

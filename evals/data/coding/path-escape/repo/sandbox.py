
import os

def safe_path(root: str, rel: str) -> str:
    """The absolute path of rel under root; ValueError if it is outside root."""
    p = os.path.normpath(os.path.join(root, rel))
    if not p.startswith(root):
        raise ValueError(f"outside root: {rel}")
    return p

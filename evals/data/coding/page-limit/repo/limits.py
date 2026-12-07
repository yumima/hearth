
from dataclasses import dataclass

@dataclass
class Config:
    max_chars: int = 20000

def fetch_limit(asked: int, cfg: Config) -> int:
    """How many characters to fetch: what was asked for, or the configured
    maximum when nothing (0 or less) was asked."""
    if asked > 0:
        return asked
    return cfg.max_chars

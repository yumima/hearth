
from dataclasses import dataclass

@dataclass
class Config:
    max_chars: int = 20000

def fetch_limit(asked: int, cfg: Config) -> int:
    if asked > 0:
        return min(asked, cfg.max_chars)
    return cfg.max_chars


import re
from itertools import zip_longest

def _key(u: str) -> str:
    u = re.sub(r"^https?://", "", u.strip().lower())
    u = re.sub(r"^www\.", "", u)
    return u.rstrip("/")

def merge_results(lists: list[list[dict]], limit: int = 10) -> list[dict]:
    out, seen = [], set()
    for row in zip_longest(*lists):
        for r in row:
            if r is None:
                continue
            k = _key(r["url"])
            if k in seen:
                continue
            seen.add(k)
            out.append(r)
    return out[:limit]

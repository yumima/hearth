
import math

def page(items: list, n: int, size: int = 10) -> list:
    """Items on page n (from 1) of pages of `size`."""
    start = n * size + 1
    return items[start:start + size]

def page_count(items: list, size: int = 10) -> int:
    return len(items) // size

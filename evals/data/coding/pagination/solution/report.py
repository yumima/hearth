
import math

def page(items: list, n: int, size: int = 10) -> list:
    start = (n - 1) * size
    return items[start:start + size]

def page_count(items: list, size: int = 10) -> int:
    return math.ceil(len(items) / size)

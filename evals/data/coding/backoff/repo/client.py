
import time

def get_with_retry(fetch, retries: int = 3, base: float = 0.5, cap: float = 4.0, sleep=time.sleep):
    """Call fetch() and return its result."""
    return fetch()

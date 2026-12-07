
import time

def get_with_retry(fetch, retries: int = 3, base: float = 0.5, cap: float = 4.0, sleep=time.sleep):
    for attempt in range(retries + 1):
        try:
            return fetch()
        except ConnectionError:
            if attempt == retries:
                raise
            sleep(min(cap, base * 2 ** attempt))

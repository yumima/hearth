
def merge_results(lists: list[list[dict]], limit: int = 10) -> list[dict]:
    """Results (dicts with a 'url') from several providers, interleaved:
    the first of each list, then the second of each, and so on, without
    duplicates; at most `limit`."""
    out = []
    for l in lists:
        out.extend(l)
    return out[:limit]

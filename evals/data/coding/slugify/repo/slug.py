
def slugify(title: str, max_len: int = 40) -> str:
    """A URL slug: accents removed (é -> e), lowercase ASCII letters and
    digits, every run of anything else becomes one hyphen, no hyphen at
    either end, cut to max_len without leaving a trailing hyphen.
    "" (or nothing usable) gives "untitled"."""
    raise NotImplementedError

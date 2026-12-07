
def drop_trailing_commas(text: str) -> str:
    """Remove a comma that comes right before } or ] (spaces and newlines
    may sit between them), so json.loads accepts the text. Commas inside
    double-quoted strings are never touched (a backslash escapes a quote)."""
    raise NotImplementedError

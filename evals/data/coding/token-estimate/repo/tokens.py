
def estimate_tokens(text: str) -> int:
    """Tokens in text without a tokenizer: every 4 ASCII characters count
    as one token (rounded down), every non-ASCII character counts as one
    token, plus 1 for the message. "" is 1."""
    raise NotImplementedError

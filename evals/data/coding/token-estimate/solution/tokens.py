
def estimate_tokens(text: str) -> int:
    a = sum(1 for c in text if ord(c) < 128)
    return a // 4 + (len(text) - a) + 1

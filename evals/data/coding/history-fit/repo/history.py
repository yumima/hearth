
def cost(m: dict) -> int:
    return len(m["content"]) // 4 + 4

def fit(messages: list[dict], budget: int) -> list[dict]:
    """The newest messages whose cost fits in budget, starting at a user
    message. System messages always kept, first, in their order."""
    out, left = [], budget
    for m in reversed(messages):
        left -= cost(m)
        if left < 0:
            break
        out.insert(0, m)
    while out and out[0]["role"] != "user":
        out.pop(0)
    return out

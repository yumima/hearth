
def cost(m: dict) -> int:
    return len(m["content"]) // 4 + 4

def fit(messages: list[dict], budget: int) -> list[dict]:
    system = [m for m in messages if m["role"] == "system"]
    rest = [m for m in messages if m["role"] != "system"]
    left = budget - sum(cost(m) for m in system)
    out = []
    for m in reversed(rest):
        left -= cost(m)
        if left < 0:
            break
        out.insert(0, m)
    while out and out[0]["role"] != "user":
        out.pop(0)
    return system + out

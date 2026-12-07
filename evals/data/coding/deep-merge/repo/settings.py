
def merge(defaults: dict, override: dict) -> dict:
    """defaults with override laid over it: nested dicts merge, anything
    else (lists included) is replaced."""
    out = defaults
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = merge(out[k], v)
        else:
            out[k] = v
    return out


import re

KINDS = {"string": str, "integer": int, "boolean": bool, "number": (int, float)}

def _coerce(v, want):
    if want == "integer":
        if isinstance(v, float) and v.is_integer():
            return int(v)
        if isinstance(v, str) and re.fullmatch(r"-?\d+", v.strip()):
            return int(v)
    if want == "boolean" and isinstance(v, str) and v.lower() in ("true", "false"):
        return v.lower() == "true"
    return None

def check(args: dict, schema: dict) -> str | None:
    for k in schema.get("required", []):
        if k not in args:
            return f"missing {k}"
    for k, v in list(args.items()):
        want = schema["properties"].get(k, {}).get("type")
        if want not in KINDS:
            continue
        ok = isinstance(v, KINDS[want]) and not (want in ("integer", "number") and isinstance(v, bool))
        if not ok:
            c = _coerce(v, want)
            if c is None:
                return f"{k} should be {want}"
            args[k] = c
    return None

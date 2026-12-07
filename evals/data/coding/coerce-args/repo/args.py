
KINDS = {"string": str, "integer": int, "boolean": bool, "number": (int, float)}

def check(args: dict, schema: dict) -> str | None:
    """None if args fit the schema, else what is wrong."""
    for k in schema.get("required", []):
        if k not in args:
            return f"missing {k}"
    for k, v in args.items():
        want = schema["properties"].get(k, {}).get("type")
        if want in KINDS and not isinstance(v, KINDS[want]):
            return f"{k} should be {want}"
    return None

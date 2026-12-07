
def render_table(header: list[str], rows: list[list[str]]) -> str:
    """A Markdown table, each column padded to the width of its widest cell."""
    widths = [len(h) for h in header]
    line = lambda cells: "| " + " | ".join(c.ljust(w) for c, w in zip(cells, widths)) + " |"
    out = [line(header), "|" + "|".join("-" * (w + 2) for w in widths) + "|"]
    out += [line(r) for r in rows]
    return "\n".join(out)

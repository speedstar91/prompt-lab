"""Text-only tables and bars (no matplotlib: nothing compiled needed)."""


def bar(value, max_value, width=30):
    n = 0 if not max_value else round(width * value / max_value)
    return "█" * max(n, 1 if value else 0)


def table(headers, rows):
    rows = [[str(c) for c in r] for r in rows]
    w = [max(len(str(h)), *(len(r[i]) for r in rows)) if rows else len(str(h)) for i, h in enumerate(headers)]
    line = lambda cells: " | ".join(str(c).ljust(w[i]) for i, c in enumerate(cells))
    out = [line(headers), "-+-".join("-" * x for x in w)] + [line(r) for r in rows]
    return "\n".join(out)

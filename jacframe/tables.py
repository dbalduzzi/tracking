"""Printed tables, medians over finite values, and rank statistics.

`table` prints a plain table and `ruled_table` one ruled in the style of the paper; both print to
stdout, and what they print ends up in reports/, so their layout is fixed. median, fmt, rank, spearman and partial_spearman return numbers or text.
"""

import numpy as np


def median(values):
    """The median of the finite values (nan if there are none)."""
    v = np.asarray([x for x in values if x == x], float)
    return float(np.median(v)) if len(v) else float("nan")


def table(header, rows, width=6):
    """Print rows (label, number, ...) under a header: two decimals, nan as '-'."""
    first = max(len(str(r[0])) for r in [header] + list(rows)) + 1
    widths = [max(width, len(h) + 1) for h in header[1:]]

    def cell(x, k):
        if isinstance(x, (str, int)):
            return f"{x:>{k}}"
        return f"{'-':>{k}}" if x != x else f"{x:>{k}.2f}"

    print(f"{header[0]:<{first}}" + "".join(f"{h:>{k}}" for h, k in zip(header[1:], widths)))
    for r in rows:
        print(f"{str(r[0]):<{first}}" + "".join(cell(x, k) for x, k in zip(r[1:], widths)))


def fmt(v, nd=2):
    """A number as text, to nd decimals ('—' for None or nan)."""
    if v is None:
        return "—"
    if isinstance(v, str):
        return v
    v = float(v)
    if not np.isfinite(v):
        return "—"
    return f"{v:.{nd}f}"


def ruled_table(header, rows, nd=2):
    """Print rows under a header and a rule, the first column left, the rest right (the style of
    "Weighing the World")."""
    cells = [[str(h) for h in header]] + [[r[0]] + [fmt(v, nd) for v in r[1:]] for r in rows]
    widths = [max(len(c[i]) for c in cells) for i in range(len(header))]
    for k, c in enumerate(cells):
        columns = [c[0].ljust(widths[0])] + [x.rjust(widths[i]) for i, x in enumerate(c[1:], 1)]
        print("  ".join(columns).rstrip())
        if k == 0:
            print("  ".join("-" * w for w in widths))


def rank(a):
    """The ranks of a's values, 0 for the smallest (ties broken by order)."""
    return np.argsort(np.argsort(np.asarray(a, float))).astype(float)


def spearman(a, b):
    """The rank correlation of a and b."""
    return float(np.corrcoef(rank(a), rank(b))[0, 1])


def partial_spearman(a, b, c):
    """The rank correlation of a and b with c partialled out."""
    ra, rb, rc = rank(a), rank(b), rank(c)
    r_ab = np.corrcoef(ra, rb)[0, 1]
    r_ac = np.corrcoef(ra, rc)[0, 1]
    r_bc = np.corrcoef(rb, rc)[0, 1]
    return float((r_ab - r_ac * r_bc) / np.sqrt((1 - r_ac**2) * (1 - r_bc**2)))

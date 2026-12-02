"""Printed tables for the full reports (`report()` of each experiment): seed ranges and ruled columns.

Shared by Experiments 1, 4, 7 and 8; the notebook's summaries use reports.py's `span` instead.
"""

from jacframe.tables import fmt


def seed_range(values, nd=2):
    """The range of the finite values over seeds, as 'lo–hi' (or one number when they agree to nd
    decimals; '–' when there are none)."""
    finite = [x for x in values if x is not None and x == x]
    if not finite:
        return "–"
    lo, hi = min(finite), max(finite)
    return f"{lo:.{nd}f}" if abs(hi - lo) < 10**-nd / 2 else f"{lo:.{nd}f}–{hi:.{nd}f}"


def show(header, rows, nd=2):
    """Print rows under a header and a rule, the first column left, the rest right (numbers that are not
    ints formatted by jacframe's fmt to nd decimals)."""
    cells = [[str(h) for h in header]] + [
        [str(r[0])] + [fmt(v, nd) if not isinstance(v, (str, int)) else str(v) for v in r[1:]] for r in rows]
    widths = [max(len(c[i]) for c in cells) for i in range(len(header))]
    for k, c in enumerate(cells):
        print("  ".join([c[0].ljust(widths[0])]
                        + [x.rjust(widths[i]) for i, x in enumerate(c[1:], 1)]).rstrip())
        if k == 0:
            print("  ".join("-" * x for x in widths))

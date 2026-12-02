"""What the notebook prints: a short summary per section, and the full tables in reports/.

Each section of the notebook writes everything its `report()` prints, unchanged, to
reports/<name>.txt (`write_full_report`), then prints the section's summary (`print_summary`): a
header line and one line per claim, in plain words with the numbers behind it, none wider than
WIDTH characters. The summaries are built in each experiment module's `summary()`, from the same
cached results as its `report()`.

In the fast mode the files go to reports/fast/, so a smoke test leaves the shipped reports alone.
"""

import contextlib
import os
import textwrap

from . import settings

WIDTH = 100  # the widest line a summary prints


def folder():
    """The folder of the full reports, relative to the working directory (the notebook's)."""
    return os.path.join("reports", "fast") if settings.FAST else "reports"


def write_full_report(name, *printers):
    """Call each printing function with its output going to reports/<name>.txt (rewritten), a blank
    line between them, and print one line naming the file."""
    os.makedirs(folder(), exist_ok=True)
    path = os.path.join(folder(), f"{name}.txt")
    with open(path, "w", encoding="utf-8") as file, contextlib.redirect_stdout(file):
        for k, printer in enumerate(printers):
            if k:
                print()
            printer()
    print(f"The full tables: {path}")


def print_summary(header, lines):
    """Print a summary: the header, then each line (a string, or a list of strings), wrapped at
    WIDTH with continuation lines indented."""
    for line in [header] + _flatten(lines):
        print(textwrap.fill(line, WIDTH, subsequent_indent="      ", break_on_hyphens=False))


def _flatten(lines):
    """The lines, with lists of lines spliced in."""
    out = []
    for line in lines:
        out += line if isinstance(line, list) else [line]
    return out


def number(x, digits=2):
    """A number as text to `digits` decimals ('–' for None or nan), without a sign on zero."""
    if x is None or x != x:
        return "–"
    text = f"{x:.{digits}f}"
    return text[1:] if text.startswith("-") and float(text) == 0 else text


def span(values, digits=2):
    """The range of the finite values as 'lo–hi' ('lo to hi' when lo is negative), or one number when
    they agree to `digits` decimals; '–' when there are none."""
    finite = [x for x in values if x is not None and x == x]
    if not finite:
        return "–"
    lo, hi = number(min(finite), digits), number(max(finite), digits)
    if lo == hi:
        return lo
    return f"{lo} to {hi}" if lo.startswith("-") else f"{lo}–{hi}"


def tiny(x):
    """A small number, such as a deviation from the mixing lemma's form, in scientific notation."""
    return f"{x:.1e}"


def tiny_span(values):
    """The range of small numbers in scientific notation, 'lo to hi'."""
    return f"{tiny(min(values))} to {tiny(max(values))}"

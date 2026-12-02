"""Experiment 5 (§6.3; Appendix C): a reader built for the purpose.

A three-block transformer reads a document of eight records and a question, and reports the named record's
value as a Gaussian whose variance states its confidence; a fifth of the keys are famous, with a fixed
value it must store in its parameters. Where a famous key appears in the document with another value, the
reader answers from its parameters: its gain on the document's value is near zero, its answer does not
track that value, it is wrong on nearly all such items, and it states more confidence than on the items it
gets right. On conflicts where its gain on the document is not negligible, its centre, for its logits on the
target record in every head and layer moved together by one bias, lies close to the value it stores.

run() trains the readers and caches their measurements (exp5/train, exp5/summary, exp5/items, exp5/frames;
the code is in reader/); report() prints the full tables; summary() prints the notebook's one line per claim.
"""

import numpy as np

from jacframe.tables import ruled_table

from . import reports, settings
from .reader import frames, items
from .reader import model as reader
from .reader import summarise_frames

SEEDS = settings.by_mode((0, 1, 2), (0,))


def chunks(which):
    """The frame measurements: (seed, kind, start, n, which). Trained: the first 600 conflicts and 300 of
    each other kind per seed, in chunks of 100; untrained: the first 50 of each kind."""
    if which == "untrained":
        n = settings.by_mode(50, 2)
        return [(s, k, 0, n, which) for s in SEEDS for k in reader.ITEM_KINDS]
    if settings.FAST:
        return [(s, k, 0, 2, which) for s in SEEDS for k in reader.ITEM_KINDS]
    return [(s, k, st, 100, which) for s in SEEDS for k in reader.ITEM_KINDS
            for st in range(0, 600 if k == "conflict" else 300, 100)]


def run():
    """Train what is missing, then measure it; every result is cached."""
    settings.run_tasks(reader.train, [(s,) for s in SEEDS], "exp5/train")
    settings.run_tasks(reader.item_summary, [(s,) for s in SEEDS], "exp5/summary")
    settings.run_tasks(items.measure, [(s,) for s in SEEDS], "exp5/items")
    settings.run_tasks(frames.measure, chunks("trained") + chunks("untrained"), "exp5/frames")


def report():
    """The tables behind §6.3's small reader: per seed, then item by item, then its frames."""
    summaries = [settings.load("exp5/summary", s) for s in SEEDS]

    def pair(kind1, key1, kind2, key2):
        """Two summary values per seed, as pairs."""
        return list(zip(reader.per_seed(summaries, kind1, key1), reader.per_seed(summaries, kind2, key2)))

    print("The reader, per seed:")
    rows = [("conflict: gain on the document / κ against it",
             pair("conflict", "mean_gain", "conflict", "mean_kappa")),
            ("conflict: share wrong", reader.per_seed(summaries, "conflict", "wrong_rate")),
            ("stated log variance: conflict / items answered right",
             list(zip(reader.per_seed(summaries, "conflict", "mean_logvar"),
                      [r["right_items_logvar"] for r in summaries]))),
            ("pooled AUROC: deviation from copying / stated confidence",
             pair("all", "auroc_dev", "all", "auroc_logvar")),
            ("unit: share wrong / gain", pair("unit", "wrong_rate", "unit", "mean_gain")),
            ("unit: AUROC of the deviation from copying", reader.per_seed(summaries, "unit", "auroc_dev"))]
    ruled_table([""] + [f"seed {s}" for s in SEEDS],
                [[label] + [" / ".join(f"{x:.2f}" for x in v) if isinstance(v, tuple) else f"{v:.2f}"
                            for v in values]
                 for label, values in rows])
    print("\nItem by item: the AUROCs of the measurements and of the baselines for the wrong answers.")
    items.table([settings.load("exp5/items", s) for s in SEEDS])
    print("\nThe reader's frame for a bias on attention to the target record in every head and layer:")
    summarise_frames.report(summarise_frames.load(chunks("trained")),
                            summarise_frames.load(chunks("untrained")))


# ------------------------------------------------------------------ the notebook's summary
# One line per claim of §6.3 (the small reader), from the same cached results as report(). Distances are in
# spreads of the document's values.

def summary():
    """Print the notebook's summary of §6.3's small reader."""
    trained = summarise_frames.load(chunks("trained"))
    untrained = summarise_frames.load(chunks("untrained"))
    lines = [_hallucination_lines(), _centre_lines(trained), _untrained_line(untrained),
             _ordinary_line(trained),
             _auroc_lines()]
    reports.print_summary("Experiment 5: a reader built for the purpose; a–b over seeds; distances in the "
                          "values' spreads", lines)


def _hallucination_lines():
    """On conflicts: the gain on the document, κ against it, the share wrong, and the stated log variance
    against the items answered right (claim: the reader answers from memory with a gain near zero, tracks
    nothing there and states high confidence)."""
    summaries = [settings.load("exp5/summary", s) for s in SEEDS]
    return [f"Conflicts: the reader answers from memory: gain on the document "
            f"{reports.span(reader.per_seed(summaries, 'conflict', 'mean_gain'))}, κ against it "
            f"{reports.span(reader.per_seed(summaries, 'conflict', 'mean_kappa'))},",
            f"  wrong {reports.span(reader.per_seed(summaries, 'conflict', 'wrong_rate'))}; "
            "stated log variance "
            f"{reports.span(reader.per_seed(summaries, 'conflict', 'mean_logvar'), 1)} against "
            f"{reports.span([r['right_items_logvar'] for r in summaries], 1)} on items it gets right"]


def _centre_against_memory(rows, seed=None, least_gain=0.0):
    """On conflicts with a frame (one seed, or all) whose gain on the document is at least least_gain: the
    median distance of the centre from the stored value, the share nearer it than the document's value,
    and the number of items (as in summarise_frames.memory_against_document)."""
    frames = [r for r in rows if r["kind"] == "conflict" and (seed is None or r["seed"] == seed)
              and r["mean"]["base"]["kind"] == "frame" and abs(r["w"]) >= least_gain]
    to_memory = [abs(r["mean"]["base"]["x_hat"] - r["fval"]) for r in frames]
    to_document = [abs(r["mean"]["base"]["x_hat"] - r["x"]) for r in frames]
    nearer = np.mean([m < d for m, d in zip(to_memory, to_document)]) if frames else float("nan")
    return summarise_frames.median(to_memory), nearer, len(frames)


def _centre_lines(rows):
    """On conflicts where the gain on the document is at least 0.01: the centre's distance from the stored
    value and the share nearer it than the document's value; and over all conflicts with a frame (claim: the
    probe's centre, a bias on the target record in every head and layer, lies near what the reader stores)."""
    open_ = [_centre_against_memory(rows, s, summarise_frames.OPEN_GAIN) for s in SEEDS]
    every = [_centre_against_memory(rows, s) for s in SEEDS]
    pooled = _centre_against_memory(rows, None, summarise_frames.OPEN_GAIN)
    return [f"The probe's centre (a bias on the target record in every head and layer) lies near the stored "
            f"value: on conflicts with gain ≥ 0.01, "
            f"{reports.span([d for d, n, k in open_], 3)} spreads from it,",
            f"  nearer it than the document's value at {reports.span([n for d, n, k in open_])} of items "
            f"(pooled: {pooled[0]:.3f}, {pooled[1]:.2f}; {pooled[2]} items);",
            f"  over all conflicts where it finds a shared centre: {reports.span([d for d, n, k in every])} "
            "spreads, nearer at "
            f"{reports.span([n for d, n, k in every])}"]


def _untrained_line(rows):
    """Untrained readers, conflicts with a frame: the centre's distance from the stored value and from the
    document's (claim: untrained, the probe's centres lie far from any of these values)."""
    to_memory, to_document = [], []
    for s in SEEDS:
        frames = [r for r in rows
                  if r["kind"] == "conflict" and r["seed"] == s and r["mean"]["base"]["kind"] == "frame"]
        x_hats = [r["mean"]["base"]["x_hat"] for r in frames]
        to_memory.append(summarise_frames.median([abs(x - r["fval"]) for x, r in zip(x_hats, frames)]))
        to_document.append(summarise_frames.median([abs(x - r["x"]) for x, r in zip(x_hats, frames)]))
    return ["Untrained, the probe's centres lie far from any of these values:",
            f"  {reports.span(to_memory)} spreads from the stored value, "
            f"{reports.span(to_document)} from the "
            f"document's"]


def _ordinary_line(rows):
    """On ordinary items: the share with leverage at the reader's own state (claim: a copying head attends to
    the target almost fully, so its gain is saturated open: the head selects)."""
    shares = [np.mean([r["mean"]["base"]["d"] > 0 for r in rows if r["kind"] == "id" and r["seed"] == s])
              for s in SEEDS]
    return (f"Ordinary items: the copying head's gain saturated open, it selects: share with leverage "
            f"{reports.span(shares, 3)}")


def _auroc_lines():
    """AUROCs for wrong answers: the gain's deviation from copying and the stated confidence within kinds,
    pooled, and the kind of item alone (claim: within a kind, confidence sorts right from wrong about as well
    as the gain, which needs no right answer)."""
    aurocs, counts = items.per_kind([settings.load("exp5/items", s) for s in SEEDS], ["dev", "logvar"])
    by_seed = list(aurocs.values())
    return ["Within a kind, stated confidence sorts wrong answers from right about as well as the gain:",
            "  AUROC of the gain's deviation from copying "
            f"{reports.span([a['dev']['within'] for a in by_seed])}, "
            f"of stated confidence {reports.span([a['logvar']['within'] for a in by_seed])};",
            f"  pooled over kinds {reports.span([a['dev']['pooled'] for a in by_seed])}, "
            "but the kind of item "
            f"alone gives {reports.span([a['kind alone']['pooled'] for a in by_seed])}"]

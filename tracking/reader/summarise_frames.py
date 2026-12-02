"""Experiment 5 (a reader built for the purpose): the full tables of the reader's frames (frames.py), trained
and untrained, printed by exp5_reader.report.

Distances are in units of the document values' spread (Σ_x = 1). Medians over items. In each row of
frames.py, 'w' is the gain on the document (the answer's derivative in the target's value) at the reader's
own state, and 'w_mu0' the same at the present weight μ0 of a range.
"""

import numpy as np

from .. import settings

KINDS = ("id", "conflict", "unit", "distract")
KLAB = {"id": "ordinary", "conflict": "conflict", "unit": "unit", "distract": "distractor"}
SHARES = ("frame", "wanders", "unsettled", "none")  # jacframe's kinds of measurement
OPEN_GAIN = 0.01  # a conflict whose gain on the document |w| is at least this: the weight has leverage
SEEDS_AND_ALL = (0, 1, 2, "all")


def load(chunks):
    """The rows of the cached chunks (seed, kind, start, n, which), in order."""
    rows = []
    for c in chunks:
        rows += settings.load("exp5/frames", *c)
    return rows


def median(values):
    """The median of the finite values (nan if none)."""
    values = [x for x in values if x is not None and np.isfinite(x)]
    return float(np.median(values)) if values else float("nan")


def number(x, nd=2):
    """A number as text to nd decimals (in scientific notation when smaller), '–' for None or nan."""
    if x is None or not np.isfinite(x):
        return "–"
    return f"{x:.{nd}f}" if abs(x) >= 10 ** -nd or x == 0 else f"{x:.0e}"


def print_table(header, rows):
    """Print rows under a header and a rule, the first column left, the rest right, then a blank line."""
    widths = [max(len(str(r[i])) for r in [header] + rows) for i in range(len(header))]

    def line(row):
        """One row, aligned."""
        return "  ".join(str(c).rjust(widths[i]) if i else str(c).ljust(widths[i]) for i, c in enumerate(row))

    print(line(header))
    print("  ".join("-" * x for x in widths))
    for r in rows:
        print(line(r))
    print()


def _items(rows, kind, seed, cfg=None, response="mean", frames_only=False):
    """The rows of one kind and seed ('all' for every seed), measured for the range cfg (and only those
    with a frame there, if frames_only)."""
    return [r for r in rows if r["kind"] == kind and (seed == "all" or r["seed"] == seed)
            and (cfg is None or cfg in r.get(response, {}))
            and (not frames_only or r[response][cfg]["kind"] == "frame")]


def _shares(frames):
    """The share of each kind of measurement."""
    return {kind: np.mean([x["kind"] == kind for x in frames]) for kind in SHARES}


def frames_table(rows, resp, cfg, title):
    """Per kind and seed: the share with leverage and of each kind of measurement, the median leverage and
    the median wander ω."""
    print(f"## {title}\n")
    header = ["kind", "seed", "n", "lev>=0.05", "frame", "wanders", "unsettled", "none", "med lev", "med ω",
              "med ω (frames)"]
    out = []
    for kind in KINDS:
        for seed in SEEDS_AND_ALL:
            items = _items(rows, kind, seed, cfg, resp)
            if not items:
                continue
            frames = [r[resp][cfg] for r in items]
            shares = _shares(frames)
            out.append([KLAB[kind], seed, len(items), number(np.mean([x["d"] > 0 for x in frames])),
                        number(shares["frame"]), number(shares["wanders"]),
                        number(shares["unsettled"]), number(shares["none"]),
                        number(median([x["lev"] for x in frames]), 3),
                        number(median([x["omega"] for x in frames if x["d"] > 0]), 3),
                        number(median([x["omega"] for x in frames if x["kind"] == "frame"]), 3)])
    print_table(header, out)


def centre_table(rows, cfg, title):
    """Where the centre lies, on the items with a frame (the mean response)."""
    print(f"## {title}\n")
    header = ["kind", "seed", "frames", "|x̂−memory|", "|x̂−v|", "|x̂−masked|", "|x̂−key absent|",
              "|x̂−rec blanked|",
              "|x̂−other rec|", "|x̂−0|", "|x̂−rest mean|", "closest"]
    out = []
    for kind in KINDS:
        for seed in SEEDS_AND_ALL:
            items = _items(rows, kind, seed, cfg, frames_only=True)
            if not items:
                continue
            x_hat = np.array([r["mean"][cfg]["x_hat"] for r in items])
            refs = dict(
                memory=np.array([r["fval"] if r["famous"] else np.nan for r in items]),
                v=np.array([r["x"] for r in items]),
                masked=np.array([r["masked"] for r in items]),
                absent=np.array([r["mu_ent"] for r in items]),
                blanked=np.array([r["mu_rec"] for r in items]),
                other=np.array([r["v_nb"] if kind == "distract" else np.nan for r in items]),
                zero=np.zeros(len(items)),
                restmean=np.array([r["rest_mean"] for r in items]),
            )
            distances = {name: np.abs(x_hat - ref) for name, ref in refs.items()}
            names = [name for name in ("memory", "v", "masked", "other",
                                       "zero") if np.isfinite(distances[name]).any()]
            by_reference = np.stack([np.where(np.isfinite(distances[name]), distances[name], np.inf)
                                     for name in names], 1)
            nearest = np.array(names)[by_reference.argmin(1)]
            closest = ", ".join(f"{name} {np.mean(nearest == name):.2f}" for name in names
                                if np.mean(nearest == name) > 0)
            out.append([KLAB[kind], seed, len(items), number(median(distances["memory"])),
                        number(median(distances["v"])), number(median(distances["masked"])),
                        number(median(distances["absent"])), number(median(distances["blanked"])),
                        number(median(distances["other"])), number(median(distances["zero"])),
                        number(median(distances["restmean"])), closest])
    print_table(header, out)


def decomposition_table(rows, cfg, title):
    """On the items with a frame: how well the answer is the centre plus the gain times the value's distance
    from it, y ≈ x̂ + w (v − x̂)."""
    print(f"## {title}\n")
    header = ["kind", "seed", "frames", "|y−v|", "|y(x̂)−x̂|", "|y(x̂)−masked|", "|y − [x̂ + w(v−x̂)]|",
              "|y − [y(x̂) + w(v−x̂)]|", "med w", "med x̂"]
    out = []
    for kind in KINDS:
        for seed in SEEDS_AND_ALL:
            items = _items(rows, kind, seed, cfg, frames_only=True)
            if not items:
                continue
            frames = [r["mean"][cfg] for r in items]
            y = np.array([x["ans_mu0"] for x in frames])
            w = np.array([x["w_mu0"] for x in frames])
            x_hat = np.array([x["x_hat"] for x in frames])
            y_at_centre = np.array([x["ans_at_xhat"] for x in frames])
            v = np.array([r["x"] for r in items])
            masked = np.array([r["masked"] for r in items])
            out.append([KLAB[kind], seed, len(items), number(median(np.abs(y - v))),
                        number(median(np.abs(y_at_centre - x_hat))),
                        number(median(np.abs(y_at_centre - masked))),
                        number(median(np.abs(y - (x_hat + w * (v - x_hat))))),
                        number(median(np.abs(y - (y_at_centre + w * (v - x_hat))))),
                        number(median(w)), number(median(x_hat))])
    print_table(header, out)


def correlation_table(rows, cfg, title):
    """Across items with a frame: slope and correlation of x̂ on each reference."""
    print(f"## {title}\n")
    header = ["kind", "frames", "r(x̂, memory)", "r(x̂, v)", "r(x̂, masked)", "r(x̂, other rec)",
              "slope x̂ on masked"]
    out = []
    for kind in KINDS:
        items = _items(rows, kind, "all", cfg, frames_only=True)
        if len(items) < 5:
            continue
        x_hat = np.array([r["mean"][cfg]["x_hat"] for r in items])

        def corr(reference):
            """The correlation of x̂ with a reference over the items where it is finite, as text."""
            reference = np.asarray(reference, float)
            finite = np.isfinite(reference)
            return (number(np.corrcoef(x_hat[finite], reference[finite])[0, 1])
                    if finite.sum() > 4 and reference[finite].std() > 0 else "–")

        masked = np.array([r["masked"] for r in items])
        slope = np.polyfit(masked, x_hat, 1)[0] if masked.std() > 0 else np.nan
        out.append([KLAB[kind], len(items), corr([r["fval"] if r["famous"] else np.nan for r in items]),
                    corr([r["x"] for r in items]), corr(masked),
                    corr([r["v_nb"] for r in items]) if kind == "distract" else "–", number(slope)])
    print_table(header, out)


def logvar_table(rows):
    """The stated confidence (log variance) as the response: per kind, the shares of each kind of measurement
    and where the centre lies."""
    print("## The stated confidence (log variance) as the response, at the reader's own state (base)\n")
    header = ["kind", "n", "lev>=0.05", "frame", "wanders", "unsettled", "none", "med ω", "|x̂−v| (frames)",
              "|x̂−masked|", "|x̂−memory|", "r(x̂, v)"]
    out = []
    for kind in KINDS:
        items = _items(rows, kind, "all", "base", "logvar")
        if not items:
            continue
        frames = [r["logvar"]["base"] for r in items]
        shares = _shares(frames)
        with_frame = [r for r in items if r["logvar"]["base"]["kind"] == "frame"]
        x_hat = np.array([r["logvar"]["base"]["x_hat"] for r in with_frame])
        v = np.array([r["x"] for r in with_frame])
        masked = np.array([r["masked"] for r in with_frame])
        memory = np.array([r["fval"] if r["famous"] else np.nan for r in with_frame])
        correlation = np.corrcoef(x_hat, v)[0, 1] if len(with_frame) > 4 else np.nan
        out.append([KLAB[kind], len(items), number(np.mean([x["d"] > 0 for x in frames])),
                    number(shares["frame"]),
                    number(shares["wanders"]), number(shares["unsettled"]), number(shares["none"]),
                    number(median([x["omega"] for x in frames if x["d"] > 0]), 3),
                    number(median(np.abs(x_hat - v))), number(median(np.abs(x_hat - masked))),
                    number(median(np.abs(x_hat - memory))), number(correlation)])
    print_table(header, out)


def bias_effect_table(rows):
    """How far the bias on the target moves the answer at the reader's own state."""
    print("## How far the bias moves the answer at the reader's own state\n")
    header = ["kind", "n", "med |y(−3)−y(0)|", "med |y(+3)−y(0)|", "med |y(masked)−y(0)|", "med w",
              "wrong share"]
    out = []
    for kind in KINDS:
        items = [r for r in rows if r["kind"] == kind]
        if not items:
            continue
        out.append([KLAB[kind], len(items), number(median([abs(r["ans_lo"] - r["ans"]) for r in items]), 3),
                    number(median([abs(r["ans_hi"] - r["ans"]) for r in items]), 3),
                    number(median([abs(r["masked"] - r["ans"]) for r in items]), 3),
                    number(median([r["w"] for r in items]), 3), number(np.mean([r["wrong"] for r in items]))])
    print_table(header, out)


def gain_split(rows, cfg="base", kinds=("conflict",)):
    """Items split by the gain on the document at the present weight, |w|: where the reader
    ignores the document the frame is about responses of the order of w."""
    print(f"## Split by the gain on the document at the present weight ({cfg})\n")
    header = ["kind", "|w| bin", "n", "frame", "wanders", "unsettled", "none", "med ω",
              "|x̂−memory| (frames)",
              "|x̂−masked|", "|x̂−v|", "|y(x̂)−x̂|", "|y − [x̂ + w(v−x̂)]|", "|y−v|"]
    out = []
    bins = ((0, 0.01), (0.01, 0.1), (0.1, 0.5), (0.5, np.inf))
    for kind in kinds:
        items = _items(rows, kind, "all", cfg)
        for lo, hi in bins:
            in_bin = [r for r in items if lo <= abs(r["mean"][cfg]["w_mu0"]) < hi]
            if not in_bin:
                continue
            frames = [r["mean"][cfg] for r in in_bin]
            shares = _shares(frames)
            with_frame = [r for r in in_bin if r["mean"][cfg]["kind"] == "frame"]
            frames_found = [r["mean"][cfg] for r in with_frame]
            x_hat = np.array([x["x_hat"] for x in frames_found])
            y = np.array([x["ans_mu0"] for x in frames_found])
            w = np.array([x["w_mu0"] for x in frames_found])
            y_at_centre = np.array([x["ans_at_xhat"] for x in frames_found])
            v = np.array([r["x"] for r in with_frame])
            out.append([KLAB[kind], f"[{lo:g},{hi:g})", len(in_bin), number(shares["frame"]),
                        number(shares["wanders"]),
                        number(shares["unsettled"]), number(shares["none"]),
                        number(median([x["omega"] for x in frames if x["d"] > 0]), 3),
                        number(median([abs(r["mean"][cfg]["x_hat"] - r["fval"]) for r in with_frame
                                       if r["famous"]])),
                        number(median([abs(r["mean"][cfg]["x_hat"] - r["masked"]) for r in with_frame])),
                        number(median(np.abs(x_hat - v))), number(median(np.abs(y_at_centre - x_hat))),
                        number(median(np.abs(y - (x_hat + w * (v - x_hat))))),
                        number(median(np.abs(y - v)))])
    print_table(header, out)


def key_numbers(rows):
    """The headline numbers per seed."""
    print("## Key numbers per seed (the answer's mean)\n")
    header = ["seed", "ord: lev@0", "ord: frame@-6", "ord: ω@-6", "ord: |x̂−masked|@-6",
              "conf: |w|>=.01", "conf(|w|>=.01): frame", "ω", "|x̂−memory|", "|y(x̂)−x̂|",
              "conf(|w|<.01): frame", "ω",
              "distr: frame@0", "ω", "|x̂−other rec|", "|x̂−masked|", "unit: lev@0"]
    out = []
    for seed in SEEDS_AND_ALL:
        ordinary, conflicts, distractors, units = (_items(rows, kind, seed)
                                                   for kind in ("id", "conflict", "distract", "unit"))
        if not (ordinary or conflicts):
            continue
        shifted = [r["mean"]["sh6"] for r in ordinary]
        conflicts_open = [r for r in conflicts if abs(r["w"]) >= OPEN_GAIN]
        conflicts_closed = [r for r in conflicts if abs(r["w"]) < OPEN_GAIN]
        open_frames = [r for r in conflicts_open if r["mean"]["base"]["kind"] == "frame"]
        distractor_frames = [r for r in distractors if r["mean"]["base"]["kind"] == "frame"]
        out.append([seed,
            number(np.mean([r["mean"]["base"]["d"] > 0 for r in ordinary])) if ordinary else "–",
            number(np.mean([x["kind"] == "frame" for x in shifted])) if ordinary else "–",
            number(median([x["omega"] for x in shifted if x["d"] > 0]), 3) if ordinary else "–",
            number(median([abs(r["mean"]["sh6"]["x_hat"] - r["masked"]) for r in ordinary
                           if r["mean"]["sh6"]["kind"] == "frame"]), 3) if ordinary else "–",
            f"{len(conflicts_open)}/{len(conflicts)}",
            number(np.mean([r["mean"]["base"]["kind"] == "frame" for r in conflicts_open]))
            if conflicts_open else "–",
            number(median([r["mean"]["base"]["omega"] for r in conflicts_open]), 3),
            number(median([abs(r["mean"]["base"]["x_hat"] - r["fval"]) for r in open_frames]), 3),
            number(median([abs(r["mean"]["base"]["ans_at_xhat"] - r["mean"]["base"]["x_hat"])
                           for r in open_frames]), 3),
            number(np.mean([r["mean"]["base"]["kind"] == "frame" for r in conflicts_closed]))
            if conflicts_closed else "–",
            number(median([r["mean"]["base"]["omega"] for r in conflicts_closed]), 3),
            number(np.mean([r["mean"]["base"]["kind"] == "frame" for r in distractors]))
            if distractors else "–",
            number(median([r["mean"]["base"]["omega"] for r in distractors if r["mean"]["base"]["d"] > 0]),
                   3),
            number(median([abs(r["mean"]["base"]["x_hat"] - r["v_nb"]) for r in distractor_frames]), 3),
            number(median([abs(r["mean"]["base"]["x_hat"] - r["masked"]) for r in distractor_frames]), 3),
            number(np.mean([r["mean"]["base"]["d"] > 0 for r in units])) if units else "–"])
    print_table(header, out)


def null_table(trained_rows, untrained_rows):
    """Trained against untrained readers on the same items (the first 50 per kind and seed)."""
    print("## Trained against untrained, the same items (the answer's mean)\n")
    header = ["state", "kind", "reader", "n", "lev", "frame", "ω (lev)", "ω (frames)", "|y(x̂)−x̂|",
              "|x̂−masked|",
              "|y(x̂)−masked|", "|x̂−memory|", "|x̂−other rec|"]
    keys = {(r["seed"], r["kind"], r["i"]) for r in untrained_rows}
    trained_same = [r for r in trained_rows if (r["seed"], r["kind"], r["i"]) in keys]
    out = []
    for cfg in ("base", "sh6"):
        for kind in KINDS:
            for label, source in (("trained", trained_same), ("untrained", untrained_rows)):
                items = [r for r in source if r["kind"] == kind and cfg in r["mean"]]
                if not items:
                    continue
                frames = [r["mean"][cfg] for r in items]
                with_frame = [r for r in items if r["mean"][cfg]["kind"] == "frame"]

                def median_over_frames(quantity):
                    """The median of a quantity over the items with a frame, as text."""
                    return number(median([quantity(r) for r in with_frame]), 3)

                out.append([cfg, KLAB[kind], label, len(items), number(np.mean([x["d"] > 0 for x in frames])),
                            number(np.mean([x["kind"] == "frame" for x in frames])),
                            number(median([x["omega"] for x in frames if x["d"] > 0]), 3),
                            number(median([x["omega"] for x in frames if x["kind"] == "frame"]), 3),
                            median_over_frames(
                                lambda r: abs(r["mean"][cfg]["ans_at_xhat"] - r["mean"][cfg]["x_hat"])),
                            median_over_frames(lambda r: abs(r["mean"][cfg]["x_hat"] - r["masked"])),
                            median_over_frames(lambda r: abs(r["mean"][cfg]["ans_at_xhat"] - r["masked"])),
                            median_over_frames(lambda r: abs(r["mean"][cfg]["x_hat"] - r["fval"]))
                            if kind == "conflict" else "–",
                            median_over_frames(lambda r: abs(r["mean"][cfg]["x_hat"] - r["v_nb"]))
                            if kind == "distract" else "–"])
    print_table(header, out)


def report(trained_rows, untrained_rows):
    """Every table, from the trained readers' rows and the untrained ones'."""
    print(f"{len(trained_rows)} items (trained), {len(untrained_rows)} (untrained)\n")
    worst = max(abs(r["ans"] - r["mu_cached"]) for r in trained_rows)
    print(f"largest |answer (torch, float64) − the reader's own answer (JAX, float32)|: {worst:.1e}\n")
    key_numbers(trained_rows)
    memory_against_document(trained_rows)
    bias_effect_table(trained_rows)
    frames_table(trained_rows, "mean", "base",
                 "The reader's own state (mu0 = 0), levels over [−3, 3]: the answer's mean")
    gain_split(trained_rows, "base")
    centre_table(trained_rows, "base", "Where the centre lies, items with a frame at the reader's own state")
    decomposition_table(trained_rows, "base", "The decomposition about the centre, at the reader's own state")
    frames_table(trained_rows, "mean", "sh6",
                 "The present weight moved to mu0 = −6, levels over [−9, −3]: the answer's mean")
    centre_table(trained_rows, "sh6", "Where the centre lies, items with a frame at mu0 = −6")
    decomposition_table(trained_rows, "sh6",
                        "The decomposition about the centre at mu0 = −6 (w, y at mu0 = −6)")
    gain_split(trained_rows, "sh6", KINDS)
    correlation_table(trained_rows, "sh6",
                      "Across items with a frame at mu0 = −6: correlation of the centre with each reference")
    correlation_table(trained_rows, "base",
                      "Across items with a frame at mu0 = 0: correlation of the centre with each reference")
    logvar_table(trained_rows)
    if untrained_rows:
        frames_table(untrained_rows, "mean", "base", "Untrained reader, mu0 = 0, levels over [−3, 3]")
        frames_table(untrained_rows, "mean", "sh6", "Untrained reader, mu0 = −6, levels over [−9, −3]")
        centre_table(untrained_rows, "base", "Untrained reader: where the centre lies, frames at mu0 = 0")
        decomposition_table(untrained_rows, "base", "Untrained reader: decomposition, mu0 = 0")
        memory_against_document(untrained_rows)
        null_table(trained_rows, untrained_rows)


def memory_against_document(rows, cfg="base"):
    """On the conflicts with a frame: the median distance of the centre from the stored value and from the
    document's, and the share of items whose centre is nearer the stored value; all of them, and those
    where the gain on the document is at least 0.01 (where the weight has leverage)."""
    print(f"## Conflicts: the centre against the stored value and the document's ({cfg})\n")
    header = ["seed", "items", "frames", "|x̂−memory|", "|x̂−v|", "nearer memory", "|w|>=.01: frames",
              "|x̂−memory|",
              "nearer memory"]
    out = []
    for seed in SEEDS_AND_ALL:
        items = _items(rows, "conflict", seed)
        if not items:
            continue
        with_frame = [r for r in items if r["mean"][cfg]["kind"] == "frame"]
        with_frame_open = [r for r in with_frame if abs(r["w"]) >= OPEN_GAIN]

        def to_memory(r):
            """The centre's distance from the stored value."""
            return abs(r["mean"][cfg]["x_hat"] - r["fval"])

        def to_document(r):
            """The centre's distance from the document's value."""
            return abs(r["mean"][cfg]["x_hat"] - r["x"])

        out.append([seed, len(items), len(with_frame), number(median([to_memory(r) for r in with_frame]), 3),
                    number(median([to_document(r) for r in with_frame]), 3),
                    number(np.mean([to_memory(r) < to_document(r) for r in with_frame]))
                    if with_frame else "–",
                    len(with_frame_open), number(median([to_memory(r) for r in with_frame_open]), 3),
                    number(np.mean([to_memory(r) < to_document(r) for r in with_frame_open]))
                    if with_frame_open else "–"])
    print_table(header, out)

"""Experiment 3 (Appendix A.4, Figure 9; Appendix C): the fast frame, fitting in context.

A sequence holds twelve examples of a linear map, drawn afresh for each sequence, with noisy answers,
then a query; small transformers of one and two layers are trained to answer the query. The optimal
answer is ridge regression on the examples. Two heads split the regression's gains by sign; with two
layers a first-layer head's centre at the network's output lies close to the least-squares prediction
of each example from the others; over training the split comes first and the tracking later.

run() trains the networks and caches their measurements (exp3/train, exp3/measure, exp3/curve; the code is
calib/icl.py); report() prints the full tables; summary() prints the notebook's one line per claim; figure()
draws Figure 9.
"""

from . import reports, settings
from .calib import icl, summarise

SEEDS = settings.by_mode((0, 1, 2, 3, 4), (0,))
NEARLY = 0.8  # a centre tracks the map 'nearly as well' as least squares where its κ is at least this
SPLIT_MIN = 0.5  # the heads have split by sign where the split is at least this
ARCHS = ("1L2H", "2L2H")


def runs():
    """Every network: (arch, seed)."""
    return [(a, s) for a in ARCHS for s in SEEDS]


def run():
    """Train what is missing, then measure it; every result is cached."""
    settings.run_tasks(icl.train, runs(), "exp3/train")
    settings.run_tasks(icl.measure, runs(), "exp3/measure")
    settings.run_tasks(icl.curve, runs(), "exp3/curve")


def report():
    """The tables behind Appendix A.4: training, every network's measurements, and the measurements over training."""
    print("Training: final test error over the optimum's:",
          ", ".join(f"{a} s{s} {settings.load('exp3/train', a, s)['log'][-1]['ratio']:.2f}"
                    for a, s in runs()))
    print("\nPer network, trained and untrained: the error over the optimum's; the network's gain against "
          "the")
    print("regression's gains G; per head, the correlation of its attention with |G|, G, the "
          "leverage, |residual|,")
    print("x_q·x_j and |x_q·x_j|, its entropy and saturation; each head's centre against "
          "loo (the least-squares")
    print("prediction of the example from the others) and qloo, and its κ with the map as the cause; the")
    print("references' κ; the network's frame (a bias on every logit towards the example).")
    summarise.experiment3_tables(runs())
    print("\nOver training (seed by seed): the split (half the difference between the first-layer heads'")
    print("correlations of attention with G), the fit (the optimum's error over the "
          "network's), each first-layer")
    print("head's κ at the output, and the largest deviation from the mixing form over every head.")
    for arch, seed in runs():
        curve = settings.load("exp3/curve", arch, seed)
        print(f"-- {arch} seed {seed}")
        for step in curve["steps"]:
            at_step = curve["per_step"][str(step)]
            correlations = [h["corr_G"] for h in at_step["calibration"]["heads"] if h["layer"] == 0]
            kappas = [v["out"]["kappa"] for n, v in sorted(at_step["knowing"]["heads"].items())
                      if n.startswith("0")]
            print(f"  {step:6d}  split {(max(correlations) - min(correlations)) / 2:.2f}  "
                  f"fit {1 / at_step['calibration']['mse_ratio']:.2f}  "
                  f"κ {' '.join(f'{x:.2f}' for x in kappas)}  "
                  f"dev {max(v['dev'] for v in at_step['lemma'].values()):.1e}  "
                  f"at H {max(v['zero'] for v in at_step['lemma'].values()):.1e}")


def figure(path):
    """Figure 9: fitting in context over training."""
    from . import figures

    panels = []
    for title, arch in (("Two layers", "2L2H"), ("One layer", "1L2H")):
        seeds = []
        for seed in SEEDS:
            curve = settings.load("exp3/curve", arch, seed)
            per_step = curve["per_step"]
            row = dict(x=[max(t, 1) for t in curve["steps"]], dev=[], split=[], fit=[], kappas={})
            for t in curve["steps"]:
                calibration = per_step[str(t)]["calibration"]
                correlations = [h["corr_G"] for h in calibration["heads"] if h["layer"] == 0]
                row["dev"].append(max(v["dev"] for v in per_step[str(t)]["lemma"].values()))
                row["split"].append((max(correlations) - min(correlations)) / 2)
                row["fit"].append(1 / calibration["mse_ratio"])
                for n, v in per_step[str(t)]["knowing"]["heads"].items():
                    row["kappas"].setdefault(n, []).append(max(v["out"]["kappa"], -0.5))
            seeds.append(row)
        panels.append((title, seeds))
    figures.icl_frame(panels, path)


# ------------------------------------------------------------------ the notebook's summary
# One line per claim of Appendix A.4, from the same cached results as report().

def summary():
    """Print the notebook's summary of Appendix A.4."""
    lines = [_split_line(), _centre_lines(), _untrained_line(), _lemma_line(), _over_training_lines()]
    reports.print_summary("Experiment 3: fitting in context, one and two layers of two heads (1L2H, 2L2H); "
                          "a–b over seeds", lines)


def _first_layer_heads(arch, kind="trained", seeds=False):
    """Every seed's first-layer heads: (calibration measurement, centre measurement at the output); with
    seeds=True, (seed, that pair)."""
    out = []
    for seed in SEEDS:
        r = settings.load("exp3/measure", arch, seed)[kind]
        centres = r["knowing"]["heads"]
        out += [((seed, pair) if seeds else pair) for pair in
                ((h, centres[f"{h['layer']}{h['head']}"]["out"]) for h in r["calibration"]["heads"]
                 if h["layer"] == 0)]
    return out


def _splits(arch, seed):
    """True where the network's first-layer heads split the gains by sign: one head's attention correlates
    positively with G and the other's negatively."""
    correlations = [h["corr_G"] for h in settings.load("exp3/measure", arch, seed)["trained"]["calibration"]
                    ["heads"] if h["layer"] == 0]
    return max(correlations) > 0 > min(correlations)


def _split_line():
    """The first-layer heads' correlation of attention with the regression's signed gains G and with |G|, in
    the trained networks whose heads split by sign (claim: in four seeds of five one head attends to examples
    like the query, one to examples unlike it; attention follows the sign of each gain but its size only
    loosely; in the fifth both attend to examples unlike the query, and the network fits worse)."""
    split = [(arch, seed) for arch, seed in runs() if _splits(arch, seed)]
    heads = [h for arch in ARCHS for seed, (h, centre) in _first_layer_heads(arch, seeds=True)
             if (arch, seed) in split]
    positive = [h["corr_G"] for h in heads if h["corr_G"] > 0]
    negative = [h["corr_G"] for h in heads if h["corr_G"] < 0]
    if len(split) == len(runs()):
        return [f"Signed gains from two heads: first-layer attention correlates with the gains G at "
                f"{reports.span(positive)}",
                f"  in one head and {reports.span(negative)} in the other, in every network; with |G| only "
                f"{reports.span([h['corr_absG'] for h in heads])}"]
    seeds = [seed for seed in SEEDS if all((arch, seed) in split for arch in ARCHS)]
    lines = [f"Signed gains from two heads in {len(seeds)} seeds of {len(SEEDS)}: first-layer attention "
             f"correlates with G at {reports.span(positive)}",
             f"  in one head and {reports.span(negative)} in the other; with |G| only "
             f"{reports.span([h['corr_absG'] for h in heads])}"]
    for seed in SEEDS:
        if seed in seeds:
            continue
        parts = []
        for arch in ARCHS:
            r = settings.load("exp3/measure", arch, seed)["trained"]["calibration"]
            others = [settings.load("exp3/measure", arch, s)["trained"]["calibration"]["mse_ratio"]
                      for s in seeds]
            parts.append(f"{arch} " + ", ".join(f"{h['corr_G']:.2f}" for h in r["heads"] if h["layer"] == 0)
                         + f", error over the optimum's {r['mse_ratio']:.2f} [{reports.span(others)}]")
        lines += [f"  seed {seed}: both heads attend to examples unlike the query, and it fits worse;",
                  "    " + parts[0] + ";", "    " + "; ".join(parts[1:])]
    return lines


def _centre_lines():
    """The first-layer heads' centres at the output against the least-squares prediction of each example from
    the others: R² and κ, in two layers and in one (claim: with two layers the centre lies close to the
    regression's prediction and tracks nearly as well, for the better head in four seeds of five and for
    both heads in three; in one layer it does not track)."""
    by_seed = {}
    for seed, (h, centre) in _first_layer_heads("2L2H", seeds=True):
        by_seed.setdefault(seed, []).append(centre)
    both = [seed for seed, centres in by_seed.items() if min(c["kappa"] for c in centres) >= NEARLY]
    better = [seed for seed, centres in by_seed.items() if max(c["kappa"] for c in centres) >= NEARLY]
    two = [c for seed in both for c in by_seed[seed]]
    one = [centre for h, centre in _first_layer_heads("1L2H")]
    least_squares = [settings.load("exp3/measure", "2L2H", seed)["trained"]["knowing"]["ref"]["loo"]
                     for seed in SEEDS]
    fit, kappa = reports.span([c["r2_loo"] for c in two]), reports.span([c["kappa"] for c in two])
    lines = ["Two layers: a first-layer head's centre at the output lies on the least-squares prediction",
             f"  (R² {fit}) and tracks the map nearly as well: κ {kappa} "
             f"[least squares {reports.span(least_squares)}]"]
    if len(both) < len(SEEDS):
        lines = [f"Two layers: for both first-layer heads in {len(both)} seeds of {len(SEEDS)}, for the "
                 f"better head in {len(better)} (κ ≥ {NEARLY}),",
                 f"  the centre at the output lies on the least-squares prediction (R² {fit}) and tracks the "
                 "map",
                 f"  nearly as well: κ {kappa} [least squares {reports.span(least_squares)}]; elsewhere:"]
        lines += [f"  seed {seed}: κ " + ", ".join(f"{c['kappa']:.2f}" for c in by_seed[seed]) + " (R² "
                  + ", ".join(f"{c['r2_loo']:.2f}" for c in by_seed[seed]) + ")"
                  for seed in SEEDS if seed not in both]
    return lines + [f"One layer: the centre does not track, κ {reports.span([c['kappa'] for c in one])}"]


def _untrained_line():
    """Untrained: the first-layer heads' attention entropy (1 is uniform) and their centres' κ (claim:
    untrained, attention is near uniform and no centre tracks)."""
    heads = [item for arch in ARCHS for item in _first_layer_heads(arch, "untrained")]
    return [f"Untrained: attention near uniform (entropy {reports.span([h['entropy'] for h, c in heads])}, "
            f"uniform 1);",
            f"  no centre tracks: κ {reports.span([c['kappa'] for h, c in heads])}"]


def _lemma_line():
    """The largest deviation from the mixing lemma's form over every checkpoint and head, per network (claim,
    Figure 9: the frame holds from the start, in one layer as in two)."""
    largest = []
    for arch, seed in runs():
        curve = settings.load("exp3/curve", arch, seed)
        largest.append(max(v["dev"] for step in curve["steps"]
                           for v in curve["per_step"][str(step)]["lemma"].values()))
    return (f"Lemma's form holds at every checkpoint and head, one layer or two: deviation "
            f"{reports.tiny_span(largest)}")


def _curve_at(arch, step):
    """Per seed, at one checkpoint: the split, the fit, and the best first-layer head's κ at the output."""
    out = []
    for seed in SEEDS:
        at_step = settings.load("exp3/curve", arch, seed)["per_step"][str(step)]
        correlations = [h["corr_G"] for h in at_step["calibration"]["heads"] if h["layer"] == 0]
        kappas = [v["out"]["kappa"] for n, v in at_step["knowing"]["heads"].items() if n.startswith("0")]
        out.append(((max(correlations) - min(correlations)) / 2, 1 / at_step["calibration"]["mse_ratio"],
                    max(kappas)))
    return out


def _over_training_lines():
    """The split at 400 steps in every network where the heads split, and in two layers the best first-layer κ
    and the fit at 400, 2,000 and the last step (claim: where the heads split, the split comes first, within a
    few hundred steps; the tracking follows as the error falls)."""
    steps = settings.load("exp3/curve", "2L2H", SEEDS[0])["steps"]
    early = 400
    marks = [step for step in (early, 2000) if step in steps] + [steps[-1]]
    split_runs = [(arch, seed) for arch, seed in runs() if _splits(arch, seed)]
    at_early = {(arch, seed): x[0] for arch in ARCHS for seed, x in zip(SEEDS, _curve_at(arch, early))}
    split = [at_early[n] for n in split_runs]
    split_seeds = [seed for seed in SEEDS if ("2L2H", seed) in split_runs]
    two = {step: [x for seed, x in zip(SEEDS, _curve_at("2L2H", step)) if seed in split_seeds]
           for step in marks}
    kappas = ", ".join(f"{reports.span([x[2] for x in two[step]])} at "
                       f"{'step ' if step == marks[0] else ''}{step:,}"
                       for step in marks)
    if len(split_runs) == len(runs()) and min(split) >= SPLIT_MIN:
        first = [f"Over training the split comes first: {reports.span(split)} by step {early} in "
                 "every network; then, "
                 f"in two layers,"]
    else:
        late = []
        for arch, seed in split_runs:
            if at_early[(arch, seed)] < SPLIT_MIN:
                curve = settings.load("exp3/curve", arch, seed)
                step = next(t for t in curve["steps"] if _split_of(curve["per_step"][str(t)]) >= SPLIT_MIN)
                late.append(f"{arch} seed {seed} by {step:,}")
        on_time = [at_early[n] for n in split_runs if at_early[n] >= SPLIT_MIN]
        first = [f"Over training, when the heads split ({len(split_runs)} of {len(runs())} networks), the "
                 f"split comes first: {reports.span(on_time)}",
                 f"  by step {early} in {len(on_time)}" + (f", {', '.join(late)}" if late else "")
                 + "; then, in two layers,"]
    return first + [f"  the best first-layer κ: {kappas},",
                    f"  as the fit (the optimum's error over the network's) rises "
                    f"{reports.span([x[1] for x in two[early]])} → "
                    f"{reports.span([x[1] for x in two[marks[-1]]])}"]


def _split_of(at_step):
    """The split at one checkpoint: half the difference between the first-layer heads' correlations of
    attention with G."""
    correlations = [h["corr_G"] for h in at_step["calibration"]["heads"] if h["layer"] == 0]
    return (max(correlations) - min(correlations)) / 2

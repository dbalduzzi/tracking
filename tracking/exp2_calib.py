"""Experiment 2 (§6.3; Appendix C): attention as the optimal gain.

Twelve tokens carry noisy measurements of a latent quantity, each with its own noise level (which the
token reports, except in the control 'nocue'), and a final token reports the latent, fixed ('static') or
drifting as a random walk ('drift'). Small transformers of one layer with one or two heads and of two
layers with two heads are trained to report it. Where the optimum has attention's form, training
calibrates a head's gain and puts its centre on the best prediction of each token from the others; under
drift its attention can be optimal while its centre stays an average.

run() trains the networks and caches their measurements (exp2/train, exp2/measure, exp2/references; the
code is in calib/); report() prints the full tables; summary() prints the notebook's one line per claim.
"""

import numpy as np

from . import reports, settings
from .calib import measure, references, summarise, tasks, train

SEEDS = settings.by_mode((0, 1, 2, 3, 4), (0,))
CONTROL_SEEDS = settings.by_mode((0, 1, 2), (0,))  # the control 'nocue' (the tables use the seeds cached)
ARCHS = settings.by_mode(("1L1H", "1L2H", "2L2H"), ("1L1H",))


def runs():
    """Every network: (task, arch, seed)."""
    return [(t, a, s) for t in tasks.TASKS for a in ARCHS for s in (CONTROL_SEEDS if t == "nocue" else SEEDS)]


def run():
    """Train what is missing, then measure it; every result is cached."""
    settings.run_tasks(train.train, runs(), "exp2/train")
    settings.run_tasks(measure.measure, runs(), "exp2/measure")
    settings.run_tasks(references.ref_centres, [()], "exp2/references")


def report():
    """The tables behind §6.3: training, every network's measurements, and the reference centres."""
    summarise.training_table(SEEDS, ARCHS)
    print("\nPer task and architecture, trained and untrained (mean over seeds [min, "
          "max]): the error over the")
    print("optimum's; the network's gain against the optimal coefficients; per head, attention "
          "against the optimal")
    print("weights, the slope of its logit on log precision, saturation; each head's centre "
          "for token j against")
    print("the best prediction of j from the others (R², median distance in spreads), its "
          "κ with the latent as")
    print("the cause, and its calibration (the mean log ratio of the implied to the actual error variance, 0")
    print("when calibrated, negative when overconfident); the network's frame, measured numerically.")
    summarise.experiment2_tables(SEEDS, ARCHS)
    reference_centres = settings.load("exp2/references", "result")
    print("\nReference centres against the best prediction of each token from the others (median distance in")
    print("spreads; R²; error about the latent over the optimum's):")
    for task, by_name in reference_centres.items():
        print(f"  {task:6s} " + "; ".join(f"{n} {v['dist_med']:.3f} / {v['r2_loo']:.3f} / "
                                          f"{v['err_ratio']:.2f}"
                                          for n, v in by_name.items()))


# ------------------------------------------------------------------ the notebook's summary
# One line per claim of §6.3, from the same cached results as report().

def summary():
    """Print the notebook's summary of §6.3."""
    lines = [_error_line(), _one_head_lines()]
    if "1L2H" in ARCHS:
        lines.append(_more_heads_line())
    lines += [_untrained_line(), _drift_lines()]
    reports.print_summary("Experiment 2: attention as the optimal gain (networks 1L1H, 1L2H, 2L2H); "
                          "a–b over seeds", lines)


def _calibrations(task, arch, kind="trained"):
    """The calibration measurements of every seed of one network."""
    return [r[kind]["calibration"] for r in summarise.load_runs(task, arch, SEEDS)]


def _heads_by_label(task, arch, kind="trained"):
    """Per head label (heads of a layer sorted by their logit's slope on log precision, as in the report):
    the head's calibration and centre measurements of every seed."""
    out = {}
    for r in summarise.load_runs(task, arch, SEEDS):
        for label, head, centre in summarise.sorted_heads(r[kind]["calibration"], r[kind]["knowing"]):
            out.setdefault(label, []).append((head, centre))
    return out


def _error_line():
    """Every trained network's error over the optimum's on the same sequences (claim: every trained network
    comes very close to the optimal error)."""
    ratios = {task: [c["mse_ratio"] for arch in ARCHS for c in _calibrations(task, arch)]
              for task in ("static", "drift")}
    return ["Every network comes close to the optimal error: its error over the optimum's on the same "
            "sequences",
            f"  fixed latent {reports.span(ratios['static'], 3)}, "
            f"drifting {reports.span(ratios['drift'], 3)}"]


def _one_head_lines():
    """One head, fixed latent: its attention against the optimal coefficients, its logit's slope on log
    precision, its centre's distance from the best prediction of each token from the others, and its
    calibration (claim: training calibrates its gain and puts its centre on the best prediction)."""
    heads = _heads_by_label("static", "1L1H")["L0h0"]
    centres = [centre["out"] for head, centre in heads if centre]
    return [f"One head (1L1H, fixed latent): attention against the optimal coefficients, correlation "
            f"{reports.span([head['corr'] for head, centre in heads], 3)};",
            f"  its logit rises one for one with log precision: slope "
            f"{reports.span([head['slope_prec'] for head, centre in heads], 3)}",
            f"  its centre lies {reports.span([c['dist_med'] for c in centres], 3)} spreads from the best "
            f"prediction of each token (R² {reports.span([c['r2_loo'] for c in centres], 3)})",
            f"  its gain close to calibrated, slightly overconfident: log ratio "
            f"{reports.span([c['k2c_cal']['log_ratio'] for c in centres])} [calibrated 0]"]


def _more_heads_line():
    """Two heads, fixed latent: each head's logit slope on log precision and its share of the network's gain,
    and the network gain's slope (claim: with more heads, calibration belongs to the network's gain)."""
    heads = _heads_by_label("static", "1L2H")
    network = [c["gain"]["slope_prec"] for c in _calibrations("static", "1L2H")]
    slopes = " and ".join(reports.span([h["slope_prec"] for h, c in heads[label]]) for label in heads)
    shares = " and ".join(reports.span([h["share_gain"] for h, c in heads[label]]) for label in heads)
    return [f"Two heads (1L2H): their logit slopes {slopes}, the network's gain {reports.span(network)};",
            f"  calibration belongs to the network's gain, the heads' shares of it {shares}"]


def _untrained_line():
    """One head, untrained: its logit's slope on log precision (claim: untrained, attention ignores the noise
    level)."""
    heads = _heads_by_label("static", "1L1H", "untrained")["L0h0"]
    return (f"Untrained, attention ignores the noise level: one head's logit slope on log precision "
            f"{reports.span([head['slope_prec'] for head, centre in heads])}")


def _drift_lines():
    """Drifting latent: the network's gain against the optimal coefficients, and each head's centre's distance
    from the best prediction at the oldest and the newest token (claim: under drift attention can be optimal
    while the centre stays an average)."""
    correlations = [c["gain"]["corr"] for arch in ARCHS for c in _calibrations("drift", arch)]
    oldest, newest = [], []
    for arch in ARCHS:
        for label, items in _heads_by_label("drift", arch).items():
            distances = [centre["out"]["dist_tok"] for head, centre in items if centre]
            if distances:
                oldest.append(np.mean(distances, 0)[0])
                newest.append(np.mean(distances, 0)[-1])
    return [f"Drifting: the network's gain follows the optimal recency, correlation "
            f"{reports.span(correlations, 3)};",
            f"  but a head's centre lies {reports.span(oldest)} spreads from the best prediction of the "
            f"oldest token,",
            f"  {reports.span(newest)} of the newest (per head, mean over seeds)"]

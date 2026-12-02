"""Experiment 7 (Appendix A.4, Frames of a network; Appendix C): when heads' frames compose.

In Experiment 4's networks the centre of a probe, a bias on the logit from the query to token j in
every head ('q'), or on every logit towards j ('all'), is measured numerically (jacframe.frame), and
compared with the heads' centres combined by their leverage at the output. Variants: without layer
norms, without MLPs, one or three blocks, low observation noise (saturation), and two walks.

run() caches the frames (exp7/frames; the code is streams/frames.py, the tables streams/summ.py); report()
prints the full tables; summary() prints the notebook's one line per claim.
"""

import numpy as np

from . import reports, settings
from .streams import frames, summ
from .tables import show

VARIANT_NAMES = ("base", "walks", "lownoise", "noln", "nomlp", "L1", "L3")  # in the tables' order
VARIANTS = settings.by_mode(
    [("base", s) for s in (0, 1, 2)] + [(v, s) for v in ("walks", "lownoise", "L1") for s in (0, 1)]
    + [(v, 0) for v in ("noln", "nomlp", "L3")], [("base", 0)])
"""The networks whose frames are measured: Experiment 4's first seeds (three base, two with a second walk)
and its variants."""


def jobs():
    """Every frame measurement: (variant, seed, which, sequences, weights)."""
    out = [(v, s, w, n, mode) for (v, s, w), (n, mode) in summ.FRAMES.items() if (v, s) in VARIANTS]
    out += [("base", s, "final", summ.N_FRAMES, "ablate") for s in (0, 1, 2) if ("base", s) in VARIANTS]
    return out


def run():
    """Measure the frames the cache lacks."""
    settings.run_tasks(frames.measure, jobs(), "exp7/frames")


def _frames_name(variant, seed, which, mode):
    """The name of a frames result, as streams/summ.py's `key` reads it."""
    suffix = "_heads" if mode == "heads" else "_ablate" if mode == "ablate" else ""
    return f"frames_{variant}_s{seed}_{which}{suffix}.json"


def report():
    """The tables behind Appendix A.4's frames of a network: per network and weight, with the walk's heads
    removed, and the conditions under which the frame exists, pooled over seeds."""
    print("Network-level frames. Per source: the share of sites with a frame (none, wanders, unsettled); the")
    print("median wander ω; distances in spreads of the network's centre from its own earlier prediction, "
          "the")
    print("filter's and the arriving value; from the first-order composition and the "
          "leverage-weighted average of")
    print("the heads' centres; the heads with leverage and the share of leverage of the "
          "opposite sign; κ of the")
    print("network's centre, of the composed heads' centres and of the best head (pooled over "
          "sites with a frame).")
    for variant, seed, which, n, mode in jobs():
        if mode != "ablate":
            print(summ.frames_table(_frames_name(variant, seed, which, mode),
                                    f"map_{variant}_s{seed}_{which}.json"))
    print("\nWith the heads whose centre tracks the walk zeroed (weight q), against none removed:")
    for variant, seed, which, n, mode in jobs():
        if mode != "ablate":
            continue
        result = settings.load("exp7/frames", variant, seed, which, n, mode)
        map_name = f"map_{variant}_s{seed}_final.json"
        ablated = summ.joined(_frames_name(variant, seed, which, mode), map_name)
        intact = summ.joined(_frames_name(variant, seed, which, "heads"), map_name)
        sites = {(r["b"], r["S"]) for r, _ in ablated}
        intact = [(frame_row, m) for frame_row, m in intact if (frame_row["b"], frame_row["S"]) in sites]
        heads = result.get("ablated") or [list(h) for h in frames.tracking_heads(variant, seed)]
        for source in (0, 1):
            kappa, n_kappa = summ.kappa_of(ablated, source, "q")
            kappa0, n_kappa0 = summ.kappa_of(intact, source, "q")
            share = np.mean([frame_row["q"]["kind"] == "frame" for frame_row, m in ablated
                             if m["S"] == source])
            share0 = np.mean([frame_row["q"]["kind"] == "frame" for frame_row, m in intact
                              if m["S"] == source])
            print(f"  {variant} s{seed}, without {'+'.join(f'{l}.{h}' for l, h in heads)}: "
                  f"{summ.NAMES[source]}: "
                  f"frame {share0:.2f} -> {share:.2f}; network centre κ {kappa0:.2f} (n={n_kappa0}) -> "
                  f"{kappa:.2f} (n={n_kappa})")
    print("\nThe conditions (weight q, pooled over the seeds): per source, sites, frame "
          "share, none, median ω,")
    print("|centre − own earlier prediction|, |centre − first order|, the share with the "
          "dominant head reachable")
    print("and little cancellation, the share with the weight closed at the output, the largest attention,")
    print("and κ of the network's centre / the composed heads / the best head.")
    rows = []
    for variant in VARIANT_NAMES:
        seeds = [s for v, s in VARIANTS if v == variant and summ.exists(f"map_{variant}_s{s}_final.json")]
        if not seeds:
            continue
        for source, x in summ.condition_row(variant, seeds, "q").items():
            kappas = (f"{x['kappa_net']:.2f} / {x['kappa_composed']:.2f} / {x['kappa_best_head']:.2f}"
                      if "kappa_net" in x else "")
            rows.append([variant, ",".join(map(str, seeds)), source, x["n"], f"{x['frame']:.2f}",
                         f"{x['none']:.2f}",
                         f"{x['omega']:.3f}", f"{x['d_pred']:.2f}", f"{x['d_fo']:.3f}", f"{x['clean']:.2f}",
                         f"{x['closed']:.2f}", f"{x['max_aj']:.2f}", kappas])
    show(["variant", "seeds", "src", "n", "frame", "none", "ω", "|x̂−pred|", "|x̂−1st|", "clean", "closed",
          "max a", "κ net / composed / best"], rows)
    for variant in VARIANT_NAMES:
        names = [(_frames_name(v, s, w, mode), f"map_{v}_s{s}_final.json")
                 for v, s, w, n, mode in jobs() if v == variant and w == "final" and mode != "ablate"]
        if names:
            print(summ.conditions_table(names, "q", variant))


# ------------------------------------------------------------------ the notebook's summary
# One line per claim of Appendix A.4 (Frames of a network), from the same cached results as report(): the
# conditions table, weight q (a bias on the logit from the query to the token in every head), seeds pooled.

def summary():
    """Print the notebook's summary of Appendix A.4's frames of a network."""
    rows = {v: _conditions(v) for v in VARIANT_NAMES}
    lines = [_walk_lines(rows["base"]["A"]), _oscillator_line(rows["base"]["B"]), _second_walk_line(rows),
             _ablated_architecture_line(rows), _depth_line(rows), _saturation_lines(rows)]
    reports.print_summary("Experiment 7: the probe's centre, a bias on a token in every head; Exp. 4's "
                          "networks, seeds pooled", lines)


def _conditions(v):
    """One variant's row of the conditions table per source ('A' the walk, 'B' the oscillator or second walk,
    'N' the noise); empty if the variant was not run."""
    seeds = [s for vv, s in VARIANTS if vv == v and summ.exists(f"map_{v}_s{s}_final.json")]
    return summ.condition_row(v, seeds, "q") if seeds else {}


def _walk_lines(walk):
    """At the walk's tokens: the share with a frame and with one head dominating, the centre's distance from
    the first-order combination of the heads' centres and from the network's own prediction, and κ of the
    network, the combination and the best head (claim: a single frame where one head dominates or the heads
    agree, through which the network knows what those heads know)."""
    return [f"Walk's tokens: a shared centre at {walk['frame']:.2f} of sites; a dominant head "
            "without cancellation at "
            f"{walk['clean']:.2f};",
            f"  centre {walk['d_fo']:.3f} spreads from the heads' centres combined by leverage, "
            f"{walk['d_pred']:.2f} from its own prediction;",
            f"  it tracks the walk as far as that combination: κ {walk['kappa_net']:.2f}, combination "
            f"{walk['kappa_composed']:.2f} [best head {walk['kappa_best_head']:.2f}]"]


def _oscillator_line(oscillator):
    """At the oscillator's tokens: the share with a frame and κ of the network's centre (claim: none where the
    heads' leverages cancel)."""
    return (f"Oscillator's tokens, where the heads pull both ways: a shared centre at {oscillator['frame']:.2f} of "
            f"sites, κ {oscillator['kappa_net']:.2f}")


def _second_walk_line(rows):
    """With two walks: κ of the network's centre and of the combination for the second walk (claim: the
    network knows what its heads know)."""
    second = rows["walks"].get("B")
    if not second:
        return "Two walks: not run"
    return (f"Two walks: the centre tracks the second as its heads do, κ {second['kappa_net']:.2f} "
            f"[combination {second['kappa_composed']:.2f}]")


def _ablated_architecture_line(rows):
    """Without layer normalisations and without multilayer perceptrons: the walk's frame share and κ (claim:
    removing either changes none of this)."""
    parts = [f"{name} shared centre {rows[v]['A']['frame']:.2f}, κ {rows[v]['A']['kappa_net']:.2f}"
             for v, name in (("noln", "without layer norms"), ("nomlp", "without MLPs")) if rows[v]]
    return ("At the walk's tokens, " + "; ".join(parts)) if parts else "Without layer norms or MLPs: not run"


def _depth_line(rows):
    """The share of the oscillator's sites with a frame, with one, two and three blocks (claim: depth matters
    through how a prediction is assembled)."""
    parts = [f"{blocks} {rows[v]['B']['frame']:.2f}" for v, blocks in (("L1", "one block"), ("base", "two"),
                                                                       ("L3", "three")) if rows[v]]
    if rows["L1"]:
        parts[0] += f" (centre κ {rows['L1']['B']['kappa_net']:.2f})"
    return "Depth, the oscillator's sites with a shared centre: " + ", ".join(parts)


def _saturation_lines(rows):
    """Nearly noiseless observations: the walk's sites with a frame, and the prediction's κ (claim: saturation
    removes the frame although the prediction tracks fully: extrinsic knowledge)."""
    if not rows["lownoise"]:
        return "Saturation: not run"
    seeds = [s for v, s in VARIANTS if v == "lownoise"]
    prediction = [summ.spec_summary(f"map_lownoise_s{s}_final.json")["pred_kappa"]["A"]["net"] for s in seeds]
    return ["Saturation (nearly noiseless observations): a shared centre at "
            f"{rows['lownoise']['A']['frame']:.2f} of the "
            f"walk's sites,",
            f"  while the prediction tracks it fully, κ {reports.span(prediction)}: extrinsic knowledge"]

"""Experiment 4 (§6.2, Figure 6; Appendix C): not every centre tracks.

A causal transformer of two blocks of four heads receives three interleaved streams (a persistent walk, a
damped oscillator, noise), each observation as an announcement token and a reading token, and predicts
each reading from its announcement. Every head has a frame at every token from initialisation; after
training a few heads' centres track the walk, none tracks the oscillator, and removing the heads that
track a stream takes the network's knowledge of it. Classed from their attention alone, heads that weigh
track and heads that select do not (with Experiment 1's heads, Figure 6).

run() trains the networks and caches the head × cause maps, the ablations and the weighing-or-selecting
units (exp4/train, exp4/map, exp4/ablate, exp4/weigh; the code is in streams/); report() and
report_weigh_select() print the full tables; summary() prints the notebook's one line per claim;
figure_weigh_select() draws Figure 6.
"""

import numpy as np

from . import reports, settings
from .streams import ablate, heads_map, summ, train, weigh
from .streams.model import NH as M_NH
from .tables import show

VARIANTS = settings.by_mode(
    [(v, s) for v in ("base", "walks") for s in (0, 1, 2, 3, 4)] + [(v, s) for v in ("lownoise", "L1")
                                                                    for s in (0, 1)]
    + [(v, 0) for v in ("noln", "nomlp", "L3")], [("base", 0)])
"""Every network: (variant, seed); the variants are streams/train.py's. Five seeds of the base networks and of
the second walk (Experiment 4); Experiment 7 measures its frames on the first three and two
(exp7_compose.VARIANTS)."""
TRACKS = 0.5  # a head's centre tracks where κ > 0.5 (Figure 6; Appendix C)
MAP_N = summ.MAP_N


def maps():
    """The map runs: every network trained, and the base networks at initialisation."""
    return ([(v, s, "final", MAP_N) for v, s in VARIANTS]
            + [(v, s, "init", MAP_N) for v, s in VARIANTS if v == "base"])


def run():
    """Train what is missing, then measure it; every result is cached."""
    settings.run_tasks(train.train, [(v, s, train.STEPS) for v, s in VARIANTS], "exp4/train")
    settings.run_tasks(heads_map.measure, maps(), "exp4/map")
    settings.run_tasks(ablate.measure, [(v, s) for v, s in VARIANTS if v in ("base", "walks")], "exp4/ablate")
    settings.run_tasks(weigh.classify, [(v, s, w) for v, s in VARIANTS for w in ("final", "init")],
                       "exp4/weigh")
    settings.run_tasks(heads_map.measure, _init_maps(), "exp4/map_init")


def _init_maps():
    """The maps at initialisation of the networks whose map exp4/map lacks there (every one but the base
    networks'): Figure 6's untrained bar measures their heads' closed-form centres from them (exp4/map_init,
    so that exp4/map, and this section's tables of it, stay as they were)."""
    return [(v, s, "init", MAP_N) for v, s in VARIANTS if v != "base"]


def _map_name(variant, seed, which):
    """The name of a map result, as streams/summ.py's `key` reads it."""
    return f"map_{variant}_s{seed}_{which}.json"


def report():
    """The tables behind §6.2: the map per network, the validation errors, the maps in full, the ablations
    and the counts of heads that weigh or select."""
    print("The map (closed form): per network, the heads whose centre tracks each source (κ ≥ 0.5, sites "
          "with")
    print("leverage, the source's innovations 1-3 steps back), the best head's κ, the median attention on "
          "the")
    print("newest reading of the heads that track A, the heads that expect without tracking anything, and "
          "the")
    print("network's prediction κ against the optimal (Kalman) filter's.")
    rows = []
    for variant, seed in VARIANTS:
        for which in ("final", "init"):
            name = _map_name(variant, seed, which)
            if not summ.exists(name):
                continue
            spec = summ.spec_summary(name)
            rows.append([f"{variant} s{seed} {which}", ", ".join(spec["know_A"]) or "–",
                         f"{spec['best_A']:.2f}",
                         ", ".join(f"{a:.2f}" for a in spec["aj_knowing_A"]) or "–",
                         ", ".join(spec["know_B"]) or "–",
                         f"{spec['best_B']:.2f}", f"{spec['expect_only']}/{spec['n_heads']}",
                         f"{spec['pred_kappa']['A']['net']:.2f} / {spec['pred_kappa']['B']['net']:.2f}",
                         f"{spec['pred_kappa']['A']['kalman']:.2f} / {spec['pred_kappa']['B']['kalman']:.2f}",
                         f"{spec['kalman_j']['A']:.2f} / {spec['kalman_j']['B']:.2f}"])
    show(["network", "track A (walk)", "best κ A", "a_newest", "track B", "best κ B", "expect only",
          "κ net A / B", "κ filter A / B", "κ filter's x_j A / B"], rows)
    print(f"\nThe optimal filter's weight on the newest reading of the walk: {filter_gain():.2f} "
          f"(median over the sites)")
    print("\nThe networks' validation error per stream at the end of training, against the optimal filter's:")
    for variant, seed in VARIANTS:
        log = settings.load("exp4/train", variant, seed, train.STEPS)["log"][-1]
        print(f"  {variant} s{seed}: "
              + "; ".join(f"{k} {e['mse']:.3f} [{e['kalman']:.3f}]" for k, e in log.items() if k != "step"))
    print("\nThe maps in full (per head: κ of the centre for A and B, in token units and in "
          "the value space; the")
    print("share of sites with leverage; the median attention on the newest reading at A's, "
          "B's and N's sites):")
    for variant, seed in VARIANTS:
        for which in ("final", "init"):
            if summ.exists(_map_name(variant, seed, which)):
                print(summ.map_table(_map_name(variant, seed, which)))
    print("\nAblation (base and two walks): the prediction's κ per source with heads "
          "zeroed, from none removed.")
    for variant, seed in VARIANTS:
        name = f"ablate_{variant}_s{seed}.json"
        if summ.exists(name):
            print(summ.ablation_table(name, _map_name(variant, seed, "final")))
    print("\nWeighing or selecting (see figure_weigh_select):")
    for which, label in (("final", "trained"), ("init", "untrained")):
        for group, (weigh_track, weigh, select_track, select) in _stream_counts(which).items():
            print(f"  streams, {label}, {group}: weighing heads that track {weigh_track}/{weigh}; "
                  f"selecting heads that track {select_track}/{select}")


def filter_gain(task="base", n_seq=MAP_N):
    """The optimal filter's gain on the walk's newest reading in its prediction of the next one, median
    over the map's sites."""
    from .streams import sites as SI
    from .streams import task as tk

    data = SI.eval_set(task, n_seq)
    gains = [tk.kalman_coefficients(data["src"][site["b"]], site["oq"], task)[site["oj"]]
             for site in SI.make_sites(data, task) if site["S"] == 0]
    return float(np.median(gains))


def _init_map_kappa(variant, seed):
    """κ of each head's closed-form centre at initialisation, {source: per head}, from exp4/map_init; None
    where it is not cached."""
    if not settings.cached("exp4/map_init", variant, seed, "init", MAP_N):
        return None
    rows = settings.load("exp4/map_init", variant, seed, "init", MAP_N)["rows"]
    return {source: summ.head_kappa(rows, source, "x")[0] for source in (0, 1)}


def _stream_units():
    """Experiment 4's weighing-or-selecting units: (which, on the oscillator, weighs, tracks), the centre the
    closed-form one (at initialisation, for the networks whose map exp4/map lacks there, from exp4/map_init;
    decoded only where neither was measured)."""
    out = []
    for variant, seed in VARIANTS:
        for which in ("final", "init"):
            if not settings.cached("exp4/weigh", variant, seed, which):
                continue
            result = settings.load("exp4/weigh", variant, seed, which)
            init_kappa = _init_map_kappa(variant, seed) if which == "init" else None
            for unit in result["units"].values():
                if unit["k_closed"] is None and init_kappa is not None:
                    closed = init_kappa[unit["S"]][unit["l"] * M_NH + unit["h"]]
                    unit = dict(unit, k_closed=None if np.isnan(closed) else float(closed))
                    if unit["k_closed"] is None:
                        continue  # no site with leverage, as at the end of training
                if unit["k_closed"] is None and which == "final":
                    continue
                kappa = unit["k_closed"] if unit["k_closed"] is not None else unit["k_dec"]
                if kappa is None:
                    continue
                oscillator = unit["S"] == 1 and variant != "walks"
                out.append((which, oscillator, unit["share_weigh"] > 0.5, kappa > TRACKS))
    return out


def _stream_counts(which):
    """Per group (walks, oscillator): heads that weigh and track, that weigh, that select and track, that
    select."""
    units = [u for u in _stream_units() if u[0] == which]
    out = {}
    for group, selected in (("walks", lambda u: not u[1]), ("oscillator", lambda u: u[1])):
        group_units = [u for u in units if selected(u)]
        if group_units:
            out[group] = (sum(u[2] and u[3] for u in group_units), sum(u[2] for u in group_units),
                          sum((not u[2]) and u[3] for u in group_units), sum(not u[2] for u in group_units))
    return out


def _induction_units():
    """Experiment 1's weighing-or-selecting units: (checkpoint tag, rule, weighs, tracks, tracks decoded).
    Tracks: the head's centre through its value map (κ_E, induction/valuespace.py's 'Ew', at the same sites:
    the frame applies along the cause, coverage ≥ knowing.COVERAGE_MIN, and κ_E > 0.5); tracks decoded: the
    held value decoded from attention (weigh.py's dec_k > 0.5), the secondary measure. The units are those
    with a held value at some site (weigh.py)."""
    from . import exp1_induction as E1
    from .induction import knowing

    out = []
    for rule, arch, seed, steps in E1.runs():
        if rule == "shuffled" or not settings.cached("exp1/weigh", rule, arch, seed, steps):
            continue
        result = settings.load("exp1/weigh", rule, arch, seed, steps)
        value_space = {}
        for unit in result["units"].values():
            kappas = unit.get("kappa", {}).get(str(unit["lag_main"]))
            if kappas and kappas.get("dec_k") is not None:
                if unit["step"] not in value_space:
                    value_space[unit["step"]] = settings.load("exp1/valuespace", rule, arch, seed, steps,
                                                              unit["step"])["heads"]
                centre = value_space[unit["step"]][f"{unit['l']}.{unit['h']}"]["Ew"] or {}
                tracks = (centre.get("k") is not None and (centre.get("cov") or 0) >= knowing.COVERAGE_MIN
                          and centre["k"] > TRACKS)
                out.append((unit["tag"], rule, unit["share_weigh"] > 0.5, tracks, kappas["dec_k"] > TRACKS))
    return out


def weigh_select_groups():
    """The figure's groups: (label, [(weighs, tracks)]), with (weighs, tracks, tracks decoded) for
    Experiment 1's."""
    induction, streams = _induction_units(), _stream_units()

    def at(tag):
        """Experiment 1's units at one checkpoint tag."""
        return [(w, t, d) for g, c, w, t, d in induction if g == tag]

    return [("induction,\nuntrained", at("untrained")),
            ("induction,\nplateau", at("plateau")),
            ("induction,\njust after\nphase change", at("after")),
            ("induction,\nend of training", at("final")),
            ("sources, untrained", [(w, t) for g, o, w, t in streams if g == "init"]),
            ("sources, walks", [(w, t) for g, o, w, t in streams if g == "final" and not o]),
            ("sources, oscillator", [(w, t) for g, o, w, t in streams if g == "final" and o])]


def report_weigh_select():
    """Figure 6's counts, and Experiment 1's held values mapped through the output maps, summed per class."""
    print("Weighing or selecting, classed from attention alone; tracking κ > 0.5 "
          "(Experiment 1: the centre through")
    print("the value map, κ_E, where the frame applies along the cause, and in the last columns the held "
          "value decoded from")
    print("attention; Experiment 4: the closed-form centre, at initialisation from exp4/map or exp4/map_init).")
    print("Counts: tracking / all.")
    rows = []
    for label, units in weigh_select_groups():
        weighing = [u for u in units if u[0]]
        selecting = [u for u in units if not u[0]]
        decoded = (f"{sum(u[2] for u in weighing)}/{len(weighing)}", f"{sum(u[2] for u in selecting)}/"
                   f"{len(selecting)}") if units and len(units[0]) > 2 else ("–", "–")
        rows.append([label.replace("\n", " "), f"{sum(u[1] for u in weighing)}/{len(weighing)}",
                     f"{sum(u[1] for u in selecting)}/{len(selecting)}", *decoded])
    show(["group", "heads that weigh", "heads that select", "weigh, decoded", "select, decoded"], rows)
    print("\nExperiment 1, at the end of training: κ_s of the held values mapped through the "
          "output maps, summed "
          "over the")
    print("heads of each class (a fitted scale that is not positive counts as not tracking), per run:")
    by_class = {"weigh": [], "select": []}
    from . import exp1_induction as E1

    for rule, arch, seed, steps in E1.runs():
        if rule == "shuffled" or not settings.cached("exp1/weigh", rule, arch, seed, steps):
            continue
        summed = settings.load("exp1/weigh", rule, arch, seed, steps).get("class_ov", {}).get("final", {})
        for group, v in summed.items():
            if v["ov_ks"] is not None:
                by_class[group].append((f"{rule}_{arch}_{seed}",
                                        v["ov_ks"] if (v["ov_s"] or 0) > 0 else -1.0))
    for group, values in by_class.items():
        print(f"  {group}: " + ", ".join(f"{name} {k:.2f}" for name, k in values))


def figure_weigh_select(path, twohop=True):
    """Figure 6: heads that weigh track, heads that select do not (Experiments 1 and 4, and with twohop the
    two-hop networks' second hop, Experiment 6 and its repeated statements: followups/noisy_twohop.py's
    weigh_select_groups, from the cache; left out where it is not cached); panel (b), the pretrained models on
    ordinary text at the token before a repeated name (exp1_prefix)."""
    from . import exp1_prefix, figures
    from .followups import noisy_twohop

    groups = weigh_select_groups() + (noisy_twohop.weigh_select_groups() if twohop else [])
    figures.weigh_select(groups, path, exp1_prefix.heads())


# ------------------------------------------------------------------ the notebook's summary
# One line per claim of §6.2, from the same cached results as report() and report_weigh_select().

def summary():
    """Print the notebook's summary of §6.2."""
    lines = [_prediction_line(), _untrained_line(), _walk_heads_lines(), _oscillator_lines(),
             _ablation_line(),
             _weigh_select_lines()]
    reports.print_summary("Experiment 4: interleaved walk, oscillator, noise; base networks, a–b over seeds; "
                          "[optimal filter]", lines)


def _spec(v, s, w="final"):
    """The map's summary of one network (the same as a row of report's first table)."""
    return summ.spec_summary(_map_name(v, s, w))


def _base_seeds():
    """The seeds of the base networks."""
    return [s for v, s in VARIANTS if v == "base"]


def _prediction_line():
    """The network's prediction's κ for the walk and the oscillator, against the optimal filter's (claim: the
    network predicts both about as well as the optimal filter)."""
    specs = [_spec("base", s) for s in _base_seeds()]

    def kappa(source):
        """The network's κ for one source [the filter's]."""
        return (f"{reports.span([sp['pred_kappa'][source]['net'] for sp in specs])} "
                f"[{reports.span([sp['pred_kappa'][source]['kalman'] for sp in specs])}]")

    return f"Prediction as good as the optimal filter's: κ walk {kappa('A')}, oscillator {kappa('B')}"


def _untrained_line():
    """At initialisation: the best head's κ for each stream (claim: untrained, no centre tracks any
    stream)."""
    specs = [_spec("base", s, "init") for s in _base_seeds()]
    return ("Untrained, no centre tracks: best head's κ, walk "
            f"{reports.span([sp['best_A'] for sp in specs])}, "
            f"oscillator {reports.span([sp['best_B'] for sp in specs])}")


def _walk_heads_lines():
    """Trained: the heads whose centre tracks the walk, their attention on the newest reading against the
    filter's gain, and the heads with a frame that track nothing (claim: only a few heads' centres track, each
    one stream)."""
    specs = [_spec("base", s) for s in _base_seeds()]
    counts = ", ".join(str(len(sp["know_A"])) for sp in specs)
    idle = ", ".join(str(sp["expect_only"]) for sp in specs)
    gains = [a for sp in specs for a in sp["aj_knowing_A"]]
    return [f"Trained, a few heads' centres track the walk (κ ≥ 0.5): {counts} of {specs[0]['n_heads']} by "
            f"seed, best κ {reports.span([sp['best_A'] for sp in specs])};",
            f"  their median attention on the newest {reports.span(gains)} [the filter's gain "
            f"{filter_gain():.2f}];",
            f"  heads with a frame almost everywhere that track nothing (κ < 0.2): {idle}",
            "  heads whose centres track part of the way (0.2 ≤ κ < 0.5, either stream): "
            + ", ".join(str(_partly("base", s)) for s in _base_seeds())]


def _partly(v, s):
    """The number of heads whose centre tracks part of the way: the larger κ over the two streams at least
    summ.TRACKS_NOTHING and below TRACKS."""
    rows = summ.load(_map_name(v, s, "final"))["rows"]
    kappas = [summ.head_kappa(rows, source, "x")[0] for source in (0, 1)]
    best = np.nanmax(np.array(kappas, float), axis=0)
    return int(np.sum((best >= summ.TRACKS_NOTHING) & (best < TRACKS)))


def _oscillator_lines():
    """The best head's κ for the oscillator in every network trained with it, and for a second walk in its
    place (claim: no head's centre tracks the oscillator; knowledge of it is held in the prediction)."""
    oscillator = [_spec(v, s)["best_B"] for v, s in VARIANTS if v != "walks"]
    second_walk = [_spec(v, s)["best_B"] for v, s in VARIANTS if v == "walks"]
    lines = [f"No head's centre tracks the oscillator, in any network: best κ {reports.span(oscillator)}"]
    if second_walk:
        lines.append("  a second walk in its place is tracked in every seed: best κ "
                     f"{reports.span(second_walk)}")
    return lines


def _without_walk_heads(s):
    """The prediction's κ for the walk with every head whose centre tracks it zeroed, and with none
    removed."""
    tracking = {tuple(int(x) for x in name.split(".")) for name in _spec("base", s)["know_A"]}
    rows = settings.load("exp4/ablate", "base", s)["rows"]
    removed = next(r for r in rows if r["mode"] == "zero" and {tuple(h) for h in r["heads"]} == tracking)
    return rows[0]["kappa"]["A"], removed["kappa"]["A"]


def _ablation_line():
    """The prediction's κ for the walk with every head whose centre tracks it removed (claim: removing those
    heads takes the network's knowledge of that stream to nothing)."""
    pairs = [_without_walk_heads(s) for s in _base_seeds()]
    return (f"Removing the heads that track the walk: the prediction's κ "
            f"{reports.span([full for full, removed in pairs])} → "
            f"{', '.join(f'{removed:.3f}' for full, removed in pairs)} (by seed)")


def _weigh_select_lines():
    """Heads that track (κ > 0.5) among those that weigh and those that select, per group of Figure 6 (claim:
    nearly every weighing head in the induction networks, and most in the interleaved streams, tracks a cause
    whose best estimate is an average, almost none that selects does)."""
    def counts(label, units, which=1):
        """The group's tracking heads among those that weigh and those that select (which=2: by the held
        value decoded from attention)."""
        weighing = [u[which] for u in units if u[0]]
        selecting = [u[which] for u in units if not u[0]]
        name = label.replace("\n", " ").split(", ", 1)[1]
        return f"{name} {sum(weighing)}/{len(weighing)} vs {sum(selecting)}/{len(selecting)}"

    groups = weigh_select_groups()
    induction = [counts(label, units) for label, units in groups if label.startswith("induction")]
    decoded = [counts(label, units, 2) for label, units in groups if label.startswith("induction")]
    streams = [counts(label, units) for label, units in groups if label.startswith("sources")]
    return ["Weighing predicts tracking: heads that track (κ > 0.5)/all, among those that "
            "weigh vs that select:",
            "  induction heads (Exp. 1), centre through the value map: " + ", ".join(induction[:2]) + ",",
            "    " + ", ".join(induction[2:]),
            "  (held value decoded from attention: " + ", ".join(decoded[:2]) + ",",
            "    " + ", ".join(decoded[2:]) + ")",
            "  streams: " + ", ".join(streams)]

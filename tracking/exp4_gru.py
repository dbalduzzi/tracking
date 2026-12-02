"""Experiment 4 with a gated recurrent network (§6.2, "A gated recurrent network"; Appendix C).

A one-layer gated recurrent unit network of 64 units, its update gate coupling forgetting and input, is trained
on Experiment 4's interleaved streams (streams/gru.py), five seeds. Every unit's weight at a reading token is
its gate's pre-activation; by the mixing lemma its frame is exact wherever its gain is unsaturated, and its
centre is the reading at which its candidate equals the state it holds (streams/gru_frames.py). The network
predicts both streams as well as the optimal filter. Nearly half the units' centres track the walk, through what
each unit holds, with gains close to the filter's, and clamping them takes the network's knowledge of the walk
to nothing. Unlike any head, a few units' centres track the oscillator: a unit's candidate reads the other
units' states, so its centre is a signed combination of what the network holds.

run() trains the networks and caches the maps, the ablations and the two checks (exp4/gru/train, map, ablate,
check, paths; the networks in exp4/gru/models); report() prints the full tables, the specification's predictions
first; summary() prints the notebook's one line per claim.
"""

import functools

import numpy as np

from . import reports, settings
from .streams import gru, gru_frames
from .streams.gru_frames import COVERAGE, TRACKS, frame_mask, unit_kappa
from .streams.summ import MAP_N, kalman_kappa_j, pooled
from .tables import show

SEEDS = settings.by_mode((0, 1, 2, 3, 4), (0,))
STREAMS = ((0, "A", "walk"), (1, "B", "oscillator"))
OBSERVATION_VARIANCE = 0.25  # the observation noise's variance (0.5²): the filter's gain is (P − 0.25) / P
PARTLY = 0.2  # a unit's centre tracks part of the way where 0.2 ≤ κ < TRACKS


def run():
    """Train what is missing, then measure it; every result is cached."""
    settings.run_tasks(gru.train, [(s, gru.STEPS) for s in SEEDS], "exp4/gru/train")
    settings.run_tasks(gru_frames.measure_map, [(s, w, MAP_N) for s in SEEDS for w in ("final", "init")],
                       "exp4/gru/map")
    for name, fn in (("ablate", gru_frames.measure_ablate), ("check", gru_frames.measure_check),
                     ("paths", gru_frames.measure_paths)):
        settings.run_tasks(fn, [(s, MAP_N) for s in SEEDS], f"exp4/gru/{name}")


# ------------------------------------------------------------------ the analysis

def diagnostics(rows, source, unit):
    """For one unit at stream S's sites: the correlation of its held state with the optimal filter's prediction
    of the reading and the held state's RMS; its median gain where it has a frame, against the filter's; the
    correlation and RMS distance of its centre from the filter's prediction; its cross-talk (the response's
    square to the other streams' causes over the square of S's own causes, lags 1-3)."""
    held, kal, gain, kalman_gain, centre, kal_framed = [], [], [], [], [], []
    cross = own = 0.0
    for r in rows:
        if r["S"] != source:
            continue
        held.append(r["held"][unit])
        kal.append(r["kal_j"])
        if frame_mask(r)[unit]:
            gain.append(r["gain_arr"][unit])
            kalman_gain.append((r["kal_var_j"] - OBSERVATION_VARIANCE) / r["kal_var_j"])
            centre.append(r["xhat"][unit])
            kal_framed.append(r["kal_j"])
            Ex = np.asarray(r["Ex"])[unit]
            for c, cause in enumerate(r["causes"]):
                if cause["src"] != source:
                    cross += Ex[c] ** 2
                elif cause["lag"] in gru_frames.KNOW_LAGS:
                    own += cause["R_j"] ** 2
    held, kal = np.array(held), np.array(kal)
    centre, kal_framed = np.array(centre), np.array(kal_framed)
    return dict(corr_held=float(np.corrcoef(held, kal)[0, 1]), rms_held=float(np.sqrt((held**2).mean())),
                gain=float(np.median(gain)) if gain else float("nan"),
                kalman_gain=float(np.median(kalman_gain)) if kalman_gain else float("nan"),
                corr_centre=float(np.corrcoef(centre, kal_framed)[0, 1]) if len(centre) > 2 else float("nan"),
                rms_centre=float(np.sqrt(np.mean((centre - kal_framed) ** 2))) if len(centre) else float("nan"),
                cross_talk=float(cross / max(own, 1e-300)))


def _map(seed, which):
    """One network's map rows."""
    return settings.load("exp4/gru/map", seed, which, MAP_N)["rows"]


@functools.lru_cache(maxsize=None)
def network(seed):
    """Everything the tables and the summary say about one network: its training, and per state (final, init)
    and stream, the units' κ and coverage, the tracking units, the best unit, the units that track part of the
    way, the ceiling (the optimal filter's prediction of the reading), the prediction's κ against the filter's,
    the diagnostics of the tracking units, their κ by lag; the share of unit-sites with a frame and the mixing
    lemma's largest relative move; then the ablations and the two checks."""
    trained = settings.load("exp4/gru/train", seed, gru.STEPS)
    out = dict(seed=seed, cell_check=trained["cell_check"], log=trained["log"][-1])
    for which in ("final", "init"):
        rows = _map(seed, which)
        d = {}
        for source, name, _ in STREAMS:
            kappa, cov = unit_kappa(rows, source)
            eligible = cov >= COVERAGE
            tracking = [int(u) for u in np.nonzero((kappa >= TRACKS) & eligible)[0]]
            best = int(np.nanargmax(np.where(eligible, kappa, -np.inf))) if eligible.any() else None
            d[name] = dict(
                kappa=kappa, coverage=cov, tracking=tracking, best=best,
                best_kappa=float(kappa[best]) if best is not None else float("nan"),
                partly=int(((kappa >= PARTLY) & (kappa < TRACKS) & eligible).sum()),
                ceiling=kalman_kappa_j(rows, source),
                prediction=pooled(rows, source, "R_next", "E_next", (0, 1, 2, 3)),
                filter=pooled(rows, source, "R_next", "E_opt_next", (0, 1, 2, 3)),
                by_lag={lag: unit_kappa(rows, source, lags=(lag,))[0] for lag in gru_frames.KNOW_LAGS},
                diagnostics={u: diagnostics(rows, source, u) for u in tracking},
                frame_share=float(np.mean([frame_mask(r).mean() for r in rows if r["S"] == source])))
        d["c0"] = float(max(np.max(np.where(r["has_root"], r["c0"], 0)) for r in rows))
        out[which] = d
    out["ablate"] = settings.load("exp4/gru/ablate", seed, MAP_N)["rows"]
    out["check"] = settings.load("exp4/gru/check", seed, MAP_N)
    out["paths"] = settings.load("exp4/gru/paths", seed, MAP_N)
    return out


def ablation(net, source):
    """The prediction's κ for each stream: intact; with the units tracking `source` clamped to their mean, and
    zeroed; with each random set of the same size clamped to its mean. None where no unit tracks the source."""
    rows = net["ablate"]
    intact = next(r for r in rows if r["kind"] == "intact")["kappa"]
    clamped = [r for r in rows if r["kind"] == "tracking" and r["source"] == source]
    if not clamped:
        return None
    mean = next(r for r in clamped if r["mode"] == "mean")["kappa"]
    zero = next(r for r in clamped if r["mode"] == "zero")["kappa"]
    random = [r["kappa"] for r in rows if r["kind"] == "random" and r["source"] == source]
    return dict(intact=intact, mean=mean, zero=zero, random=random)


def predictions(nets):
    """The specification's predictions, per seed: P1 the prediction near the filter's (κ within 0.05, squared
    error within 5%, per stream); P2 some unit tracks the walk; P3 none tracks the oscillator (where P1 holds
    for it); P4 clamping the walk's units takes the walk's κ below 0.1 (full) or half (partial), and random sets
    of the same size spare half in at least three of five draws (specific); P5 untrained, no unit tracks; C0 the
    mixing lemma's largest relative move over every network."""
    out = dict(P1={}, P2={}, P3={}, P4={}, P5={})
    for net in nets:
        s, f, log = net["seed"], net["final"], net["log"]
        out["P1"][s] = {name: bool(f[name]["prediction"] >= f[name]["filter"] - 0.05
                                   and log[name]["mse"] <= 1.05 * log[name]["kalman"])
                        for _, name, _ in STREAMS}
        out["P2"][s] = len(f["A"]["tracking"]) >= 1
        if out["P1"][s]["B"]:
            out["P3"][s] = len(f["B"]["tracking"]) == 0
        walk = ablation(net, 0)
        if walk is not None:
            intact, clamped = walk["intact"]["A"], walk["mean"]["A"]
            spared = sum(k["A"] >= 0.5 * intact for k in walk["random"])
            out["P4"][s] = dict(intact=intact, clamped=clamped, full=clamped < 0.1,
                                partial=clamped < 0.5 * intact, spared=spared, specific=spared >= 3)
        out["P5"][s] = not net["init"]["A"]["tracking"] and not net["init"]["B"]["tracking"]
    out["C0"] = max(max(net["final"]["c0"], net["init"]["c0"]) for net in nets)
    return out


def _verdict(passes):
    """'holds' where every seed passes, 'fails' where none does, 'weakens' otherwise."""
    passes = list(passes)
    if not passes:
        return "–"
    return "holds" if all(passes) else "fails" if not any(passes) else "weakens"


def _nets():
    """Every network's analysis."""
    return [network(s) for s in SEEDS]


# ------------------------------------------------------------------ the full tables

def report():
    """The tables behind §6.2's gated recurrent network: the specification's predictions, each network, each
    tracking unit, the ablations and the checks."""
    nets = _nets()
    P = predictions(nets)
    print("A gated recurrent network on Experiment 4's streams: one layer of 64 units, the update gate "
          "coupling forgetting")
    print(f"and input; {len(nets)} seeds. A unit's centre tracks a stream where κ ≥ {TRACKS} (its innovations "
          f"1-3 of its own steps")
    print(f"back, pooled over the sites where the unit has a frame) and it has a frame at ≥ {COVERAGE:.0%} of "
          f"the stream's sites.")
    print("\nThe specification's predictions, per seed (holds: every seed; weakens: some; fails: none):")
    print(f"  P1 prediction near the optimal filter (κ within 0.05, squared error within 5%): "
          f"{_verdict(v['A'] and v['B'] for v in P['P1'].values())}; "
          + ", ".join(f"s{s} walk {v['A']}, oscillator {v['B']}" for s, v in P["P1"].items()))
    print(f"  P2 some unit's centre tracks the walk: {_verdict(P['P2'].values())}; {P['P2']}")
    print(f"  P3 no unit's centre tracks the oscillator: {_verdict(P['P3'].values())}; {P['P3']}")
    print(f"  P4 clamping the walk's units (to their mean) removes the walk: full (κ < 0.1) "
          f"{_verdict(v['full'] for v in P['P4'].values())}, partial (below half) "
          f"{_verdict(v['partial'] for v in P['P4'].values())}; random sets of the same size spare half in at "
          f"least 3 of 5 draws {_verdict(v['specific'] for v in P['P4'].values())}")
    for s, v in P["P4"].items():
        print(f"     s{s}: κ walk {v['intact']:.3f} → {v['clamped']:.3f}; random sets sparing half: "
              f"{v['spared']} of 5")
    print(f"  P5 untrained, no unit's centre tracks: {_verdict(P['P5'].values())}; {P['P5']}")
    print(f"  C0 the mixing lemma for every unit: the largest move of a unit's state under a gate bias "
          f"in [−3, 3] at its centre, relative to its move at the arriving reading: {P['C0']:.1e}")
    print("\nPer network: validation error over the optimal filter's (walk, oscillator, noise); the "
          "prediction's κ [the filter's];")
    print("the filter's prediction of the reading (the best a centre can do); the units whose centre tracks; "
          "the best unit's κ;")
    print(f"the units tracking part of the way ({PARTLY} ≤ κ < {TRACKS}); the share of unit-sites with a "
          f"frame; the mixing lemma's check.")
    rows = []
    for net in nets:
        log = net["log"]
        for which in ("final", "init"):
            d = net[which]
            ratio = " / ".join(f"{log[k]['mse'] / log[k]['kalman']:.3f}" for k in ("A", "B", "N")) \
                if which == "final" else "–"
            rows.append([f"s{net['seed']} {'trained' if which == 'final' else 'untrained'}", ratio]
                        + [f"{d[n]['prediction']:.3f} [{d[n]['filter']:.3f}]" for _, n, _ in STREAMS]
                        + [f"{d['A']['ceiling']:.3f} / {d['B']['ceiling']:.3f}"]
                        + [f"{len(d[n]['tracking'])}" for _, n, _ in STREAMS]
                        + [f"{d[n]['best_kappa']:.3f}" for _, n, _ in STREAMS]
                        + [f"{d['A']['partly']} / {d['B']['partly']}",
                           f"{d['A']['frame_share']:.2f} / {d['B']['frame_share']:.2f}", f"{d['c0']:.1e}"])
    show(["network", "error / filter's", "κ walk", "κ oscillator", "filter's x_j", "track walk", "track osc.",
          "best walk", "best osc.", "part way", "frames", "lemma"], rows)
    print(f"\n(the cell in float64 against torch.nn.GRU, largest difference: "
          + ", ".join(f"s{net['seed']} {net['cell_check']:.1e}" for net in nets) + ")")
    for source, name, label in STREAMS:
        print(f"\nThe units whose centre tracks the {label}, per network: κ, coverage, κ by lag 1/2/3; the "
              f"held state's correlation with")
        print("the filter's prediction and its RMS; the median gain [the filter's]; the centre's correlation "
              "with the filter's prediction")
        print("and RMS distance from it; cross-talk; the share of the response through the other units' "
              "states; κ through the own")
        print("state alone, the other units' alone, both; κ from finite differences of the root (first 15 "
              "sites).")
        for net in nets:
            d = net["final"][name]
            paths = net["paths"].get(str(source))
            check = net["check"].get(str(source))
            print(f"  seed {net['seed']}: {len(d['tracking'])} units" + ("" if d["tracking"] else " (none)"))
            table = []
            for k, u in enumerate(d["tracking"]):
                dg = d["diagnostics"][u]
                table.append([f"unit {u}", d["kappa"][u], d["coverage"][u],
                              " / ".join(f"{d['by_lag'][lag][u]:.2f}" for lag in gru_frames.KNOW_LAGS),
                              dg["corr_held"], dg["rms_held"], f"{dg['gain']:.2f} [{dg['kalman_gain']:.2f}]",
                              dg["corr_centre"], dg["rms_centre"], dg["cross_talk"],
                              paths["share_other"][k], paths["kappa_own"][k], paths["kappa_other"][k],
                              paths["kappa_full"][k], check["kappa_fd"][k]])
            if table:
                show(["", "κ", "cov.", "by lag", "corr held", "RMS held", "gain", "corr centre", "RMS centre",
                      "cross", "via others", "κ own", "κ others", "κ both", "κ diff."], table)
    print("\nAblation (sequences after the map's): the prediction's κ per stream and its squared error, with "
          "units clamped at")
    print("every step to their mean state, or zeroed; random sets of the same size clamped to their mean.")
    for net in nets:
        table = [[r["kind"], {None: "–", 0: "walk", 1: "oscillator"}[r["source"]], r["mode"], len(r["units"]),
                  r["kappa"]["A"], r["kappa"]["B"], r["mse"]["A"], r["mse"]["B"]] for r in net["ablate"]]
        print(f"  seed {net['seed']}:")
        show(["units", "tracking", "clamp", "n", "κ walk", "κ osc.", "error walk", "error osc."], table, nd=3)
    print("\nCheck: the centres' responses by the implicit function theorem against central differences of the "
          "root,")
    worst = [f"s{net['seed']} " + ", ".join(f"{label} {net['check'][str(source)]['worst_rel']:.1e}"
                                            for source, _, label in STREAMS if str(source) in net["check"])
             for net in nets]
    print("the largest relative difference (first 15 sites per stream): " + "; ".join(worst))


# ------------------------------------------------------------------ the notebook's summary
# One line per claim of §6.2's paragraph on the gated recurrent network, from the same results as report().

def summary():
    """Print the notebook's summary of §6.2's gated recurrent network."""
    nets = _nets()
    lines = [_prediction_line(nets), _frame_line(nets), _walk_lines(nets), _clamp_line(nets),
             _oscillator_lines(nets)]
    reports.print_summary(f"Experiment 4, a gated recurrent network: 64 units, {len(nets)} seeds, a–b over "
                          f"seeds; "
                          "[optimal filter]", lines)


def _units(nets, name):
    """Per network, the tracking units of stream `name` and their diagnostics and paths."""
    source = {"A": 0, "B": 1}[name]
    return [(net, net["final"][name], net["paths"].get(str(source))) for net in nets]


def _prediction_line(nets):
    """The prediction's κ for both streams and its error, against the optimal filter's (claim: it predicts them
    as well as the optimal filter)."""
    def kappa(name):
        return (f"{reports.span([net['final'][name]['prediction'] for net in nets])} "
                f"[{reports.span([net['final'][name]['filter'] for net in nets])}]")

    ratios = [net["log"][k]["mse"] / net["log"][k]["kalman"] for net in nets for k in ("A", "B")]
    return (f"Prediction as good as the optimal filter's: κ walk {kappa('A')}, oscillator {kappa('B')}; "
            f"squared error over the filter's {reports.span(ratios, 3)}")


def _frame_line(nets):
    """The mixing lemma for the units' gates, and how often a unit has a frame (claim: each unit's frame for its
    gate is exact wherever its gain is unsaturated)."""
    c0 = max(max(net["final"]["c0"], net["init"]["c0"]) for net in nets)
    shares = [net["final"][n]["frame_share"] for net in nets for _, n, _ in STREAMS]
    return (f"Each unit's frame for its gate is exact: at its centre a gate bias moves its state at most "
            f"{reports.tiny(c0)} of its move at the arriving reading; a frame at {reports.span(shares)} of "
            "unit-sites")


def _walk_lines(nets):
    """The units whose centre tracks the walk: how many, how far, their gain against the filter's and the path
    of their response (claim: nearly half the units' centres track the walk, through what each unit holds, with
    gains close to the filter's)."""
    units = _units(nets, "A")
    counts = ", ".join(str(len(d["tracking"])) for _, d, _ in units)
    gains = [np.median([d["diagnostics"][u]["gain"] for u in d["tracking"]])
             for _, d, _ in units if d["tracking"]]
    filter_gain = [d["diagnostics"][d["tracking"][0]]["kalman_gain"] for _, d, _ in units if d["tracking"]]
    held = [np.median([abs(d["diagnostics"][u]["corr_held"]) for u in d["tracking"]])
            for _, d, _ in units if d["tracking"]]
    others = [np.median(p["share_other"]) for _, d, p in units if p]
    return [f"Nearly half the units' centres track the walk (κ ≥ {TRACKS}): {counts} of {gru.H} by seed, best "
            f"κ {reports.span([d['best_kappa'] for _, d, _ in units])} [the filter's prediction of the reading "
            f"{reports.span([d['ceiling'] for _, d, _ in units])}];",
            f"  their median gain {reports.span(gains)} [the filter's {reports.span(filter_gain)}]; their held "
            f"states follow the filter's prediction (median |r| {reports.span(held)});",
            f"  through what each unit holds: the path through the other units' states carries a median "
            f"{reports.span([100 * x for x in others], 0)}% of the response"]


def _clamp_line(nets):
    """Clamping the walk's units, against random sets of the same size (claim: clamping them takes the network's
    knowledge of the walk to nothing)."""
    walk = [ablation(net, 0) for net in nets]
    walk = [w for w in walk if w is not None]
    if not walk:
        return "Clamping the walk's units: no unit tracks the walk"
    return (f"Clamping them to their mean takes the prediction's κ for the walk "
            f"{reports.span([w['intact']['A'] for w in walk])} → "
            f"{reports.span([w['mean']['A'] for w in walk])} "
            f"(zeroed {reports.span([w['zero']['A'] for w in walk])}); random sets of the same size "
            f"{reports.span([k['A'] for w in walk for k in w['random']])}")


def _oscillator_lines(nets):
    """The units whose centre tracks the oscillator, and the paths of their response (claim: a few units'
    centres track the oscillator, through the other units' states that the candidate reads)."""
    units = _units(nets, "B")
    counts = ", ".join(str(len(d["tracking"])) for _, d, _ in units)
    kappas = [d["kappa"][u] for _, d, _ in units for u in d["tracking"]]
    paths = [p for _, _, p in units if p]
    if not paths:
        return [f"No unit's centre tracks the oscillator: best κ "
                f"{reports.span([d['best_kappa'] for _, d, _ in units])}"]

    def median(key, scale=1):
        return reports.span([scale * np.median(p[key]) for p in paths], 0 if scale == 100 else 2)

    return [f"A few units' centres track the oscillator: {counts} of {gru.H} by seed, κ {reports.span(kappas)} "
            f"[the filter's prediction of the reading {reports.span([d['ceiling'] for _, d, _ in units])}];",
            f"  the path through the other units' states carries a median {median('share_other', 100)}% of the "
            f"response; neither path alone tracks:",
            f"  median κ through the own state {median('kappa_own')}, through the others "
            f"{median('kappa_other')}, both {median('kappa_full')}"]

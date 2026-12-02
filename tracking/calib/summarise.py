"""The full tables of Experiment 2 (attention as the optimal gain) and Experiment 3 (the fast frame), printed
by exp2_calib.report and exp3_icl.report from the cached measurements (measure.py, icl.py).

Every entry is the mean over seeds, with the range [min, max] where there are several. Heads are not
identifiable across seeds, so in each network the heads of a layer are sorted by their slope of logit on log
precision (Experiment 2), and 'h0' is the most precision-weighting.
"""

import json
import math
import statistics

from .. import settings
from . import tasks


def mean_range(values, fmt="{:.3f}"):
    """The mean of the finite values, with '[min,max]' when there are several; 'n/a' when there are none."""
    values = [v for v in values if v is not None and not (isinstance(v, float) and math.isnan(v))]
    if not values:
        return "n/a"
    mean = statistics.mean(values)
    if len(values) == 1:
        return fmt.format(mean)
    return (fmt + " [" + fmt + "," + fmt + "]").format(mean, min(values), max(values))


def load_runs(task, arch, seeds):
    """The cached Experiment 2 measurements of one task and architecture, for the seeds that have one."""
    return [settings.load("exp2/measure", task, arch, s) for s in seeds
            if settings.cached("exp2/measure", task, arch, s)]


def sorted_heads(calibration, knowing=None):
    """Heads of each layer sorted by slope_prec, descending: list of (label, the head's calibration
    measurement, its knowing measurement or None)."""
    out = []
    layers = sorted({h["layer"] for h in calibration["heads"]})
    for l in layers:
        heads = sorted([h for h in calibration["heads"] if h["layer"] == l], key=lambda h: -h["slope_prec"])
        for i, head in enumerate(heads):
            centre = None if knowing is None else knowing["heads"].get(f"{head['layer']}{head['head']}")
            out.append((f"L{l}h{i}", head, centre))
    return out


def nested_get(d, path):
    """d['a']['b']... for path 'a.b...', None where any level is missing."""
    for k in path.split("."):
        if d is None:
            return None
        d = d.get(k) if isinstance(d, dict) else None
    return d


def experiment2_tables(seeds, archs=("1L1H", "1L2H", "2L2H")):
    """Experiment 2's tables, per task, architecture and kind (trained, untrained)."""
    for task in tasks.TASKS:
        for arch in archs:
            runs = load_runs(task, arch, seeds)
            if not runs:
                continue
            print("")
            print(f"--- {task} {arch}  ({len(runs)} seeds)")
            for kind in ("trained", "untrained"):
                calibrations = [r[kind]["calibration"] for r in runs if "calibration" in r[kind]]
                knowings = [r[kind].get("knowing") for r in runs]
                if not calibrations:
                    continue
                _network_lines(task, kind, calibrations)
                by_label = {}
                for calibration, knowing in zip(calibrations, knowings):
                    for label, head, centre in sorted_heads(calibration, knowing):
                        by_label.setdefault(label, []).append((head, centre))
                _head_lines(task, by_label)
                if all(k is not None for k in knowings):
                    _knowing_lines(task, by_label, knowings)
                composition = [r[kind].get("composition") for r in runs if r[kind].get("composition")]
                if composition:
                    _composition_lines(task, kind, runs, composition)


def _network_lines(task, kind, calibrations):
    """The network's error against the optimum's, its gain against the optimal coefficients, and the
    optimum's own features."""
    if task == "nocue":
        print(f"  [{kind}] error variance / best equal-weights estimator: "
              f"{mean_range([c['mse'] / c['uniform_mse_emp'] for c in calibrations])} "
              f"(the oracle optimum with the cue: "
              f"{mean_range([c['opt_mse_emp'] / c['uniform_mse_emp'] for c in calibrations])})")
    print(f"  [{kind}] error variance / optimal: {mean_range([c['mse_ratio'] for c in calibrations])}   "
          f"network gain vs w*: corr {mean_range([c['gain']['corr'] for c in calibrations])}, "
          f"rel. err {mean_range([c['gain']['rel_err'] for c in calibrations])}, "
          f"sum g {mean_range([c['gain']['sum'] for c in calibrations])} "
          f"(opt {calibrations[0]['gain']['sum_opt']:.3f})")
    print(f"      network gain: slope of log g on log precision "
          f"{mean_range([c['gain'].get('slope_prec') for c in calibrations])}; "
          f"share g<=0 {mean_range([c['gain'].get('neg') for c in calibrations])}")
    if task == "drift" or kind == "trained":
        print("      profile by position, optimal w*: "
              + " ".join(f"{v:.3f}" for v in calibrations[0]["opt_profile"]))
        print("      profile by position, gain g (seed mean): "
              + " ".join(f"{statistics.mean(c['gain']['profile'][j] for c in calibrations):.3f}"
                         for j in range(12)))
    print(f"      optimal: slope of log w* on log precision "
          f"{mean_range([c['opt_slope_prec'] for c in calibrations])}; "
          f"KL(w*||uniform) {mean_range([c['kl_uniform'] for c in calibrations])}; "
          f"prior share {calibrations[0]['prior_opt']:.3f}")


def _head_lines(task, by_label):
    """Per head label: attention against the optimal coefficients, the logit's slopes, saturation, and the
    value gain and its share of the network's gain."""
    print("      head   corr(a,w*)  KL(w*||a)      slope s~logprec  slope s~logw*  self(prior)  "
          "sat:closed/open   anyopen")
    for label, items in by_label.items():
        heads = [h for h, _ in items]
        print(f"      {label}  {mean_range([h['corr'] for h in heads])}  "
              f"{mean_range([h['kl'] for h in heads])}  "
              f"{mean_range([h['slope_prec'] for h in heads])}  {mean_range([h['slope_w'] for h in heads])}  "
              f"{mean_range([h['self'] for h in heads])}  {mean_range([h['sat_closed'] for h in heads])}/"
              f"{mean_range([h['sat_open'] for h in heads])}  {mean_range([h['any_open'] for h in heads])}")
        print(f"            value gain r.dv/dy: slope on log precision "
              f"{mean_range([h.get('vgain_slope_prec') for h in heads])}, "
              f"within-sequence CV {mean_range([h.get('vgain_cv') for h in heads])}, "
              "share of the network gain through this head "
              f"{mean_range([h.get('share_gain') for h in heads])}")
        if task == "drift":
            print("            attention by position: "
                  + " ".join(f"{statistics.mean(h['profile'][j] for h in heads):.3f}" for j in range(12)))
            print("            value gain by position: "
                  + " ".join(f"{statistics.mean(h['vgain_profile'][j] for h in heads):.3f}"
                             for j in range(12)))


def _knowing_lines(task, by_label, knowings):
    """Per head label and mapping: its centre against the best predictions, κ, the error against the
    optimum's and the calibration; then the references' κ."""
    print("      knowing (centre mapped to y_j through the head's readout direction = 'out'; "
          "value-space LS = 'val'):")
    print("      head  map  found   R2(loo)        dist(spreads)   R2(loo_target)  dist_target "
          "  kappa            "
          "err/P          calibration log ratio")
    for label, items in by_label.items():
        for mapping in ("out", "val"):
            centres = [centre[mapping] for _, centre in items if centre is not None]
            if not centres:
                continue
            print(f"      {label} {mapping}  {mean_range([x['found'] for x in centres], '{:.2f}')}  "
                  f"{mean_range([x['r2_loo'] for x in centres])}  "
                  f"{mean_range([x['dist_med'] for x in centres])}  "
                  f"{mean_range([x['r2_loo_target'] for x in centres])}  "
                  f"{mean_range([x['dist_target_med'] for x in centres])}  "
                  f"{mean_range([x['kappa'] for x in centres])}  "
                  f"{mean_range([x['err_ratio'] for x in centres])}  "
                  f"{mean_range([x['k2c_cal']['log_ratio'] for x in centres])}")
            if task == "drift" and mapping == "out":
                to_loo = [[x["dist_tok"][j] for x in centres] for j in range(12)]
                to_target = [[x["dist_target_tok"][j] for x in centres] for j in range(12)]
                print("         dist to loo by position:    "
                      + " ".join(f"{statistics.mean(t):.2f}" for t in to_loo))
                print("         dist to target by position: "
                      + " ".join(f"{statistics.mean(t):.2f}" for t in to_target))
                kappa_by_token = [[x["kappa_tok"][j] for x in centres] for j in range(12)]
                print("         kappa by position:          "
                      + " ".join(f"{statistics.mean(t):.2f}" for t in kappa_by_token))
    references = knowings[0]["ref"]
    print("      references' kappa: "
          + ", ".join(f"{n} {mean_range([k['ref'][n]['kappa'] for k in knowings])}" for n in references)
          + f"; optimal's calibration log ratio "
            f"{mean_range([k['ref']['loo']['k2c_cal']['log_ratio'] for k in knowings])}")
    if task == "drift":
        for name, label in (("loo", "(loo):        "), ("sm", "(sm):         "),
                            ("loo_target", "(loo_target): "),
                            ("uniform", "(uniform):    ")):
            print(f"      references' kappa by position {label}"
                  + " ".join(f"{v:.2f}" for v in knowings[0]["ref"][name]["kappa_tok"]))


def _composition_lines(task, kind, runs, composition):
    """Part C: the network-level frame (its share, ω, its centre's distance from loo and loo_target) and each
    head's frame at the output against its closed-form centre."""
    network = [c["all"] for c in composition]
    print(f"      network-level frame (bias on every logit towards j; {sum(x['n'] for x in network)} sites): "
          f"frame share {mean_range([x['frame'] for x in network])}, "
          f"omega med {mean_range([x.get('omega_med') for x in network], '{:.2g}')}, "
          f"dist to loo med {mean_range([x.get('dist_loo_med') for x in network])} spreads, "
          f"within 1/2 spread {mean_range([x.get('within_half') for x in network])}, "
          f"R2(loo) {mean_range([x.get('r2_loo') for x in network])}, "
          f"calibration log ratio {mean_range([nested_get(x, 'k2c_cal.log_ratio') for x in network])}")
    print(f"         kinds: {[x['kinds'] for x in network]}")
    rows = [row for r in runs for row in r[kind].get("composition_rows", [])]
    frames = [row for row in rows if row["all"]["kind"] == "frame"]
    if frames:
        to_loo = sorted(abs(row["all"]["x_hat"] - row["loo"]) / row["spread"] for row in frames)
        to_target = sorted(abs(row["all"]["x_hat"] - row["loo_target"]) / row["spread"] for row in frames)
        print(f"         pooled over seeds ({len(frames)} frames of {len(rows)} sites): "
              "median distance to loo "
              f"{statistics.median(to_loo):.3f}, to loo_target {statistics.median(to_target):.3f} spreads; "
              f"share within 1/2 spread of loo {sum(d < 0.5 for d in to_loo) / len(to_loo):.2f}, "
              f"of loo_target {sum(d < 0.5 for d in to_target) / len(to_target):.2f}")
        if task == "drift":
            by_token = {}
            for row in frames:
                by_token.setdefault(row["tok"], []).append(
                    (abs(row["all"]["x_hat"] - row["loo"]) / row["spread"],
                     abs(row["all"]["x_hat"] - row["loo_target"]) / row["spread"]))
            print("         by token (median dist to loo / to loo_target): "
                  + "; ".join(f"j={t}: {statistics.median(x for x, _ in v):.2f}/"
                              f"{statistics.median(y for _, y in v):.2f}"
                              for t, v in sorted(by_token.items())))
    for head_key in composition[0]["heads"]:
        heads = [c["heads"][head_key] for c in composition if head_key in c["heads"]]
        print(f"      one head's logit, head {head_key} (unsorted): "
              f"frame share {mean_range([x['frame'] for x in heads])}, "
              f"omega {mean_range([x.get('omega_med') for x in heads], '{:.2g}')}, "
              f"dist to loo {mean_range([x.get('dist_loo_med') for x in heads])}, "
              "dist to closed-form centre med "
              f"{mean_range([x.get('dist_closed_med') for x in heads], '{:.2g}')} "
              f"(max {mean_range([x.get('dist_closed_max') for x in heads], '{:.2g}')}; "
              f"closed form found at {mean_range([x.get('closed_found') for x in heads], '{:.2f}')})")


def experiment3_tables(runs):
    """Experiment 3's tables, per network."""
    for arch, seed in runs:
        r = settings.load("exp3/measure", arch, seed)
        print(f"--- {r['arch']} seed {r['seed']}")
        for kind in ("trained", "untrained"):
            calibration, knowing = r[kind]["calibration"], r[kind]["knowing"]
            composition = r[kind]["composition"]["summary"]
            print(f"  [{kind}] error / optimal {calibration['mse_ratio']:.3f} "
                  f"(zero predictor {calibration['zero_mse'] / calibration['opt_mse']:.1f}); "
                  f"network gain vs G: corr {calibration['gain']['corr']:.3f}, "
                  f"rel err {calibration['gain']['rel_err']:.3f}")
            print("      head  corr(a,|G|) corr(a,G) corr(a,lev) corr(a,|res|) corr(a,xq.xj) corr(a,|xq.xj|) "
                  "entropy sat")
            for h in calibration["heads"]:
                print(f"      L{h['layer']}h{h['head']}  {h['corr_absG']:.3f}  {h['corr_G']:.3f}  "
                      f"{h['corr_lev']:.3f}  {h['corr_resid']:.3f}  {h['corr_sim']:.3f}  "
                      f"{h['corr_abssim']:.3f}  "
                      f"{h['entropy']:.3f}  {h['sat']:.3f}")
            print("      head map found  R2(loo)  corr(loo)  dist(loo)  R2(qloo)  corr(qloo)  "
                  "dist(qloo)  R2(others)  "
                  "kappa")
            for head_key, head in knowing["heads"].items():
                for mapping in ("out", "val"):
                    x = head[mapping]
                    print(f"      {head_key} {mapping}  {x['found']:.2f}  {x['r2_loo']:.3f}  "
                          f"{x['corr_loo']:.3f}  "
                          f"{x['dist_loo_med']:.3f}  {x['r2_qloo']:.3f}  {x['corr_qloo']:.3f}  "
                          f"{x['dist_qloo_med']:.3f}  {x['r2_others']:.3f}  {x['kappa']:.3f}")
            print("      references' kappa (w as cause): "
                  + ", ".join(f"{n} {v:.3f}" for n, v in knowing["ref"].items()))
            rounded = {q: (round(v, 3) if isinstance(v, float) else v) for q, v in composition.items()}
            print(f"      network-level frame: {json.dumps(rounded)}")


def training_table(seeds, archs=("1L1H", "1L2H", "2L2H")):
    """Experiment 2's training: each network's final test error over the optimum's expected error."""
    print("Training: final test error over the optimum's expected error (4,096 test sequences, "
          "so about 2% sampling")
    print("noise; the ratios in the tables use the optimum's error on the same sequences):")
    for task in tasks.TASKS:
        for arch in archs:
            ratios = [settings.load("exp2/train", task, arch, s)["log"][-1]["ratio"] for s in seeds
                      if settings.cached("exp2/train", task, arch, s)]
            if ratios:
                print(f"  {task:7s} {arch}: {mean_range(ratios)}")

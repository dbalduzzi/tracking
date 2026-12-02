"""The tables of the cued-reliability follow-up (cued_compose.py), from its cached results only.

Per network state (trained, untrained), pooled over the seeds, per stream (A walk, B oscillator, N noise):
  training    the network's error against the cued filter's, the cue-blind filter's and its own with the cues
              removed;
  the cue     how it moves the heads' logits i -> j: d_h = d logit_h / d c_j; among the heads that carry the
              pull at the output (|A_h| >= 5% of sum |A_h|), the share of sites where all share d's sign, the
              dominant head's d, the other pull-heads' d over the dominant's, and the share of the d's
              variation over the cue's range that one fixed ratio explains (rank-1 share of d at the eight
              levels); the share of the cue's effect on the prediction and on its slope that passes through the
              logits i -> j (sum_h g_h d_h / g_c, sum_h A_h d_h / A_c); the dominant head's value leakage over
              the cue's range, in spreads; the correlation of the dominant head's attention with the cue;
  frames      for the cue and for the probe (a bias on every head's logit i -> j): the share of sites with a
              frame (and none, wanders, unsettled), the median wander; the distances of the cue's centre from
              the probe's, from the heads' centres combined by pull and by the cue's pull, from the one-step
              centre, the nearest and the dominant head's, the network's own earlier prediction, the filter's
              and the arriving value, in spreads;
  tracking    pooled κ for the stream's innovations 1-3 steps back: the cue's centre, the probe's, the pull and
              cue-pull combinations, the best head, the filter's prediction of x_j, and the prediction itself.
"""

import numpy as np

from .. import settings
from ..streams import summ
from . import cued_compose as C

NAMES = ("A", "B", "N")


def _load(seeds, which, n_seq):
    rows = []
    for s in seeds:
        if settings.cached(f"{C.NAME}/measure", s, which, n_seq):
            rows += [dict(r, seed=s) for r in settings.load(f"{C.NAME}/measure", s, which, n_seq)["rows"]]
    return rows


def _med(v):
    v = np.array([a for a in v if a is not None and np.isfinite(a)], float)
    return float(np.median(v)) if len(v) else float("nan")


def _kappa(rows, source, E_of, R_key="R_j", lags=C.KNOW_LAGS):
    """Pooled κ of the responses E_of(row) (a list per cause, or None to skip the row)."""
    num = den = 0.0
    n = 0
    for r in rows:
        if r["S"] != source:
            continue
        E = E_of(r)
        if E is None:
            continue
        n += 1
        for c, cause in enumerate(r["causes"]):
            if cause["src"] != source or cause["lag"] not in lags:
                continue
            num += (cause[R_key] - E[c]) ** 2
            den += cause[R_key] ** 2
    return (1 - num / den if den > 0 else float("nan")), n


def _pull(r):
    """The heads' pulls A_h, with heads that have no held value set to zero, and their closed-form centres."""
    A = np.array(r["fo"]["A"], float)
    x = np.array([h["x_lin"] for h in r["heads"]], float)
    Ex = np.array([h["Ex"] for h in r["heads"]], float)
    ok = np.isfinite(x) & np.isfinite(Ex).all(1)
    return np.where(ok, A, 0.0), np.where(ok, x, 0.0), np.where(ok[:, None], Ex, 0.0)


def _combined(r, by_cue):
    """The heads' centres combined by pull (A_h) or by the cue's pull (d_h A_h): the centre and its responses."""
    A, x, Ex = _pull(r)
    w = A * np.array(r["cue_fo"]["d"]) if by_cue else A
    if abs(w.sum()) < 1e-12:
        return None, None
    return float(w @ x / w.sum()), list(w @ Ex / w.sum())


def _frame_E(key):
    return lambda r: r[key]["dx"] if r[key].get("kind") == "frame" and "dx" in r[key] else None


def _best_head_kappa(rows, source):
    """The best head's κ (closed-form token-unit centre), per seed, averaged."""
    out = []
    for s in sorted({r["seed"] for r in rows}):
        sr = [r for r in rows if r["seed"] == s and r["S"] == source]
        if sr:
            out.append(float(np.nanmax(summ.head_kappa(sr, source, "x")[0])))
    return float(np.mean(out)) if out else float("nan")


def cue_lines(rows, source):
    """How the cue moves the heads' logits at one stream's sites."""
    agree, dom_d, ratios, rank1, through_g, through_A, leak, aj, cj, kg = ([] for _ in range(10))
    for r in rows:
        if r["S"] != source:
            continue
        A, _, _ = _pull(r)
        d = np.array(r["cue_fo"]["d"])
        pull = np.abs(A) >= C.LEV_SHARE * np.abs(A).sum()
        dom = int(np.argmax(np.abs(A)))
        dom_d.append(d[dom])
        if pull.sum() >= 2:
            agree.append(bool(np.all(np.sign(d[pull]) == np.sign(d[dom]))))
            ratios += [float(d[h] / d[dom]) for h in np.flatnonzero(pull) if h != dom and abs(d[dom]) > 1e-9]
            D = np.array(r["cue_fo"]["d_levels"])[:, pull]
            s = np.linalg.svd(D, compute_uv=False)
            rank1.append(float(s[0] ** 2 / (s**2).sum()))
        g = np.array(r["fo"]["g"])
        fo = r["cue_fo"]
        if abs(fo["gc"]) > 1e-9:
            through_g.append(float(g @ d / fo["gc"]))
        if abs(fo["Ac"]) > 1e-9:
            through_A.append(float(A @ d / fo["Ac"]))
        leak.append(abs(fo["leak"][dom]) * (C.C_RANGE[1] - C.C_RANGE[0]) / np.sqrt(r["kal_var_j"]))
        aj.append(r["heads"][dom]["aj"])
        cj.append(r["c_j"])
        kg.append(r["kal_gain_j"])
    corr = lambda a, b: (float(np.corrcoef(a, b)[0, 1]) if len(a) > 2 and np.std(a) > 0 and np.std(b) > 0
                         else float("nan"))
    return (f"  cue -> logits: pull-heads share d's sign at {np.mean(agree) if agree else float('nan'):.2f} of "
            f"{len(agree)} sites with >= 2 pull-heads; dominant head's d median {_med(dom_d):+.2f} "
            f"(negative at {np.mean(np.array(dom_d) < 0):.2f}); other pull-heads' d / dominant's: median "
            f"{_med(ratios):+.2f} [IQR {_q(ratios, .25):+.2f}, {_q(ratios, .75):+.2f}]; rank-1 share over the "
            f"cue's levels {_med(rank1):.3f}\n"
            f"  share of the cue's effect through the logits i->j: on the prediction {_med(through_g):.2f}, on "
            f"its slope {_med(through_A):.2f}; dominant head's value leakage over the cue's range "
            f"{_med(leak):.2f} spreads; corr(dominant head's a_j, cue) {corr(aj, cj):+.2f}, corr(a_j, the "
            f"filter's gain on x_j) {corr(aj, kg):+.2f}")


def _q(v, p):
    v = np.array([a for a in v if np.isfinite(a)], float)
    return float(np.quantile(v, p)) if len(v) else float("nan")


def frame_lines(rows, source):
    """The cue's and the probe's frames at one stream's sites, their distances and tracking."""
    sr = [r for r in rows if r["S"] == source]
    lines = []
    for key, label in (("cue", "cue  "), ("q", "probe")):
        kinds = [r[key]["kind"] for r in sr]
        share = {k: np.mean([x == k for x in kinds]) for k in ("frame", "none", "wanders", "unsettled")}
        om_frame = _med([r[key]["omega"] for r in sr if r[key]["kind"] == "frame"])
        om_all = _med([r[key]["omega"] for r in sr])
        lines.append(f"  {label}: frame {share['frame']:.2f} (none {share['none']:.2f}, wanders "
                     f"{share['wanders']:.2f}, unsettled {share['unsettled']:.2f}); median ω {om_frame:.3f} with a "
                     f"frame, {om_all:.2f} at all sites")
    dist = {k: [] for k in ("probe", "pull", "cuepull", "onestep", "near", "dom", "pred", "kal", "x")}
    for r in sr:
        if r["cue"]["kind"] != "frame":
            continue
        sd = np.sqrt(r["kal_var_j"])
        xh = r["cue"]["x_hat"]
        if r["q"]["kind"] == "frame":
            dist["probe"].append(abs(xh - r["q"]["x_hat"]) / sd)
        for k, by_cue in (("pull", False), ("cuepull", True)):
            c, _ = _combined(r, by_cue)
            if c is not None:
                dist[k].append(abs(xh - c) / sd)
        fo = r["cue_fo"]
        if abs(fo["Ac"]) > 1e-12:
            dist["onestep"].append(abs(xh - (r["x_j"] - fo["gc"] / fo["Ac"])) / sd)
        A, x, _ = _pull(r)
        pull = np.abs(A) >= C.LEV_SHARE * np.abs(A).sum()
        if pull.any():
            dist["near"].append(float(np.min(np.abs(x[pull] - xh)) / sd))
        dist["dom"].append(abs(x[int(np.argmax(np.abs(A)))] - xh) / sd)
        dist["pred"].append(abs(xh - r["pred_j"]) / sd)
        dist["kal"].append(abs(xh - r["kal_j"]) / sd)
        dist["x"].append(abs(xh - r["x_j"]) / sd)
    lines.append("  cue's centre, median distance in spreads from: " + ", ".join(
        f"{k} {_med(v):.2f} (n={len(v)})" for k, v in dist.items()))
    if source < 2:
        k_cue, n_cue = _kappa(rows, source, _frame_E("cue"))
        k_q, n_q = _kappa(rows, source, _frame_E("q"))
        both = lambda r: r["cue"].get("kind") == "frame" and r["q"].get("kind") == "frame"
        k_cue_b, n_b = _kappa([r for r in rows if both(r)], source, _frame_E("cue"))
        k_q_b, _ = _kappa([r for r in rows if both(r)], source, _frame_E("q"))
        cue_sites = [r for r in rows if r["cue"].get("kind") == "frame"]
        k_pull, _ = _kappa(cue_sites, source, lambda r: _combined(r, False)[1])
        k_cuepull, _ = _kappa(cue_sites, source, lambda r: _combined(r, True)[1])
        k_kal, _ = _kappa(rows, source, lambda r: r["E_opt_j"])
        k_pred, _ = _kappa(rows, source, lambda r: r["E_next"], R_key="R_next", lags=(0, 1, 2, 3))
        k_kal_next, _ = _kappa(rows, source, lambda r: r["E_opt_next"], R_key="R_next", lags=(0, 1, 2, 3))
        lines.append(f"  κ (lags 1-3): cue's centre {k_cue:.2f} (n={n_cue}); probe's {k_q:.2f} (n={n_q}); on the "
                     f"{n_b} sites where both have a frame, cue {k_cue_b:.2f}, probe {k_q_b:.2f}; at the cue's frame "
                     f"sites, heads combined by pull {k_pull:.2f}, by the cue's pull {k_cuepull:.2f}; best head "
                     f"{_best_head_kappa(rows, source):.2f}; filter's prediction of x_j {k_kal:.2f}; the network's "
                     f"prediction {k_pred:.2f} (filter {k_kal_next:.2f})")
    return lines


def training_lines(seeds):
    lines = []
    for s in seeds:
        if not settings.cached(f"{C.NAME}/train", s, C.STEPS):
            continue
        log = settings.load(f"{C.NAME}/train", s, C.STEPS)["log"][-1]
        lines.append(f"  seed {s}: " + "; ".join(
            f"{k} net {v['mse']:.3f} / no cue {v['no_cue']:.3f} / filter {v['kalman']:.3f} / cue-blind filter "
            f"{v['blind']:.3f}" for k, v in log.items() if k != "step"))
    return lines


def per_seed_lines(seeds, which, n_seq):
    lines = []
    for s in seeds:
        rows = _load([s], which, n_seq)
        if not rows:
            continue
        parts = []
        for source in (0, 1):
            sr = [r for r in rows if r["S"] == source]
            fr = np.mean([r["cue"]["kind"] == "frame" for r in sr])
            fq = np.mean([r["q"]["kind"] == "frame" for r in sr])
            kc = _kappa(rows, source, _frame_E("cue"))
            kq = _kappa(rows, source, _frame_E("q"))
            parts.append(f"{NAMES[source]}: cue frame {fr:.2f} κ {kc[0]:.2f}; probe frame {fq:.2f} κ {kq[0]:.2f}")
        lines.append(f"  seed {s}: " + "; ".join(parts))
    return lines


def path_lines(seeds, which, n_seq):
    """Pooled over seeds, per stream: the share of the cue's effect on the prediction (g_c) and on its slope
    (A_c) carried by each logit group and block, and by no logit; shares are projections pooled over sites,
    sum_s G_s T_s / sum_s T_s^2, with T the total."""
    rows = []
    for s in seeds:
        if settings.cached(f"{C.NAME}/paths", s, which, n_seq):
            rows += settings.load(f"{C.NAME}/paths", s, which, n_seq)["rows"]
    if not rows:
        return []
    lines = ["  paths of the cue (share of g_c | of A_c), block.group; 'values' = no logit:"]
    for source in (0, 1, 2):
        sr = [r for r in rows if r["S"] == source]
        parts = []
        for key, tot in (("g", "gc"), ("A", "Ac")):
            T = np.array([r[tot] for r in sr])
            G = np.array([r[key] for r in sr])  # (sites, L, groups)
            den = (T**2).sum()
            shares = {f"{l}.{g}": float((G[:, l, k] * T).sum() / den)
                      for l in range(G.shape[1]) for k, g in enumerate(sr[0]["groups"])}
            shares["values"] = float(((T - G.sum((1, 2))) * T).sum() / den)
            parts.append(", ".join(f"{k} {v:+.2f}" for k, v in shares.items() if abs(v) >= 0.02))
        lines.append(f"  {NAMES[source]}: g_c: {parts[0]}  |  A_c: {parts[1]}")
    return lines


def main(seeds=C.SEEDS, n_seq=C.N_SEQ):
    print("Cued reliability: the network's frame through the cue on the token, against the probe.")
    print(f"Noise sd log-uniform on [{C.SIG_LO}, {C.SIG_HI}]; cue log(sigma/{C.SIG_MID:.3f}) on the reading token; "
          f"{C.STEPS} steps; seeds {list(seeds)}; {n_seq} sequences each.")
    print("Validation errors (second half of each sequence):")
    print("\n".join(training_lines(seeds)))
    for which in ("final", "init"):
        rows = _load(seeds, which, n_seq)
        if not rows:
            continue
        print(f"\n== {'trained' if which == 'final' else 'untrained'}: {len(rows)} sites, seeds "
              f"{sorted({r['seed'] for r in rows})}")
        for source in (0, 1, 2):
            print(f"{NAMES[source]} ({sum(r['S'] == source for r in rows)} sites):")
            print(cue_lines(rows, source))
            print("\n".join(frame_lines(rows, source)))
        print("\n".join(path_lines(seeds, which, n_seq)))
        print("per seed:")
        print("\n".join(per_seed_lines(seeds, which, n_seq)))


# ------------------------------------------------------------------ the notebook's summary

def _stream_numbers(rows, source):
    """The numbers the summary quotes at one stream's sites: how the cue moves the heads that carry the pull,
    the share of sites with a frame for the cue and for the probe, the cue's centre's distances, and κ."""
    sr = [r for r in rows if r["S"] == source]
    agree, rank1, through = [], [], []
    dist = {k: [] for k in ("probe", "pull", "cuepull", "pred")}
    for r in sr:
        A, x, _ = _pull(r)
        d = np.array(r["cue_fo"]["d"])
        pull = np.abs(A) >= C.LEV_SHARE * np.abs(A).sum()
        dom = int(np.argmax(np.abs(A)))
        if pull.sum() >= 2:
            agree.append(bool(np.all(np.sign(d[pull]) == np.sign(d[dom]))))
            s = np.linalg.svd(np.array(r["cue_fo"]["d_levels"])[:, pull], compute_uv=False)
            rank1.append(float(s[0] ** 2 / (s**2).sum()))
        if abs(r["cue_fo"]["gc"]) > 1e-9:
            through.append(float(np.array(r["fo"]["g"]) @ d / r["cue_fo"]["gc"]))
        if r["cue"]["kind"] != "frame":
            continue
        sd, xh = np.sqrt(r["kal_var_j"]), r["cue"]["x_hat"]
        if r["q"]["kind"] == "frame":
            dist["probe"].append(abs(xh - r["q"]["x_hat"]) / sd)
        for k, by_cue in (("pull", False), ("cuepull", True)):
            c, _ = _combined(r, by_cue)
            if c is not None:
                dist[k].append(abs(xh - c) / sd)
        dist["pred"].append(abs(xh - r["pred_j"]) / sd)
    seeds = sorted({r["seed"] for r in sr})
    return dict(
        agree=float(np.mean(agree)) if agree else float("nan"), rank1=_med(rank1), through=_med(through),
        frame_cue=float(np.mean([r["cue"]["kind"] == "frame" for r in sr])),
        frame_q=float(np.mean([r["q"]["kind"] == "frame" for r in sr])),
        **{f"d_{k}": _med(v) for k, v in dist.items()},
        k_cue=_kappa(rows, source, _frame_E("cue"))[0], k_q=_kappa(rows, source, _frame_E("q"))[0],
        k_cue_seeds=[_kappa([r for r in rows if r["seed"] == s], source, _frame_E("cue"))[0] for s in seeds],
        k_best=_best_head_kappa(rows, source), k_kal=_kappa(rows, source, lambda r: r["E_opt_j"])[0])


def summary(seeds=C.SEEDS, n_seq=C.N_SEQ):
    """Print the notebook's summary of the cued variant ("A weight, not a probe"), from the cache."""
    from .. import reports
    num, span = reports.number, reports.span
    logs = [settings.load(f"{C.NAME}/train", s, C.STEPS)["log"][-1] for s in seeds
            if settings.cached(f"{C.NAME}/train", s, C.STEPS)]

    def errors(stream):
        v = [log[stream] for log in logs]
        return (f"{span([x['mse'] for x in v], 3)} [cued filter {span([x['kalman'] for x in v], 3)}; cues "
                f"removed {span([x['no_cue'] for x in v], 3)}]")

    trained, untrained = _load(seeds, "final", n_seq), _load(seeds, "init", n_seq)
    walk, osc = _stream_numbers(trained, 0), _stream_numbers(trained, 1)
    walk0, osc0 = _stream_numbers(untrained, 0), _stream_numbers(untrained, 1)
    lines = [
        f"The network uses the cue: error on the walk {errors('A')}, on the oscillator {errors('B')}",
        [f"Walk's tokens: the cue moves the logits of the heads that carry the pull with one sign at "
         f"{num(walk['agree'])} of sites, in fixed ratios (one ratio explains {walk['rank1']:.3f} of their change "
         f"over the cue's levels);",
         f"  a frame at {num(walk['frame_cue'])} of sites [probe {num(walk['frame_q'])}]; its centre "
         f"{num(walk['d_probe'])} spreads from the probe's, {num(walk['d_pull'])} from the heads' centres "
         f"combined by pull;",
         f"  it tracks the walk as far as the probe's: κ {num(walk['k_cue'])} [probe {num(walk['k_q'])}; the "
         f"filter's prediction of the reading {num(walk['k_kal'])}]"],
        [f"Oscillator's tokens: a frame at {num(osc['frame_cue'])} of sites [probe {num(osc['frame_q'])}]; "
         f"{num(osc['through'])} of the cue's effect on the prediction passes through the heads' logits on the "
         f"token;",
         f"  its centre {num(osc['d_pred'])} spreads from the network's own prediction of the reading, "
         f"{num(osc['d_pull'])} from the heads' centres combined by pull ({num(osc['d_cuepull'])} by the cue's "
         f"pull);",
         f"  it tracks the oscillator further than any head: κ {num(osc['k_cue'])} ({span(osc['k_cue_seeds'])} "
         f"by seed) [best head {num(osc['k_best'])}; the filter's prediction of the reading {num(osc['k_kal'])}]"],
        f"Untrained, nothing tracks: κ of the cue's centre, walk {num(walk0['k_cue'])}, oscillator "
        f"{num(osc0['k_cue'])} [probe {num(walk0['k_q'])}, {num(osc0['k_q'])}]"]
    reports.print_summary(f"Experiment 7, cued reliability: the network's frame for a cue it is given, against "
                          f"the probe; {len(logs)} seeds pooled, {n_seq} sequences each", lines)


if __name__ == "__main__":
    settings.configure()
    main()

"""Experiment 4 (not every centre tracks) and Experiment 7 (when heads' frames compose): the summaries and
full tables of Experiment 4's map (heads_map.py) and ablations (ablate.py), and of Experiment 7's
network-level frames (frames.py).

Results are named here by file names of the form map_<variant>_s<seed>_<which>.json, frames_...,
ablate_...; `key` maps a name to the cached result (exp4/map, exp4/ablate, exp7/frames; FRAMES lists
Experiment 7's runs). Sources: S = 0 the walk ('A'), 1 the oscillator or the second walk ('B'), 2 the
noise ('N').
"""

import re

import numpy as np

from .. import settings

NAMES = ("A", "B", "N")
NH = 4  # heads per block (model.NH): a head's index in a map row is 4 l + h
LEV_MIN = 0.05  # jacframe's least leverage; a head's leverage on token j's value directions is 1 - a_j
KNOW_LAGS = (1, 2, 3)  # the causes moved: the source's innovations 1-3 of its steps before the token (§6.2)
MAP_N = settings.by_mode(100, 10)  # the map's evaluation sequences
N_FRAMES, N_FRAMES_Q = settings.by_mode(20, 2), settings.by_mode(16, 2)  # Experiment 7's sequences
FRAMES = {("base", s, "final"): (N_FRAMES, "heads") for s in (0, 1, 2)}
FRAMES.update({("base", 0, "init"): (N_FRAMES_Q, "qonly"), ("walks", 0, "final"): (N_FRAMES, "full")})
FRAMES.update({(v, s, "final"): (N_FRAMES_Q, "qonly")
               for v, s in (("walks", 1), ("lownoise", 0), ("lownoise", 1), ("noln", 0), ("nomlp", 0),
                            ("L1", 0),
                            ("L1", 1), ("L3", 0))})
"""Experiment 7's frame measurements: (variant, seed, which) -> (sequences, weights measured)."""

# The classes of spec_summary (Experiment 4's first table and the notebook's summary of §6.2):
TRACKS = 0.5  # a head's centre tracks a source where its κ is at least this (§6.2, 'a few heads track')
TRACKS_NOTHING = 0.2  # ... and tracks nothing where its κ for both sources is below this (§6.2)
FRAME_ALMOST_EVERYWHERE = 0.95  # 'expect only': the head has leverage at this share of its sites, or more
# The heads' condition at the output (Experiment 7's conditions table; Appendix A.4, Frames of a network):
REACHABLE_OFF = 1  # a head's own centre is reachable where it is less than this many token units off
CANCELLATION = 0.1  # leverage of the opposite sign at least this share of the total: the heads cancel
SATURATED_GAIN = 0.95  # a head's gain a_j above this: saturated
CLOSED_AT_OUTPUT = 0.05  # the weight is closed at the output where |A| / |J| is below this
LEVERAGE_SHARE = 0.05  # a head counts in the composition where its |A_h| is at least this share of Σ |A_h|


def key(name):
    """The cache entry (name, args) of a result named map_..., ablate_... or frames_...json."""
    m = re.match(r"map_(\w+?)_s(\d)_(final|init)\.json$", name)
    if m:
        return "exp4/map", (m[1], int(m[2]), m[3], MAP_N)
    m = re.match(r"ablate_(\w+?)_s(\d)\.json$", name)
    if m:
        return "exp4/ablate", (m[1], int(m[2]))
    m = re.match(r"frames_(\w+?)_s(\d)_(final|init)(_heads|_ablate)?\.json$", name)
    if m:
        v, s, w, ext = m[1], int(m[2]), m[3], m[4]
        if ext == "_ablate":
            return "exp7/frames", (v, s, w, N_FRAMES, "ablate")
        n, mode = FRAMES.get((v, s, w), (None, None))
        if (ext == "_heads") != (mode == "heads"):
            return None
        return "exp7/frames", (v, s, w, n, mode)
    return None


def exists(name):
    """True if the named result is cached."""
    entry = key(name)
    return entry is not None and settings.cached(entry[0], *entry[1])


def load(name):
    """The named cached result."""
    entry = key(name)
    return settings.load(entry[0], *entry[1])


def has_lev(head):
    """True where a head (a map row's entry) has leverage at its site: 1 − a_j at least LEV_MIN."""
    return 1 - head["aj"] >= LEV_MIN


def head_kappa(rows, source, kind="tok", lags=KNOW_LAGS):
    """Per head: kappa-bar pooled over the sites of source S (with leverage) and S's own causes at
    `lags`: x = the token-unit centre (input x_j in every path) against R_j; tok = along the token's
    direction in the head's own input; val = over all of E in the head's own input (Definition 3).
    Also the share of S's sites where the head has leverage."""
    n_heads = len(rows[0]["heads"])
    num = np.zeros(n_heads)
    den = np.zeros(n_heads)
    n_leverage = np.zeros(n_heads)
    n_sites = 0
    for r in rows:
        if r["S"] != source:
            continue
        n_sites += 1
        for hh, h in enumerate(r["heads"]):
            if not has_lev(h):
                continue
            n_leverage[hh] += 1
            for c, cause in enumerate(r["causes"]):
                if cause["src"] != source or cause["lag"] not in lags:
                    continue
                if kind == "x":
                    num[hh] += (cause["R_j"] - h["Ex"][c]) ** 2
                    den[hh] += cause["R_j"] ** 2
                elif kind == "tok":
                    num[hh] += (h["Rt"][c] - h["Et"][c]) ** 2
                    den[hh] += h["Rt"][c] ** 2
                else:
                    num[hh] += h["num_val"][c]
                    den[hh] += h["den_val"][c]
    kappa = np.where(den > 0, 1 - num / np.maximum(den, 1e-300), np.nan)  # nan: no site with leverage
    return kappa, n_leverage / max(n_sites, 1)


def lag0_check(rows):
    """The largest |E| along the token's direction for lag-0 causes (must be 0: knowledge is of the
    past)."""
    largest = 0.0
    for r in rows:
        for h in r["heads"]:
            for c, cause in enumerate(r["causes"]):
                if cause["src"] == r["S"] and cause["lag"] == 0:
                    largest = max(largest, abs(h["Et"][c]))
    return largest


def cross_talk(rows, source):
    """Per head: at the sites of S, the centre's response to the other sources' innovations (where
    the incoming token does not move) over the incoming token's response to S's own (lags 1-3):
    sum E^2 / sum R^2, along the token's direction."""
    n_heads = len(rows[0]["heads"])
    num = np.zeros(n_heads)
    den = np.zeros(n_heads)
    for r in rows:
        if r["S"] != source:
            continue
        for hh, h in enumerate(r["heads"]):
            if not has_lev(h):
                continue
            for c, cause in enumerate(r["causes"]):
                if cause["src"] != source:
                    num[hh] += h["Ex"][c] ** 2
                elif cause["lag"] in KNOW_LAGS:
                    den[hh] += cause["R_j"] ** 2
    return num / np.maximum(den, 1e-300)


def noise_response(rows):
    """Per head: at the noise source's sites, the RMS response of the centre (token units) to N's
    own earlier values (lags 1-2), where the incoming token does not move at all; and the same
    quantity for A's sites and A's causes, as a scale."""
    n_heads = len(rows[0]["heads"])
    out = {}
    for source in (2, 0):
        sum_sq = np.zeros(n_heads)
        count = np.zeros(n_heads)
        for r in rows:
            if r["S"] != source:
                continue
            for hh, h in enumerate(r["heads"]):
                if not has_lev(h):
                    continue
                for c, cause in enumerate(r["causes"]):
                    if cause["src"] == source and cause["lag"] in (1, 2):
                        sum_sq[hh] += h["Ex"][c] ** 2
                        count[hh] += 1
        out[NAMES[source]] = np.sqrt(sum_sq / np.maximum(count, 1))
    return out


def pooled(rows, source, R_key, E_key, lags, row_E=None):
    """kappa-bar of the responses r[E_key] (or row_E(r)) against cause[R_key], pooled over the sites of
    source S and its causes at `lags`; nan where R is zero."""
    num = den = 0.0
    for r in rows:
        if r["S"] != source:
            continue
        E = r[E_key] if row_E is None else row_E(r)
        for c, cause in enumerate(r["causes"]):
            if cause["src"] != source or cause["lag"] not in lags:
                continue
            num += (cause[R_key] - E[c]) ** 2
            den += cause[R_key] ** 2
    return 1 - num / den if den > 0 else float("nan")


def prediction_kappa(rows, source):
    """kappa-bar of the network's prediction of the next value (Definition 1), own lags 0-3 before
    j (1-4 before the next value), and of the Kalman prediction."""
    return dict(net=pooled(rows, source, "R_next", "E_next", (0, 1, 2, 3)),
                kalman=pooled(rows, source, "R_next", "E_opt_next", (0, 1, 2, 3)))


def kalman_kappa_j(rows, source):
    """kappa-bar of the optimal filter's prediction of x_j against R_j (the best a centre can do)."""
    return pooled(rows, source, "R_j", "E_opt_j", KNOW_LAGS)


def gain_median(rows, source):
    """Per head, the median of its gain a_j (attention on the newest reading) over the sites of S."""
    n_heads = len(rows[0]["heads"])
    return np.array([np.median([r["heads"][hh]["aj"] for r in rows if r["S"] == source])
                     for hh in range(n_heads)])


def map_table(name):
    """The map in full, per head: κ of the centre for A and B in token units and in the value space, the share
    of sites with leverage, the median gain at A's, B's and N's sites, the cross-talk and the responses to
    noise; and per source the prediction's κ against the filter's."""
    rows = load(name)["rows"]
    heads = [(h["l"], h["h"]) for h in rows[0]["heads"]]
    kappa_token = {source: head_kappa(rows, source, "x") for source in (0, 1)}
    kappa_value = {source: head_kappa(rows, source, "val") for source in (0, 1)}
    cross = {source: cross_talk(rows, source) for source in (0, 1)}
    noise = noise_response(rows)
    gains = {source: gain_median(rows, source) for source in (0, 1, 2)}
    lines = [f"== {name}: {len(rows)} sites; lag-0 check max|E| = {lag0_check(rows):.2e}",
             "head   kA_x    kB_x     kA_val  kB_val   levA levB   ajA    ajB    ajN    xtalkA "
             "xtalkB  Nresp  Aresp"]
    for hh, (l, h) in enumerate(heads):
        lines.append(f"{l}.{h}   {kappa_token[0][0][hh]:7.2f} {kappa_token[1][0][hh]:7.2f}  "
                     f"{kappa_value[0][0][hh]:7.2f} {kappa_value[1][0][hh]:7.2f}   "
                     f"{kappa_token[0][1][hh]:.2f} {kappa_token[1][1][hh]:.2f}  "
                     f"{gains[0][hh]:.3f}  {gains[1][hh]:.3f}  {gains[2][hh]:.3f}   "
                     f"{cross[0][hh]:6.3f} {cross[1][hh]:6.3f}  {noise['N'][hh]:.3f}  {noise['A'][hh]:.3f}")
    for source in (0, 1):
        prediction = prediction_kappa(rows, source)
        lines.append(f"source {NAMES[source]}: prediction kappa {prediction['net']:.3f} "
                     f"(Kalman {prediction['kalman']:.3f}); "
                     f"Kalman prediction of x_j: kappa {kalman_kappa_j(rows, source):.3f}")
    return "\n".join(lines)


def ablation_table(name, map_name=None):
    """Per ablated set (singles and the knowing pairs), the change in the prediction's kappa per
    source and in its error, against no ablation; with the heads' own map kappas (token units)."""
    rows = load(name)["rows"]
    base = rows[0]
    map_kappa = None
    if map_name is not None:
        map_rows = load(map_name)["rows"]
        map_kappa = {source: head_kappa(map_rows, source, "x")[0] for source in (0, 1)}
    lines = [f"== {name}: none: kappa A {base['kappa']['A']:.3f} B {base['kappa']['B']:.3f}; "
             f"mse A {base['mse']['A']:.3f} B {base['mse']['B']:.3f} N {base['mse']['N']:.3f}"]
    lines.append("heads        mode   dkA     dkB    dmseA   dmseB   dmseN"
                 + ("   map kA  map kB" if map_kappa else ""))
    for r in rows[1:]:
        removed = [tuple(h) for h in r["heads"]]
        label = "+".join(f"{l}.{h}" for l, h in removed)
        extra = ""
        if map_kappa is not None:
            indices = [l * NH + h for l, h in removed]
            extra = ("   " + " ".join(f"{map_kappa[0][i]:.2f}" for i in indices) + " | "
                     + " ".join(f"{map_kappa[1][i]:.2f}" for i in indices))
        lines.append(f"{label:12s} {r['mode']:5s} {r['kappa']['A'] - base['kappa']['A']:7.3f} "
                     f"{r['kappa']['B'] - base['kappa']['B']:7.3f} "
                     f"{r['mse']['A'] - base['mse']['A']:7.3f} {r['mse']['B'] - base['mse']['B']:7.3f} "
                     f"{r['mse']['N'] - base['mse']['N']:7.3f}" + extra)
    return "\n".join(lines)


# ------------------------------------------------------------------ Experiment 7: the network's frames
def median(values):
    """The median of the finite values (nan if none)."""
    values = np.array([a for a in values if a is not None and np.isfinite(a)], float)
    return float(np.median(values)) if len(values) else float("nan")


def q90(values):
    """The 90th percentile of the finite values (nan if none)."""
    values = np.array([a for a in values if a is not None and np.isfinite(a)], float)
    return float(np.quantile(values, 0.9)) if len(values) else float("nan")


def joined(frames_name, map_name):
    """Frames rows joined to the map rows of the same sites (by sequence and source): (frames row, map
    row)."""
    frame_rows = load(frames_name)["rows"]
    map_rows = {(r["b"], r["S"]): r for r in load(map_name)["rows"]}
    return [(frame_row, map_rows[(frame_row["b"], frame_row["S"])]) for frame_row in frame_rows
            if (frame_row["b"], frame_row["S"]) in map_rows]


def kappa_of(pairs, source, key, lags=KNOW_LAGS):
    """kappa-bar of a measured centre (frames row[key]['dx']) for source S, pooled over the sites
    with a frame; and the number of such sites."""
    num = den = 0.0
    n = 0
    for frame_row, m in pairs:
        if m["S"] != source or frame_row.get(key, {}).get("kind") != "frame" or "dx" not in frame_row[key]:
            continue
        n += 1
        for c, cause in enumerate(m["causes"]):
            if cause["src"] != source or cause["lag"] not in lags:
                continue
            num += (cause["R_j"] - frame_row[key]["dx"][c]) ** 2
            den += cause["R_j"] ** 2
    return (1 - num / den if den > 0 else float("nan")), n


def head_kappa_sites(pairs, source, need_frame_key=None):
    """kappa-bar of each head's token-unit centre over the same sites (optionally only those where
    the network has a frame through need_frame_key)."""
    rows = [m for frame_row, m in pairs
            if m["S"] == source
            and (need_frame_key is None or frame_row.get(need_frame_key, {}).get("kind") == "frame")]
    if not rows:
        return None
    return head_kappa(rows, source, "x")[0]


def composition(pairs, key="q", lev_share=LEVERAGE_SHARE):
    """Per site with a network frame through `key`: the network centre against
    - fo: the first-order network centre, x_j - g/A (exactly the A-weighted average of the heads'
      first-order output centres);
    - wavg: the A-weighted average of the heads' closed-form centres (linearised, token units);
    - each head's closed-form centre, for heads with leverage at the output (|A_h| at least
      lev_share of sum |A_h|): the nearest, the dominant (largest |A_h|), and their spread;
    - pred_j (the network's own earlier prediction of x_j), kal_j and x_j.
    Distances in units of the Kalman spread sd_j."""
    out = dict(n=0, d_fo=[], d_wavg=[], d_near=[], d_dom=[], spread=[], d_pred=[], d_kal=[], d_x=[],
               d_head_x=[], n_lev=[], neg_w=[], omega=[], reach=[])
    for frame_row, m in pairs:
        frame = frame_row.get(key, {})
        if frame.get("kind") != "frame" or "fo" not in m:
            continue
        sd = np.sqrt(m["kal_var_j"])
        x_hat = frame["x_hat"]
        first = m["fo"]
        A = np.array(first["A"])
        g = np.array(first["g"])
        head_centres = np.array([h["x_lin"] for h in m["heads"]], dtype=float)
        finite = np.isfinite(head_centres)
        A = np.where(finite, A, 0.0)
        head_centres = np.where(finite, head_centres, 0.0)
        A_network = first["Aq"] if key == "q" else first["Aa"]
        g_network = first["gq"] if key == "q" else first["ga"]
        out["n"] += 1
        out["omega"].append(frame["omega"])
        out["reach"].append(frame["reach"])
        out["d_fo"].append(abs(x_hat - (m["x_j"] - g_network / A_network)) / sd)
        out["d_wavg"].append(abs(x_hat - (A @ head_centres) / A.sum()) / sd)
        with_leverage = np.abs(A) >= lev_share * np.abs(A).sum()
        out["n_lev"].append(int(with_leverage.sum()))
        out["neg_w"].append(float(np.abs(A[A * A.sum() < 0]).sum() / np.abs(A).sum()))
        if with_leverage.any():
            distances = np.abs(head_centres[with_leverage] - x_hat) / sd
            out["d_near"].append(float(distances.min()))
            out["d_dom"].append(float(abs(head_centres[np.argmax(np.abs(A))] - x_hat) / sd))
            out["d_head_x"].append(float(np.median(np.abs(head_centres[with_leverage] - m["x_j"]) / sd)))
            if with_leverage.sum() >= 2:
                out["spread"].append(float(np.std(head_centres[with_leverage]) / sd))
        out["d_pred"].append(abs(x_hat - m["pred_j"]) / sd)
        out["d_kal"].append(abs(x_hat - m["kal_j"]) / sd)
        out["d_x"].append(abs(x_hat - m["x_j"]) / sd)
    return out


def kappa_composed(pairs, source, key="q", lags=KNOW_LAGS):
    """kappa-bar of the first-order composition of the heads' centres, sum_h A_h E_h / sum_h A_h,
    over the sites where the network has a frame through key: what the leverage-weighted average
    of the heads' knowing predicts for the network's."""
    num = den = 0.0
    for frame_row, m in pairs:
        if m["S"] != source or frame_row.get(key, {}).get("kind") != "frame" or "fo" not in m:
            continue
        A = np.array(m["fo"]["A"])
        Ex = np.array([h["Ex"] for h in m["heads"]], dtype=float)  # (nH, n_c)
        finite = np.isfinite(Ex).all(1)  # a head attending to the token at exactly 1 has no v_{-j}
        A = np.where(finite, A, 0.0)
        composed = (A @ np.where(finite[:, None], Ex, 0.0)) / A.sum()
        for c, cause in enumerate(m["causes"]):
            if cause["src"] != source or cause["lag"] not in lags:
                continue
            num += (cause["R_j"] - composed[c]) ** 2
            den += cause["R_j"] ** 2
    return 1 - num / den if den > 0 else float("nan")


def frames_table(frames_name, map_name):
    """Experiment 7's table of one network: per weight and source, the kinds of frame, the centre's distances
    and its κ against the composed heads' and the best head's; and the per-head frames at the output against
    the closed-form centres."""
    pairs = joined(frames_name, map_name)
    lines = [f"== {frames_name} ({len(pairs)} sites)"]
    for key in ("q", "all"):
        if not pairs or key not in pairs[0][0]:
            continue
        for source in (0, 1, 2):
            source_pairs = [(frame_row, m) for frame_row, m in pairs if m["S"] == source]
            if not source_pairs:
                continue
            lines.append(_frames_line(source_pairs, key, source))
    # per-head frames at the output (if measured)
    head_keys = [k for k in pairs[0][0] if k.startswith("h")] if pairs else []
    if head_keys:
        lines += _head_output_frames_lines(pairs, head_keys)
    return "\n".join(lines)


def _frames_line(source_pairs, key, source):
    """One line of frames_table: one weight at one source's sites."""
    kinds = [frame_row[key]["kind"] for frame_row, _ in source_pairs]
    share = np.mean([k == "frame" for k in kinds])
    comp = composition(source_pairs, key)
    line = (f"{key:3s} {NAMES[source]}: frame {share:.2f} (none {np.mean([k == 'none' for k in kinds]):.2f}, "
            f"wanders {np.mean([k == 'wanders' for k in kinds]):.2f}, "
            f"unsettled {np.mean([k == 'unsettled' for k in kinds]):.2f}); "
            f"omega {median(comp['omega']):.3f}; |x^-pred_j| {median(comp['d_pred']):.2f}, "
            f"|x^-kal| {median(comp['d_kal']):.2f}, "
            f"|x^-x_j| {median(comp['d_x']):.2f}; to first order {median(comp['d_fo']):.3f}, "
            f"to A-wavg of heads {median(comp['d_wavg']):.2f}, "
            f"nearest head {median(comp['d_near']):.2f}, dominant head {median(comp['d_dom']):.2f}, "
            f"head spread {median(comp['spread']):.2f}, "
            f"heads with leverage {median(comp['n_lev']):.0f}, neg weight share {median(comp['neg_w']):.2f}")
    if source < 2:
        kappa, n = kappa_of(source_pairs, source, key)
        head_kappas = head_kappa_sites(source_pairs, source, key)
        line += (f"; network centre kappa {kappa:.3f} (n={n}); "
                 f"composed heads' kappa {kappa_composed(source_pairs, source, key):.3f}; "
                 f"best head kappa {np.nanmax(head_kappas) if head_kappas is not None else float('nan'):.3f}")
    return line


def _head_output_frames_lines(pairs, head_keys):
    """Per-head frames at the output, binned by how far the head's own centre is off its curve: the share
    with a frame and the output centre's distance from the closed-form centre."""
    sites = []
    for frame_row, m in pairs:
        if m["S"] == 2:
            continue
        sd = np.sqrt(m["kal_var_j"])
        for key in head_keys:
            if key not in frame_row:
                continue
            l, h = int(key[1]), int(key[2])
            head = m["heads"][l * NH + h]
            frame = frame_row[key]
            sites.append(dict(kind=frame["kind"], off=head["off"], aj=head["aj"],
                              d=(abs(frame["x_hat"] - head["x_lin"]) / sd) if frame.get("kind") == "frame"
                              else float("nan")))
    lines = []
    for lo, hi in ((0, 0.25), (0.25, 1), (1, 1e9)):
        selected = [s for s in sites if lo <= s["off"] / 1.0 < hi]
        if selected:
            lines.append(f"per-head output frames, head off-curve in [{lo},{hi}) token units: "
                         f"n={len(selected)}, "
                         f"frame {np.mean([s['kind'] == 'frame' for s in selected]):.2f}, "
                         f"|output centre - closed form| median {median([s['d'] for s in selected]):.2f} sd "
                         f"(q90 {q90([s['d'] for s in selected]):.2f})")
    return lines


def spec_summary(name, thr=TRACKS, low=TRACKS_NOTHING):
    """One network's map in brief: the heads whose centre tracks each source (kappa_x >= thr), the best kappa
    per source and its head, the best head's kappa per lag, the tracking heads' median gain, the heads that
    have a frame almost everywhere but track nothing ('expect_only': leverage at >= 95% of sites, kappa < low
    for both sources), and the prediction's and the filter's kappa."""
    rows = load(name)["rows"]
    heads = [(h["l"], h["h"]) for h in rows[0]["heads"]]
    kappa = {source: head_kappa(rows, source, "x") for source in (0, 1)}
    gains = {source: gain_median(rows, source) for source in (0, 1)}
    out = dict(name=name)
    for source in (0, 1):
        tracking = [hh for hh in range(len(heads)) if kappa[source][0][hh] >= thr]
        out[f"know_{NAMES[source]}"] = [f"{heads[hh][0]}.{heads[hh][1]}" for hh in tracking]
        out[f"best_{NAMES[source]}"] = float(np.nanmax(kappa[source][0]))
        best = int(np.nanargmax(kappa[source][0]))
        out[f"best_head_{NAMES[source]}"] = f"{heads[best][0]}.{heads[best][1]}"
        out[f"best_lags_{NAMES[source]}"] = [float(head_kappa(rows, source, "x", lags=(lag,))[0][best])
                                        for lag in (1, 2, 3)]
        out[f"aj_knowing_{NAMES[source]}"] = [float(gains[source][hh]) for hh in tracking]
    expect_only = [hh for hh in range(len(heads))
                   if min(kappa[0][1][hh], kappa[1][1][hh]) >= FRAME_ALMOST_EVERYWHERE
                   and np.nanmax([kappa[0][0][hh], kappa[1][0][hh]]) < low]
    out["expect_only"] = len(expect_only)
    out["n_heads"] = len(heads)
    out["pred_kappa"] = {NAMES[source]: prediction_kappa(rows, source) for source in (0, 1)}
    out["kalman_j"] = {NAMES[source]: kalman_kappa_j(rows, source) for source in (0, 1)}
    return out


def site_features(frame_row, m, key="q"):
    """Per site: whether the network has a frame through `key`, and what the heads look like at the
    output: the dominant head (largest |A_h|) and whether its own centre is reachable (off < 1 token
    unit), the share of |A| with the sign opposite to the sum (cancellation), the saturation of the
    dominant head, and the distance of the network centre from the first-order composition."""
    first = m["fo"]
    A = np.array(first["A"])
    total = np.abs(A).sum()
    dominant = int(np.argmax(np.abs(A)))
    head = m["heads"][dominant]
    frame = frame_row[key]
    sd = np.sqrt(m["kal_var_j"])
    A_network = first["Aq"] if key == "q" else first["Aa"]
    g_network = first["gq"] if key == "q" else first["ga"]
    return dict(frame=frame["kind"] == "frame", kind=frame["kind"], omega=frame["omega"],
                dom_share=float(np.abs(A[dominant]) / max(total, 1e-300)), dom_off=head["off"],
                dom_aj=head["aj"],
                neg=float(np.abs(A[A * A.sum() < 0]).sum() / max(total, 1e-300)),
                lev_out=float(abs(A_network) / max(abs(first["J"]), 1e-300)),
                d_fo=((abs(frame["x_hat"] - (m["x_j"] - g_network / A_network)) / sd)
                      if frame["kind"] == "frame" else float("nan")),
                S=m["S"])


def _reachable(d):
    """The dominant head's own centre is reachable."""
    return d["dom_off"] < REACHABLE_OFF


def _unreachable(d):
    """The dominant head's own centre is not reachable."""
    return d["dom_off"] >= REACHABLE_OFF


def _cancelling(d):
    """The heads' leverages cancel."""
    return d["neg"] >= CANCELLATION


def _little_cancellation(d):
    """The heads' leverages hardly cancel."""
    return d["neg"] < CANCELLATION


def conditions_table(names, key="q", label=""):
    """Pooled over the given (frames, map) pairs: the network's frame share by the heads' condition."""
    features = []
    for frames_name, map_name in names:
        if exists(frames_name) and exists(map_name):
            features += [site_features(frame_row, m, key) for frame_row, m in joined(frames_name, map_name)
                         if "fo" in m]
    if not features:
        return f"{label}: no data"
    lines = [f"{label} ({len(features)} sites, weight {key}): network frame share by the "
             "heads' condition at the "
             f"output"]
    groups = [
        ("dominant head reachable (off<1), little cancellation (neg<0.1)",
         lambda d: _reachable(d) and _little_cancellation(d)),
        ("dominant head reachable, cancellation (neg>=0.1)", lambda d: _reachable(d) and _cancelling(d)),
        ("dominant head unreachable (off>=1), little cancellation",
         lambda d: _unreachable(d) and _little_cancellation(d)),
        ("dominant head unreachable, cancellation", lambda d: _unreachable(d) and _cancelling(d)),
        ("dominant head saturated (a_j>0.95)", lambda d: d["dom_aj"] > SATURATED_GAIN),
        ("weight closed at the output (|A|/|J| < 0.05 at the arriving value)",
         lambda d: d["lev_out"] < CLOSED_AT_OUTPUT),
        ("weight open at the output (|A|/|J| >= 0.05)", lambda d: d["lev_out"] >= CLOSED_AT_OUTPUT),
    ]
    for group_label, selected in groups:
        group = [d for d in features if selected(d)]
        if group:
            lines.append(f"   {group_label}: n={len(group)}, frame "
                         f"{np.mean([d['frame'] for d in group]):.2f}, "
                         f"wanders {np.mean([d['kind'] == 'wanders' for d in group]):.2f}, "
                         f"none {np.mean([d['kind'] == 'none' for d in group]):.2f}, "
                         f"median omega {median([d['omega'] for d in group]):.2f}, "
                         f"|centre - first order| {median([d['d_fo'] for d in group]):.3f} sd")
    return "\n".join(lines)


def condition_row(variant, seeds, key="q"):
    """Pooled over seeds, per tracked source: network frame share; median omega; |centre - first
    order|; network centre kappa (pooled) against the mean over seeds of the best head's kappa on
    the same sites; and the share of sites whose dominant head is reachable without cancellation."""
    out = {}
    for source in (0, 1, 2):
        pairs = []
        for seed in seeds:
            for ext in ("_heads", ""):
                frames_name = f"frames_{variant}_s{seed}_final{ext}.json"
                map_name = f"map_{variant}_s{seed}_final.json"
                if exists(frames_name) and exists(map_name):
                    pairs += [(frame_row, m, seed) for frame_row, m in joined(frames_name, map_name)
                              if m["S"] == source]
                    break
        if not pairs:
            continue
        features = [site_features(frame_row, m, key) for frame_row, m, _ in pairs if "fo" in m]
        with_frame = [(frame_row, m) for frame_row, m, _ in pairs if frame_row[key]["kind"] == "frame"]
        row = dict(n=len(pairs),
                   frame=float(np.mean([frame_row[key]["kind"] == "frame" for frame_row, _, _ in pairs])),
                   none=float(np.mean([frame_row[key]["kind"] == "none" for frame_row, _, _ in pairs])),
                   omega=median([frame_row[key]["omega"] for frame_row, m in with_frame]),
                   d_fo=median([d["d_fo"] for d in features]),
                   clean=(float(np.mean([_reachable(d) and _little_cancellation(d) for d in features]))
                          if features else float("nan")),
                   dom_sat=(float(np.mean([d["dom_aj"] > SATURATED_GAIN for d in features])) if features
                            else float("nan")),
                   closed=(float(np.mean([d["lev_out"] < CLOSED_AT_OUTPUT for d in features])) if features
                           else float("nan")),
                   max_aj=median([max(h["aj"] for h in m["heads"]) for frame_row, m, _ in pairs]),
                   d_pred=median([abs(frame_row[key]["x_hat"] - m["pred_j"]) / np.sqrt(m["kal_var_j"])
                                  for frame_row, m in with_frame]))
        if source < 2:
            kappa, n = kappa_of([(frame_row, m) for frame_row, m, _ in pairs], source, key)
            row["kappa_net"], row["n_kappa"] = kappa, n
            row["kappa_composed"] = kappa_composed([(frame_row, m) for frame_row, m, _ in pairs], source, key)
            bests = []
            for seed in seeds:
                seed_pairs = [(frame_row, m) for frame_row, m, s in pairs if s == seed]
                head_kappas = head_kappa_sites(seed_pairs, source, None) if seed_pairs else None
                if head_kappas is not None:
                    bests.append(float(np.nanmax(head_kappas)))
            row["kappa_best_head"] = float(np.mean(bests)) if bests else float("nan")
        out[NAMES[source]] = row
    return out

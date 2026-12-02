"""Experiment 4 with a gated recurrent network: every unit's frame, its centre's tracking, the prediction's, the
ablations, and two checks of the centres' responses.

At a site of Experiment 4 (streams/sites.py: per sequence and stream S, a query 2 o_q and the token j = 2 o_j +
1 of S's latest reading before it, with S's causes), unit i's weight at the reading token j is its update gate's
pre-activation. By the mixing lemma its frame is exact: the unit's new state is h_i + (1 − z_i)(n_i(x) − h_i),
and a bias on the gate reaches z_i but neither n_i nor h_i. Its centre, in the reading's units, is the reading
x̂_i at which the candidate equals the state held after the announcement, n_i(x̂_i) = h_{i,j−1}: found on a grid
over [−8, 8] (step 0.05) and refined by bisection, the root nearest the arriving reading x_j where there are
several. The unit has a frame at a site where such a root exists and its gain at the arriving reading is
unsaturated, 0.05 ≤ 1 − z_i ≤ 0.95.

  measure_map    per site of the first n_seq evaluation sequences: each unit's centre, its gains at the arriving
                 reading and at the centre, its held state, the centre's response to every cause (by the
                 implicit function theorem, every earlier reading moved by the cause), the mixing lemma's check
                 (c0: the largest move of the unit's state under a gate bias in [−3, 3] at its centre, relative
                 to its move at the arriving reading), and the prediction's response at the query (Definition 1)
  measure_ablate the units whose centre tracks a stream, clamped at every step to their mean state (over 512
                 reference sequences) or to zero, and five random sets of the same size: the prediction's κ per
                 stream on the sites of the next n_seq evaluation sequences (make_sites seed 8), and the squared
                 error per stream on 512 validation sequences
  measure_check  the tracking units' centre responses recomputed by central differences of the root itself, at
                 the first 15 sites of each stream, and their κ from those differences
  measure_paths  each tracking unit's centre response split into the path through its own held state and the
                 path through the other units' states (the candidate's recurrent input r_i (W_hn h + b_hn)_i),
                 and κ of each path alone

A unit's centre tracks a stream S (unit_kappa) where κ ≥ 0.5, pooled over S's sites where the unit has a frame
and S's innovations one to three of its own steps before j, and the unit has a frame at at least a quarter of
S's sites. Everything here runs in float64.
"""

import numpy as np
import torch
from torch.func import jacfwd

from .. import settings
from . import gru as G
from . import sites as SI
from . import task as tk

F64 = torch.float64
GRID = torch.arange(-8.0, 8.0 + 1e-9, 0.05, dtype=F64)  # where a centre is looked for
BISECT = 60  # bisection steps refining each root
GAIN_MIN, GAIN_MAX = 0.05, 0.95  # an unsaturated gain 1 − z_i
BIASES = torch.linspace(-3, 3, 7, dtype=F64)  # the gate biases of the mixing lemma's check
KNOW_LAGS = (1, 2, 3)  # the causes: the stream's innovations 1-3 of its own steps before the token
TRACKS, COVERAGE = 0.5, 0.25  # a unit's centre tracks: κ at least TRACKS, a frame at COVERAGE of the sites
FD_STEP, FD_SITES = 1e-4, 15  # the finite-difference check: the step, and the sites per stream
E6 = torch.eye(G.DIN, dtype=F64)[6]


class Site:
    """The network on one sequence, as a function of the causes eps (every reading moved by eps @ deltas)."""

    def __init__(self, p, data, site):
        self.p, self.site = p, site
        b = site["b"]
        self.src = data["src"][b : b + 1]
        self.x = torch.as_tensor(data["x"][b], dtype=F64)
        self.deltas = torch.as_tensor(np.stack([c["delta"] for c in site["causes"]]), dtype=F64)
        self.n_c = self.deltas.shape[0]
        self.S, self.i, self.j = site["S"], site["i"], site["j"]

    def u(self, eps):
        """The tokens with the causes moved by eps."""
        return G.tokens(self.src, (self.x + eps @ self.deltas)[None], F64)

    def held(self, eps):
        """The state after the announcement before reading j, h_{j−1} (H,)."""
        return G.run(self.p, self.u(eps), upto=self.j)[0, self.j - 1]

    def prediction(self, eps, clamp=None):
        """The readout at the query i (the state after the announcement i)."""
        states = G.run(self.p, self.u(eps), upto=self.i + 1, clamp=clamp)
        return states[0, self.i] @ self.p["w"] + self.p["b"]

    def reading_token(self, xs):
        """The reading tokens V(S, x) for readings xs (n,) -> (n, 7)."""
        base = torch.zeros(G.DIN, dtype=F64)
        base[3 + self.S] = 1.0
        return base[None] + xs[:, None] * E6[None]


def unit_gaps(p, site, h, xs):
    """g_i(x_i) = n_i(x_i; h) − h_i for each unit i at its own reading xs[i] (H,)."""
    _, _, n, _ = G.gates(p, site.reading_token(xs), h.expand(G.H, G.H))
    return torch.diagonal(n) - h


def centres(p, site, h, x_j):
    """Each unit's centre, the root of n_i(x) − h_i nearest x_j (nan where there is none on the grid), and
    whether it has one."""
    _, _, n_grid, _ = G.gates(p, site.reading_token(GRID), h.expand(len(GRID), G.H))
    g = (n_grid - h).numpy()  # (grid, H)
    xs = GRID.numpy()
    lo = np.full(G.H, np.nan)
    hi = np.full(G.H, np.nan)
    for k in range(G.H):
        change = np.nonzero(g[:-1, k] * g[1:, k] <= 0)[0]
        if len(change) == 0:
            continue
        mids = 0.5 * (xs[change] + xs[change + 1])
        c = change[np.argmin(np.abs(mids - x_j))]
        lo[k], hi[k] = xs[c], xs[c + 1]
    ok = ~np.isnan(lo)
    a = torch.as_tensor(np.where(ok, lo, 0.0), dtype=F64)
    b = torch.as_tensor(np.where(ok, hi, 0.0), dtype=F64)
    ga = unit_gaps(p, site, h, a)
    for _ in range(BISECT):
        m = 0.5 * (a + b)
        gm = unit_gaps(p, site, h, m)
        left = (ga * gm) <= 0
        b = torch.where(left, m, b)
        a = torch.where(left, a, m)
        ga = torch.where(left, ga, gm)
    root = 0.5 * (a + b)
    root = torch.where(torch.as_tensor(ok), root, torch.full_like(root, float("nan")))
    return root, ok


def map_site(p, data, site):
    """Every unit's frame at one site (module docstring), and the prediction's response to the causes."""
    st = Site(p, data, site)
    eps0 = torch.zeros(st.n_c, dtype=F64)
    with torch.no_grad():
        h = st.held(eps0)
    x_j = site["x_j"]
    xhat, ok = centres(p, st, h, x_j)
    xh = torch.where(torch.as_tensor(ok), xhat, torch.zeros_like(xhat))
    with torch.no_grad():  # the gains at the arriving reading and at each unit's centre
        _, z_arr, n_arr, zpre_arr = G.gates(p, st.reading_token(torch.tensor([x_j], dtype=F64))[0], h)
        _, z_c, n_c, zpre_c = G.gates(p, st.reading_token(xh), h.expand(G.H, G.H))
        z_c, n_c, zpre_c = torch.diagonal(z_c), torch.diagonal(n_c), torch.diagonal(zpre_c)
    # the mixing lemma: unit i's new state under a bias on its gate, at its centre and at the arriving reading
    sb = torch.sigmoid(zpre_c[None] + BIASES[:, None])
    move_c = (sb * h + (1 - sb) * n_c - (z_c * h + (1 - z_c) * n_c)).abs().max(0).values
    sa = torch.sigmoid(zpre_arr[None] + BIASES[:, None])
    move_a = (sa * h + (1 - sa) * n_arr - (z_arr * h + (1 - z_arr) * n_arr)).abs().max(0).values
    # the centre's response to each cause: −(∂g/∂h · ∂h/∂ε) / (∂g/∂x)
    dH = jacfwd(st.held)(eps0)  # (H, causes)
    gx = torch.diagonal(jacfwd(lambda xs: unit_gaps(p, st, h, xs))(xh))
    Gh = jacfwd(lambda hh: unit_gaps(p, st, hh, xh))(h)  # (H, H)
    Ex = -(Gh @ dH) / gx[:, None]
    E_next = jacfwd(st.prediction)(eps0)
    with torch.no_grad():
        pred_i = float(st.prediction(eps0))
    row = {k: v for k, v in site.items() if k != "causes"}
    row["causes"] = [{k: v for k, v in c.items() if k != "delta"} for c in site["causes"]]
    row.update(
        xhat=xhat.numpy(), has_root=ok, gain_arr=(1 - z_arr).numpy(), gain_c=(1 - z_c).numpy(),
        held=h.numpy(), n_arr=n_arr.numpy(), gx=gx.detach().numpy(), Ex=Ex.detach().numpy(),
        c0=(move_c / move_a.clamp_min(1e-300)).numpy(), E_next=E_next.detach().numpy(), pred_i=pred_i)
    return row


def measure_map(seed, which, n_seq):
    """The map of one network, trained ('final') or untrained ('init'), on the first n_seq evaluation
    sequences (cached as exp4/gru/map)."""
    with settings.default_dtype(F64):
        p = G.load(seed, which)
        data = SI.eval_set("base", n_seq)
        sites = SI.make_sites(data, "base")
        rows = [map_site(p, data, s) for s in sites]
    return dict(seed=seed, which=which, rows=rows)


def frame_mask(row):
    """The units with a frame at a map row: a centre, and an unsaturated gain at the arriving reading."""
    gain = np.asarray(row["gain_arr"])
    return np.asarray(row["has_root"], bool) & (gain >= GAIN_MIN) & (gain <= GAIN_MAX)


def unit_kappa(rows, source, lags=KNOW_LAGS):
    """Per unit: κ of its centre for stream S, pooled over S's sites where it has a frame and S's causes at
    `lags`, and its coverage (the share of S's sites where it has a frame)."""
    num = np.zeros(G.H)
    den = np.zeros(G.H)
    cov = np.zeros(G.H)
    n_sites = 0
    for r in rows:
        if r["S"] != source:
            continue
        n_sites += 1
        frame = frame_mask(r)
        cov += frame
        Ex = np.asarray(r["Ex"])
        for c, cause in enumerate(r["causes"]):
            if cause["src"] != source or cause["lag"] not in lags:
                continue
            num += frame * (cause["R_j"] - Ex[:, c]) ** 2
            den += frame * cause["R_j"] ** 2
    kappa = np.where(den > 0, 1 - num / np.maximum(den, 1e-300), np.nan)
    return kappa, cov / max(n_sites, 1)


def tracking_units(rows, source):
    """The units whose centre tracks stream S."""
    kappa, cov = unit_kappa(rows, source)
    return [int(i) for i in np.nonzero((kappa >= TRACKS) & (cov >= COVERAGE))[0]]


def _map_rows(seed, n_seq):
    """The trained network's cached map."""
    return settings.load("exp4/gru/map", seed, "final", n_seq)["rows"]


def kappa_prediction(p, data, sites, clamp):
    """The prediction's κ per stream (its own innovations 0-3 before j, against the move of the predicted
    reading), pooled over the sites."""
    num, den = {0: 0.0, 1: 0.0}, {0: 0.0, 1: 0.0}
    for site in sites:
        if site["S"] == 2:
            continue
        st = Site(p, data, site)
        E = jacfwd(lambda e: st.prediction(e, clamp))(torch.zeros(st.n_c, dtype=F64)).numpy()
        for c, cause in enumerate(site["causes"]):
            if cause["src"] != site["S"]:
                continue
            num[site["S"]] += (cause["R_next"] - E[c]) ** 2
            den[site["S"]] += cause["R_next"] ** 2
    return {tk.NAMES[s]: 1 - num[s] / den[s] for s in (0, 1)}


def squared_error(p, data_val, clamp):
    """The squared error per stream over the second half of each validation sequence."""
    with torch.no_grad():
        y = G.predict(p, data_val["src"], data_val["x"], clamp=clamp).numpy()
    half = slice(tk.NOBS // 2, tk.NOBS)
    error = (y[:, half] - data_val["x"][:, half]) ** 2
    return {tk.NAMES[s]: float(error[data_val["src"][:, half] == s].mean()) for s in range(tk.NSRC)}


def measure_ablate(seed, n_seq):
    """The ablations of one trained network (cached as exp4/gru/ablate): intact; the units whose centre tracks
    each stream (on the map's n_seq sequences) clamped to their mean or to zero; five random sets of the same
    size clamped to their mean. Measured on the next n_seq evaluation sequences."""
    with settings.default_dtype(F64):
        p = G.load(seed, "final")
        rows = _map_rows(seed, n_seq)
        data_all = SI.eval_set("base", 2 * n_seq)
        data = {k: v[n_seq : 2 * n_seq] for k, v in data_all.items()}
        sites = SI.make_sites(data, "base", seed=8)
        data_val = tk.sample(np.random.default_rng(99), 512, "base")
        reference = tk.sample(np.random.default_rng(31337), 512, "base")
        with torch.no_grad():
            means = G.run(p, G.tokens(reference["src"], reference["x"], F64)).mean((0, 1)).numpy()
        out = dict(seed=seed, means=means, rows=[])

        def one(kind, units, mode, source):
            clamp = None
            if units:
                values = means[units] if mode == "mean" else np.zeros(len(units))
                clamp = (list(units), torch.as_tensor(values, dtype=F64))
            out["rows"].append(dict(kind=kind, source=source, units=list(units), mode=mode,
                                    kappa=kappa_prediction(p, data, sites, clamp),
                                    mse=squared_error(p, data_val, clamp)))

        one("intact", [], "none", None)
        for source in (0, 1):
            units = tracking_units(rows, source)
            if not units:
                continue
            for mode in ("mean", "zero"):
                one("tracking", units, mode, source)
            rng = np.random.default_rng(500 + source)
            drawn = 0
            while drawn < 5:
                pick = sorted(int(v) for v in rng.choice(G.H, size=len(units), replace=False))
                if pick != sorted(units):
                    one("random", pick, "mean", source)
                    drawn += 1
    return out


def measure_check(seed, n_seq):
    """The tracking units' centre responses against central differences of the root, at the first FD_SITES
    sites of each stream (cached as exp4/gru/check): the largest relative difference, and κ from each."""
    with settings.default_dtype(F64):
        p = G.load(seed, "final")
        rows = _map_rows(seed, n_seq)
        data = SI.eval_set("base", n_seq)
        sites = SI.make_sites(data, "base")
        out = {}
        for source in (0, 1):
            units = tracking_units(rows, source)
            if not units:
                continue
            worst = 0.0
            num_fd, num_ift, den = np.zeros(len(units)), np.zeros(len(units)), np.zeros(len(units))
            done = 0
            for site, row in zip(sites, rows):
                if site["S"] != source or done >= FD_SITES:
                    continue
                done += 1
                st = Site(p, data, site)
                has_root = np.asarray(row["has_root"], bool)
                for c, cause in enumerate(site["causes"]):
                    if cause["src"] != source or cause["lag"] not in KNOW_LAGS:
                        continue
                    roots = []
                    for sign in (1, -1):
                        eps = torch.zeros(st.n_c)
                        eps[c] = sign * FD_STEP
                        with torch.no_grad():
                            h = st.held(eps)
                        roots.append(centres(p, st, h, site["x_j"])[0].numpy())
                    fd = (roots[0] - roots[1]) / (2 * FD_STEP)
                    ift = np.asarray(row["Ex"])[:, c]
                    for k, u in enumerate(units):
                        if not has_root[u] or not np.isfinite(fd[u]):
                            continue
                        worst = max(worst, abs(fd[u] - ift[u]) / max(abs(ift[u]), 1e-3))
                        num_fd[k] += (cause["R_j"] - fd[u]) ** 2
                        num_ift[k] += (cause["R_j"] - ift[u]) ** 2
                        den[k] += cause["R_j"] ** 2
            out[str(source)] = dict(units=units, sites=done, worst_rel=worst,
                                    kappa_fd=(1 - num_fd / den).tolist(),
                                    kappa_ift=(1 - num_ift / den).tolist())
    return out


def measure_paths(seed, n_seq):
    """Each tracking unit's centre response through its own held state and through the other units' states
    (cached as exp4/gru/paths): κ of each path alone and of both, and the share of the response's square through
    the other units."""
    with settings.default_dtype(F64):
        p = G.load(seed, "final")
        rows = _map_rows(seed, n_seq)
        data = SI.eval_set("base", n_seq)
        sites = SI.make_sites(data, "base")
        out = {}
        for source in (0, 1):
            units = tracking_units(rows, source)
            if not units:
                continue
            acc = {k: np.zeros(len(units)) for k in ("own", "other", "full", "den", "own_sq", "other_sq")}
            for site, row in zip(sites, rows):
                if site["S"] != source:
                    continue
                frame = frame_mask(row)
                st = Site(p, data, site)
                eps0 = torch.zeros(st.n_c)
                with torch.no_grad():
                    h = st.held(eps0)
                xh = torch.as_tensor(np.nan_to_num(np.asarray(row["xhat"], float)))
                dH = jacfwd(st.held)(eps0)
                gx = torch.diagonal(jacfwd(lambda xs: unit_gaps(p, st, h, xs))(xh))
                Gh = jacfwd(lambda hh: unit_gaps(p, st, hh, xh))(h)
                eye = torch.eye(G.H)
                own = -((Gh * eye) @ dH) / gx[:, None]
                other = -((Gh * (1 - eye)) @ dH) / gx[:, None]
                for c, cause in enumerate(site["causes"]):
                    if cause["src"] != source or cause["lag"] not in KNOW_LAGS:
                        continue
                    R = cause["R_j"]
                    for k, u in enumerate(units):
                        if not frame[u]:
                            continue
                        o, t = float(own[u, c]), float(other[u, c])
                        acc["own"][k] += (R - o) ** 2
                        acc["other"][k] += (R - t) ** 2
                        acc["full"][k] += (R - o - t) ** 2
                        acc["den"][k] += R**2
                        acc["own_sq"][k] += o**2
                        acc["other_sq"][k] += t**2
            d = acc["den"]
            out[str(source)] = dict(
                units=units, kappa_own=(1 - acc["own"] / d).tolist(),
                kappa_other=(1 - acc["other"] / d).tolist(),
                kappa_full=(1 - acc["full"] / d).tolist(),
                share_other=(acc["other_sq"] / (acc["own_sq"] + acc["other_sq"])).tolist())
    return out

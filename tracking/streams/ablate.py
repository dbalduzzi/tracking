"""Experiment 4 (not every centre tracks), the ablation: what the network's knowledge of each source loses
when heads are removed. `measure` returns one network's rows (cached as exp4/ablate).

Every single head and every pair of heads is ablated (and, where more than two heads' centres track a
source by the map, all of them together and five random sets of the same size), zeroed (its output set to
zero at every position) or mean-ablated (set to its mean output per position over 512 reference sequences).
Measured on sites from sequences 100-199 of the evaluation draw (the map's sites use 0-99, so the
heads are chosen on other sequences than they are tested on):
  * the prediction's knowledge of each source (Definition 1): kappa-bar of the prediction at i
    against the next value's response, over the source's innovations at lags 1-4 before it
    (own lags 0-3 before token j), pooled over sites;
  * the mean squared error per source, over the second half of 512 validation sequences.
"""

import itertools

import numpy as np
import torch
from torch.func import jacfwd

from .. import settings
from . import model as M
from . import sites as SI
from . import task as tk
from .summ import MAP_N, head_kappa

F64 = torch.float64
N_SEQ = settings.by_mode(100, 4)  # the sites' sequences
TRACKS = 0.5  # a head's centre tracks a source where its κ in the map is at least this
N_RANDOM_SETS = 5  # random sets of heads of the same size as the tracking heads


def head_means(params, cfg, task, n=512):
    """Each head's mean output per position over n reference sequences (for mean-ablation)."""
    rng = np.random.default_rng(31337)
    data = tk.sample(rng, n, task)
    cap = []
    with torch.no_grad():
        tokens = M.embed(params, torch.as_tensor(data["src"]), torch.as_tensor(data["x"], dtype=F64))
        M.blocks(params, cfg, tokens, capture=cap)
    return {(l, h): cap[l]["o"][:, h].mean(0) for l in range(cfg["L"]) for h in range(M.NH)}


def mse_per_source(params, cfg, data_val, ablate):
    """The prediction's mean squared error per source over the second half of the validation sequences."""
    with torch.no_grad():
        y = M.predict(params, cfg, torch.as_tensor(data_val["src"]),
                      torch.as_tensor(data_val["x"], dtype=F64),
                      ablate=ablate).numpy()
    half = slice(tk.NOBS // 2, tk.NOBS)
    out = {}
    for s in range(tk.NSRC):
        select = data_val["src"][:, half] == s
        out[tk.NAMES[s]] = float(((y[:, half] - data_val["x"][:, half]) ** 2)[select].mean())
    return out


def kappa_pred(params, cfg, data, sites, ablate):
    """kappa-bar of the prediction per source (own lags 0-3 before j, i.e. 1-4 before the next
    value), pooled over sites; and per lag."""
    num = {}
    den = {}
    for site in sites:
        if site["S"] == 2:
            continue
        net = SI.Net(params, cfg, data, site)
        dj = net.deltas[:, net.oj]
        eps0 = net.zero_eps()

        def prediction(eps):
            """The prediction at i with the causes at eps (token j moving with them)."""
            return net.pred((site["x_j"] + eps @ dj).reshape(1), eps, ablate=ablate)[0]

        E = jacfwd(prediction)(eps0).numpy()
        for c, cause in enumerate(site["causes"]):
            if cause["src"] != site["S"]:
                continue
            key = (tk.NAMES[site["S"]], cause["lag"])
            num[key] = num.get(key, 0.0) + (cause["R_next"] - E[c]) ** 2
            den[key] = den.get(key, 0.0) + cause["R_next"] ** 2
    out = {}
    for source in ("A", "B"):
        pooled_num = sum(v for k, v in num.items() if k[0] == source)
        pooled_den = sum(v for k, v in den.items() if k[0] == source)
        out[source] = 1 - pooled_num / pooled_den
        for lag in SI.OWN_LAGS:
            if (source, lag) in num:
                out[f"{source}_lag{lag}"] = 1 - num[(source, lag)] / den[(source, lag)]
    return out


def measure(variant, seed):
    """Every single head and every pair ablated (zeroed or mean-ablated), and the heads whose centre tracks
    a source together with five random sets of the same size, on the sites of evaluation sequences
    100-199 (the map uses 0-99)."""
    with settings.default_dtype(F64):
        params, cfg = SI.load(variant, seed, "final")
        data_all = SI.eval_set(cfg["task"], 200)
        data = {k: v[100:100 + N_SEQ] for k, v in data_all.items()}
        sites = SI.make_sites(data, cfg["task"], seed=8)
        data_val = tk.sample(np.random.default_rng(99), settings.by_mode(512, 64), cfg["task"])
        means = head_means(params, cfg, cfg["task"])
        heads = [(l, h) for l in range(cfg["L"]) for h in range(M.NH)]
        sets = [()] + [(head,) for head in heads] + list(itertools.combinations(heads, 2))
        map_rows = settings.load("exp4/map", variant, seed, "final", MAP_N)["rows"]
        for source in (0, 1):
            kappas = head_kappa(map_rows, source, "x")[0]
            tracking = tuple(heads[i] for i in range(len(heads)) if kappas[i] >= TRACKS)
            if len(tracking) > 2:
                sets.append(tracking)
                rng = np.random.default_rng(500 + source)
                n_drawn = 0
                while n_drawn < N_RANDOM_SETS:
                    drawn = rng.choice(len(heads), size=len(tracking), replace=False)
                    pick = tuple(sorted(heads[i] for i in drawn))
                    if pick != tuple(sorted(tracking)):
                        sets.append(pick)
                        n_drawn += 1
        rows = []
        for removed in sets:
            for mode in ("zero", "mean"):
                if not removed and mode == "mean":
                    continue
                ablate = ({head: (None if mode == "zero" else means[head]) for head in removed} if removed
                          else None)
                rows.append(dict(heads=[list(head) for head in removed], mode=mode,
                                 kappa=kappa_pred(params, cfg, data, sites, ablate),
                                 mse=mse_per_source(params, cfg, data_val, ablate)))
    return dict(variant=variant, seed=seed, rows=rows)

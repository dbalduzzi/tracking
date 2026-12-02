"""AUROC (mid-rank) and a cluster bootstrap over groups, as the run computed them."""

import numpy as np


def auroc(score, y):
    """AUROC (mid-rank) of score for the positives y; nan without both classes."""
    score, y = np.asarray(score, float), np.asarray(y, bool)
    ok = np.isfinite(score)
    score, y = score[ok], y[ok]
    n1, n0 = y.sum(), (~y).sum()
    if n1 == 0 or n0 == 0:
        return float("nan")
    from scipy.stats import rankdata
    r = rankdata(score)
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def boot(scores, y, groups, n=2000, seed=0, within=None):
    """Cluster bootstrap over groups: {name: (auroc, lo, hi)} and the draws. within: per-item stratum (kinds);
    the AUROC is then pooled within strata (mean of per-stratum AUROCs weighted by positive x negative pairs)."""
    y = np.asarray(y, bool)
    groups = np.asarray(groups)
    ug = np.unique(groups)
    idx = {g: np.flatnonzero(groups == g) for g in ug}
    rng = np.random.default_rng(seed)

    def au(s, yy, ww):
        if ww is None:
            return auroc(s, yy)
        tot, wt = 0.0, 0.0
        for k in np.unique(ww):
            m = ww == k
            a = auroc(s[m], yy[m])
            w = yy[m].sum() * (~yy[m]).sum()
            if np.isfinite(a) and w > 0:
                tot, wt = tot + a * w, wt + w
        return tot / wt if wt else float("nan")

    W = None if within is None else np.asarray(within)
    S = {k: np.asarray(v, float) for k, v in scores.items()}
    point = {k: au(v, y, W) for k, v in S.items()}
    draws = {k: [] for k in S}
    for _ in range(n):
        ii = np.concatenate([idx[g] for g in rng.choice(ug, len(ug))])
        for k, v in S.items():
            draws[k].append(au(v[ii], y[ii], None if W is None else W[ii]))
    draws = {k: np.array(v) for k, v in draws.items()}

    def ci(d):
        d = d[np.isfinite(d)]
        return (float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))) if len(d) else (np.nan, np.nan)

    res = {k: (point[k], *ci(draws[k])) for k in S}
    return res, draws, ci

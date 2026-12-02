"""Experiment 2 (attention as the optimal gain): reference centres, measured as the heads' are (part B's
sequences of seed 0): how far simple centres lie from the optimal prediction of token j from the others,
loo_j, in spreads sqrt(Var(y_j | y_−j)), and their error about θ_j relative to the optimum's P_j.

  uniform  the plain average of the other tokens (an averaging head with no calibration)
  sm       the optimal softmax head's centre (equal to loo in the static tasks)
  target   loo_target, the optimal estimate of the target from the others
  last     the measurement of the token before j (a centre by recency alone)
  loo      the optimum itself (distance 0)
Cached as exp2/references.
"""

import torch

from .. import settings
from . import measure as M
from . import tasks


def ref_centres():
    """Per task and reference centre: the median distance from loo in spreads, the share within half a
    spread, R² against loo, the error about θ_j over the optimum's, and the median distance per token."""
    out = {}
    with settings.default_dtype(torch.float64):
        for task in tasks.TASKS:
            batch = tasks.draw(task, M.NCAL, torch.Generator().manual_seed(2024))
            opt = tasks.optimal(task, batch["y"], batch["sigma"])
            batch = {k: v[: M.NCEN] for k, v in batch.items()}
            opt = {k: v[: M.NCEN] for k, v in opt.items() if v.dim() > 0}
            y, n = batch["y"], tasks.N
            uniform = (y.sum(1, keepdim=True) - y) / (n - 1)
            last = torch.cat([y[:, 1:2], y[:, :-1]], 1)  # token j−1's y (token 1's for j = 0)
            spread = opt["var_loo"].sqrt()
            res = {}
            for name, centre in (("uniform", uniform), ("sm", opt["sm"]), ("target", opt["loo_target"]),
                                 ("last", last), ("loo", opt["loo"])):
                distance = (centre - opt["loo"]).abs() / spread
                res[name] = dict(dist_med=float(distance.median()),
                                 within_half=float((distance < 0.5).double().mean()),
                                 r2_loo=M.r2(centre, opt["loo"]),
                                 err_ratio=float(((centre - batch["theta"]) ** 2).mean() / opt["P"].mean()),
                                 dist_tok=[float(distance[:, j].median()) for j in range(n)])
            out[task] = res
    return out
